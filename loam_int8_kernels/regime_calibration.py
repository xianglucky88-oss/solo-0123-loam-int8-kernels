"""按设备工况采集激活范围并校准。

全天混合校准会让数量占绝对多数的稳态轨迹把少数启动、高压临界轨迹的
激活范围“吸收”进同一个参数。本模块把校准队列按调用者声明的工况分开，
每个工况先在参考浮点路径上采集自己的逐层激活范围，再：

* 为每个工况生成一套可切换的逐图层 INT8 图（``graphs``）；
* 按“每个工况同等权重”聚合出一套共用激活配置（``shared``），
  工况内部重复复制多少行都不会改变聚合结果（仅受浮点求和误差影响，
  契约误差上界为 1e-6）。

单条轨迹属于哪个工况只由调用者通过 :class:`RegimeCohort` /
``ReplaySample.regime`` 提供，本模块不根据数值自行推断工况。
"""

from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping, Sequence

from .affine import fit_affine
from .float_layer import run as run_float_layer
from .layout import validated
from .matrix import Matrix
from .qparams import QParams
from .quantize import quantize
from .quant_layer import QuantLayer
from .range_estimate import activation_range, weight_ranges
from .symmetric import symmetric

#: 跨工况范围聚合方式：取覆盖全部工况的并集边界（默认，保证约束不互相掩盖）。
COMBINE_COVER = 'cover'
#: 跨工况范围聚合方式：按工况权重对端点做加权平均（每工况同等权重即算术平均）。
COMBINE_BALANCED = 'balanced'
COMBINE_MODES = (COMBINE_COVER, COMBINE_BALANCED)

#: 配置切换模式：按声明工况使用各自的校准图。
CONFIG_PER_REGIME = 'per_regime'
#: 配置切换模式：所有工况共用一套等权聚合配置。
CONFIG_SHARED = 'shared'
CONFIG_MODES = (CONFIG_PER_REGIME, CONFIG_SHARED)

#: 复制不变性契约：逐层重标定值的绝对误差不得超过百万分之一。
DUPLICATION_TOLERANCE = 1e-6


@dataclass(frozen=True)
class RegimeCohort:
    """一个工况的校准队列。

    ``inputs`` 的每一行是一条校准轨迹的传感器行（允许包含重复复制行）；
    ``trace_ids`` 可选，仅用于把校准轨迹与留验轨迹做不重叠核对。
    ``weight`` 是该工况在跨工况聚合中的权重，默认 1.0，即每个工况同等权重。
    """

    regime: str
    inputs: Matrix
    trace_ids: tuple[str, ...] = ()
    weight: float = 1.0

    def __post_init__(self):
        if not isinstance(self.regime, str) or not self.regime.strip():
            raise ValueError('工况名称需要非空字符串')
        if not isinstance(self.inputs, Matrix):
            raise ValueError('工况校准输入必须是 Matrix')
        if not all(isfinite(value) for row in self.inputs.rows for value in row):
            raise ValueError('工况校准输入需要有限数值')
        if not isinstance(self.weight, (int, float)) or not isfinite(self.weight) or self.weight <= 0:
            raise ValueError('工况校准权重须为正有限数')
        ids = tuple(self.trace_ids)
        if any(not isinstance(trace_id, str) or not trace_id.strip() for trace_id in ids):
            raise ValueError('校准轨迹编号需要非空字符串')
        if len(set(ids)) != len(ids):
            raise ValueError('同一工况的校准轨迹编号不能重复')
        object.__setattr__(self, 'trace_ids', ids)

    @property
    def cases(self) -> int:
        return self.inputs.shape[0]


@dataclass(frozen=True)
class RegimeCalibration:
    """逐工况校准结果：既包含每工况图，也包含等权聚合的共用图。"""

    layers: tuple
    regime_names: tuple[str, ...]
    ranges: dict[str, tuple[tuple[float, float], ...]]
    shared_ranges: tuple[tuple[float, float], ...]
    shared: tuple[QuantLayer, ...]
    graphs: dict[str, tuple[QuantLayer, ...]]
    regime_weights: dict[str, float]
    combine: str

    def __post_init__(self):
        if self.combine not in COMBINE_MODES:
            raise ValueError(f'未知范围聚合方式 {self.combine}')
        if not self.regime_names:
            raise ValueError('至少校准一个工况')

    @property
    def shared_config(self) -> tuple[QParams, ...]:
        """共用配置中每层输入的仿射激活参数。"""
        return tuple(layer.input_params for layer in self.shared)

    def config_for(self, regime: str, mode: str = CONFIG_PER_REGIME) -> tuple[QParams, ...]:
        """返回某工况在指定切换模式下的逐层激活配置。"""
        return tuple(layer.input_params for layer in self.graph_for(regime, mode))

    def graph_for(self, regime: str, mode: str = CONFIG_PER_REGIME) -> tuple[QuantLayer, ...]:
        """按 ``mode`` 解析该工况回放时应使用的量化图。

        ``per_regime`` 使用该工况自己的校准图；``shared`` 使用等权聚合共用图。
        """
        if mode == CONFIG_SHARED:
            return self.shared
        if mode != CONFIG_PER_REGIME:
            raise ValueError(f'未知配置切换模式 {mode}')
        try:
            return self.graphs[regime]
        except KeyError as exc:
            raise KeyError(f'工况 {regime!r} 没有对应的校准配置') from exc

    def mapping(self, mode: str = CONFIG_PER_REGIME) -> dict[str, tuple[QuantLayer, ...]]:
        """返回可直接传给 :func:`replay_release` 的 工况→量化图 映射。"""
        if mode == CONFIG_SHARED:
            return {regime: self.shared for regime in self.regime_names}
        return dict(self.graphs)

    # --- 便捷的映射式访问：cal['critical'] / cal['shared'] ---
    def __getitem__(self, key: str) -> tuple[QuantLayer, ...]:
        if key == 'shared':
            return self.shared
        return self.graphs[key]

    def __contains__(self, key: object) -> bool:
        return key == 'shared' or key in self.graphs

    def __iter__(self):
        return iter(self.regime_names)

    def __len__(self) -> int:
        return len(self.regime_names)


def normalize_cohorts(cohorts) -> dict[str, RegimeCohort]:
    """把多种队列写法规范化为保序的 工况→RegimeCohort 映射。

    接受：

    * ``{regime: Matrix}``；
    * ``{regime: RegimeCohort}``；
    * 由 :class:`RegimeCohort` 组成的序列。
    """
    if isinstance(cohorts, Mapping):
        result: dict[str, RegimeCohort] = {}
        for regime, cohort in cohorts.items():
            if isinstance(cohort, RegimeCohort):
                if cohort.regime != regime:
                    raise ValueError(f'队列键 {regime!r} 与工况名 {cohort.regime!r} 不一致')
                result[regime] = cohort
            elif isinstance(cohort, Matrix):
                result[regime] = RegimeCohort(regime, cohort)
            else:
                raise ValueError('工况队列必须是 Matrix 或 RegimeCohort')
        return result
    if isinstance(cohorts, Sequence) and not isinstance(cohorts, (str, bytes)):
        result = {}
        for cohort in cohorts:
            if not isinstance(cohort, RegimeCohort):
                raise ValueError('工况队列序列的每项必须是 RegimeCohort')
            if cohort.regime in result:
                raise ValueError(f'工况 {cohort.regime!r} 重复校准')
            result[cohort.regime] = cohort
        return result
    raise ValueError('cohorts 必须是 工况映射或 RegimeCohort 序列')


def replicate_rows(matrix: Matrix, repeats: int) -> Matrix:
    """把矩阵的整组行重复 ``repeats`` 次（``repeats`` 为含原组在内的复制倍数）。

    例如 ``repeats=32`` 会把原有每一行依次复制 32 份，形成确定性的
    “从固定样本重复复制出来的稳态轨迹批”。
    """
    if type(repeats) is not int or repeats < 1:
        raise ValueError('复制倍数须为正整数')
    return Matrix(tuple(row for row in matrix.rows for _ in range(repeats)))


def collect_layer_ranges(layers, inputs: Matrix) -> tuple[tuple[float, float], ...]:
    """在浮点参考路径上采集每层输入的 ``(low, high)`` 观测范围。

    与 :func:`loam_int8_kernels.calibrate.calibrate` 的范围采集完全同构：
    第 ``k`` 层的输入范围来自前 ``k-1`` 层浮点输出。
    """
    reference = inputs
    ranges = []
    for layer in validated(layers):
        ranges.append(activation_range(reference))
        reference = run_float_layer(layer, reference)
    return tuple(ranges)


def combine_ranges(ranges_by_regime: Mapping[str, Sequence[tuple[float, float]]],
                   weights: Mapping[str, float], mode: str = COMBINE_COVER) -> tuple[tuple[float, float], ...]:
    """按工况权重聚合逐层范围。

    ``cover`` 取各工况端点的并集（最小下界、最大上界），任何工况的约束
    都不会被其他工况掩盖；``balanced`` 对端点做加权平均，每工况权重相等
    时即等权平均。两种方式都只依赖每个工况的极值，因此工况内部复制行
    不改变结果。
    """
    if mode not in COMBINE_MODES:
        raise ValueError(f'未知范围聚合方式 {mode}')
    names = tuple(ranges_by_regime)
    if not names:
        raise ValueError('至少需要一个工况的范围')
    layer_count = len(ranges_by_regime[names[0]])
    if any(len(ranges_by_regime[name]) != layer_count for name in names):
        raise ValueError('各工况的逐层范围数量不一致')
    total_weight = sum(weights[name] for name in names)
    combined = []
    for layer_index in range(layer_count):
        endpoints = tuple(ranges_by_regime[name][layer_index] for name in names)
        if mode == COMBINE_COVER:
            low = min(low for low, _ in endpoints)
            high = max(high for _, high in endpoints)
        else:
            low = sum(weights[name] * endpoint[0]
                      for name, endpoint in zip(names, endpoints, strict=True)) / total_weight
            high = sum(weights[name] * endpoint[1]
                       for name, endpoint in zip(names, endpoints, strict=True)) / total_weight
            low = min(low, 0.0)
            high = max(high, 0.0)
        combined.append((low, high))
    return tuple(combined)


def build_graph(layers, activation_params) -> tuple[QuantLayer, ...]:
    """用给定的逐层激活参数组装量化图；权重仍按输出列对称量化。

    ``activation_params`` 可以是与层对齐的 ``QParams`` 序列，也可以是
    层名到 :class:`QParams` 的映射。
    """
    layers = validated(layers)
    if isinstance(activation_params, Mapping):
        params = tuple(activation_params[layer.name] for layer in layers)
    else:
        params = tuple(activation_params)
        if len(params) != len(layers):
            raise ValueError('激活参数数量与层数不一致')
    graph = []
    for layer, input_params in zip(layers, params, strict=True):
        if not isinstance(input_params, QParams):
            raise ValueError('逐层激活参数必须是 QParams')
        weights = quantize(layer.weights, symmetric(weight_ranges(layer.weights)))
        graph.append(QuantLayer(layer.name, weights, layer.bias, layer.activation, input_params))
    return tuple(graph)


def calibrate_regimes(layers, cohorts, *, combine: str = COMBINE_COVER) -> RegimeCalibration:
    """按调用者声明的工况分别校准，并产出等权聚合的共用配置。

    参数
    ----
    layers:
        浮点参考模型层链（最后一层必须输出单评分由回放入口校验）。
    cohorts:
        工况校准队列，见 :func:`normalize_cohorts`。每个工况的权重默认相等。
    combine:
        共用配置的范围聚合方式，``cover``（默认）或 ``balanced``。

    返回 :class:`RegimeCalibration`，其中 ``graphs[regime]`` 是该工况的
    专属图，``shared`` 是所有工况等权约束下的共用图。
    """
    layers = validated(layers)
    cohort_map = normalize_cohorts(cohorts)
    ranges_by_regime: dict[str, tuple[tuple[float, float], ...]] = {}
    graphs: dict[str, tuple[QuantLayer, ...]] = {}
    for regime, cohort in cohort_map.items():
        ranges = collect_layer_ranges(layers, cohort.inputs)
        ranges_by_regime[regime] = ranges
        params = tuple(fit_affine(low, high) for low, high in ranges)
        graphs[regime] = build_graph(layers, params)
    weights = {regime: cohort_map[regime].weight for regime in cohort_map}
    shared_ranges = combine_ranges(ranges_by_regime, weights, combine)
    shared_params = tuple(fit_affine(low, high) for low, high in shared_ranges)
    shared = build_graph(layers, shared_params)
    return RegimeCalibration(
        layers=tuple(layers),
        regime_names=tuple(cohort_map),
        ranges=ranges_by_regime,
        shared_ranges=shared_ranges,
        shared=shared,
        graphs=graphs,
        regime_weights=weights,
        combine=combine,
    )


@dataclass(frozen=True)
class DuplicationInvariance:
    """复制稳态组前后，临界轨迹重标定结果与分类的不变性核对。"""

    duplicated_regime: str
    repeats: int
    probe_trace_ids: tuple[str, ...]
    max_layer_output_abs_error: float
    max_scale_abs_error: float
    max_zero_abs_error: int
    layer_errors: dict[str, float] = field(default_factory=dict)
    class_pairs: tuple[dict, ...] = ()
    classification_stable: bool = True
    tolerance: float = DUPLICATION_TOLERANCE

    @property
    def passed(self) -> bool:
        return (self.classification_stable
                and self.max_layer_output_abs_error <= self.tolerance
                and self.max_scale_abs_error <= self.tolerance)

    def to_dict(self) -> dict:
        return {
            'duplicated_regime': self.duplicated_regime,
            'repeats': self.repeats,
            'probe_trace_ids': list(self.probe_trace_ids),
            'max_layer_recalibration_abs_error': self.max_layer_output_abs_error,
            'max_qparams_scale_abs_error': self.max_scale_abs_error,
            'max_qparams_zero_abs_error': self.max_zero_abs_error,
            'layer_errors': dict(self.layer_errors),
            'class_pairs': [dict(pair) for pair in self.class_pairs],
            'classification_stable': self.classification_stable,
            'tolerance': self.tolerance,
            'passed': self.passed,
        }


def _verdict_class(report_regime_result, trace_id):
    verdict = report_regime_result.verdicts.get(trace_id)
    if verdict is None:
        return None
    return (bool(verdict.review), bool(verdict.final_trip), verdict.decision_source,
            bool(verdict.quantized_trip))


def check_duplication_invariance(layers, cohorts, *, duplicated_regime: str, repeats: int,
                                 probe_samples, policy, probe_regime: str | None = None,
                                 combine: str = COMBINE_COVER, tile=None,
                                 tolerance: float = DUPLICATION_TOLERANCE) -> DuplicationInvariance:
    """核对“复制整个稳态组不改变临界轨迹分类、逐层重标定误差 ≤ 1e-6”。

    做法：

    1. 用原始队列校准得到 ``cal_base``；
    2. 把 ``duplicated_regime`` 的整组输入行复制 ``repeats`` 份，其余工况
       原样保留，再以相同的每工况等权设置校准得到 ``cal_dup``；
    3. 用两者的**共用等权配置图**分别回放同一条（批）临界留验轨迹，
       逐层出计算输出的最大绝对误差与 QParams 尺度差；
    4. 比较每条探针轨迹的复判标记与最终停机分类。

    探针轨迹的工况由 ``probe_samples`` 中每条 ``ReplaySample.regime`` 提供；
    ``probe_regime`` 仅用于选择策略（默认取探针中出现的唯一工况）。
    """
    from .release_gate import ReplaySample, replay_release  # 局部导入避免循环

    cohort_map = normalize_cohorts(cohorts)
    if duplicated_regime not in cohort_map:
        raise ValueError(f'待复制工况 {duplicated_regime!r} 不在校准队列中')
    if type(repeats) is not int or repeats < 1:
        raise ValueError('复制倍数须为正整数')
    probe_samples = tuple(probe_samples)
    if not probe_samples:
        raise ValueError('需要至少一条临界探针轨迹')
    regimes_in_probe = {sample.regime for sample in probe_samples}
    if probe_regime is None:
        if len(regimes_in_probe) != 1:
            raise ValueError('多工况探针需显式指定 probe_regime')
        probe_regime = next(iter(regimes_in_probe))
    if probe_regime not in regimes_in_probe:
        raise ValueError('probe_regime 与探针轨迹工况不一致')

    cal_base = calibrate_regimes(layers, cohort_map, combine=combine)
    duplicated_map = dict(cohort_map)
    base_cohort = cohort_map[duplicated_regime]
    duplicated_inputs = replicate_rows(base_cohort.inputs, repeats)
    duplicated_map[duplicated_regime] = RegimeCohort(
        duplicated_regime, duplicated_inputs, trace_ids=(), weight=base_cohort.weight)
    cal_dup = calibrate_regimes(layers, duplicated_map, combine=combine)

    probe_matrix = Matrix(tuple(sample.sensor_row for sample in probe_samples))
    base_outputs = run_int8_graphs(cal_base.shared, probe_matrix, tile=tile)
    dup_outputs = run_int8_graphs(cal_dup.shared, probe_matrix, tile=tile)

    layer_errors: dict[str, float] = {}
    max_layer_error = 0.0
    for layer in cal_base.shared:
        base_grid = base_outputs[layer.name]
        dup_grid = dup_outputs[layer.name]
        if base_grid.shape != dup_grid.shape:
            raise ValueError('复制前后逐层输出形状不一致')
        layer_max = max(abs(a - b) for left, right in zip(base_grid.rows, dup_grid.rows, strict=True)
                        for a, b in zip(left, right, strict=True))
        layer_errors[layer.name] = layer_max
        max_layer_error = max(max_layer_error, layer_max)

    max_scale_error = 0.0
    max_zero_error = 0
    for base_layer, dup_layer in zip(cal_base.shared, cal_dup.shared, strict=True):
        max_scale_error = max(max_scale_error, abs(base_layer.input_params.scale - dup_layer.input_params.scale))
        max_zero_error = max(max_zero_error, abs(base_layer.input_params.zero - dup_layer.input_params.zero))

    policies = {probe_regime: policy}
    report_base = replay_release(layers, cal_base.shared, probe_samples, policies, tile=tile)
    report_dup = replay_release(layers, cal_dup.shared, probe_samples, policies, tile=tile)
    base_result = report_base.regimes[probe_regime]
    dup_result = report_dup.regimes[probe_regime]

    class_pairs = []
    stable = True
    for sample in probe_samples:
        base_class = _verdict_class(base_result, sample.trace_id)
        dup_class = _verdict_class(dup_result, sample.trace_id)
        pair = {'trace_id': sample.trace_id, 'base': base_class, 'duplicated': dup_class}
        class_pairs.append(pair)
        if base_class != dup_class:
            stable = False

    return DuplicationInvariance(
        duplicated_regime=duplicated_regime,
        repeats=repeats,
        probe_trace_ids=tuple(sample.trace_id for sample in probe_samples),
        max_layer_output_abs_error=max_layer_error,
        max_scale_abs_error=max_scale_error,
        max_zero_abs_error=max_zero_error,
        layer_errors=layer_errors,
        class_pairs=tuple(class_pairs),
        classification_stable=stable,
        tolerance=tolerance,
    )


def run_int8_graphs(graph, inputs: Matrix, tile=None):
    """对单个量化图运行有名称逐层输出（本地辅助，避免顶层循环导入）。"""
    from .execution import run_int8
    return run_int8(graph, inputs, tile=tile)


# 调用别名：按工况校准 / 逐工况校准。
calibrate_by_regime = calibrate_regimes
calibrate_regime = calibrate_regimes
calibrate_per_regime = calibrate_regimes
verify_duplication_invariance = check_duplication_invariance
