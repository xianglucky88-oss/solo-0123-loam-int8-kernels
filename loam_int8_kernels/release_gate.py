"""Replay controller decisions before releasing a quantized edge model.

回放支持按调用者声明的工况给出策略与激活配置：

* ``ReleasePolicy`` 在原有阈值保护带、评分误差、越界比例、最小样本数之外，
  新增 ``max_float_review_ratio``（允许的浮点复判比例）；
* ``replay_release`` 的 ``quantized`` 可以是旧的单一量化图（默认旧行为）、
  ``工况 -> 量化图`` 映射，或 :class:`RegimeCalibration`（配合
  ``config_mode='per_regime'|'shared'`` 切换）；
* 每条轨迹都产出 :class:`TraceVerdict`：INT8 分数、浮点分数、是否进入保护带
  复判、复判后最终停机决定；
* 阻挡报告按工况给出涉及的轨迹编号，缺样本时不允许跨工况补足；
* :func:`check_batch_row_consistency` 核对混批与逐条回放的分数、复判与
  最终停机决定一致。
"""

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Mapping

from .execution import run_float, run_int8
from .matrix import Matrix
from .regime_calibration import CONFIG_PER_REGIME, RegimeCalibration
from .saturation import saturation, saturation_rows


@dataclass(frozen=True)
class ReleasePolicy:
    trip_at: float
    float_guard: float
    max_score_error: float
    max_clipped_share: float
    minimum_cases: int
    #: 该工况允许落入阈值保护带、改由浮点复判的轨迹比例上限；None 表示不限制。
    max_float_review_ratio: float | None = None

    def __post_init__(self):
        values = (self.trip_at, self.float_guard, self.max_score_error, self.max_clipped_share)
        if (not all(isfinite(value) for value in values) or self.float_guard < 0 or self.max_score_error < 0
                or not 0 <= self.max_clipped_share <= 1
                or type(self.minimum_cases) is not int or self.minimum_cases < 1):
            raise ValueError('发布判定参数无效')
        if self.max_float_review_ratio is not None and (
                not isfinite(self.max_float_review_ratio)
                or not 0 <= self.max_float_review_ratio <= 1):
            raise ValueError('浮点复判比例上限须在 [0, 1] 之间')


@dataclass(frozen=True)
class ReplaySample:
    trace_id: str
    regime: str
    sensor_row: tuple[float, ...]


@dataclass(frozen=True)
class TraceVerdict:
    """单条轨迹的回放结论：分数、保护带复判标记与最终停机决定。"""

    trace_id: str
    regime: str
    float_score: float
    int8_score: float
    score_error: float
    #: INT8 评分是否落在阈值保护带内（需要浮点复判）。
    review: bool
    #: 仅按 INT8 评分得到的停机判断。
    quantized_trip: bool
    #: 应用保护带复判规则后的最终停机决定（保护带内以浮点评分为准）。
    final_trip: bool
    #: 最终决定的来源：``quantized`` 或 ``float_review``。
    decision_source: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RegimeResult:
    cases: int = 0
    quantized_controls: int = 0
    float_controls: int = 0
    missed_trips: list[str] = field(default_factory=list)
    false_trips: list[str] = field(default_factory=list)
    score_violations: list[str] = field(default_factory=list)
    peak_error: float = 0.0
    layer_clipping: dict[str, float] = field(default_factory=dict)
    blockers: list[str] = field(default_factory=list)
    #: 浮点复判轨迹占本工况全部轨迹的比例。
    float_review_ratio: float = 0.0
    #: 策略要求的最少样本数。
    required_cases: int = 0
    #: 进入浮点复判的轨迹编号。
    review_traces: list[str] = field(default_factory=list)
    #: 每层出现激活越界元素的轨迹编号（层名 -> 轨迹编号列表）。
    clipping_traces: dict[str, list[str]] = field(default_factory=dict)
    #: 每条轨迹命中的阻挡代码（轨迹编号 -> 代码列表）。
    trace_blockers: dict[str, list[str]] = field(default_factory=dict)
    #: 每条轨迹的完整回放结论。
    verdicts: dict[str, TraceVerdict] = field(default_factory=dict)


@dataclass(frozen=True)
class ReleaseReport:
    approved: bool
    regimes: dict[str, RegimeResult]
    #: 每个被阻挡工况涉及的轨迹编号（按出现顺序去重）；空元组表示工况无轨迹。
    blocked_regimes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: 每个工况命中的阻挡代码。
    blocking_codes: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data['blocking_traces'] = list(self.blocking_traces)
        return data

    @property
    def blocking_traces(self) -> tuple[str, ...]:
        seen: list[str] = []
        for trace_ids in self.blocked_regimes.values():
            for trace_id in trace_ids:
                if trace_id not in seen:
                    seen.append(trace_id)
        return tuple(seen)


@dataclass(frozen=True)
class BatchRowConsistency:
    """混批（按工况成批）与逐条回放的一致性核对结果。"""

    consistent: bool
    compared: int
    max_float_score_diff: float
    max_int8_score_diff: float
    max_score_error_diff: float
    mismatches: tuple[dict, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class HoldoutValidation:
    """保留未参与校准轨迹的留验结果。"""

    report: ReleaseReport
    holdout_trace_ids: tuple[str, ...]
    calibration_trace_ids: tuple[str, ...]
    disjoint: bool

    @property
    def approved(self) -> bool:
        return self.report.approved and self.disjoint

    def to_dict(self) -> dict:
        return {
            'approved': self.approved,
            'disjoint': self.disjoint,
            'holdout_trace_ids': list(self.holdout_trace_ids),
            'calibration_trace_ids': list(self.calibration_trace_ids),
            'release': self.report.to_dict(),
        }


def classify_score(reference: float, approximate: float, policy: ReleasePolicy) -> dict:
    """统一的阈值保护带判定，混批与逐条路径共用，保证决定对应一致。"""
    error = abs(reference - approximate)
    review = abs(approximate - policy.trip_at) <= policy.float_guard
    quantized_trip = approximate >= policy.trip_at
    if review:
        return {
            'error': error,
            'review': True,
            'quantized_trip': quantized_trip,
            'final_trip': reference >= policy.trip_at,
            'decision_source': 'float_review',
        }
    return {
        'error': error,
        'review': False,
        'quantized_trip': quantized_trip,
        'final_trip': quantized_trip,
        'decision_source': 'quantized',
    }


def _float_topology(layers):
    return tuple((layer.name, layer.weights.shape, layer.activation) for layer in layers)


def _quant_topology(graph):
    return tuple((layer.name, layer.weights.data.shape, layer.activation) for layer in graph)


def check_graph_topology(layers, graph) -> None:
    """量化图与参考图的层次、形状和激活必须对应。"""
    layers = tuple(layers)
    graph = tuple(graph)
    if not layers or _float_topology(layers) != _quant_topology(graph):
        raise ValueError('量化图和参考图的层次、形状和激活必须对应')


def resolve_graph_map(quantized, policy_regimes, *, config_mode: str = CONFIG_PER_REGIME) -> dict[str, tuple]:
    """把调用者提交的激活配置解析为 工况 -> 量化图。

    支持三种提交方式：单一量化图（一套共用配置，旧行为）、工况映射、
    :class:`RegimeCalibration`（按 ``config_mode`` 选择每工况图或共用图）。
    单轨迹工况只来自 ``ReplaySample.regime``，本函数不做任何数值推断。
    """
    if isinstance(quantized, RegimeCalibration):
        return quantized.mapping(config_mode)
    if isinstance(quantized, Mapping):
        return {str(regime): tuple(graph) for regime, graph in quantized.items()}
    graph = tuple(quantized)
    return {str(regime): graph for regime in policy_regimes}


@dataclass(frozen=True)
class _CohortEvaluation:
    verdicts: dict[str, TraceVerdict]
    peak_error: float
    score_violations: tuple[str, ...]
    missed_trips: tuple[str, ...]
    false_trips: tuple[str, ...]
    quantized_controls: int
    float_controls: int
    review_traces: tuple[str, ...]
    layer_clipping: dict[str, float]
    clipping_traces: dict[str, tuple[str, ...]]
    float_review_ratio: float


def evaluate_cohort(layers, graph, entries, policy: ReleasePolicy, tile=None, *, output_name: str | None = None) -> _CohortEvaluation:
    """对同一工况的一批轨迹运行浮点对照与 INT8 回放，产出逐条结论与越界统计。"""
    entries = tuple(entries)
    if not entries:
        raise ValueError('工况回放队列不能为空')
    output = output_name or layers[-1].name
    inputs = Matrix(tuple(sample.sensor_row for sample in entries))
    expected = run_float(layers, inputs)[output].rows
    actual = run_int8(graph, inputs, tile=tile)

    layer_clipping: dict[str, float] = {}
    clipping_traces: dict[str, list[str]] = {layer.name: [] for layer in graph}
    current = inputs
    for layer in graph:
        observed = saturation(current, layer.input_params)
        clipped = observed['outside_high'] + observed['outside_low']
        layer_clipping[layer.name] = clipped / observed['samples']
        for sample, (outside_low, outside_high) in zip(entries, saturation_rows(current, layer.input_params), strict=True):
            if outside_low + outside_high > 0:
                clipping_traces[layer.name].append(sample.trace_id)
        current = actual[layer.name]

    verdicts: dict[str, TraceVerdict] = {}
    score_violations: list[str] = []
    missed_trips: list[str] = []
    false_trips: list[str] = []
    review_traces: list[str] = []
    peak_error = 0.0
    quantized_controls = 0
    float_controls = 0

    for sample, (reference,), (approximate,) in zip(entries, expected, actual[output].rows, strict=True):
        decision = classify_score(reference, approximate, policy)
        error = decision['error']
        peak_error = max(error, peak_error)
        if error > policy.max_score_error:
            score_violations.append(sample.trace_id)
        if decision['review']:
            float_controls += 1
            review_traces.append(sample.trace_id)
        else:
            quantized_controls += 1
            if reference >= policy.trip_at > approximate:
                missed_trips.append(sample.trace_id)
            elif approximate >= policy.trip_at > reference:
                false_trips.append(sample.trace_id)
        verdicts[sample.trace_id] = TraceVerdict(
            trace_id=sample.trace_id,
            regime=sample.regime,
            float_score=reference,
            int8_score=approximate,
            score_error=error,
            review=decision['review'],
            quantized_trip=decision['quantized_trip'],
            final_trip=decision['final_trip'],
            decision_source=decision['decision_source'],
        )

    cases = len(entries)
    return _CohortEvaluation(
        verdicts=verdicts,
        peak_error=peak_error,
        score_violations=tuple(score_violations),
        missed_trips=tuple(missed_trips),
        false_trips=tuple(false_trips),
        quantized_controls=quantized_controls,
        float_controls=float_controls,
        review_traces=tuple(review_traces),
        layer_clipping=layer_clipping,
        clipping_traces={name: tuple(ids) for name, ids in clipping_traces.items()},
        float_review_ratio=float_controls / cases,
    )


def replay_traces(layers, graph, samples, policy: ReleasePolicy, tile=None) -> tuple[TraceVerdict, ...]:
    """用同一套量化图回放一批同配置轨迹，按输入顺序返回逐条结论。"""
    evaluation = evaluate_cohort(layers, tuple(graph), tuple(samples), policy, tile=tile)
    return tuple(evaluation.verdicts.values())


def replay_one(layers, graph, sample: ReplaySample, policy: ReleasePolicy, tile=None) -> TraceVerdict:
    """逐条回放单条轨迹（1 行矩阵），用于与混批路径核对。"""
    return replay_traces(layers, graph, (sample,), policy, tile=tile)[0]


def replay_release(layers, quantized, samples, policies, *, tile=None,
                   config_mode: str = CONFIG_PER_REGIME) -> ReleaseReport:
    """Use floating-point fallback near the INT8 trip threshold; gate by operating regime.

    ``quantized`` 支持单一共用图（旧签名）、工况→图映射或
    :class:`RegimeCalibration`。每个策略工况独立校验样本量、越界比例、
    最大评分误差、浮点复判比例与控制分歧；任一工况不合格都阻挡发布，
    且不会用其他工况的样本补足。
    """
    samples = tuple(samples)
    if not policies:
        raise ValueError('至少配置一种设备运行工况')
    trace_ids = {sample.trace_id for sample in samples}
    if len(trace_ids) != len(samples) or any(not trace.strip() for trace in trace_ids):
        raise ValueError('回放轨迹编号需要非空且唯一')
    cohorts = {regime: [] for regime in policies}
    for sample in samples:
        if sample.regime not in cohorts:
            raise ValueError(f'未知设备工况 {sample.regime}')
        cohorts[sample.regime].append(sample)

    layers = tuple(layers)
    graph_map = resolve_graph_map(quantized, tuple(policies), config_mode=config_mode)
    if not isinstance(quantized, (RegimeCalibration, Mapping)):
        check_graph_topology(layers, quantized)
    else:
        for graph in graph_map.values():
            check_graph_topology(layers, graph)
    if layers[-1].weights.shape[1] != 1:
        raise ValueError('控制模型必须输出单个停机评分')

    output = layers[-1].name
    reports: dict[str, RegimeResult] = {}
    blocked_regimes: dict[str, tuple[str, ...]] = {}
    blocking_codes: dict[str, tuple[str, ...]] = {}

    for regime, entries in cohorts.items():
        policy = policies[regime]
        result = RegimeResult(cases=len(entries), required_cases=policy.minimum_cases)
        reports[regime] = result
        codes: list[str] = []

        if len(entries) < policy.minimum_cases:
            result.blockers.append('insufficient_cases')
            codes.append('insufficient_cases')
            for sample in entries:
                result.trace_blockers.setdefault(sample.trace_id, []).append('insufficient_cases')

        if not entries:
            blocked_regimes[regime] = ()
            blocking_codes[regime] = tuple(result.blockers)
            continue

        graph = graph_map.get(regime)
        if graph is None:
            raise ValueError(f'工况 {regime!r} 缺少激活配置，不能依靠其他工况样本补足')

        evaluation = evaluate_cohort(layers, graph, entries, policy, tile=tile, output_name=output)
        result.quantized_controls = evaluation.quantized_controls
        result.float_controls = evaluation.float_controls
        result.missed_trips = list(evaluation.missed_trips)
        result.false_trips = list(evaluation.false_trips)
        result.score_violations = list(evaluation.score_violations)
        result.peak_error = evaluation.peak_error
        result.layer_clipping = dict(evaluation.layer_clipping)
        result.float_review_ratio = evaluation.float_review_ratio
        result.review_traces = list(evaluation.review_traces)
        result.clipping_traces = {name: list(ids) for name, ids in evaluation.clipping_traces.items()}
        result.verdicts = dict(evaluation.verdicts)

        for layer_name, share in result.layer_clipping.items():
            if share > policy.max_clipped_share:
                code = f'activation_clipping:{layer_name}'
                result.blockers.append(code)
                codes.append(code)
                for trace_id in result.clipping_traces.get(layer_name, ()):
                    result.trace_blockers.setdefault(trace_id, []).append(code)

        if (policy.max_float_review_ratio is not None
                and result.float_review_ratio > policy.max_float_review_ratio):
            code = 'float_review_ratio'
            result.blockers.append(code)
            codes.append(code)
            for trace_id in result.review_traces:
                result.trace_blockers.setdefault(trace_id, []).append(code)

        if result.quantized_controls == 0:
            result.blockers.append('no_quantized_controls')
            codes.append('no_quantized_controls')
            for sample in entries:
                result.trace_blockers.setdefault(sample.trace_id, []).append('no_quantized_controls')

        if result.missed_trips or result.false_trips:
            result.blockers.append('control_mismatch')
            codes.append('control_mismatch')
            for trace_id in (*result.missed_trips, *result.false_trips):
                result.trace_blockers.setdefault(trace_id, []).append('control_mismatch')

        if result.score_violations:
            result.blockers.append('score_error')
            codes.append('score_error')
            for trace_id in result.score_violations:
                result.trace_blockers.setdefault(trace_id, []).append('score_error')

        implicated: list[str] = []
        for trace_id in result.trace_blockers:
            if trace_id not in implicated:
                implicated.append(trace_id)
        blocked_regimes[regime] = tuple(implicated)
        blocking_codes[regime] = tuple(codes)

    return ReleaseReport(
        approved=all(not result.blockers for result in reports.values()),
        regimes=reports,
        blocked_regimes=blocked_regimes,
        blocking_codes=blocking_codes,
    )


def check_batch_row_consistency(layers, quantized, samples, policies, *, tile=None,
                               config_mode: str = CONFIG_PER_REGIME,
                               numeric_tolerance: float = 1e-12) -> BatchRowConsistency:
    """核对混批回放与逐条回放的分数、复判标记和最终停机决定是否一一对应。"""
    samples = tuple(samples)
    if not samples:
        raise ValueError('一致性核对需要至少一条轨迹')
    report = replay_release(layers, quantized, samples, policies, tile=tile, config_mode=config_mode)
    graph_map = resolve_graph_map(quantized, tuple(policies), config_mode=config_mode)

    mismatches: list[dict] = []
    max_float_diff = 0.0
    max_int8_diff = 0.0
    max_error_diff = 0.0
    for sample in samples:
        graph = graph_map.get(sample.regime)
        if graph is None:
            raise ValueError(f'工况 {sample.regime!r} 缺少激活配置')
        row_verdict = replay_one(layers, graph, sample, policies[sample.regime], tile=tile)
        batch_verdict = report.regimes[sample.regime].verdicts[sample.trace_id]
        float_diff = abs(row_verdict.float_score - batch_verdict.float_score)
        int8_diff = abs(row_verdict.int8_score - batch_verdict.int8_score)
        error_diff = abs(row_verdict.score_error - batch_verdict.score_error)
        max_float_diff = max(max_float_diff, float_diff)
        max_int8_diff = max(max_int8_diff, int8_diff)
        max_error_diff = max(max_error_diff, error_diff)
        class_match = (
            row_verdict.review == batch_verdict.review
            and row_verdict.quantized_trip == batch_verdict.quantized_trip
            and row_verdict.final_trip == batch_verdict.final_trip
            and row_verdict.decision_source == batch_verdict.decision_source
        )
        if (float_diff > numeric_tolerance or int8_diff > numeric_tolerance
                or error_diff > numeric_tolerance or not class_match):
            mismatches.append({
                'trace_id': sample.trace_id,
                'regime': sample.regime,
                'float_score_batch': batch_verdict.float_score,
                'float_score_row': row_verdict.float_score,
                'int8_score_batch': batch_verdict.int8_score,
                'int8_score_row': row_verdict.int8_score,
                'float_diff': float_diff,
                'int8_diff': int8_diff,
                'class_match': class_match,
            })
    return BatchRowConsistency(
        consistent=not mismatches,
        compared=len(samples),
        max_float_score_diff=max_float_diff,
        max_int8_score_diff=max_int8_diff,
        max_score_error_diff=max_error_diff,
        mismatches=tuple(mismatches),
    )


def assert_batch_row_consistency(layers, quantized, samples, policies, *, tile=None,
                                 config_mode: str = CONFIG_PER_REGIME,
                                 numeric_tolerance: float = 1e-12) -> BatchRowConsistency:
    """核对混批与逐条一致；不一致时抛出 ``AssertionError`` 并附带差异明细。"""
    consistency = check_batch_row_consistency(
        layers, quantized, samples, policies, tile=tile,
        config_mode=config_mode, numeric_tolerance=numeric_tolerance)
    if not consistency.consistent:
        raise AssertionError(f'混批与逐条回放不一致: {consistency.mismatches}')
    return consistency


# 语义别名。
batch_row_consistency = check_batch_row_consistency


def validate_holdout(layers, quantized, holdout_samples, policies, *,
                     calibration_trace_ids=(), tile=None,
                     config_mode: str = CONFIG_PER_REGIME) -> HoldoutValidation:
    """用保留的、未参与校准的轨迹验证配置；核对校准/留验编号不重叠。"""
    holdout_samples = tuple(holdout_samples)
    holdout_ids = tuple(sample.trace_id for sample in holdout_samples)
    calibration_ids = tuple(calibration_trace_ids)
    disjoint = not (set(holdout_ids) & set(calibration_ids))
    report = replay_release(layers, quantized, holdout_samples, policies,
                            tile=tile, config_mode=config_mode)
    return HoldoutValidation(
        report=report,
        holdout_trace_ids=holdout_ids,
        calibration_trace_ids=calibration_ids,
        disjoint=disjoint,
    )


# 留验评估别名。
evaluate_holdout = validate_holdout


def make_release_policy(*, trip_at, float_guard=0.0, max_score_error=1.0,
                        max_clipped_share=1.0, minimum_cases=1,
                        max_float_review_ratio=None,
                        max_review_ratio=None,
                        max_float_controls_ratio=None) -> ReleasePolicy:
    """构造 :class:`ReleasePolicy`，兼容“浮点复判比例上限”的不同命名。

    ``max_review_ratio`` 与 ``max_float_controls_ratio`` 都是
    ``max_float_review_ratio`` 的别名；同时给出时以显式的
    ``max_float_review_ratio`` 为准。
    """
    if max_float_review_ratio is None:
        max_float_review_ratio = max_review_ratio if max_review_ratio is not None else max_float_controls_ratio
    return ReleasePolicy(
        trip_at=trip_at,
        float_guard=float_guard,
        max_score_error=max_score_error,
        max_clipped_share=max_clipped_share,
        minimum_cases=minimum_cases,
        max_float_review_ratio=max_float_review_ratio,
    )
