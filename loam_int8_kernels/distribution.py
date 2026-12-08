"""逐层、逐输出列核对两条分布路径首次出现差异的位置。

泵站场景里共同激活范围会掩盖少数工况的分布偏移。本模块对浮点参考图与
INT8 图（或任意两组同名逐层输出）按层顺序、按输出列顺序计算分布差异，
返回第一个超过阈值的 ``(层, 输出列)``，并保留全部层列间隙供复核。

模型可以只有两层，但各输出列尺度可以刻意不同（例如某列权重峰值为
``1e3``、另一列为 ``1e-3``）；因此差异定位始终细化到列，避免全局标量
误差被大尺度列主导、把小尺度列上的首次偏移漏掉。
"""

from dataclasses import asdict, dataclass
from statistics import mean
from typing import Mapping, Sequence

from .execution import run_float, run_int8
from .matrix import Matrix

METRIC_MAX_ABS = 'max_abs'
METRIC_MEAN_ABS = 'mean_abs'
METRIC_RANGE_GAP = 'range_gap'
METRIC_MEAN_GAP = 'mean_gap'
METRICS = (METRIC_MAX_ABS, METRIC_MEAN_ABS, METRIC_RANGE_GAP, METRIC_MEAN_GAP)


@dataclass(frozen=True)
class ColumnDistribution:
    """单个层输出列的确定性分布摘要。"""

    layer: str
    layer_index: int
    column: int
    count: int
    low: float
    high: float
    mean: float
    peak_abs: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ColumnGap:
    """某一层某一输出列上两条分布的差异。"""

    layer: str
    layer_index: int
    column: int
    metric: str
    value: float
    threshold: float | None

    @property
    def exceeded(self) -> bool:
        return self.threshold is not None and self.value > self.threshold

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class FirstDivergence:
    """按层→列顺序扫描得到的首次分布差异位置。"""

    metric: str
    threshold: float | None
    layer: str | None
    layer_index: int | None
    column: int | None
    value: float | None
    gaps: tuple[ColumnGap, ...]

    @property
    def found(self) -> bool:
        return self.layer is not None

    def to_dict(self) -> dict:
        return {
            'metric': self.metric,
            'threshold': self.threshold,
            'layer': self.layer,
            'layer_index': self.layer_index,
            'column': self.column,
            'value': self.value,
            'found': self.found,
            'gaps': [gap.to_dict() for gap in self.gaps],
        }


def column_distributions(outputs: Mapping[str, Matrix], layers: Sequence) -> dict[str, tuple[ColumnDistribution, ...]]:
    """计算每个层每个输出列的 min/max/mean/peak_abs 摘要。"""
    result: dict[str, tuple[ColumnDistribution, ...]] = {}
    for layer_index, layer in enumerate(tuple(layers)):
        grid = outputs[layer.name]
        columns = []
        for column_index in range(grid.shape[1]):
            values = tuple(row[column_index] for row in grid.rows)
            columns.append(ColumnDistribution(
                layer=layer.name,
                layer_index=layer_index,
                column=column_index,
                count=len(values),
                low=min(values),
                high=max(values),
                mean=mean(values),
                peak_abs=max(abs(value) for value in values),
            ))
        result[layer.name] = tuple(columns)
    return result


def _column_gap_value(metric: str, reference: tuple[float, ...], candidate: tuple[float, ...]) -> float:
    if metric == METRIC_MAX_ABS:
        return max(abs(a - b) for a, b in zip(reference, candidate, strict=True))
    if metric == METRIC_MEAN_ABS:
        return mean(abs(a - b) for a, b in zip(reference, candidate, strict=True))
    if metric == METRIC_RANGE_GAP:
        return max(abs(min(reference) - min(candidate)), abs(max(reference) - max(candidate)))
    if metric == METRIC_MEAN_GAP:
        return abs(mean(reference) - mean(candidate))
    raise ValueError(f'未知分布差异度量 {metric}；可选 {METRICS}')


def distribution_gaps(layers, reference_outputs: Mapping[str, Matrix],
                      candidate_outputs: Mapping[str, Matrix], *,
                      metric: str = METRIC_MAX_ABS,
                      threshold: float | None = None) -> tuple[ColumnGap, ...]:
    """按层顺序、列顺序计算全部层列差异。

    ``reference_outputs`` 与 ``candidate_outputs`` 必须包含同名层且形状一致；
    配对类度量（max_abs/mean_abs）要求两行集合按相同轨迹顺序对齐。
    """
    if metric not in METRICS:
        raise ValueError(f'未知分布差异度量 {metric}')
    gaps: list[ColumnGap] = []
    for layer_index, layer in enumerate(tuple(layers)):
        if layer.name not in reference_outputs or layer.name not in candidate_outputs:
            raise ValueError(f'逐层输出缺少层 {layer.name!r}')
        reference = reference_outputs[layer.name]
        candidate = candidate_outputs[layer.name]
        if reference.shape != candidate.shape:
            raise ValueError(f'层 {layer.name} 的对照与候选输出形状不一致')
        for column_index in range(reference.shape[1]):
            ref_column = tuple(row[column_index] for row in reference.rows)
            cand_column = tuple(row[column_index] for row in candidate.rows)
            value = _column_gap_value(metric, ref_column, cand_column)
            gaps.append(ColumnGap(layer.name, layer_index, column_index, metric, value, threshold))
    return tuple(gaps)


def first_distribution_divergence(layers, reference_outputs: Mapping[str, Matrix],
                                   candidate_outputs: Mapping[str, Matrix], *,
                                   metric: str = METRIC_MAX_ABS,
                                   threshold: float | None = None) -> FirstDivergence:
    """返回首次超过 ``threshold`` 的层列位置；没有任何间隙超限时 ``found=False``。"""
    gaps = distribution_gaps(layers, reference_outputs, candidate_outputs, metric=metric, threshold=threshold)
    for gap in gaps:
        if gap.exceeded:
            return FirstDivergence(metric, threshold, gap.layer, gap.layer_index,
                                   gap.column, gap.value, gaps)
    first = gaps[0] if gaps else None
    return FirstDivergence(metric, threshold, None, None, None,
                           first.value if first is not None else None, gaps)


def locate_input_divergence(layers, probes: Matrix, graph, *, metric: str = METRIC_MAX_ABS,
                            threshold: float | None = None, tile=None) -> FirstDivergence:
    """在同一批输入上运行浮点图与给定 INT8 图，定位量化分布差异首次出现位置。"""
    reference = run_float(layers, probes)
    candidate = run_int8(tuple(graph), probes, tile=tile)
    return first_distribution_divergence(layers, reference, candidate, metric=metric, threshold=threshold)


# 语义别名，方便按“分布首次差异定位”的不同叫法调用。
locate_distribution_divergence = first_distribution_divergence
distribution_first_gap = first_distribution_divergence
locate_first_divergence = first_distribution_divergence
first_gap_location = first_distribution_divergence
