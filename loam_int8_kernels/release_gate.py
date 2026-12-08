"""Replay controller decisions before releasing a quantized edge model."""

from dataclasses import dataclass, field
from math import isfinite

from .execution import run_float, run_int8
from .matrix import Matrix
from .saturation import saturation


@dataclass(frozen=True)
class ReleasePolicy:
    trip_at: float
    float_guard: float
    max_score_error: float
    max_clipped_share: float
    minimum_cases: int

    def __post_init__(self):
        values = (self.trip_at, self.float_guard, self.max_score_error, self.max_clipped_share)
        if (not all(isfinite(value) for value in values) or self.float_guard < 0 or self.max_score_error < 0
                or not 0 <= self.max_clipped_share <= 1
                or type(self.minimum_cases) is not int or self.minimum_cases < 1):
            raise ValueError('发布判定参数无效')


@dataclass(frozen=True)
class ReplaySample:
    trace_id: str
    regime: str
    sensor_row: tuple[float, ...]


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


@dataclass(frozen=True)
class ReleaseReport:
    approved: bool
    regimes: dict[str, RegimeResult]


def replay_release(layers, quantized, samples, policies, *, tile=None, backend='python'):
    """Use floating-point fallback near the INT8 trip threshold; gate by operating regime."""
    samples = tuple(samples)
    if not policies:
        raise ValueError('至少配置一种设备运行工况')
    traces = {sample.trace_id for sample in samples}
    if len(traces) != len(samples) or any(not trace.strip() for trace in traces):
        raise ValueError('回放轨迹编号需要非空且唯一')
    cohorts = {regime: [] for regime in policies}
    for sample in samples:
        if sample.regime not in cohorts:
            raise ValueError(f'未知设备工况 {sample.regime}')
        cohorts[sample.regime].append(sample)
    layers = tuple(layers)
    quantized = tuple(quantized)
    reference_graph = tuple((layer.name, layer.weights.shape, layer.activation) for layer in layers)
    candidate_graph = tuple((layer.name, layer.weights.data.shape, layer.activation) for layer in quantized)
    if not layers or reference_graph != candidate_graph:
        raise ValueError('量化图和参考图的层次、形状和激活必须对应')
    if layers[-1].weights.shape[1] != 1:
        raise ValueError('控制模型必须输出单个停机评分')

    reports = {}
    output = layers[-1].name
    for regime, entries in cohorts.items():
        policy = policies[regime]
        result = reports[regime] = RegimeResult(cases=len(entries))
        if len(entries) < policy.minimum_cases:
            result.blockers.append('insufficient_cases')
        if not entries:
            continue
        inputs = Matrix(tuple(sample.sensor_row for sample in entries))
        expected = run_float(layers, inputs)[output].rows
        actual = run_int8(quantized, inputs, tile=tile, backend=backend)
        current = inputs
        for layer in quantized:
            observed = saturation(current, layer.input_params)
            clipped = observed['outside_high'] + observed['outside_low']
            share = clipped / observed['samples']
            result.layer_clipping[layer.name] = share
            if share > policy.max_clipped_share:
                result.blockers.append(f'activation_clipping:{layer.name}')
            current = actual[layer.name]
        for sample, (reference,), (approximate,) in zip(entries, expected, actual[output].rows, strict=True):
            error = abs(reference - approximate)
            result.peak_error = max(error, result.peak_error)
            if error > policy.max_score_error:
                result.score_violations.append(sample.trace_id)
            if abs(approximate - policy.trip_at) <= policy.float_guard:
                result.float_controls += 1
                continue
            result.quantized_controls += 1
            if reference >= policy.trip_at > approximate:
                result.missed_trips.append(sample.trace_id)
            elif approximate >= policy.trip_at > reference:
                result.false_trips.append(sample.trace_id)
        if result.quantized_controls == 0:
            result.blockers.append('no_quantized_controls')
        if result.missed_trips or result.false_trips:
            result.blockers.append('control_mismatch')
        if result.score_violations:
            result.blockers.append('score_error')
    return ReleaseReport(all(not result.blockers for result in reports.values()), reports)
