"""零位偏移诊断求解器。

对每条轨迹把传感器读数构建为偏移变量 ``k`` 的分段函数，经符号 INT8 传播
得到每个被观测层列的分段常量整数激活，再按观测闭区间转成精确的整数可行
区间。所有轨迹的可行集求交后：

* 按“互不相邻”的闭区间输出（相邻整数必须合并）；
* 每个可行区间两端给出逐条观测的回放评分核对；
* 区间之间仍在量程内的不可行偏移给出被违反的观测与评分；
* 全局矛盾时用贪心删除产出最小矛盾集（去掉任意一项即恢复可行）。
"""

from dataclasses import dataclass
from fractions import Fraction

from .exact_int8 import Int8Model
from .piecewise import NEG_INF, POS_INF, PConst, sensor_piece, symbolic_clamp, symbolic_linear
from .schema import Case, Observation, Trajectory

ENUMERABLE_LIMIT = 1_000_000
STATUS_UNIQUE = 'unique'
STATUS_MULTIPLE = 'multiple'
STATUS_CONTRADICTION = 'contradiction'
STATUS_NO_EVIDENCE = 'no_evidence'
STATUS_INPUT_ERROR = 'input_error'


@dataclass
class SymbolicTrajectory:
    trajectory: int
    columns: dict[tuple[str, int], PConst]


def build_symbolic(model: Int8Model, trajectory: Trajectory, per_grid: tuple[int, ...]) -> SymbolicTrajectory:
    inputs = [sensor_piece(nominal, step)
              for nominal, step in zip(trajectory.nominal, per_grid, strict=True)]
    columns: dict[tuple[str, int], PConst] = {}
    current = inputs
    for spec in model.layers:
        if spec.kind == 'clamp':
            current = symbolic_clamp(spec, current)
        else:
            current = symbolic_linear(spec, current)
        for column, piece in enumerate(current):
            columns[(spec.name, column)] = piece
    return SymbolicTrajectory(trajectory.trajectory, columns)


def feasible_intervals(piece: PConst, model: Int8Model, observation: Observation,
                       lower: int, upper: int) -> list[tuple[int, int]]:
    """单条观测在 [lower, upper] 内的整数可行闭区间。"""
    intervals = []
    for index, grid_value in enumerate(piece.values):
        cut_left, cut_right = piece.cuts[index], piece.cuts[index + 1]
        # 切点 b 表示 b 与 b+1 间断，段 (cut_left, cut_right] 的整数为
        # floor(cut_left)+1 .. floor(cut_right)；哨兵侧回退到量程边界。
        seg_begin = lower if cut_left == NEG_INF else max(lower, _floor(cut_left) + 1)
        seg_end = upper if cut_right == POS_INF else min(upper, _floor(cut_right))
        if seg_begin > seg_end:
            continue
        score = model.score(observation.layer, observation.column, grid_value)
        if observation.lower <= score <= observation.upper:
            intervals.append((seg_begin, seg_end))
    return _merge_adjacent(intervals)


def _floor(value: Fraction) -> int:
    return value.numerator // value.denominator


def _merge_adjacent(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    merged = [intervals[0]]
    for begin, end in intervals[1:]:
        last_begin, last_end = merged[-1]
        if begin <= last_end + 1:
            merged[-1] = (last_begin, max(last_end, end))
        else:
            merged.append((begin, end))
    return merged


def intersect_interval_sets(left: list[tuple[int, int]],
                            right: list[tuple[int, int]]) -> list[tuple[int, int]]:
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        begin = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if begin <= end:
            result.append((begin, end))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return _merge_adjacent(result)


def diagnose(case: Case) -> dict:
    if case.errors:
        return {'status': STATUS_INPUT_ERROR, 'errors': case.errors,
                'feasible_intervals': [], 'evidence': [], 'contradiction': None}

    symbolic = {traj.trajectory: build_symbolic(case.model, traj, case.per_grid)
                for traj in case.trajectories}
    observations = [obs for traj in case.trajectories for obs in traj.logs]

    if not observations:
        return {
            'status': STATUS_NO_EVIDENCE,
            'feasible_intervals': [(case.range_lower, case.range_upper)],
            'evidence': [],
            'contradiction': None,
            'note': '没有任何留存日志，偏移量程内所有整数均与零证据相容',
        }

    per_observation = []
    feasible = [(case.range_lower, case.range_upper)]
    for observation in observations:
        piece = symbolic[observation.trajectory].columns[(observation.layer, observation.column)]
        intervals = feasible_intervals(piece, case.model, observation,
                                       case.range_lower, case.range_upper)
        per_observation.append((observation, piece, intervals))
        feasible = intersect_interval_sets(feasible, intervals)

    if not feasible:
        contradiction = _minimal_unsat(per_observation, case)
        return {
            'status': STATUS_CONTRADICTION,
            'feasible_intervals': [],
            'evidence': [_evidence_entry(obs, piece, intervals, case)
                         for obs, piece, intervals in per_observation],
            'contradiction': contradiction,
        }

    status = STATUS_UNIQUE if (len(feasible) == 1
                               and feasible[0][0] == feasible[0][1]) else STATUS_MULTIPLE
    witness = _gap_witnesses(per_observation, feasible, case)
    endpoint_checks = _endpoint_checks(per_observation, feasible, case)
    return {
        'status': status,
        'feasible_intervals': [[begin, end] for begin, end in feasible],
        'endpoint_scores': endpoint_checks,
        'infeasible_witnesses': witness,
        'evidence': [_evidence_entry(obs, piece, intervals, case)
                     for obs, piece, intervals in per_observation],
        'contradiction': None,
    }


def _evidence_entry(observation: Observation, piece: PConst,
                    intervals: list[tuple[int, int]], case: Case) -> dict:
    return {
        'trajectory': observation.trajectory,
        'layer': observation.layer,
        'column': observation.column,
        'bounds': [_num(observation.lower), _num(observation.upper)],
        'feasible_intervals': [[begin, end] for begin, end in intervals],
    }


def _endpoint_checks(per_observation, feasible, case: Case) -> list[dict]:
    checks = []
    for begin, end in feasible:
        for endpoint in (begin, end):
            scores = []
            for observation, piece, _ in per_observation:
                grid = piece.value_at(endpoint)
                score = case.model.score(observation.layer, observation.column, grid)
                scores.append({
                    'trajectory': observation.trajectory,
                    'layer': observation.layer,
                    'column': observation.column,
                    'offset': endpoint,
                    'grid_value': grid,
                    'score': _num(score),
                    'bounds': [_num(observation.lower), _num(observation.upper)],
                    'inside': observation.lower <= score <= observation.upper,
                })
            checks.append({'endpoint': endpoint, 'interval': [begin, end], 'checks': scores})
    return checks


def _gap_witnesses(per_observation, feasible, case: Case) -> list[dict]:
    witnesses = []
    gaps = _gap_ranges(feasible, case.range_lower, case.range_upper)
    enumerable = case.range_upper - case.range_lower <= ENUMERABLE_LIMIT
    for gap_begin, gap_end in gaps:
        offsets = range(gap_begin, gap_end + 1) if enumerable else (gap_begin, gap_end)
        for offset in offsets:
            violations = []
            for observation, piece, _ in per_observation:
                grid = piece.value_at(offset)
                score = case.model.score(observation.layer, observation.column, grid)
                if not observation.lower <= score <= observation.upper:
                    violations.append({
                        'trajectory': observation.trajectory,
                        'layer': observation.layer,
                        'column': observation.column,
                        'offset': offset,
                        'grid_value': grid,
                        'score': _num(score),
                        'bounds': [_num(observation.lower), _num(observation.upper)],
                    })
            witnesses.append({'offset': offset, 'gap': [gap_begin, gap_end],
                              'violations': violations})
    return witnesses


def _gap_ranges(feasible, lower: int, upper: int) -> list[tuple[int, int]]:
    gaps = []
    cursor = lower
    for begin, end in feasible:
        if cursor < begin:
            gaps.append((cursor, begin - 1))
        cursor = end + 1
    if cursor <= upper:
        gaps.append((cursor, upper))
    return gaps


def _minimal_unsat(per_observation, case: Case) -> dict:
    """贪心删除得到不可约矛盾集：每删一项都检查剩余集合是否恢复可行。"""
    remaining = list(range(len(per_observation)))
    for candidate in list(remaining):
        trial = [index for index in remaining if index != candidate]
        if _subset_feasible(per_observation, trial, case):
            continue
        remaining = trial
    mus = [per_observation[index][0] for index in remaining]
    # 独立验证不可约性
    irreducible = True
    for dropped in range(len(remaining)):
        trial = [index for pos, index in enumerate(remaining) if pos != dropped]
        if not _subset_feasible(per_observation, trial, case):
            irreducible = False
    return {
        'observations': [{
            'trajectory': obs.trajectory, 'layer': obs.layer, 'column': obs.column,
            'bounds': [_num(obs.lower), _num(obs.upper)],
        } for obs in mus],
        'irreducible': irreducible,
    }


def _subset_feasible(per_observation, indices, case: Case) -> bool:
    feasible = [(case.range_lower, case.range_upper)]
    for index in indices:
        _, _, intervals = per_observation[index]
        feasible = intersect_interval_sets(feasible, intervals)
        if not feasible:
            return False
    return True


def _num(value: Fraction):
    if value.denominator == 1:
        return value.numerator
    return float(value)
