"""诊断会话：整批、乱序、分批提交证据得到一致结果。

求解器对观测的处理是交换且幂等的：可行区间只依赖观测集合。会话负责维护
已提交的轨迹与日志，重复轨迹（编号不同但标称读数与日志完全相同）得到
相同的诊断状态与可行区间。
"""

from copy import deepcopy

from .diagnosis import diagnose
from .schema import Case, Observation, Trajectory, load_case


class DiagnosticSession:
    def __init__(self, document: dict):
        self._template = load_case(document)
        self._trajectories = {traj.trajectory: traj for traj in self._template.trajectories}

    @property
    def template(self) -> Case:
        return self._template

    def submit_all(self) -> dict:
        return self._diagnose(list(self._trajectories.values()))

    def submit_shuffled(self) -> dict:
        ordered = sorted(self._trajectories.values(),
                         key=lambda traj: (-traj.trajectory, len(traj.logs)))
        return self._diagnose(ordered)

    def submit_batches(self, batch_count: int = 3) -> list[dict]:
        ordered = sorted(self._trajectories.values(), key=lambda traj: traj.trajectory)
        batches = [[] for _ in range(batch_count)]
        for index, trajectory in enumerate(ordered):
            batches[index % batch_count].append(trajectory)
        return [self._diagnose(batch) for batch in batches if batch]

    def append_duplicate_trajectory(self, source_id: int, new_id: int) -> dict:
        """附加一条编号不同、标称读数与日志完全相同的轨迹后重新诊断。"""
        source = self._trajectories[source_id]
        duplicate_logs = tuple(
            Observation(new_id, obs.layer, obs.column, obs.lower, obs.upper)
            for obs in source.logs)
        duplicate = Trajectory(new_id, source.nominal, duplicate_logs)
        trajectories = list(self._trajectories.values()) + [duplicate]
        return self._diagnose(trajectories)

    def _diagnose(self, trajectories: list[Trajectory]) -> dict:
        case = deepcopy(self._template)
        object.__setattr__(case, 'trajectories', tuple(trajectories))
        return diagnose(case)
