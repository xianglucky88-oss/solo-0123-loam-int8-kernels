"""检修单与冻结 INT8 模型的加载、结构校验。

所有数值在边界处即转为 :class:`fractions.Fraction` 或严格整数，非法输入不
抛出中断，而是收集为带轨迹编号的结构化错误，由诊断器统一报告。
"""

from dataclasses import dataclass, field
from fractions import Fraction

from .exact_int8 import ACTIVATIONS, INT8_MAX, INT8_MIN, ROUND_MODES, ClampSpec, Int8Model, LinearSpec

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


@dataclass
class Observation:
    trajectory: int
    layer: str
    column: int
    lower: Fraction
    upper: Fraction


@dataclass
class Trajectory:
    trajectory: int
    nominal: tuple[int, ...]
    logs: tuple[Observation, ...]


@dataclass
class Case:
    model: Int8Model
    range_lower: int
    range_upper: int
    per_grid: tuple[int, ...]
    trajectories: tuple[Trajectory, ...]
    errors: list[dict] = field(default_factory=list)


def _fraction(value, label: str, errors: list[dict], trajectory=None) -> Fraction | None:
    if isinstance(value, bool):
        errors.append(_error(f'{label} 必须是数值', trajectory, value))
        return None
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            pass
    errors.append(_error(f'{label} 必须是整数或精确十进制字符串', trajectory, value))
    return None


def _integer(value, label: str, errors: list[dict], trajectory=None) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(_error(f'{label} 必须是整数', trajectory, value))
        return None
    return value


def _error(message: str, trajectory, value) -> dict:
    item = {'message': message, 'value': _safe(value)}
    if trajectory is not None:
        item['trajectory'] = trajectory
    return item


def _safe(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _check_int_bounds(value: int, lower: int, upper: int, label: str,
                      errors: list[dict], trajectory=None) -> bool:
    if not lower <= value <= upper:
        errors.append(_error(f'{label} 超出 [{lower}, {upper}]', trajectory, value))
        return False
    return True


def load_model(spec: dict, errors: list[dict]) -> Int8Model | None:
    if not isinstance(spec, dict) or not isinstance(spec.get('layers'), list) or not spec['layers']:
        errors.append(_error('模型必须包含非空 layers 列表', None, spec))
        return None
    layers = []
    seen_names = set()
    previous_width = None
    for index, layer_spec in enumerate(spec['layers']):
        if not isinstance(layer_spec, dict):
            errors.append(_error(f'第 {index} 层必须是对象', None, layer_spec))
            return None
        kind = layer_spec.get('kind', 'linear')
        name = layer_spec.get('name', f'layer_{index}')
        if not isinstance(name, str) or not name.strip():
            errors.append(_error(f'第 {index} 层名称非法', None, name))
            return None
        if name in seen_names:
            errors.append(_error(f'层名 {name} 重复', None, name))
            return None
        seen_names.add(name)
        round_mode = layer_spec.get('round_mode', spec.get('round_mode', 'half_up'))
        if round_mode not in ROUND_MODES:
            errors.append(_error(f'层 {name} 舍入模式非法（允许 {ROUND_MODES}）', None, round_mode))
            return None
        activation = layer_spec.get('activation', 'identity')
        if activation not in ACTIVATIONS:
            errors.append(_error(f'层 {name} 激活非法（允许 {ACTIVATIONS}）', None, activation))
            return None
        qmin = layer_spec.get('qmin', INT8_MIN)
        qmax = layer_spec.get('qmax', INT8_MAX)
        if not isinstance(qmin, int) or isinstance(qmin, bool) or not isinstance(qmax, int) or isinstance(qmax, bool):
            errors.append(_error(f'层 {name} 饱和边界必须为整数', None, (qmin, qmax)))
            return None
        if not INT8_MIN <= qmin < qmax <= INT8_MAX:
            errors.append(_error(f'层 {name} 饱和边界非法，须满足 INT8 范围内 qmin<qmax', None, (qmin, qmax)))
            return None
        scale = _fraction(layer_spec.get('output_scale', layer_spec.get('scale')),
                          f'层 {name} 比例', errors)
        if scale is None or scale <= 0:
            errors.append(_error(f'层 {name} 比例须为正', None, layer_spec.get('output_scale')))
            return None
        zero = _integer(layer_spec.get('output_zero', layer_spec.get('zero', 0)),
                        f'层 {name} 零点', errors)
        if zero is None or not _check_int_bounds(zero, INT8_MIN, INT8_MAX, f'层 {name} 零点', errors):
            return None

        if kind == 'clamp':
            if previous_width is None:
                errors.append(_error(f'clamp 层 {name} 不能作为首层', None, name))
                return None
            layers.append(ClampSpec(name, qmin, qmax, scale, zero, activation))
            continue
        if kind != 'linear':
            errors.append(_error(f'层 {name} 类型非法（linear/clamp）', None, kind))
            return None

        weights_raw = layer_spec.get('weights')
        if not isinstance(weights_raw, list) or not weights_raw or any(
                not isinstance(row, list) or not row for row in weights_raw):
            errors.append(_error(f'层 {name} 权重必须是非空二维列表', None, weights_raw))
            return None
        width = len(weights_raw[0])
        weights = []
        for row in weights_raw:
            if len(row) != width:
                errors.append(_error(f'层 {name} 权重行列不齐', None, weights_raw))
                return None
            int_row = []
            for cell in row:
                if isinstance(cell, bool) or not isinstance(cell, int):
                    errors.append(_error(f'层 {name} 权重必须为整数格点', None, cell))
                    return None
                if not INT8_MIN <= cell <= INT8_MAX:
                    errors.append(_error(f'层 {name} 权重超出 INT8 范围', None, cell))
                    return None
                int_row.append(cell)
            weights.append(tuple(int_row))
        bias_raw = layer_spec.get('bias', [0] * width)
        if not isinstance(bias_raw, list) or len(bias_raw) != width:
            errors.append(_error(f'层 {name} 偏置宽度须为 {width}', None, bias_raw))
            return None
        bias = tuple(_fraction(value, f'层 {name} 偏置', errors) for value in bias_raw)
        if any(value is None for value in bias):
            return None
        ws_raw = layer_spec.get('weight_scale', [1] * width)
        if not isinstance(ws_raw, list) or len(ws_raw) != width:
            errors.append(_error(f'层 {name} 权重比例宽度须为 {width}', None, ws_raw))
            return None
        weight_scale = tuple(_fraction(value, f'层 {name} 权重比例', errors) for value in ws_raw)
        if any(value is None or value <= 0 for value in weight_scale):
            errors.append(_error(f'层 {name} 权重比例须为正', None, ws_raw))
            return None
        input_scale = _fraction(layer_spec.get('input_scale'), f'层 {name} 输入比例', errors)
        if input_scale is None or input_scale <= 0:
            errors.append(_error(f'层 {name} 输入比例须为正', None, layer_spec.get('input_scale')))
            return None
        input_zero = _integer(layer_spec.get('input_zero', 0), f'层 {name} 输入零点', errors)
        if input_zero is None or not _check_int_bounds(input_zero, INT8_MIN, INT8_MAX,
                                                       f'层 {name} 输入零点', errors):
            return None
        if previous_width is not None and len(weights) != previous_width:
            errors.append(_error(
                f'层 {name} 输入维度 {len(weights)} 与上一层输出 {previous_width} 不符', None, name))
            return None
        layers.append(LinearSpec(name, tuple(weights), weight_scale, bias, input_scale,
                                 input_zero, scale, zero, round_mode, activation, qmin, qmax))
        previous_width = width
    return Int8Model(tuple(layers))


def load_case(document: dict) -> Case:
    errors: list[dict] = []
    if not isinstance(document, dict):
        return Case(None, INT32_MIN, INT32_MAX, (), (),
                    [_error('检修单根节点必须是对象', None, type(document).__name__)])
    model = load_model(document.get('model', {}), errors)

    range_lower = _integer(document.get('range_lower', INT32_MIN), '偏移量程下限', errors)
    range_upper = _integer(document.get('range_upper', INT32_MAX), '偏移量程上限', errors)
    if range_lower is not None and range_upper is not None and range_lower > range_upper:
        errors.append(_error('偏移量程下限不得大于上限', None, [range_lower, range_upper]))

    per_grid_raw = document.get('per_grid', [])
    if not isinstance(per_grid_raw, list) or not per_grid_raw:
        errors.append(_error('per_grid 必须是非空整数列表', None, per_grid_raw))
        per_grid = ()
    else:
        per_grid_list = []
        for value in per_grid_raw:
            integer = _integer(value, '每格偏移读数变化', errors)
            if integer is not None:
                per_grid_list.append(integer)
        per_grid = tuple(per_grid_list)

    trajectories_raw = document.get('trajectories', [])
    if not isinstance(trajectories_raw, list) or not trajectories_raw:
        errors.append(_error('至少需要一条轨迹', None, trajectories_raw))
        trajectories = ()
    else:
        trajectories = _load_trajectories(trajectories_raw, model, per_grid, errors)

    lower = range_lower if range_lower is not None else INT32_MIN
    upper = range_upper if range_upper is not None else INT32_MAX
    return Case(model, lower, upper, per_grid, trajectories, errors)


def _load_trajectories(raw, model: Int8Model | None, per_grid: tuple[int, ...],
                       errors: list[dict]) -> tuple[Trajectory, ...]:
    trajectories = []
    seen_ids = set()
    layer_widths = _layer_widths(model) if model is not None else {}
    for entry in raw:
        if not isinstance(entry, dict):
            errors.append(_error('轨迹必须是对象', None, entry))
            continue
        trajectory = _integer(entry.get('trajectory'), '轨迹编号', errors)
        if trajectory is None:
            continue
        if trajectory in seen_ids:
            errors.append(_error('轨迹编号重复', trajectory, trajectory))
            continue
        seen_ids.add(trajectory)
        nominal_raw = entry.get('nominal', [])
        if not isinstance(nominal_raw, list) or not nominal_raw:
            errors.append(_error('标称读数必须是非空整数列表', trajectory, nominal_raw))
            continue
        nominal = []
        for value in nominal_raw:
            integer = _integer(value, '标称读数', errors, trajectory)
            if integer is not None:
                nominal.append(integer)
        nominal = tuple(nominal)
        if per_grid and len(nominal) != len(per_grid):
            errors.append(_error(
                f'标称读数通道数 {len(nominal)} 与 per_grid {len(per_grid)} 不一致',
                trajectory, len(nominal)))
        logs_raw = entry.get('logs', [])
        if not isinstance(logs_raw, list):
            errors.append(_error('日志必须是列表', trajectory, logs_raw))
            logs_raw = []
        logs = []
        for log in logs_raw:
            observation = _load_log(log, trajectory, model, layer_widths, errors)
            if observation is not None:
                logs.append(observation)
        trajectories.append(Trajectory(trajectory, nominal, tuple(logs)))
    return tuple(trajectories)


def _layer_widths(model: Int8Model) -> dict[str, int]:
    widths = {}
    for layer in model.layers:
        widths[layer.name] = layer.width if layer.kind == 'linear' else None
    # clamp 层宽度继承首层输入维度，运行时由上一层决定
    last_linear_width = None
    for layer in model.layers:
        if layer.kind == 'linear':
            last_linear_width = layer.width
            widths[layer.name] = layer.width
        else:
            widths[layer.name] = last_linear_width
    return widths


def _load_log(log, trajectory: int, model: Int8Model | None, layer_widths: dict,
              errors: list[dict]) -> Observation | None:
    if not isinstance(log, dict):
        errors.append(_error('日志条目必须是对象', trajectory, log))
        return None
    layer = log.get('layer')
    if not isinstance(layer, str) or not layer.strip():
        errors.append(_error('日志层名非法', trajectory, layer))
        return None
    if model is not None and layer not in layer_widths:
        errors.append(_error(f'非法层列：模型不存在层 {layer}', trajectory, layer))
        return None
    column = _integer(log.get('column'), '输出列', errors, trajectory)
    if column is None:
        return None
    if model is not None and (column < 0 or column >= layer_widths[layer]):
        errors.append(_error(
            f'非法层列：层 {layer} 列 {column} 越界（宽度 {layer_widths[layer]}）',
            trajectory, column))
        return None
    lower = _fraction(log.get('lower'), '区间下限', errors, trajectory)
    upper = _fraction(log.get('upper'), '区间上限', errors, trajectory)
    if lower is None or upper is None:
        return None
    if lower > upper:
        errors.append(_error('观测闭区间下限不得大于上限', trajectory, [str(lower), str(upper)]))
        return None
    return Observation(trajectory, layer, column, lower, upper)
