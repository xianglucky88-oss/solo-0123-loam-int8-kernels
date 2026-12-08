"""精确 INT8 推理内核。

与既有浮点审计内核不同，本模块全程使用 :class:`fractions.Fraction` 做精确
有理运算，舍入与饱和都在整数/有理数层面完成，保证逐格回放与符号分析得到
完全一致的评分，且不引入任何浮点误差。

模型由两类冻结层组成：

* ``linear``：仿射输入量化 → 整数矩阵乘累加 → 精确有理反缩放与偏置 →
  半格舍入（``half_up`` / ``half_even``）→ 限幅饱和 → 可选 ReLU。
* ``clamp``：对整数激活直接限幅的饱和平台层，仅声明自己的评分比例/零点。
"""

from dataclasses import dataclass
from fractions import Fraction

INT8_MIN = -128
INT8_MAX = 127
ROUND_MODES = ('half_up', 'half_even')
ACTIVATIONS = ('identity', 'relu')


def round_half_up(value: Fraction) -> int:
    """向正无穷方向处理半格（1.5→2，-1.5→-1）。"""
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def round_half_even(value: Fraction) -> int:
    """银行家舍入：半格取最近偶数。"""
    numerator, denominator = value.numerator, value.denominator
    floor = numerator // denominator
    twice_remainder = 2 * (numerator - floor * denominator)
    if twice_remainder < denominator:
        return floor
    if twice_remainder > denominator:
        return floor + 1
    # 精确半格平局：floor 与 floor+1 中取偶数
    return floor if floor % 2 == 0 else floor + 1


def round_value(value: Fraction, mode: str) -> int:
    if mode == 'half_up':
        return round_half_up(value)
    if mode == 'half_even':
        return round_half_even(value)
    raise ValueError(f'未知舍入模式 {mode}')


def clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class LinearSpec:
    name: str
    weights: tuple[tuple[int, ...], ...]          # 行=输入通道，列=输出列
    weight_scale: tuple[Fraction, ...]            # 逐输出列对称权重比例
    bias: tuple[Fraction, ...]
    input_scale: Fraction
    input_zero: int
    output_scale: Fraction
    output_zero: int
    round_mode: str = 'half_up'
    activation: str = 'identity'
    qmin: int = INT8_MIN
    qmax: int = INT8_MAX

    def __post_init__(self):
        if not self.weights or any(not row or len(row) != len(self.weights[0])
                                   for row in self.weights):
            raise ValueError('权重必须是非空矩形二维结构')
        if len(self.weight_scale) != self.width or len(self.bias) != self.width:
            raise ValueError('权重比例与偏置宽度须等于输出列数')

    @property
    def kind(self) -> str:
        return 'linear'

    @property
    def scale(self) -> Fraction:
        return self.output_scale

    @property
    def zero(self) -> int:
        return self.output_zero

    @property
    def width(self) -> int:
        return len(self.weights[0])


@dataclass(frozen=True)
class ClampSpec:
    name: str
    qmin: int
    qmax: int
    scale: Fraction
    zero: int
    activation: str = 'identity'

    @property
    def kind(self) -> str:
        return 'clamp'

    @property
    def width(self) -> int:
        return 0


@dataclass(frozen=True)
class Int8Model:
    layers: tuple[LinearSpec | ClampSpec, ...]

    @property
    def layer_names(self) -> tuple[str, ...]:
        return tuple(layer.name for layer in self.layers)

    def layer(self, name: str):
        for layer in self.layers:
            if layer.name == name:
                return layer
        raise KeyError(name)

    def run(self, sensor_values: tuple[int, ...]) -> dict[str, tuple[int, ...]]:
        """逐格送入整数传感器读数，返回每层的整数激活。"""
        activations: dict[str, tuple[int, ...]] = {}
        current = tuple(sensor_values)
        for layer in self.layers:
            if layer.kind == 'clamp':
                current = _run_clamp(layer, current)
            else:
                current = _run_linear(layer, current)
            activations[layer.name] = current
        return activations

    def score(self, layer_name: str, column: int, grid_value: int) -> Fraction:
        """按该层公开的比例/零点把整数格点还原为公开评分。"""
        layer = self.layer(layer_name)
        return (Fraction(grid_value) - layer.zero) * layer.scale


def quantize_inputs(values: tuple[int, ...], spec: LinearSpec) -> tuple[int, ...]:
    quantized = []
    for value in values:
        scaled = Fraction(value) / spec.input_scale + Fraction(spec.input_zero)
        quantized.append(clamp(round_value(scaled, spec.round_mode), spec.qmin, spec.qmax))
    return tuple(quantized)


def _run_linear(spec: LinearSpec, values: tuple[int, ...]) -> tuple[int, ...]:
    if len(values) != len(spec.weights):
        raise ValueError(f'层 {spec.name} 输入维度 {len(values)} 与权重 {len(spec.weights)} 不符')
    quantized = quantize_inputs(values, spec)
    outputs = []
    for column in range(spec.width):
        accumulator = 0
        for row, weight_row in zip(quantized, spec.weights, strict=True):
            accumulator += row * weight_row[column]
        real = (Fraction(accumulator) * spec.input_scale * spec.weight_scale[column]
                + spec.bias[column])
        if spec.activation == 'relu' and real < 0:
            real = Fraction(0)
        grid = round_value(real / spec.output_scale, spec.round_mode) + spec.output_zero
        outputs.append(clamp(grid, spec.qmin, spec.qmax))
    return tuple(outputs)


def _run_clamp(spec: ClampSpec, values: tuple[int, ...]) -> tuple[int, ...]:
    outputs = [clamp(value, spec.qmin, spec.qmax) for value in values]
    if spec.activation == 'relu':
        outputs = [max(0, value) for value in outputs]
    elif spec.activation != 'identity':
        raise ValueError(f'层 {spec.name} 未知激活 {spec.activation}')
    return tuple(outputs)
