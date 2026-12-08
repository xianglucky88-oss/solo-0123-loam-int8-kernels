"""偏移变量的分段常量精确表示。

零位偏移是所有轨迹共用的整数变量 ``k``。对某条轨迹，传感器读数
``x_i(k) = nominal_i + per_grid_i * k`` 是 ``k`` 的仿射函数。经过 INT8
网络后，每个层列的整数激活在全部整数 ``k`` 上只取有限个值（至多 256 个
格点），因此是 ``k`` 的分段常量函数。

实现采用统一的整数切点约定：所有切点都放整数 ``b``，表示整数 ``k<=b``
属左段、``k>=b+1`` 属右段。半格阈值解出的实数切点 ``c`` 一律落为
``floor(c)``，于是半整数平局天然落在两个整数段之间；每个分段的值直接用
精确 INT8 引擎在该段最小整数（``ceil(左切点)``）上定值，half_up 与
half_even 都无需任何方向特判即可逐格一致。
"""

from dataclasses import dataclass
from fractions import Fraction

from .exact_int8 import clamp, round_value

NEG_INF = Fraction(-10**40)
POS_INF = Fraction(10**40)


def _containing_index(cuts, point: Fraction) -> int:
    """返回满足 cuts[i] < point <= cuts[i+1] 的段号 i。

    切点 b 表示在整数 b 与 b+1 之间断开，因此段 i（cuts[i], cuts[i+1]]
    覆盖整数 k = floor(cuts[i])+1 .. floor(cuts[i+1])。
    """
    lo, hi = 0, len(cuts) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if point <= cuts[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo - 1


def _floor(value: Fraction) -> int:
    return value.numerator // value.denominator


@dataclass(frozen=True)
class PConst:
    """分段常量函数。

    切点 b 表示在整数 b 与 b+1 之间断开，第 i 段覆盖满足
    ``cuts[i] < k <= cuts[i+1]`` 的整数 k（两端为正负无穷哨兵）。
    """

    cuts: tuple[Fraction, ...]
    values: tuple[int, ...]

    def __post_init__(self):
        if len(self.cuts) != len(self.values) + 1 or not self.values:
            raise ValueError('分段常量结构非法')
        if any(self.cuts[i] >= self.cuts[i + 1] for i in range(len(self.cuts) - 1)):
            raise ValueError('切点必须严格递增')

    def segment_index(self, k: int) -> int:
        return _containing_index(self.cuts, Fraction(k))

    def value_at(self, k: int) -> int:
        return self.values[self.segment_index(k)]

    def value_at_fraction(self, point: Fraction) -> int:
        return self.values[_containing_index(self.cuts, point)]


@dataclass(frozen=True)
class PLinear:
    """分段仿射函数 value(k) = intercept + slope * k。"""

    cuts: tuple[Fraction, ...]
    intercepts: tuple[Fraction, ...]
    slopes: tuple[Fraction, ...]

    def __post_init__(self):
        if not (len(self.cuts) == len(self.intercepts) + 1 == len(self.slopes) + 1):
            raise ValueError('分段线性结构非法')

    def segment_index(self, k: int) -> int:
        return _containing_index(self.cuts, Fraction(k))

    def value_at(self, k: int) -> Fraction:
        index = self.segment_index(k)
        return self.intercepts[index] + self.slopes[index] * Fraction(k)

    def value_at_fraction(self, point: Fraction) -> Fraction:
        index = _containing_index(self.cuts, point)
        return self.intercepts[index] + self.slopes[index] * point

    def slope_at_fraction(self, point: Fraction) -> Fraction:
        return self.slopes[_containing_index(self.cuts, point)]


def sensor_piece(nominal: int, per_grid: int) -> PLinear:
    """传感器通道 x(k) = nominal + per_grid * k。"""
    return PLinear((NEG_INF, POS_INF), (Fraction(nominal),), (Fraction(per_grid),))


def _segment_representative(left: Fraction, right: Fraction) -> Fraction:
    """返回分段覆盖的最小整数；该整数段为空时退化为 1/3 分数探针。

    切点约定：整数切点 b 表示在 b 与 b+1 之间断开，故开区间段
    ``(left, right)`` 覆盖的整数为 ``k > left`` 且 ``k < right``，
    最小整数为 ``floor(left)+1``。分数切点 c 同理，最小整数为 ``floor(c)+1``。
    负无穷侧直接取 right-1。
    """
    if left == NEG_INF:
        return right - 1 if right != POS_INF else Fraction(0)
    first = _floor(left) + 1
    # 段 (left, right] 包含整数 first 当且仅当 first <= floor(right)
    if right == POS_INF or first <= _floor(right):
        return Fraction(first)
    return left + (right - left) / 3


def const_as_linear(source: PConst) -> PLinear:
    """把分段常量视作斜率为 0 的分段线性，便于层间接续。"""
    return PLinear(source.cuts, tuple(Fraction(value) for value in source.values),
                   tuple(Fraction(0) for _ in source.values))


def _refine(source, cuts: list[Fraction]):
    if isinstance(source, PConst):
        source = const_as_linear(source)
    intercepts, slopes = [], []
    for index in range(len(cuts) - 1):
        point = _segment_representative(cuts[index], cuts[index + 1])
        segment = _containing_index(source.cuts, point)
        intercepts.append(source.intercepts[segment])
        slopes.append(source.slopes[segment])
    return PLinear(tuple(cuts), tuple(intercepts), tuple(slopes))


def _integer_boundary_cut(cut: Fraction, left: Fraction, right: Fraction,
                          evaluator=None) -> int | None:
    """把实数阈值切点落为整数边界，保留全部理论切点（不做同值合并）。

    返回整数 b 表示在 b 与 b+1 之间断开。区域端点本身已是边界，无需重复。

    * 非整数解 c：量化值在 floor(c)+1 处切换，边界取 floor(c)。
    * 整数解 c（精确半格平局）：half_up / half_even 在 c 处的进位方向可能
      不同，用 ``evaluator`` 比较 c-1 与 c 的实际量化结果，决定边界落在
      c-1（c 进入右段）还是 c（c 留在左段）。
    """
    if not (left < cut < right):
        return None
    if cut.denominator != 1:
        return _floor(cut)
    if evaluator is None:
        return _floor(cut)
    integer = int(cut)
    if evaluator(integer - 1) == evaluator(integer):
        # c 与其左侧整数同值：c 留在左段，边界取 c，下一个整数从右段开始。
        return integer
    return integer - 1


def symbolic_quantize_inputs(spec, inputs: list) -> list[PConst]:
    """符号化复刻 exact_int8.quantize_inputs：每层入口的仿射量化与饱和。"""
    outputs = []
    half = Fraction(1, 2)
    for source in inputs:
        boundaries = set()
        for index in range(len(source.cuts) - 1):
            left, right = source.cuts[index], source.cuts[index + 1]
            if isinstance(source, PConst):
                intercept = Fraction(source.values[index])
                slope = Fraction(0)
            else:
                intercept = source.intercepts[index]
                slope = source.slopes[index]
            scaled_intercept = intercept / spec.input_scale + Fraction(spec.input_zero)
            scaled_slope = slope / spec.input_scale
            if scaled_slope == 0:
                continue

            def evaluate(integer: int) -> int:
                scaled = scaled_intercept + scaled_slope * integer
                return clamp(round_value(scaled, spec.round_mode), spec.qmin, spec.qmax)

            def add_boundary(boundary: Fraction):
                cut = (boundary - scaled_intercept) / scaled_slope
                placed = _integer_boundary_cut(cut, left, right, evaluate)
                if placed is not None:
                    boundaries.add(placed)

            for grid in range(spec.qmin, spec.qmax + 1):
                add_boundary(Fraction(grid) - half)
            add_boundary(Fraction(spec.qmin) - half)
            add_boundary(Fraction(spec.qmax) + half)

        final_cuts = _build_cuts(source, boundaries)
        values = []
        for index in range(len(final_cuts) - 1):
            point = _segment_representative(final_cuts[index], final_cuts[index + 1])
            raw = source.value_at_fraction(point)
            scaled = raw / spec.input_scale + Fraction(spec.input_zero)
            values.append(clamp(round_value(scaled, spec.round_mode), spec.qmin, spec.qmax))
        outputs.append(PConst(tuple(final_cuts), tuple(values)))
    return outputs


def _build_cuts(source, boundaries: set[int]) -> list[Fraction]:
    """合并来源切点（可能为分数）与新整数边界，保持严格递增。"""
    cuts = set(source.cuts)
    cuts.update(Fraction(boundary) for boundary in boundaries)
    return sorted(cuts)


def symbolic_linear(spec, inputs: list) -> list[PConst]:
    """一层 linear INT8 的符号传播，输出每列的分段常量整数激活。"""
    quantized = symbolic_quantize_inputs(spec, inputs)
    base_cuts = sorted({cut for source in quantized for cut in source.cuts})
    refined = [_refine(source, base_cuts) for source in quantized]
    width = spec.width
    half = Fraction(1, 2)
    outputs = []

    for column in range(width):
        real_intercepts, real_slopes = [], []
        for index in range(len(base_cuts) - 1):
            intercept = sum(source.intercepts[index] * weight[column]
                            for source, weight in zip(refined, spec.weights, strict=True))
            slope = sum(source.slopes[index] * weight[column]
                        for source, weight in zip(refined, spec.weights, strict=True))
            factor = spec.input_scale * spec.weight_scale[column]
            real_intercepts.append(intercept * factor + spec.bias[column])
            real_slopes.append(slope * factor)

        boundaries = set()
        lower_grid = spec.qmin - spec.output_zero
        upper_grid = spec.qmax - spec.output_zero
        for index in range(len(base_cuts) - 1):
            left, right = base_cuts[index], base_cuts[index + 1]
            intercept, slope = real_intercepts[index], real_slopes[index]

            def output_grid(integer: int) -> int:
                real = intercept + slope * integer
                if spec.activation == 'relu' and real < 0:
                    real = Fraction(0)
                grid = round_value(real / spec.output_scale, spec.round_mode) + spec.output_zero
                return clamp(grid, spec.qmin, spec.qmax)

            if spec.activation == 'relu' and slope != 0:
                zero_cut = -intercept / slope
                placed = _integer_boundary_cut(zero_cut, left, right, output_grid)
                if placed is not None:
                    boundaries.add(placed)
            if slope == 0:
                continue
            base_grid = intercept / spec.output_scale
            step = slope / spec.output_scale

            def add_boundary(boundary: Fraction):
                cut = (boundary - base_grid) / step
                placed = _integer_boundary_cut(cut, left, right, output_grid)
                if placed is not None:
                    boundaries.add(placed)

            for grid in range(lower_grid, upper_grid + 1):
                add_boundary(Fraction(grid) - half)
            add_boundary(Fraction(lower_grid) - half)
            add_boundary(Fraction(upper_grid) + half)

        final_cuts = sorted(set(base_cuts) | {Fraction(b) for b in boundaries})
        values = []
        for index in range(len(final_cuts) - 1):
            point = _segment_representative(final_cuts[index], final_cuts[index + 1])
            base = sum(source.value_at_fraction(point) * weight[column]
                       for source, weight in zip(refined, spec.weights, strict=True))
            real = Fraction(base) * spec.input_scale * spec.weight_scale[column] + spec.bias[column]
            if spec.activation == 'relu' and real < 0:
                real = Fraction(0)
            grid = round_value(real / spec.output_scale, spec.round_mode) + spec.output_zero
            values.append(clamp(grid, spec.qmin, spec.qmax))
        outputs.append(PConst(tuple(final_cuts), tuple(values)))
    return outputs


def symbolic_clamp(spec, inputs: list[PConst]) -> list[PConst]:
    """clamp 层不引入新切点，只在现有分段上限幅。"""
    cuts = sorted({cut for source in inputs for cut in source.cuts})
    outputs = []
    for source in inputs:
        values = []
        for index in range(len(cuts) - 1):
            point = _segment_representative(cuts[index], cuts[index + 1])
            raw = source.value_at_fraction(point)
            value = clamp(raw, spec.qmin, spec.qmax)
            if spec.activation == 'relu':
                value = max(0, value)
            values.append(value)
        outputs.append(PConst(tuple(cuts), tuple(values)))
    return outputs
