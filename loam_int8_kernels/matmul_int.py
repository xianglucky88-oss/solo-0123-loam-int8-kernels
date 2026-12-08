"""运行带仿射偏移校正和边界检查的整数矩阵乘法。"""

from functools import partial
from .integer_dot import dot
from .matrix import Matrix
from .offsets import centered
from .overflow import checked_int32
from .packing import pack
from .shape_contract import dot_shape
from .tiling import tiled_dot

def matmul_int(left, right, *, tile=None):
    if len(left.params) != 1:
        raise ValueError('左矩阵须使用统一激活参数')
    _, width, _ = dot_shape(left.data, right.data)
    packed = pack(right.data)
    params = right.column_params()
    calculate = dot if tile is None else partial(tiled_dot, width=tile)
    left_zero = left.params[0].zero
    rows = []
    for row in left.data.rows:
        row_sum = sum(row)
        out = []
        for column, col_sum, param in zip(packed.columns, packed.sums, params, strict=True):
            value = centered(calculate(row, column), row_sum, col_sum, width, left_zero, param.zero)
            out.append(checked_int32(value))
        rows.append(tuple(out))
    return Matrix(tuple(rows))
