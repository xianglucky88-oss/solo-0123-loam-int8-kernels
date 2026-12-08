"""将浮点矩阵转换为共享或逐列仿射 INT8。"""

from .matrix import Matrix
from .rounding import encode
from .storage import Quantized

def quantize(matrix, params):
    params = tuple(params)
    expanded = params * matrix.shape[1] if len(params) == 1 else params
    rows = tuple(tuple(encode(value, param) for value, param in zip(row, expanded, strict=True)) for row in matrix.rows)
    return Quantized(Matrix(rows), params)
