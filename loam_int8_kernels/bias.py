"""给重标定结果添加输出列偏置。"""

from .matrix import Matrix
from .shape_contract import bias_shape

def add_bias(matrix, bias):
    bias_shape(bias, matrix.shape[1])
    return Matrix(tuple(tuple(value + extra for value, extra in zip(row, bias, strict=True)) for row in matrix.rows))
