"""计算拥有相同形状规则的浮点对照矩阵乘法。"""

from math import fsum
from .matrix import Matrix
from .shape_contract import dot_shape

def matmul_float(left, right):
    dot_shape(left, right)
    columns = right.columns()
    return Matrix(tuple(tuple(fsum(a * b for a, b in zip(row, col, strict=True)) for col in columns)
                        for row in left.rows))
