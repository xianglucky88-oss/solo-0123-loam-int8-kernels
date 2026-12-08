"""重建量化矩阵的可解释浮点值。"""

from .matrix import Matrix

def dequantize(quantized):
    params = quantized.column_params()
    rows = tuple(tuple((value - param.zero) * param.scale for value, param in zip(row, params, strict=True))
                 for row in quantized.data.rows)
    return Matrix(rows)
