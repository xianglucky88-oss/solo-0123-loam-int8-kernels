"""将两种整数内核的累加矩阵逐位置复核。"""

from .matmul_int import matmul_int
from .dequantize import dequantize
from .matmul_float import matmul_float
from .rescale import rescale
from .error_summary import error_summary

def conformance(left, right, tile):
    integer = matmul_int(left, right)
    tiled = matmul_int(left, right, tile=tile)
    scaled = rescale(tiled, left.params[0], right.column_params())
    reference = matmul_float(dequantize(left), dequantize(right))
    return {'equal': integer == tiled, 'accumulators': tiled.rows,
            'dequantized_product_error': error_summary(reference, scaled)}
