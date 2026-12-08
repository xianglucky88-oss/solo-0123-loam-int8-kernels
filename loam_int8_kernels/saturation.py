"""统计量化上下边界与越出训练动态范围的输入。"""

from .qparams import INT8_MAX, INT8_MIN

def saturation(matrix, params):
    low = (INT8_MIN - params.zero) * params.scale
    high = (INT8_MAX - params.zero) * params.scale
    values = [value for row in matrix.rows for value in row]
    return {'outside_low': sum(value < low for value in values), 'outside_high': sum(value > high for value in values),
            'min_level': low, 'max_level': high, 'samples': len(values)}
