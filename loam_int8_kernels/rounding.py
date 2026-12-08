"""对量化格点执行最近整数及限幅。"""

from .qparams import INT8_MIN, INT8_MAX

def clip_int8(value):
    return min(INT8_MAX, max(INT8_MIN, value))

def encode(value, params):
    scaled = value / params.scale + params.zero
    if scaled >= INT8_MAX:
        return INT8_MAX
    if scaled <= INT8_MIN:
        return INT8_MIN
    return clip_int8(round(scaled))
