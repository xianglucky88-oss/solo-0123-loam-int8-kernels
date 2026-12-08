"""从激活范围推导可表达实数零的仿射参数。"""

from .qparams import QParams, INT8_MIN, INT8_MAX
from .rounding import clip_int8

def fit_affine(low, high):
    if not low <= 0 <= high:
        raise ValueError('仿射范围必须包含 0')
    scale = high / (INT8_MAX - INT8_MIN) - low / (INT8_MAX - INT8_MIN)
    if scale == 0:
        return QParams(1.0, 0)
    zero = clip_int8(round(INT8_MIN - low / scale))
    return QParams(scale, zero)
