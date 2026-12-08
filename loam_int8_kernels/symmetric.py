"""从各输出列的最大绝对值确定对称权重比例。"""

from .qparams import INT8_MAX, QParams

def symmetric(peaks):
    return tuple(QParams(peak / INT8_MAX or 1.0, 0) for peak in peaks)
