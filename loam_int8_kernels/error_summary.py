"""提供逐元素误差、RMSE 与绝对误差极值。"""

from math import sqrt
from statistics import mean

def error_summary(reference, actual):
    if reference.shape != actual.shape:
        raise ValueError('误差对照矩阵形状不一致')
    errors = [found - expected for left, right in zip(reference.rows, actual.rows, strict=True)
              for expected, found in zip(left, right, strict=True)]
    return {'max_abs': max(map(abs, errors)), 'mae': mean(map(abs, errors)),
            'rmse': sqrt(mean(value * value for value in errors)), 'bias': mean(errors)}
