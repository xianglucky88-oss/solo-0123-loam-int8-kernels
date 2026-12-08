"""在 INT32 输出上应用激活与分列权重比例。"""

from .matrix import Matrix

def rescale(accumulators, activation, weights):
    return Matrix(tuple(tuple(value * (activation.scale * parameter.scale)
                              for value, parameter in zip(row, weights, strict=True)) for row in accumulators.rows))
