"""实现 CPU 推理中使用的逐元素非线性。"""

from .matrix import Matrix

def activate(matrix, kind):
    if kind == 'identity':
        return matrix
    if kind != 'relu':
        raise ValueError('未知激活函数')
    return Matrix(tuple(tuple(max(0.0, value) for value in row) for row in matrix.rows))
