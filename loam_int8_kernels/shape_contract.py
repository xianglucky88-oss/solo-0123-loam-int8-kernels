"""校验矩阵内积维度、偏置和量化方向。"""

def dot_shape(left, right):
    if left.shape[1] != right.shape[0]:
        raise ValueError('矩阵内积维度不匹配')
    return left.shape[0], left.shape[1], right.shape[1]

def bias_shape(bias, columns):
    if len(bias) != columns:
        raise ValueError('偏置尺寸与输出列不符')
