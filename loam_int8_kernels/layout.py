"""校验模型层链的身份及输入输出轴。"""

def validated(layers):
    layers = tuple(layers)
    names = [layer.name for layer in layers]
    if not names or len(names) != len(set(names)):
        raise ValueError('模型无层或存在同名层')
    for left, right in zip(layers, layers[1:]):
        if left.weights.shape[1] != right.weights.shape[0]:
            raise ValueError('相邻全连接层的宽度不匹配')
    return layers
