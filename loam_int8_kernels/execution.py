"""为浮点和整数图提供有名称的逐层输出。"""

from .float_layer import run
from .layout import validated

def run_float(layers, values):
    result = {}
    for layer in validated(layers):
        values = run(layer, values)
        result[layer.name] = values
    return result

def run_int8(layers, values, tile=None):
    result = {}
    for layer in layers:
        if layer.name in result:
            raise ValueError('存在同名层')
        values = layer.run(values, tile=tile)
        result[layer.name] = values
    if not result:
        raise ValueError('量化模型无层')
    return result
