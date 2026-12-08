"""将逐层误差与实际进入该层的激活动态范围关联。"""

from .error_summary import error_summary
from .execution import run_float, run_int8
from .saturation import saturation

def audit(layers, quantized_layers, inputs, tile=None, backend='python'):
    quantized_layers = tuple(quantized_layers)
    truth = run_float(layers, inputs)
    actual = run_int8(quantized_layers, inputs, tile=tile, backend=backend)
    if tuple(truth) != tuple(actual):
        raise ValueError('浮点和量化层不对应')
    report = {}
    previous = inputs
    for layer in quantized_layers:
        report[layer.name] = {'error': error_summary(truth[layer.name], actual[layer.name]),
                              'input_range': saturation(previous, layer.input_params)}
        previous = actual[layer.name]
    return report
