"""串联高精度参考乘加、偏置和激活。"""

from .activations import activate
from .bias import add_bias
from .matmul_float import matmul_float

def run(layer, inputs):
    return activate(add_bias(matmul_float(inputs, layer.weights), layer.bias), layer.activation)
