"""按照校准参数执行单层 INT8 推断。"""

from dataclasses import dataclass
from .activations import activate
from .bias import add_bias
from .matmul_int import matmul_int
from .qparams import QParams
from .quantize import quantize
from .rescale import rescale
from .storage import Quantized

@dataclass(frozen=True)
class QuantLayer:
    name: str
    weights: Quantized
    bias: tuple
    activation: str
    input_params: QParams

    def run(self, inputs, tile=None):
        left = quantize(inputs, (self.input_params,))
        accum = matmul_int(left, self.weights, tile=tile)
        scaled = rescale(accum, self.input_params, self.weights.column_params())
        return activate(add_bias(scaled, self.bias), self.activation)
