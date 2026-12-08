"""定义输入输出边界明确的 MLP 全连接层。"""

from dataclasses import dataclass
from math import isfinite
from .matrix import Matrix
from .shape_contract import bias_shape

@dataclass(frozen=True)
class Layer:
    name: str
    weights: Matrix
    bias: tuple[float, ...]
    activation: str = 'identity'

    def __post_init__(self):
        bias_shape(self.bias, self.weights.shape[1])
        if not self.name.strip() or any(not isfinite(value) for value in self.bias):
            raise ValueError('层名称或偏置非法')
        if self.activation not in {'identity', 'relu'}:
            raise ValueError('未知激活函数')
