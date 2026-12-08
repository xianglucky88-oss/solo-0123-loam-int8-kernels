"""绑定每个量化矩阵的整数值与逐列或全图参数。"""

from dataclasses import dataclass
from .matrix import Matrix
from .qparams import INT8_MIN, INT8_MAX, QParams

@dataclass(frozen=True)
class Quantized:
    data: Matrix
    params: tuple[QParams, ...]

    def __post_init__(self):
        if len(self.params) not in (1, self.data.shape[1]):
            raise ValueError('量化参数应共享或逐列给出')
        if any(type(value) is not int or not INT8_MIN <= value <= INT8_MAX for row in self.data.rows for value in row):
            raise ValueError('量化值必须是 INT8 整数')

    def column_params(self):
        if len(self.params) == 1:
            return self.params * self.data.shape[1]
        return self.params
