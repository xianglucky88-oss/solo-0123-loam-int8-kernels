"""声明 INT8 范围、比例及零点契约。"""

from dataclasses import dataclass
from math import isfinite

INT8_MIN = -128
INT8_MAX = 127

@dataclass(frozen=True)
class QParams:
    scale: float
    zero: int

    def __post_init__(self):
        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError('量化比例须为正有限数')
        if type(self.zero) is not int or not INT8_MIN <= self.zero <= INT8_MAX:
            raise ValueError('INT8 零点越界')
