"""冻结矩形矩阵并检查数值与形状。"""

from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Matrix:
    rows: tuple

    def __post_init__(self):
        values = tuple(tuple(row) for row in self.rows)
        if not values or not values[0] or any(len(row) != len(values[0]) for row in values):
            raise ValueError('需要非空矩形矩阵')
        if any(type(value) not in (int, float) or not isfinite(value) for row in values for value in row):
            raise ValueError('矩阵需要有限的数值')
        object.__setattr__(self, 'rows', values)

    @property
    def shape(self):
        return len(self.rows), len(self.rows[0])

    def columns(self):
        return tuple(zip(*self.rows, strict=True))
