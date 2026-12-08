"""按列打包权重并保留可用于零点补偿的各列和。"""

from dataclasses import dataclass

@dataclass(frozen=True)
class Packed:
    columns: tuple
    sums: tuple

def pack(data):
    columns = data.columns()
    return Packed(columns, tuple(map(sum, columns)))
