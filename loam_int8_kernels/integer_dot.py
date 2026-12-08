"""计算普通整数点积供参考内核使用。"""

def dot(row, column):
    return sum(a * b for a, b in zip(row, column, strict=True))
