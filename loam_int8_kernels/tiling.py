"""将内积按块处理并支持尾块。"""

def tiled_dot(row, column, width=16):
    if type(width) is not int or width < 1:
        raise ValueError('块长必须为正整数')
    if len(row) != len(column):
        raise ValueError('分块内积长度不匹配')
    total = 0
    for start in range(0, len(row), width):
        end = min(start + width, len(row))
        total += sum(row[index] * column[index] for index in range(start, end))
    return total
