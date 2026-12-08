"""估计矩阵和每输出列的观测极值。"""

def activation_range(matrix):
    low = min(min(row) for row in matrix.rows)
    high = max(max(row) for row in matrix.rows)
    return min(low, 0.0), max(high, 0.0)

def weight_ranges(matrix):
    return tuple(max(abs(value) for value in col) for col in matrix.columns())
