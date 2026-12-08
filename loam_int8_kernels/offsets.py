"""将整数原始点积转换成双零点中心化点积。"""

def centered(raw, row_sum, col_sum, width, left_zero, right_zero):
    return raw - right_zero * row_sum - left_zero * col_sum + width * left_zero * right_zero
