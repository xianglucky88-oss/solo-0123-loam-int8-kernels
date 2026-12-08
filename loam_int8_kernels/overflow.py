"""用显式边界约束 INT32 累加值。"""

LOWER = -(2 ** 31)
UPPER = 2 ** 31 - 1

def checked_int32(value):
    if not LOWER <= value <= UPPER:
        raise OverflowError('量化点积超出 INT32 累加范围')
    return value
