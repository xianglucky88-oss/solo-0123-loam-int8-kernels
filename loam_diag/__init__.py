"""泵站检修零位偏移故障诊断（精确 INT8）。"""

from .diagnosis import (
    STATUS_CONTRADICTION,
    STATUS_MULTIPLE,
    STATUS_NO_EVIDENCE,
    STATUS_UNIQUE,
    build_symbolic,
    diagnose,
)
from .exact_int8 import Int8Model, round_half_even, round_half_up
from .schema import INT32_MAX, INT32_MIN, load_case
from .session import DiagnosticSession

__all__ = [
    'Int8Model',
    'round_half_up',
    'round_half_even',
    'load_case',
    'diagnose',
    'build_symbolic',
    'DiagnosticSession',
    'INT32_MAX',
    'INT32_MIN',
    'STATUS_UNIQUE',
    'STATUS_MULTIPLE',
    'STATUS_CONTRADICTION',
    'STATUS_NO_EVIDENCE',
]
