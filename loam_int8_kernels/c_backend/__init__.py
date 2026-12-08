"""Python facade for the optional Linux C backend.

The native kernel lives next to this package in ``loam_c.c`` /
``loam_c.h`` and is built into ``libloam_cbackend.so`` by ``build.sh`` or
the Makefile.  The ctypes binding and the selectable graph entry live in
:mod:`loam_int8_kernels.cbackend`; this package re-exports its public API so
both import paths work::

    from loam_int8_kernels.c_backend import CSession, c_backend_available
    from loam_int8_kernels import run_int8
    run_int8(quantized, inputs, backend='c')
"""

from ..cbackend import (
    ACT_IDENTITY,
    ACT_RELU,
    CSession,
    LOAM_ERR_ARGUMENT,
    LOAM_ERR_NOMEM,
    LOAM_ERR_OVERFLOW,
    LOAM_OK,
    c_backend_available,
    c_layer_forward,
    c_matmul_int,
    load_library,
    run_int8_c,
    version,
)

__all__ = [
    "CSession",
    "c_backend_available",
    "c_layer_forward",
    "c_matmul_int",
    "load_library",
    "run_int8_c",
    "version",
    "LOAM_OK",
    "LOAM_ERR_ARGUMENT",
    "LOAM_ERR_OVERFLOW",
    "LOAM_ERR_NOMEM",
    "ACT_IDENTITY",
    "ACT_RELU",
]
