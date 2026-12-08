"""Optional Linux C backend for the loam INT8 kernels.

This module loads ``c_backend/libloam_cbackend.so`` through :mod:`ctypes`
(standard library only) and exposes:

* :func:`c_backend_available` - whether the C library can be loaded;
* :func:`run_int8_c` - graph entry with the same ``{layer_name: Matrix}``
  contract as :func:`loam_int8_kernels.execution.run_int8`;
* :class:`CSession` - reusable model handle that keeps the column-packed
  weight layout and per-column parameters across replay batches;
* :func:`c_matmul_int` / :func:`c_layer_forward` - low-level kernels used by
  the correctness harness to compare integer accumulators element by element.

Quantization of float activations stays in the shared Python code path
(``loam_int8_kernels.quantize``), so the int8 values handed to C are exactly
those the pure-Python reference produces.  The C kernel owns the exact integer
dot product, twin-zero correction, INT32 overflow check, per-column rescale,
bias and activation.

If the shared library is absent (e.g. a deployment without a C compiler),
:func:`c_backend_available` returns ``False`` and the existing Python backend
keeps working unchanged.
"""

from __future__ import annotations

import ctypes as ct
import os
import subprocess
import threading
from pathlib import Path
from typing import Optional

from .matrix import Matrix
from .quantize import quantize
from .shape_contract import bias_shape
from .storage import Quantized

_C_BACKEND_DIR = Path(__file__).resolve().parent / "c_backend"
_PACKAGE_DIR = Path(__file__).resolve().parent
_LIB_NAME = "libloam_cbackend.so"

# Mirrors loam_c.h
LOAM_OK = 0
LOAM_ERR_ARGUMENT = 1
LOAM_ERR_OVERFLOW = 2
LOAM_ERR_NOMEM = 3
LOAM_ERR_BADACTIVATION = 4

ACT_IDENTITY = 0
ACT_RELU = 1

_P_I8 = ct.POINTER(ct.c_int8)
_P_I32 = ct.POINTER(ct.c_int32)
_P_D = ct.POINTER(ct.c_double)
_P_I = ct.POINTER(ct.c_int)

_lib: Optional[ct.CDLL] = None
_load_error: Optional[str] = None
_load_lock = threading.Lock()


def library_path() -> Optional[Path]:
    """Return the configured/on-disk library path, or ``None``."""
    env_path = os.environ.get("LOAM_C_BACKEND_LIB")
    if env_path:
        return Path(env_path)
    for candidate in (_C_BACKEND_DIR / _LIB_NAME, _PACKAGE_DIR / _LIB_NAME):
        if candidate.exists():
            return candidate
    return None


def build_library(timeout: float = 180.0) -> bool:
    """Build the C library with the bundled Makefile/build script.

    Returns ``True`` on success.  Missing compilers or build failures return
    ``False`` instead of raising so callers can fall back to Python.
    """
    build_script = _C_BACKEND_DIR / "build.sh"
    if not build_script.exists():
        return False
    try:
        proc = subprocess.run(
            ["bash", str(build_script)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and (_C_BACKEND_DIR / _LIB_NAME).exists()


def _configure(lib: ct.CDLL) -> None:
    lib.loam_version.restype = ct.c_char_p

    lib.loam_matmul_int.argtypes = [
        ct.c_int, ct.c_int, ct.c_int,
        _P_I8, _P_I8, _P_I32, ct.c_int32,
        _P_I32, _P_I, _P_I,
    ]
    lib.loam_matmul_int.restype = ct.c_int

    lib.loam_layer_forward.argtypes = [
        ct.c_int, ct.c_int, ct.c_int,
        _P_I8, _P_I8,
        _P_D, _P_I32, _P_D,
        ct.c_double, ct.c_int32, ct.c_int,
        _P_D, _P_I32, _P_I, _P_I,
    ]
    lib.loam_layer_forward.restype = ct.c_int


def load_library() -> ct.CDLL:
    """Load and configure the C shared library (cached, thread-safe)."""
    global _lib, _load_error
    if _lib is not None:
        return _lib
    with _load_lock:
        if _lib is not None:
            return _lib
        path = library_path()
        env_override = os.environ.get("LOAM_C_BACKEND_LIB")
        if (path is None or not path.exists()) and env_override is None:
            # No explicit library path: try the bundled build once so a
            # source-only checkout with a compiler works out of the box.
            if os.environ.get("LOAM_C_BACKEND_NO_AUTOBUILD") is None:
                build_library()
            path = library_path()
        if path is None or not path.exists():
            _load_error = (
                "找不到 C 后端共享库 libloam_cbackend.so；"
                "请运行 bash build_c_backend.sh（需要 gcc/cc 与 make），"
                "或使用 backend='python' 旧后端"
            )
            raise RuntimeError(_load_error)
        try:
            lib = ct.CDLL(str(path))
            _configure(lib)
        except OSError as exc:  # pragma: no cover - platform dependent
            _load_error = f"无法加载 C 后端 {path}: {exc}"
            raise RuntimeError(_load_error) from exc
        _lib = lib
        return lib


def c_backend_available() -> bool:
    """True when the C backend can be built/loaded in this environment."""
    try:
        load_library()
    except Exception:
        return False
    return True


def reset_library_cache() -> None:
    """Drop the cached library handle (test helper)."""
    global _lib, _load_error
    with _load_lock:
        _lib = None
        _load_error = None


def version() -> str:
    return load_library().loam_version().decode("utf-8")


def _check_rc(rc: int, bad_row: ct.c_int, bad_col: ct.c_int, where: str) -> None:
    if rc == LOAM_OK:
        return
    if rc == LOAM_ERR_OVERFLOW:
        raise OverflowError(
            "量化点积超出 INT32 累加范围"
            f"（C 后端 {where}，首个越界单元 row={bad_row.value}, col={bad_col.value}）"
        )
    if rc == LOAM_ERR_ARGUMENT:
        raise ValueError(f"C 后端收到非法形状或参数（{where}）")
    if rc == LOAM_ERR_NOMEM:
        raise MemoryError(f"C 后端内存分配失败（{where}）")
    if rc == LOAM_ERR_BADACTIVATION:
        raise ValueError(f"未知激活函数（{where}）")
    raise RuntimeError(f"C 后端返回未知错误码 {rc}（{where}）")


def _row_flat(rows) -> tuple[int, ...]:
    return tuple(value for row in rows for value in row)


def _column_flat(rows, k: int, n: int) -> tuple[int, ...]:
    """Flatten row-major W[k][j] into column-packed Wcol[j*K+k]."""
    if not rows or len(rows) != k or any(len(row) != n for row in rows):
        raise ValueError("矩阵内积维度不匹配")
    return tuple(rows[k_idx][j] for j in range(n) for k_idx in range(k))


def _double_matrix(buf, m: int, n: int) -> Matrix:
    return Matrix(tuple(tuple(buf[i * n + j] for j in range(n)) for i in range(m)))


def _int32_matrix(buf, m: int, n: int) -> Matrix:
    return Matrix(tuple(tuple(int(buf[i * n + j]) for j in range(n)) for i in range(m)))


def _activation_code(kind: str) -> int:
    if kind == "identity":
        return ACT_IDENTITY
    if kind == "relu":
        return ACT_RELU
    raise ValueError("未知激活函数")


def c_matmul_int(left: Quantized, right: Quantized) -> Matrix:
    """C twin of :func:`loam_int8_kernels.matmul_int.matmul_int`.

    Returns the centered, INT32-checked accumulator matrix.  Any out-of-range
    cell raises :class:`OverflowError`; no partial matrix is returned.
    """
    if len(left.params) != 1:
        raise ValueError("左矩阵须使用统一激活参数")
    m, k = left.data.shape
    k2, n = right.data.shape
    if k != k2:
        raise ValueError("矩阵内积维度不匹配")
    lib = load_library()

    a_buf = (ct.c_int8 * (m * k))(*_row_flat(left.data.rows))
    w_flat = _column_flat(right.data.rows, k, n)
    w_buf = (ct.c_int8 * (k * n))(*w_flat)
    params = right.column_params()
    wz_buf = (ct.c_int32 * n)(*[p.zero for p in params])
    acc_buf = (ct.c_int32 * (m * n))()
    bad_row = ct.c_int(-1)
    bad_col = ct.c_int(-1)

    rc = lib.loam_matmul_int(
        m, k, n,
        a_buf, w_buf, wz_buf, ct.c_int32(left.params[0].zero),
        acc_buf, ct.byref(bad_row), ct.byref(bad_col),
    )
    _check_rc(rc, bad_row, bad_col, "matmul_int")
    return _int32_matrix(acc_buf, m, n)


def c_layer_forward(
    left: Quantized,
    right: Quantized,
    bias,
    activation: str = "identity",
    *,
    return_accumulators: bool = False,
):
    """Run one fused C layer (matmul + rescale + bias + activation)."""
    if len(left.params) != 1:
        raise ValueError("左矩阵须使用统一激活参数")
    m, k = left.data.shape
    k2, n = right.data.shape
    if k != k2:
        raise ValueError("矩阵内积维度不匹配")
    bias_shape(bias, n)
    lib = load_library()

    a_buf = (ct.c_int8 * (m * k))(*_row_flat(left.data.rows))
    w_flat = _column_flat(right.data.rows, k, n)
    w_buf = (ct.c_int8 * (k * n))(*w_flat)
    params = right.column_params()
    wz_buf = (ct.c_int32 * n)(*[p.zero for p in params])
    ws_buf = (ct.c_double * n)(*[float(p.scale) for p in params])
    bias_buf = (ct.c_double * n)(*[float(b) for b in bias])
    out_buf = (ct.c_double * (m * n))()
    acc_buf = (ct.c_int32 * (m * n))() if return_accumulators else None
    bad_row = ct.c_int(-1)
    bad_col = ct.c_int(-1)

    rc = lib.loam_layer_forward(
        m, k, n,
        a_buf, w_buf, ws_buf, wz_buf, bias_buf,
        float(left.params[0].scale), ct.c_int32(left.params[0].zero),
        _activation_code(activation),
        out_buf, acc_buf, ct.byref(bad_row), ct.byref(bad_col),
    )
    _check_rc(rc, bad_row, bad_col, "layer_forward")
    out_matrix = _double_matrix(out_buf, m, n)
    if return_accumulators:
        return out_matrix, _int32_matrix(acc_buf, m, n)
    return out_matrix


class _PreparedLayer:
    __slots__ = (
        "layer", "k", "n", "w_buf", "wz_buf", "ws_buf", "bias_buf", "code",
    )

    def __init__(self, layer):
        weights = layer.weights
        k, n = weights.data.shape
        if len(layer.bias) != n:
            raise ValueError("偏置尺寸与输出列不符")
        params = weights.column_params()
        w_flat = _column_flat(weights.data.rows, k, n)
        self.layer = layer
        self.k = k
        self.n = n
        # Keep the ctypes buffers alive for the lifetime of the session.
        self.w_buf = (ct.c_int8 * (k * n))(*w_flat)
        self.wz_buf = (ct.c_int32 * n)(*[p.zero for p in params])
        self.ws_buf = (ct.c_double * n)(*[float(p.scale) for p in params])
        self.bias_buf = (ct.c_double * n)(*[float(b) for b in layer.bias])
        self.code = _activation_code(layer.activation)


class CSession:
    """Reusable C model handle.

    Weight layout conversion and parameter array preparation happen once in
    :meth:`__init__`; repeated :meth:`run` calls replay batches against the
    same calibrated model.
    """

    def __init__(self, quantized_layers):
        self.layers = tuple(quantized_layers)
        names = [layer.name for layer in self.layers]
        if not names or len(names) != len(set(names)):
            raise ValueError("量化模型无层或存在同名层")
        self._lib = load_library()
        self._specs = [_PreparedLayer(layer) for layer in self.layers]

    def run(self, inputs: Matrix, *, return_accumulators: bool = False):
        cur = inputs
        outputs: dict[str, Matrix] = {}
        accumulators: dict[str, Matrix] = {}
        for spec in self._specs:
            layer = spec.layer
            # Identical Python-side affine quantization as QuantLayer.run.
            left = quantize(cur, (layer.input_params,))
            m, k = left.data.shape
            if k != spec.k:
                raise ValueError("矩阵内积维度不匹配")
            a_buf = (ct.c_int8 * (m * k))(*_row_flat(left.data.rows))
            out_buf = (ct.c_double * (m * spec.n))()
            acc_buf = (ct.c_int32 * (m * spec.n))() if return_accumulators else None
            bad_row = ct.c_int(-1)
            bad_col = ct.c_int(-1)

            rc = self._lib.loam_layer_forward(
                m, k, spec.n,
                a_buf, spec.w_buf, spec.ws_buf, spec.wz_buf, spec.bias_buf,
                float(layer.input_params.scale),
                ct.c_int32(layer.input_params.zero),
                spec.code,
                out_buf, acc_buf, ct.byref(bad_row), ct.byref(bad_col),
            )
            _check_rc(rc, bad_row, bad_col, f"layer {layer.name}")

            out_matrix = _double_matrix(out_buf, m, spec.n)
            outputs[layer.name] = out_matrix
            if return_accumulators:
                accumulators[layer.name] = _int32_matrix(acc_buf, m, spec.n)
            cur = out_matrix

        if return_accumulators:
            return outputs, accumulators
        return outputs

    def close(self) -> None:
        self._specs = []

    def __enter__(self) -> "CSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def run_int8_c(quantized_layers, inputs: Matrix) -> dict[str, Matrix]:
    """One-shot C graph inference, same contract as ``run_int8(..., backend='c')``."""
    with CSession(quantized_layers) as session:
        return session.run(inputs)
