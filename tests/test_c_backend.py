"""Stdlib unittest coverage for the optional C backend.

Run from the repository root::

    python3 -m unittest discover -s tests -v

The heavyweight 257x127x1 representative load and the full gate report live in
``examples/c_backend_bench.py``; this module keeps a fast, self-contained
contract suite (exact integer accumulation, rescale tolerance, nonzero
zeros / tails / per-column scales, overflow atomicity, backend fallback).
"""

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loam_int8_kernels import (  # noqa: E402
    Layer,
    Matrix,
    QParams,
    CSession,
    calibrate,
    c_backend_available,
    c_matmul_int,
    run_int8,
)
from loam_int8_kernels import cbackend  # noqa: E402
from loam_int8_kernels.matmul_int import matmul_int  # noqa: E402
from loam_int8_kernels.quantize import quantize  # noqa: E402
from loam_int8_kernels.storage import Quantized  # noqa: E402


def tiny_model():
    layers = (
        Layer("hidden",
              Matrix(((0.6, -0.2, 0.1), (0.3, 0.9, -0.4), (-0.8, 0.2, 0.5))),
              (0.1, -0.2, 0.05), "relu"),
        Layer("score", Matrix(((0.6,), (-0.7,), (0.25,))), (0.02,)),
    )
    calibration = Matrix(((-1.0, 3.0, 1.0), (2.0, -2.0, 0.0),
                          (0.7, 0.0, -3.0), (2.0, 3.0, 1.0)))
    probes = Matrix(((0.3, 2.0, 3.0), (-1.0, 1.0, -2.0), (5.0, -2.0, 1.0)))
    return layers, calibration, probes, calibrate(layers, calibration)


class CBackendContractTests(unittest.TestCase):
    def test_library_available_and_version(self):
        self.assertTrue(c_backend_available(),
                        "C 后端应可构建/加载；先运行 bash build_c_backend.sh")
        self.assertIn("loam-cbackend", cbackend.version())

    def test_tiny_graph_matches_python_bit_exact(self):
        _, _, probes, q = tiny_model()
        py = run_int8(q, probes, backend="python")
        c = run_int8(q, probes, backend="c")
        self.assertEqual(set(py), {"hidden", "score"})
        for name in py:
            self.assertEqual(py[name].shape, c[name].shape)
            for row_py, row_c in zip(py[name].rows, c[name].rows, strict=True):
                for a, b in zip(row_py, row_c, strict=True):
                    self.assertEqual(a, b, f"{name} 浮点输出应逐位一致")

    def test_target_shaped_layer_accumulators_exact(self):
        # 257 -> 127 的第一层，256 行固定负载（与发布基准同一构造）。
        from examples.c_backend_bench import (
            BATCH_ROWS, TOTAL_ROWS, build_workload, config_batches,
            count_exact_cells, python_trace,
        )
        _layers, inputs, q = build_workload()
        batches = config_batches(inputs, "batches32")
        self.assertEqual(len(batches), TOTAL_ROWS // BATCH_ROWS)
        total_cells = 0
        for batch in batches:
            trace = python_trace(q, batch)
            with CSession(q) as session:
                c_outs, c_accs = session.run(batch, return_accumulators=True)
            for name in ("hidden", "trip_score"):
                _total, mism = count_exact_cells(trace[name]["acc"], c_accs[name])
                self.assertEqual(mism, [], f"{name} 整数累加不一致: {mism[:3]}")
                total_cells += _total
                diff = max(
                    abs(a - b)
                    for ra, rb in zip(trace[name]["out"].rows, c_outs[name].rows,
                                      strict=True)
                    for a, b in zip(ra, rb, strict=True)
                )
                self.assertLessEqual(diff, 1e-9)
        self.assertEqual(total_cells, (8 * 127 + 8 * 1) * 32)

    def test_nonzero_zeros_and_tail_blocks(self):
        a_params = (QParams(0.05, -14),)
        b_params = (QParams(0.07, 10),)
        a = quantize(Matrix(((1, 0, -2, 3, 0), (0, 1, 2, 1, -1))), a_params)
        b = quantize(Matrix(((2, 1), (.25, 2), (-1, 1), (1, .2), (.5, -1))),
                     b_params)
        direct = matmul_int(a, b)
        tiled = matmul_int(a, b, tile=3)
        c_acc = c_matmul_int(a, b)
        self.assertEqual(direct, tiled)
        self.assertEqual(direct.rows, c_acc.rows)

    def test_per_column_distinct_scales_and_zeros_sweep(self):
        import random
        rng = random.Random(4242)
        for m, k, n in ((1, 1, 1), (3, 17, 4), (2, 33, 5), (4, 257, 127)):
            a_q = Quantized(
                Matrix(tuple(tuple(rng.randint(-128, 127) for _ in range(k))
                             for _ in range(m))),
                (QParams(1.0, rng.randint(-80, 80)),),
            )
            w_q = Quantized(
                Matrix(tuple(tuple(rng.randint(-128, 127) for _ in range(n))
                             for _ in range(k))),
                tuple(QParams(0.001 * (j + 1), rng.randint(-100, 100))
                      for j in range(n)),
            )
            self.assertEqual(matmul_int(a_q, w_q).rows, c_matmul_int(a_q, w_q).rows)

    def test_overflow_is_atomic(self):
        big_k = 33026
        unit = (QParams(1, -128),)
        left = quantize(Matrix(((255,) * big_k,)), unit)
        right = quantize(Matrix(((255,),) * big_k), unit)
        with self.assertRaises(OverflowError):
            c_matmul_int(left, right)

        from loam_int8_kernels.quant_layer import QuantLayer
        layer = QuantLayer("big", right, (0.0,), "identity", QParams(1.0, -128))
        with self.assertRaises(OverflowError):
            run_int8((layer,), Matrix(((255,) * big_k,)), backend="c")
        # 越界后同一进程的合法调用仍正常。
        good_a = Quantized(Matrix(((1, 2), (3, 4))), (QParams(1.0, 0),))
        good_w = Quantized(Matrix(((1, 0), (0, 1))),
                           (QParams(1.0, 0), QParams(1.0, 0)))
        self.assertEqual(c_matmul_int(good_a, good_w).rows, ((1, 2), (3, 4)))

    def test_unknown_backend_rejected(self):
        _, _, probes, q = tiny_model()
        with self.assertRaises(ValueError):
            run_int8(q, probes, backend="nope")

    def test_missing_library_falls_back_to_python(self):
        _, _, probes, q = tiny_model()
        old_lib = os.environ.get("LOAM_C_BACKEND_LIB")
        old_build = os.environ.get("LOAM_C_BACKEND_NO_AUTOBUILD")
        os.environ["LOAM_C_BACKEND_LIB"] = str(ROOT / "no-such" / "lib.so")
        os.environ["LOAM_C_BACKEND_NO_AUTOBUILD"] = "1"
        cbackend.reset_library_cache()
        try:
            self.assertFalse(c_backend_available())
            auto = run_int8(q, probes, backend="auto")
            py = run_int8(q, probes, backend="python")
            self.assertEqual(set(auto), set(py))
            with self.assertRaises(RuntimeError):
                run_int8(q, probes, backend="c")
        finally:
            if old_lib is None:
                os.environ.pop("LOAM_C_BACKEND_LIB", None)
            else:
                os.environ["LOAM_C_BACKEND_LIB"] = old_lib
            if old_build is None:
                os.environ.pop("LOAM_C_BACKEND_NO_AUTOBUILD", None)
            else:
                os.environ["LOAM_C_BACKEND_NO_AUTOBUILD"] = old_build
            cbackend.reset_library_cache()
        self.assertTrue(c_backend_available())


class DemoCliBackendTests(unittest.TestCase):
    def test_demo_infer_c_matches_python(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import demo  # type: ignore
        py = demo.run("infer", "python")
        c = demo.run("infer", "c")
        self.assertEqual(py, c)


if __name__ == "__main__":
    unittest.main(verbosity=2)
