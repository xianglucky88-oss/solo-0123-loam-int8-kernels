#!/usr/bin/env python3
"""C 后端与纯 Python 参考路径的正确性核对和回放基准。

代表负载（与泵站发布回放一致的两层稠密停机评分模型）：

* 输入宽 257，隐藏宽 127（ReLU），输出宽 1（停机评分，恒等）；
* 固定确定性输入 256 行；两种配置：
    - ``batch256``：一次处理 256 行；
    - ``batches32``：连续 32 批，每批 8 行；
* 两条路径使用同一份 ``calibrate`` 得到的已校准模型（相同 int8 权重、
  逐列尺度、零点、偏置），全部单线程运行。

子命令：

* ``verify``  逐层整数累加逐元素核对、重标定误差、非零零点/逐列尺度/
  尾块/溢出原子性、后端选择与无编译器回退；
* ``time``    计时工作进程（由 ``report`` 以子进程方式调用）；
* ``mem``     峰值内存工作进程；
* ``report``  执行全部核对、计时与内存对比，写 c_backend_report.json。

用法（在仓库根目录）::

    python3 -m examples.c_backend_bench verify
    python3 -m examples.c_backend_bench report
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loam_int8_kernels import (  # noqa: E402
    CSession,
    Layer,
    Matrix,
    QParams,
    calibrate,
    c_backend_available,
    c_matmul_int,
    run_int8,
)
from loam_int8_kernels.activations import activate  # noqa: E402
from loam_int8_kernels.bias import add_bias  # noqa: E402
from loam_int8_kernels.matmul_int import matmul_int  # noqa: E402
from loam_int8_kernels.quantize import quantize  # noqa: E402
from loam_int8_kernels.rescale import rescale  # noqa: E402
from loam_int8_kernels.storage import Quantized  # noqa: E402
from loam_int8_kernels.cbackend import c_layer_forward  # noqa: E402

# ---- 固定代表负载规格 -------------------------------------------------------
SEED = 20261208
INPUT_WIDTH = 257
HIDDEN_WIDTH = 127
OUTPUT_WIDTH = 1
TOTAL_ROWS = 256
BATCH_ROWS = 8
N_BATCHES = TOTAL_ROWS // BATCH_ROWS  # 32
RESCALE_TOL = 1e-9
SPEEDUP_RATIO_TARGET = 1.5  # C 中位数 <= Python 的 2/3（至少快 1/3）
MEMORY_RATIO_LIMIT = 2.0

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


# ---- 固定模型与输入（两条路径、所有进程共用同一构造） -----------------------
def build_workload():
    """构造确定性的 257->127(relu)->1 泵站停机评分模型与 256 行固定输入。"""
    rng = random.Random(SEED)

    input_rows = []
    for i in range(TOTAL_ROWS):
        row = []
        for k in range(INPUT_WIDTH):
            # 传感器慢漂移 + 谐波 + 确定性噪声 + 稀疏启动尖峰
            value = 0.35 * ((k % 17) / 16.0)
            value += 0.25 * __import__("math").sin(k / 9.0 + i / 13.0)
            value += rng.uniform(-0.08, 0.08)
            if (i * INPUT_WIDTH + k) % 997 == 0:
                value += 1.6
            row.append(value)
        input_rows.append(tuple(row))
    inputs = Matrix(tuple(input_rows))

    w_hidden = Matrix(
        tuple(tuple(rng.uniform(-0.6, 0.6) for _ in range(HIDDEN_WIDTH))
              for _ in range(INPUT_WIDTH))
    )
    b_hidden = tuple(rng.uniform(-0.05, 0.05) for _ in range(HIDDEN_WIDTH))
    w_score = Matrix(
        tuple(tuple(rng.uniform(-0.9, 0.9) for _ in range(OUTPUT_WIDTH))
              for _ in range(HIDDEN_WIDTH))
    )
    b_score = (0.02,)
    layers = (
        Layer("hidden", w_hidden, b_hidden, "relu"),
        Layer("trip_score", w_score, b_score, "identity"),
    )
    # 同一已校准模型：校准一次，Python 与 C 路径都只消费这份 QuantLayer 元组。
    quantized = calibrate(layers, inputs)
    return layers, inputs, quantized


def batch_matrices(inputs: Matrix, size: int = BATCH_ROWS):
    rows = inputs.rows
    return [Matrix(tuple(rows[i:i + size])) for i in range(0, len(rows), size)]


def config_batches(inputs: Matrix, config: str):
    if config == "batch256":
        return [inputs]
    if config == "batches32":
        return batch_matrices(inputs)
    raise ValueError(f"未知配置 {config}")


# ---- 参考轨迹（逐层保留整数累加器与浮点输出） ------------------------------
def python_trace(quantized, inputs: Matrix):
    """逐行展开 QuantLayer.run，额外保留每层的整数累加矩阵。"""
    current = inputs
    trace = {}
    for layer in quantized:
        left = quantize(current, (layer.input_params,))
        accum = matmul_int(left, layer.weights)
        scaled = rescale(accum, layer.input_params, layer.weights.column_params())
        output = activate(add_bias(scaled, layer.bias), layer.activation)
        trace[layer.name] = {"left": left, "acc": accum, "out": output}
        current = output
    return trace


def max_abs_matrix_diff(a: Matrix, b: Matrix) -> float:
    if a.shape != b.shape:
        raise ValueError(f"形状不一致 {a.shape} vs {b.shape}")
    return max(
        abs(x - y)
        for row_a, row_b in zip(a.rows, b.rows, strict=True)
        for x, y in zip(row_a, row_b, strict=True)
    )


def count_exact_cells(a: Matrix, b: Matrix):
    total = a.shape[0] * a.shape[1]
    mismatches = [
        (i, j, a.rows[i][j], b.rows[i][j])
        for i in range(a.shape[0])
        for j in range(a.shape[1])
        if a.rows[i][j] != b.rows[i][j]
    ]
    return total, mismatches


def expect_overflow(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except OverflowError as exc:
        return True, str(exc)
    return False, "未抛出 OverflowError"


# ---- 核对套件 ---------------------------------------------------------------
class VerifyReport:
    def __init__(self):
        self.checks = []
        self.details = {}

    def check(self, name, ok, detail=None):
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail is not None else ""))
        return ok

    @property
    def ok(self):
        return all(item["ok"] for item in self.checks)


def verify_target_workload(rep: VerifyReport):
    layers, inputs, q = build_workload()
    rep.details["workload"] = {
        "seed": SEED,
        "shapes": [f"{INPUT_WIDTH}x{HIDDEN_WIDTH}", f"{HIDDEN_WIDTH}x{OUTPUT_WIDTH}"],
        "rows": TOTAL_ROWS,
        "configs": ["batch256", "batches32"],
        "backend_available": c_backend_available(),
        "calibrated_zeros": {
            layer.name: layer.input_params.zero for layer in q
        },
        "per_column_weight_scales": {
            layer.name: [p.scale for p in layer.weights.column_params()]
            for layer in q
        },
    }

    for config in ("batch256", "batches32"):
        batches = config_batches(inputs, config)
        agg_cells = 0
        agg_mismatch = 0
        worst_float = 0.0
        entry_worst = 0.0
        layer_shapes_ok = True

        # 同一会话连续回放该配置的全部批次（模型权重布局只准备一次）。
        with CSession(q) as session:
            c_outputs_all = []
            for batch in batches:
                py_trace = python_trace(q, batch)
                c_outputs, c_accs = session.run(batch, return_accumulators=True)
                c_entry = run_int8(q, batch, backend="c")
                py_entry = run_int8(q, batch, backend="python")

                c_outputs_all.append(c_outputs)

                if set(c_outputs) != {layer.name for layer in q}:
                    layer_shapes_ok = False
                if set(c_entry) != set(py_entry):
                    layer_shapes_ok = False

                for layer in q:
                    name = layer.name
                    py = py_trace[name]

                    # 1) 内核级：同一批 Python 量化 int8 输入，C 累加器 vs
                    #    Python 直接点积 + 零点校正 + INT32 检查。
                    kernel_acc = c_matmul_int(py["left"], layer.weights)
                    total, mism = count_exact_cells(py["acc"], kernel_acc)
                    agg_cells += total
                    agg_mismatch += len(mism)
                    if mism[:3]:
                        rep.check(
                            f"{config}/{name}/kernel_acc_exact", False,
                            f"前几个不一致 {mism[:3]}",
                        )

                    # 2) 图级：C 整条图返回的逐层累加器（其下一层输入来自
                    #    C 重标定输出再量化）与 Python 参考逐元素一致。
                    total_g, mism_g = count_exact_cells(py["acc"], c_accs[name])
                    agg_mismatch += len(mism_g) - 0  # 仅记录，避免重复计数语义
                    if mism_g:
                        rep.check(
                            f"{config}/{name}/graph_acc_exact", False,
                            f"不一致 {mism_g[:3]}",
                        )

                    # 3) 重标定结果绝对误差 <= 1e-9（且记录实际最大误差）。
                    d_trace = max_abs_matrix_diff(py["out"], c_outputs[name])
                    d_entry = max_abs_matrix_diff(py_entry[name], c_entry[name])
                    worst_float = max(worst_float, d_trace)
                    entry_worst = max(entry_worst, d_entry)
                    if d_trace > RESCALE_TOL or d_entry > RESCALE_TOL:
                        rep.check(
                            f"{config}/{name}/rescale_tol", False,
                            f"trace_max={d_trace:.3e} entry_max={d_entry:.3e}",
                        )

                    expected_shape = (batch.shape[0], layer.weights.data.shape[1])
                    if c_outputs[name].shape != expected_shape:
                        layer_shapes_ok = False
                    if py["out"].shape != expected_shape:
                        layer_shapes_ok = False

        rep.check(
            f"{config}/integer_accumulators_elementwise",
            agg_mismatch == 0,
            f"核对 {agg_cells} 个累加单元，不一致 {agg_mismatch} 个",
        )
        rep.check(
            f"{config}/rescaled_outputs_within_1e-9",
            worst_float <= RESCALE_TOL and entry_worst <= RESCALE_TOL,
            f"逐层最大绝对误差 trace={worst_float:.3e} entry={entry_worst:.3e}",
        )
        rep.check(f"{config}/complete_named_layer_outputs", layer_shapes_ok,
                  "两层均交付且形状正确")

        # 4) 批次无关性：32 个 8 行批的 C 输出拼起来必须等于一次 256 行调用。
        if config == "batches32":
            full_c = run_int8(q, inputs, backend="c")
            invariant_ok = True
            detail = {}
            for layer in q:
                name = layer.name
                stacked = tuple(
                    row
                    for batch_out in c_outputs_all
                    for row in batch_out[name].rows
                )
                stacked_matrix = Matrix(stacked)
                d = max_abs_matrix_diff(full_c[name], stacked_matrix)
                detail[name] = d
                invariant_ok &= d == 0.0
            rep.check("batches32/equals_single_batch256_C", invariant_ok,
                      f"逐元素最大差 {detail}")

    return q, inputs


def verify_conformance_edges(rep: VerifyReport):
    """非零零点、小尾块、逐列不同尺度的独立核对（复刻 demo conformance 数据）。"""
    left_params = (QParams(0.05, -14),)
    right_params = (QParams(0.07, 10),)
    a = quantize(Matrix(((1, 0, -2, 3, 0), (0, 1, 2, 1, -1))), left_params)
    b = quantize(Matrix(((2, 1), (.25, 2), (-1, 1), (1, .2), (.5, -1))), right_params)

    acc_direct = matmul_int(a, b)
    acc_tiled = matmul_int(a, b, tile=3)
    acc_c = c_matmul_int(a, b)
    rep.check("edge/nonzero_zero_tail/direct_vs_tiled", acc_direct == acc_tiled,
              "tile=3，K=5 含 2 行尾块")
    total, mism = count_exact_cells(acc_direct, acc_c)
    rep.check("edge/nonzero_zero_tail/C_vs_python_acc", not mism,
              f"{total} 单元，不一致 {len(mism)}")

    out_c, acc_c2 = c_layer_forward(a, b, (0.0, 0.0), "identity",
                                    return_accumulators=True)
    scaled = rescale(acc_tiled, a.params[0], b.column_params())
    expected = add_bias(scaled, (0.0, 0.0))
    d = max_abs_matrix_diff(expected, out_c)
    _, mism_acc = count_exact_cells(acc_tiled, acc_c2)
    rep.check("edge/nonzero_zero_tail/C_rescale", d <= RESCALE_TOL and not mism_acc,
              f"最大绝对误差 {d:.3e}，累加不一致 {len(mism_acc)}")

    # 随机形状/零点/尾块扫描：覆盖 K 不是常见块宽倍数的情形。
    rng = random.Random(99173)
    shapes = [
        (1, 1, 1), (1, 17, 3), (3, 5, 2), (8, 16, 4), (7, 127, 3),
        (3, 257, 127), (2, 33, 5), (4, 65, 8), (1, 128, 1), (5, 31, 7),
    ]
    sweep_cells = 0
    sweep_mism = 0
    fused_worst = 0.0
    for (m, k, n) in shapes:
        a_rows = tuple(
            tuple(rng.randint(-128, 127) for _ in range(k)) for _ in range(m)
        )
        w_rows = tuple(
            tuple(rng.randint(-128, 127) for _ in range(n)) for _ in range(k)
        )
        za = rng.randint(-80, 80)
        a_q = Quantized(Matrix(a_rows), (QParams(1.0, za),))
        w_params = tuple(
            QParams(0.002 * (j + 1) + rng.uniform(0.0, 0.0005),
                   rng.randint(-100, 100))
            for j in range(n)
        )
        w_q = Quantized(Matrix(w_rows), w_params)
        py_acc = matmul_int(a_q, w_q)
        c_acc = c_matmul_int(a_q, w_q)
        total, mism = count_exact_cells(py_acc, c_acc)
        sweep_cells += total
        sweep_mism += len(mism)
        if k in (5, 17, 33, 257):
            tiled = matmul_int(a_q, w_q, tile=3)
            if tiled != py_acc:
                sweep_mism += 1
        # 融合重标定（带偏置 + ReLU）对照 Python 全链。
        bias = tuple(rng.uniform(-0.1, 0.1) for _ in range(n))
        kind = "relu" if (m + k + n) % 2 else "identity"
        c_out, c_acc_f = c_layer_forward(a_q, w_q, bias, kind,
                                         return_accumulators=True)
        ref = activate(
            add_bias(rescale(py_acc, a_q.params[0], w_q.column_params()), bias),
            kind,
        )
        fused_worst = max(fused_worst, max_abs_matrix_diff(ref, c_out))
        _, mism_f = count_exact_cells(py_acc, c_acc_f)
        sweep_mism += len(mism_f)

    rep.check("edge/shape_tail_zero_sweep_acc", sweep_mism == 0,
              f"{len(shapes)} 组形状，{sweep_cells} 单元全部逐元素一致")
    rep.check("edge/per_column_scales_fused_rescale",
              fused_worst <= RESCALE_TOL, f"融合层最大绝对误差 {fused_worst:.3e}")


def verify_overflow_atomicity(rep: VerifyReport):
    big_k = 33026
    unit = (QParams(1, -128),)
    extreme_left = quantize(Matrix(((255,) * big_k,)), unit)
    extreme_right = quantize(Matrix(((255,),) * big_k), unit)

    py_raises, py_msg = expect_overflow(matmul_int, extreme_left, extreme_right)
    rep.check("overflow/demo_extreme_python_raises", py_raises, py_msg)

    c_raises, c_msg = expect_overflow(c_matmul_int, extreme_left, extreme_right)
    rep.check("overflow/demo_extreme_C_raises", c_raises, c_msg)

    # 直接检查 C ABI 返回码与越界坐标。
    import ctypes as ct
    from loam_int8_kernels import cbackend

    lib = cbackend.load_library()
    m, k, n = 1, big_k, 1
    a_buf = (ct.c_int8 * (m * k))(*cbackend._row_flat(extreme_left.data.rows))
    w_flat = cbackend._column_flat(extreme_right.data.rows, k, n)
    w_buf = (ct.c_int8 * (k * n))(*w_flat)
    wz = (ct.c_int32 * n)(-128)
    acc = (ct.c_int32 * (m * n))()
    br, bc = ct.c_int(-9), ct.c_int(-9)
    rc = lib.loam_matmul_int(m, k, n, a_buf, w_buf, wz, ct.c_int32(-128),
                             acc, ct.byref(br), ct.byref(bc))
    rep.check("overflow/C_abi_return_code_and_coords",
              rc == cbackend.LOAM_ERR_OVERFLOW and br.value == 0 and bc.value == 0,
              f"rc={rc}, row={br.value}, col={bc.value}")

    # 多单元调用中只有 (0,0) 越界：利用非零零点中心化，使 (0,0) 的中心化
    # 结果为 K*255^2 量级越过 INT32_MAX，而其余三个单元中心化后恰为 0。
    # 整次调用必须报错且不交付矩阵。
    m2, n2 = 2, 2
    a_rows = ((127,) * big_k, (-128,) * big_k)
    w_rows = tuple((127, 0) for _ in range(big_k))
    a_q = Quantized(Matrix(a_rows), (QParams(1.0, -128),))
    w_q = Quantized(Matrix(w_rows),
                    (QParams(1.0, -128), QParams(1.0, 0)))
    py_multi_raises, py_multi_msg = expect_overflow(matmul_int, a_q, w_q)
    multi_raises, multi_msg = expect_overflow(c_matmul_int, a_q, w_q)
    coord_ok = (py_multi_raises and multi_raises
                and "row=0" in multi_msg and "col=0" in multi_msg)
    rep.check("overflow/single_cell_in_multi_call_atomic", coord_ok,
              f"python={py_multi_msg} | C={multi_msg}")

    # 图入口同样原子：构造一个越界 QuantLayer，C 与 Python 入口都必须抛
    # OverflowError，调用方拿不到任何逐层结果。
    from loam_int8_kernels.quant_layer import QuantLayer

    overflow_layer = QuantLayer(
        name="big_score", weights=extreme_right, bias=(0.0,),
        activation="identity", input_params=QParams(1.0, -128),
    )
    big_input = Matrix(((255,) * big_k,))
    for backend in ("c", "python"):
        returned = {"value": None}

        def _call():
            returned["value"] = run_int8((overflow_layer,), big_input,
                                         backend=backend)

        raised, msg = expect_overflow(_call)
        rep.check(f"overflow/graph_entry_{backend}_no_partial_output",
                  raised and returned["value"] is None, msg)

    # 越界之后库仍可正常处理后续合法调用（无状态损坏）。
    ok_after = False
    try:
        good_a = Quantized(Matrix(((1, 2), (3, 4))), (QParams(1.0, 0),))
        good_w = Quantized(Matrix(((1, 0), (0, 1))),
                           (QParams(1.0, 0), QParams(1.0, 0)))
        good = c_matmul_int(good_a, good_w)
        ok_after = good.rows == ((1, 2), (3, 4))
    except Exception as exc:  # noqa: BLE001
        ok_after = False
        rep.details["overflow_after_error"] = str(exc)
    rep.check("overflow/subsequent_valid_call_ok", ok_after)


def verify_backend_selection(rep: VerifyReport):
    _, inputs, q = build_workload()
    probes = batch_matrices(inputs, BATCH_ROWS)[:2]
    small = Matrix(tuple(row for b in probes for row in b.rows))

    c_result = run_int8(q, small, backend="c")
    auto_result = run_int8(q, small, backend="auto")
    py_result = run_int8(q, small, backend="python")
    same = all(
        max_abs_matrix_diff(c_result[name], py_result[name]) == 0.0
        and max_abs_matrix_diff(auto_result[name], py_result[name]) == 0.0
        for name in py_result
    )
    rep.check("backend/selection_c_auto_python_equivalent", same,
              f"c_available={c_backend_available()}")

    bad_raises = False
    try:
        run_int8(q, small, backend="bogus")
    except ValueError:
        bad_raises = True
    rep.check("backend/unknown_rejected", bad_raises)

    # 无 C 编译器/库的部署：强制指向不存在的库并禁止自动构建，
    # auto 必须回退 Python，显式 c 必须给出清晰 RuntimeError。
    code = (
        "import json, sys\n"
        "sys.path.insert(0, %r)\n"
        "from loam_int8_kernels import Matrix, Layer, calibrate, run_int8\n"
        "from loam_int8_kernels import cbackend\n"
        "cbackend.reset_library_cache()\n"
        "avail = cbackend.c_backend_available()\n"
        "layers = (Layer('a', Matrix(((1.0, 0.5), (-0.2, 0.7))), (0.1, -0.2), 'relu'),\n"
        "          Layer('s', Matrix(((0.6,), (-0.4,))), (0.0,)))\n"
        "cal = Matrix(((0.2, 0.4), (-0.3, 0.1), (0.5, -0.2)))\n"
        "q = calibrate(layers, cal)\n"
        "inp = Matrix(((0.3, -0.1), (-0.2, 0.2)))\n"
        "auto = run_int8(q, inp, backend='auto')\n"
        "auto_ok = set(auto) == {'a', 's'}\n"
        "c_error = None\n"
        "try:\n"
        "    run_int8(q, inp, backend='c')\n"
        "except RuntimeError as exc:\n"
        "    c_error = str(exc)\n"
        "print(json.dumps({'available': avail, 'auto_ok': auto_ok, 'c_runtime_error': c_error is not None}))\n"
        % str(ROOT)
    )
    env = dict(os.environ)
    env.update(THREAD_ENV)
    env["LOAM_C_BACKEND_LIB"] = str(ROOT / "does_not_exist" / "libloam_cbackend.so")
    env["LOAM_C_BACKEND_NO_AUTOBUILD"] = "1"
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                          env=env, capture_output=True, text=True, timeout=120)
    fallback_ok = False
    detail = proc.stdout.strip() or proc.stderr.strip()[-500:]
    if proc.returncode == 0:
        try:
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            fallback_ok = (not payload["available"] and payload["auto_ok"]
                           and payload["c_runtime_error"])
            detail = json.dumps(payload, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    rep.check("backend/missing_lib_auto_fallback_and_c_error", fallback_ok, detail)


def run_verify() -> dict:
    print("=== C 后端正确性核对 ===")
    print(f"Python {sys.version.split()[0]} | c_backend_available={c_backend_available()}")
    rep = VerifyReport()
    verify_target_workload(rep)
    verify_conformance_edges(rep)
    verify_overflow_atomicity(rep)
    verify_backend_selection(rep)
    summary = {
        "ok": rep.ok,
        "checks": rep.checks,
        "details": rep.details,
    }
    out_path = ROOT / "c_backend_verify.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"核对结果已写入 {out_path}：{sum(c['ok'] for c in rep.checks)}/"
          f"{len(rep.checks)} 项通过")
    return summary


# ---- 计时 / 内存工作进程 -----------------------------------------------------
def pin_to_core_zero():
    try:
        os.sched_setaffinity(0, {0})
        return True
    except OSError:
        return False


def flow_python(q, batches):
    return [run_int8(q, batch, backend="python") for batch in batches]


def flow_c_entry(q, batches):
    # 每次入口调用都经过 ctypes 边界、数组布局与结果装箱；
    # run_int8(backend='c') 内部每次创建会话并转换权重布局。
    return [run_int8(q, batch, backend="c") for batch in batches]


def flow_c_session(q, batches):
    # 同一已校准模型的会话复用：初始化/布局转换在 with 进入时计入本次流程。
    with CSession(q) as session:
        return [session.run(batch) for batch in batches]


FLOWS = {
    "python": flow_python,
    "c": flow_c_entry,
    "csession": flow_c_session,
}


def cmd_time(args):
    if args.pin:
        pinned = pin_to_core_zero()
    else:
        pinned = False
    _, inputs, q = build_workload()
    batches = config_batches(inputs, args.config)
    flow = FLOWS[args.backend]

    for _ in range(args.warmup):
        flow(q, batches)

    samples_ms = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        results = flow(q, batches)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(elapsed_ms)
        # 保留结果并触碰，防止任何死代码消除（Python 本身不会优化）。
        if args.checksum:
            _checksum(results)
    payload = {
        "mode": "time",
        "backend": args.backend,
        "config": args.config,
        "pinned_core0": pinned,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "samples_ms": [round(v, 4) for v in samples_ms],
        "median_ms": round(statistics.median(samples_ms), 4),
        "min_ms": round(min(samples_ms), 4),
        "max_ms": round(max(samples_ms), 4),
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def _checksum(results):
    total = 0.0
    for layers in results:
        for matrix in layers.values():
            for row in matrix.rows:
                total += sum(row)
    return total


def cmd_mem(args):
    if args.pin:
        pin_to_core_zero()
    _, inputs, q = build_workload()
    batches = config_batches(inputs, args.config)
    flow = FLOWS[args.backend]
    results = flow(q, batches)
    checksum = _checksum(results)  # 结果全部保留到进程结束
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    vmhwm = None
    try:
        status = Path("/proc/self/status").read_text()
        for line in status.splitlines():
            if line.startswith("VmHWM:"):
                vmhwm = int(line.split()[1])
    except OSError:
        pass
    if isinstance(results, list):
        first = results[0]
        result_layers = {name: list(matrix.shape) for name, matrix in first.items()}
        n_units = len(results)
    else:
        result_layers = {name: list(matrix.shape) for name, matrix in results.items()}
        n_units = 1
    payload = {
        "mode": "mem",
        "backend": args.backend,
        "config": args.config,
        "units": n_units,
        "rss_max_kib": int(rss_kib),
        "vmhwm_kib": vmhwm,
        "checksum": checksum,
        "result_layers": result_layers,
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


# ---- 总报告（子进程驱动，保证路径间隔离且内存可测） -------------------------
def run_worker(mode, backend, config, *, repeats=15, rounds=1, pin=True):
    outputs = []
    for _ in range(rounds):
        cmd = [sys.executable, "-m", "examples.c_backend_bench", mode,
               "--backend", backend, "--config", config, "--pin"]
        if mode == "time":
            cmd += ["--repeats", str(repeats), "--warmup", "2"]
        env = dict(os.environ)
        env.update(THREAD_ENV)
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env,
                              capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"worker {mode}/{backend}/{config} 失败:\n{proc.stderr[-2000:]}")
        line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
        outputs.append(json.loads(line))
    return outputs


def cmd_report(args):
    print("=== 1/3 正确性与边界核对（同进程） ===")
    verify_summary = run_verify()

    print("\n=== 2/3 计时对比（独立单线程工作进程，固定到 CPU0） ===")
    timing = {}
    for config in ("batches32", "batch256"):
        rounds = args.rounds if config == "batches32" else 1
        timing[config] = {}
        for backend in ("python", "c", "csession"):
            rounds_data = run_worker("time", backend, config,
                                     repeats=args.repeats, rounds=rounds)
            medians = [item["median_ms"] for item in rounds_data]
            timing[config][backend] = {
                "round_medians_ms": medians,
                "headline_median_ms": round(statistics.median(medians), 4),
                "last_samples_ms": rounds_data[-1]["samples_ms"],
                "pinned": rounds_data[-1]["pinned_core0"],
            }
            print(f"  {config:9s} {backend:8s} 中位数 "
                  f"{timing[config][backend]['headline_median_ms']:8.2f} ms "
                  f"(各轮 {['%.1f' % m for m in medians]})")

    py32 = timing["batches32"]["python"]["headline_median_ms"]
    c32 = timing["batches32"]["c"]["headline_median_ms"]
    ratio32 = py32 / c32
    reduction32 = 1.0 - c32 / py32
    speed_gate = ratio32 >= SPEEDUP_RATIO_TARGET

    py256 = timing["batch256"]["python"]["headline_median_ms"]
    c256 = timing["batch256"]["c"]["headline_median_ms"]
    ratio256 = py256 / c256

    print("\n=== 3/3 峰值内存对比（独立进程，保留全部结果） ===")
    mem = {}
    for backend in ("python", "c"):
        data = run_worker("mem", backend, "batches32", pin=True)[0]
        mem[backend] = data
        print(f"  batches32 {backend:6s} VmHWM {data.get('vmhwm_kib')/1024:6.2f} MiB"
              f" (ru_maxrss {data['rss_max_kib']/1024:.2f} MiB)")

    def peak_kib(payload):
        # /proc VmHWM is the kernel's high-water mark of resident pages;
        # ru_maxrss corroborates it.
        return payload.get("vmhwm_kib") or payload["rss_max_kib"]

    mem_py_peak = peak_kib(mem["python"])
    mem_c_peak = peak_kib(mem["c"])
    mem_ratio = mem_c_peak / mem_py_peak
    mem_gate = mem_ratio <= MEMORY_RATIO_LIMIT

    gates = {
        "correctness_all_checks": verify_summary["ok"],
        "batches32_speedup_at_least_one_third": {
            "pass": speed_gate,
            "python_median_ms": py32,
            "c_entry_median_ms": c32,
            "speedup_ratio": round(ratio32, 3),
            "time_reduction_fraction": round(reduction32, 4),
            "required_ratio": SPEEDUP_RATIO_TARGET,
        },
        "batch256_reference": {
            "python_median_ms": py256,
            "c_entry_median_ms": c256,
            "speedup_ratio": round(ratio256, 3),
        },
        "peak_memory_c_at_most_2x_python": {
            "pass": mem_gate,
            "metric": "VmHWM KiB (ru_maxrss corroborated)",
            "python_peak_kib": mem_py_peak,
            "c_peak_kib": mem_c_peak,
            "python_ru_maxrss_kib": mem["python"]["rss_max_kib"],
            "c_ru_maxrss_kib": mem["c"]["rss_max_kib"],
            "ratio": round(mem_ratio, 3),
            "limit": MEMORY_RATIO_LIMIT,
        },
    }
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": {"platform": sys.platform, "python": sys.version.split()[0],
                 "cpu_count": os.cpu_count()},
        "workload": verify_summary["details"].get("workload"),
        "gates": gates,
        "verify_checks": verify_summary["checks"],
        "timing": timing,
        "memory": mem,
        "overall_pass": all(
            [verify_summary["ok"], speed_gate, mem_gate]
        ),
    }
    out_path = ROOT / "c_backend_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 发布门槛结论 ===")
    print(f"  正确性/边界核对：{'全部通过' if verify_summary['ok'] else '存在失败项'}")
    print(f"  32 批耗时：Python 中位 {py32:.2f} ms → C 入口 {c32:.2f} ms，"
          f"缩短 {reduction32*100:.1f}%（目标 ≥33.3%）→ {'达标' if speed_gate else '未达标'}")
    print(f"  256 单批参考：Python {py256:.2f} ms → C {c256:.2f} ms"
          f"（{ratio256:.2f}×）")
    print(f"  峰值内存：C/Python = {mem_ratio:.2f}×（VmHWM {mem_c_peak/1024:.1f} vs "
          f"{mem_py_peak/1024:.1f} MiB，上限 2×）→ {'达标' if mem_gate else '未达标'}")
    print(f"  完整报告：{out_path}")
    return 0 if report["overall_pass"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="loam C 后端核对与回放基准")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify", help="逐层正确性与边界核对")

    t = sub.add_parser("time", help="计时工作进程")
    t.add_argument("--backend", choices=tuple(FLOWS), required=True)
    t.add_argument("--config", choices=("batch256", "batches32"), required=True)
    t.add_argument("--repeats", type=int, default=15)
    t.add_argument("--warmup", type=int, default=2)
    t.add_argument("--pin", action="store_true", help="固定到 CPU0")
    t.add_argument("--checksum", action="store_true")

    m = sub.add_parser("mem", help="峰值内存工作进程")
    m.add_argument("--backend", choices=("python", "c", "csession"), required=True)
    m.add_argument("--config", choices=("batch256", "batches32"), default="batches32")
    m.add_argument("--pin", action="store_true")

    r = sub.add_parser("report", help="完整核对+计时+内存报告")
    r.add_argument("--repeats", type=int, default=15)
    r.add_argument("--rounds", type=int, default=3)

    args = parser.parse_args(argv)
    if args.command == "verify":
        summary = run_verify()
        return 0 if summary["ok"] else 1
    if args.command == "time":
        return cmd_time(args)
    if args.command == "mem":
        return cmd_mem(args)
    if args.command == "report":
        return cmd_report(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
