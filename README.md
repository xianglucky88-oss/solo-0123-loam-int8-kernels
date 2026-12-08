# 壤积低精度推理

为小型 CPU MLP 提供可读的 INT8 矩阵内核和量化误差审计。支持输入仿射量化、按输出列的对称权重量化，以及直接和分块两条整数累加路径。

需要 Python 3.11 或更新版本。运行时只使用标准库。样例使用确定性的本地合成输入。

```bash
python3 -m compileall -q loam_int8_kernels examples
```

在仓库根目录运行样例，程序将结果以 JSON 写到标准输出。

| 操作 | 命令 | 可观察结果 |
|---|---|---|
| 量化模型推理 | `python3 -m examples.demo infer` | 输出两个有名称的网络层结果 |
| 浮点与量化误差比对 | `python3 -m examples.demo audit` | 输出逐层最大误差、RMSE 和激活范围外计数 |
| 零点与溢出边界 | `python3 -m examples.demo conformance` | 校验非零零点与小尾块的整数结果，并示范溢出拒绝 |
| 边缘泵停机模型发布回放 | `python3 -m examples.demo release` | 按不同工况比较 INT8 和浮点评分的停机决策，定位需要浮点复判的临界点和阻止发布的轨迹。 |

## Python 调用

```python
from loam_int8_kernels import Layer, Matrix, audit, calibrate, run_int8

layers = (Layer('projection', Matrix(((.5,), (-.2,))), (.1,), 'relu'),)
representatives = Matrix(((-1, 3), (2, -2), (0, 1)))
probes = Matrix(((1, 2), (2, 0)))
quantized = calibrate(layers, representatives)
print(run_int8(quantized, probes, tile=2)['projection'].rows)
print(audit(layers, quantized, probes))
```

- 输入矩阵为行主序，行代表样本。权重形状为 `(输入维度, 输出维度)`，偏置按输出列应用。
- 激活使用一个仿射 INT8 参数，校准生成的权重按输出列使用对称参数。底层矩阵乘法也接受右矩阵的非零零点。每个中心化点积检查 INT32 边界。输出经反缩放、加偏置和可选 ReLU 转为浮点矩阵。
- `tile` 选择参考分块内核，默认使用直接点积。审计输出逐层 MAE、RMSE、绝对误差峰值和观测输入超出校准格点范围的计数。

## Linux C 后端（可选加速，单线程）

仓库附带一个纯 C11 内核 `loam_int8_kernels/c_backend/loam_c.c`，编译为
`libloam_cbackend.so` 后由标准库 `ctypes` 加载（`loam_int8_kernels/cbackend.py`），
运行时不依赖 numpy 或任何第三方包，也不创建线程。C 内核负责整数点积、双零点
中心化、INT32 边界检查、逐列重标定、加偏置与 ReLU；浮点输入的仿射量化仍走
与旧路径完全相同的 Python `quantize`，因此两条路径消费的 int8 输入逐位相同。

构建（需要 gcc/cc 与 make；已提供的 `.so` 可直接使用）：

```bash
bash build_c_backend.sh
# 或：make -C loam_int8_kernels/c_backend all
make -C loam_int8_kernels/c_backend test   # C ABI 手工核对（含溢出用例）
```

选用方式（现有推理入口新增 `backend` 关键字，默认仍是 `'python'`，旧行为不变）：

```python
from loam_int8_kernels import calibrate, run_int8
run_int8(quantized, probes, backend='c')      # 强制 C；库缺失时抛 RuntimeError 并给出构建提示
run_int8(quantized, probes, backend='auto')   # 有 C 用 C，无 C 编译器/库时自动回退 Python
```

`audit(..., backend='c')` 与 `replay_release(..., backend='c')` 同样支持；
命令行演示可用 `python3 -m examples.demo release --backend c` 或环境变量
`LOAM_BACKEND=c`（`--backend=auto` 亦可）。无 C 编译器的部署无需任何改动：
`backend='python'` 是默认值，`auto` 会在构建/加载失败时静默回到旧后端。
需要跨 32 批复用同一模型的列打包布局时，可直接使用 `CSession(quantized)`
（`with CSession(...) as session: session.run(batch)`）。

正确性与性能核对（代表负载：257→127 ReLU→1 单列停机评分，固定种子输入 256 行；
同一已校准模型；`batch256` 一次 256 行与 `batches32` 连续 32 批×8 行）：

```bash
python3 -m examples.c_backend_bench verify    # 22 项核对，退出码非 0 即有失败
python3 -m examples.c_backend_bench report    # 核对 + 独立进程计时/内存门槛，写 c_backend_report.json
python3 -m unittest discover -s tests -v      # 9 个契约测试
```

`verify` 覆盖：两种配置下两层完整命名输出；C 整数累加器与 Python 参考
`matmul_int` 逐元素一致（每配置 32,768 个累加单元，0 不一致）；重标定结果
最大绝对误差为 0（要求 ≤ 1e-9）；非零左右零点、每列不同权重尺度与零点、
K=1/5/17/33/127/257 等尾块形状扫描；INT32 最终累加溢出（33026×255² 量级）
以及多单元调用中单个单元越界时整次调用抛 `OverflowError`、不返回部分输出，
且越界后后续调用正常；库缺失时 `auto` 回退 Python、显式 `c` 报清晰错误。

本机（aarch64 Linux，工作进程固定到同一 CPU 核、单线程，15 次采样×3 轮取轮中位数）
的实测结果（详见 `c_backend_report.json`，数值随机器变化）：

| 流程 | 纯 Python 中位 | C 入口中位 | 变化 |
|---|---:|---:|---:|
| 32 批 × 8 行（含交 C、布局转换、初始化、结果回传） | 270.1 ms | 95.5 ms | **缩短 64.6%**（目标 ≥ 1/3） |
| 256 行单批 | 267.6 ms | 32.8 ms | 8.16× |
| 32 批、`CSession` 复用权重布局 | — | 32.9 ms | 会话化回放参考值 |

同条件独立进程峰值内存（保留全部结果，`VmHWM`）：Python 21.9 MiB，
C 22.3 MiB，比值 1.02（要求 ≤ 2×）。泵站审计与发布回放仍取得同名逐层
`Matrix` 输出，且在小演示上 C 与 Python 的 JSON 结果逐字节相同。

## 边缘泵停机模型发布回放

停机阈值由控制策略显式配置。INT8 评分处于阈值保护带时标记为浮点复判，保护带之外逐条检查漏停、误停。每个工况还需满足样本量、量化路径覆盖、误差和逐层超量化范围占比阈值。整体验证只有在所有要求工况达标时才通过。

基线使用生产入口验证，自动化测试套件延后维护。
