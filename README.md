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
| 边缘泵停机模型发布回放 | `python3 -m examples.demo release` | 固定稳态/启动/临界样本 + 整组复制稳态轨迹的完整按工况发布报告（含旧版 `approved`/`regimes` 顶层键） |
| 发布验收断言清单 | `python3 -m examples.demo verify` | 逐条核对复制不变性（≤1e-6）、分布首次差异位置、混批/逐条一致、逐工况三项指标与三类阻挡场景；全部通过退出码为 0 |
| 旧版单校准回放 | `python3 -m examples.demo legacy-release` | 改造前的全局校准 + 逐工况策略 JSON，行为保持不变 |

`python3 -m examples.pump_scenario` 直接打印同一份完整场景 JSON；
`python3 -m unittest tests.test_pump_regime_release -v` 运行 14 个验收用例。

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

## 边缘泵停机模型发布回放

停机阈值由控制策略显式配置。INT8 评分处于阈值保护带时标记为浮点复判，保护带之外逐条检查漏停、误停。每个工况还需满足样本量、量化路径覆盖、误差和逐层超量化范围占比阈值。整体验证只有在所有要求工况达标时才通过。

### 按工况校准与留验

全天样本中稳态占绝大多数，少数启动与高压临界轨迹会被单一共同激活范围掩盖。新的按工况流程把校准队列按调用者声明的工况分开（`RegimeCohort(regime, Matrix, trace_ids, weight=1.0)`），每个工况先在浮点参考路径上采集自己的逐层范围，再由 `calibrate_regimes` 产出：

- `graphs[regime]`：按声明工况切换的专属 INT8 图（每工况自己的逐层仿射激活参数，权重仍按输出列对称量化）；
- `shared`：所有工况按**同等权重**聚合出的一套共用激活配置（`combine='cover'` 取覆盖全部工况的范围并集，或 `'balanced'` 对端点等权平均）。

工况内部把稳态组整组复制任意倍数都不改变每个工况的极值，因此共用配置与临界轨迹结论逐位稳定；`check_duplication_invariance` 核对复制前后临界探针的逐层重标定输出最大绝对误差与 QParams 尺度差（契约上限 `DUPLICATION_TOLERANCE = 1e-6`）以及停机/复判分类。

保留的未参与校准轨迹通过 `validate_holdout` / `release_entry` 回放；校准轨迹编号与留验编号重叠会标记 `disjoint=False`。发布入口 `release_entry(...)` 汇总留验门槛、混批/逐条一致性、复制不变性与分布定位，返回 JSON 友好报告；`raise_on_blocked=True` 时抛 `ReleaseBlocked`，消息和 `blocked_regimes` / `blocking_codes` 明确列出涉及的工况与轨迹编号。工况样本不足只阻塞该工况（`insufficient_cases`），不会用其他工况的样本补足。

配置提交方式三选一，且旧调用完全保留：

```python
from loam_int8_kernels import (
    Layer, Matrix, RegimeCohort, ReleasePolicy, ReplaySample,
    calibrate_regimes, release_entry, check_batch_row_consistency,
    first_distribution_divergence, run_float,
)

layers = (Layer('features', Matrix(((.5, .1, .05), (.1, .4, .02), (.2, -.1, .01))),
                (0., 0., 0.), 'relu'),
          Layer('trip_score', Matrix(((1.,), (.5,), (.25,))), (-.2,), 'identity'))

cohorts = {
    'steady':   RegimeCohort('steady', Matrix(steady_cal_rows), steady_cal_ids),
    'startup':  RegimeCohort('startup', Matrix(startup_cal_rows), startup_cal_ids),
    'critical': RegimeCohort('critical', Matrix(critical_cal_rows), critical_cal_ids),
}
policy = ReleasePolicy(trip_at=0.9, float_guard=0.04, max_score_error=0.02,
                       max_clipped_share=0.05, minimum_cases=4,
                       max_float_review_ratio=0.5)  # 允许的浮点复判比例
holdout = [ReplaySample('critical-h-01', 'critical', row), ...]  # 工况只由调用者提供

# 方式一：按声明工况切换配置（默认 config_mode='per_regime'）
report = release_entry(layers=layers, calibration_cohorts=cohorts,
                       holdout_samples=holdout,
                       policies={'steady': policy, 'startup': policy, 'critical': policy},
                       duplication_spec={'duplicated_regime': 'steady', 'repeats': 32,
                                         'probe_samples': critical_probes, 'policy': policy})

# 方式二：一套共用等权配置（config_mode='shared'）；也可直接传 单一量化图
# 或 {regime: QuantLayer 图} 映射给 replay_release。
# 混批与逐条回放一致性：
consistency = check_batch_row_consistency(layers, calibration, holdout, policies)
assert consistency.consistent and consistency.max_int8_score_diff == 0.0

# 分布差异首次出现的层/列定位（至少两层、输出列尺度不同的确定性模型）：
divergence = first_distribution_divergence(layers, float_outputs_a, float_outputs_b,
                                           metric='max_abs', threshold=1e-6)
print(divergence.layer, divergence.column, divergence.value)
```

逐工况报告包含激活越界元素比例（`layer_clipping`，并通过 `clipping_traces` 定位到轨迹）、最大评分误差 `peak_error`、浮点复判比例 `float_review_ratio` 与逐条 `TraceVerdict`（INT8/浮点分数、是否保护带复判、最终停机决定及来源）。混批按工况成批计算与逐条 1 行回放共用同一套判定函数 `classify_score`，分数与决定严格一致。

### 兼容性

- 旧的 `calibrate(layers, representative_inputs)` 与 `replay_release(layers, quantized, samples, policies, tile=...)` 签名、`ReleasePolicy` 的五个位置参数和旧报告字段保持不变；`python3 -m examples.demo legacy-release` 复现改造前的稳态通过、启动段越界结论。
- 运行时只使用 Python 标准库，Python 3.11+；所有示例数据为固定字面量，无随机数，结果可逐位复现。

基线使用生产入口验证，自动化测试套件见 `tests/`（`python3 -m unittest discover -s tests`）。
