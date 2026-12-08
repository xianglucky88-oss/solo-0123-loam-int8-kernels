# 泵站检修零位偏移诊断（`loam_diag`）

在已部署的 INT8 模型、层配置与权重全部冻结的前提下，判断各条轨迹留存的层评分
闭区间能否由**所有轨迹共用的同一个整数零位偏移**解释。求解全程使用
`fractions.Fraction` 精确有理运算，不引入浮点误差；逐格回放与符号分段共用同一
套整数推理逻辑，二者结果完全一致。

## 诊断问题

检修单给出：

* 一个共同的整数偏移量程 `[range_lower, range_upper]`（可覆盖整个有符号 32 位）；
* 每个通道每格偏移引起的有符号读数变化 `per_grid`；
* 每条轨迹的传感器标称读数 `nominal`，以及本次实际留存的层名、输出列、闭区间。

轨迹 `t` 在偏移 `k` 下送入第 `i` 个传感器的整数读数为
`x_i(k) = nominal_t,i + per_grid_i * k`，所有轨迹共用同一个 `k`。未留存日志的
输出不构成证据，不参与约束。

## 精确 INT8 语义（`exact_int8.py`）

* `linear` 层：仿射输入量化（含限幅饱和）→ 整数矩阵乘累加 → 精确有理反缩放与
  偏置 → 可选 ReLU → 半格舍入 → 限幅。
* `clamp` 层：对整数激活直接限幅的饱和平台层。
* 舍入模式：`half_up`（半格向远离零方向进位）与 `half_even`（银行家偶舍入）。
* 评分按层公开的 `(output_scale, output_zero)` 还原：
  `score = (grid - zero) * scale`，是精确有理数；区间等号按该公开评分判断。

## 符号分段（`piecewise.py`）

每个被观测层列的整数激活是偏移 `k` 的分段常量函数。切点统一落为整数边界
`b`，表示在 `b` 与 `b+1` 之间断开；半格阈值通过精确求值回调确定归属，因此
`half_up` 与 `half_even` 的平局都能逐格正确处理。每列至多 256 个格点，分段数
有界，全 int32 量程也在毫秒级完成，且真实饱和平台端点完整保留。

## 报告字段（`diagnosis.py`）

| 字段 | 含义 |
|---|---|
| `status` | `unique` / `multiple` / `contradiction` / `no_evidence` / `input_error` |
| `feasible_intervals` | 使每条留存区间同时成立的全部整数偏移，有序、互不相邻的闭区间（相邻整数自动合并） |
| `endpoint_scores` | 每个可行区间两端按轨迹、层、列逐条核对的回放评分 |
| `infeasible_witnesses` | 区间相邻处仍在量程内的不可行偏移，附至少一条被违反的观测及其评分 |
| `evidence` | 每条观测单独允许的偏移区间 |
| `contradiction` | 矛盾时给出不可约矛盾集（MUS）：去掉其中任意一项，剩余观测至少有一个可行偏移 |

矛盾集由贪心删除构造并独立校验不可约性。一维区间系统满足 Helly 性质，区间 MUS
大小恒为 2，求解器不会把冗余观测塞入矛盾集。

## 输入错误

非法层列、非法量程、无效观测区间统一收集为结构化错误（`input_error`），与轨迹
相关的错误附 `trajectory` 编号，不因首个错误中断而丢失其余问题。

## 一致性保证

观测处理是交换且幂等的，`DiagnosticSession` 支持整批、乱序、分批提交，可行区间
保持一致；附加一条编号不同但标称读数与全部日志相同的轨迹，得到相同诊断状态与
可行区间。

## 命令行

```bash
# 普通调用（从仓库根）
python3 -m loam_diag.cli diagnose cases/acceptance_two_segments.json
python3 -m loam_diag.cli replay   cases/acceptance_contradiction.json --offset 3

# 隔离模式（忽略环境变量与用户站点包，适合读取不可信检修单）
python3 -I bin/diagnose diagnose cases/acceptance_full_int32.json
```

## 测试

```bash
python3 -I tests/test_diagnosis.py
```

覆盖：单轨迹两段互不相接候选、合并中间层证据缩到唯一候选、两轨迹单独有解合并
矛盾及 MUS 不可约性、全 int32 饱和平台端点与边界证据、半格两种舍入的随机逐格
一致性、输入错误附轨迹编号、无证据独立标明、整批/乱序/分批一致、重复轨迹同判。
