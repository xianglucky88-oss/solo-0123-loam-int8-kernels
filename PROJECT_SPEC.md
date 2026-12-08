# 壤积低精度推理产品规格

为小型 CPU MLP 提供可读的 INT8 矩阵内核和量化误差审计。支持输入仿射量化、按输出列的对称权重量化，以及直接和分块两条整数累加路径。

**领域** AI/ML · 算子开发与优化

模型部署工程师在 CPU 上检查小型 MLP 的低精度推理误差。输入与权重校准→对称/仿射 int8→整数矩阵累加→浮点基准逐层验真。

## 生产工作流

### 量化模型推理

`python3 -m examples.demo infer`

- 流程为 用代表输入校准 → 打包权重 → 低精度推断 → 逐层输出。
- 成功时输出两个有名称的网络层结果。
- 边界或失败表现为相邻层维度不符或输入形状非法时引发 ValueError。

### 浮点与量化误差比对

`python3 -m examples.demo audit`

- 流程为 浮点整图对照 → 低精度整图推断 → 逐层比较并计算越界。
- 成功时输出逐层最大误差、RMSE 和激活范围外计数。
- 边界或失败表现为参考与量化拓扑不一致时引发 ValueError。

### 零点与溢出边界

`python3 -m examples.demo conformance`

- 流程为 准备非零零点矩阵 → 按两条路径累加 → 比较重建值 → 检查 INT32 边界。
- 成功时校验非零零点与小尾块的整数结果，并示范溢出拒绝。
- 边界或失败表现为超出 INT32 的中心化结果引发 OverflowError。

### 边缘泵停机模型发布回放

`python3 -m examples.demo release`

- 工作流依次执行复用浮点与量化图运行逐工况轨迹 → 检查逐层范围并计算阈值保护带下的停机分歧 → 按必需工况汇总样本、误差与决策门槛。
- 给出每种工况的量化与复判覆盖、漏停和误停轨迹以及发布判定。
- 工况缺样本、激活越界或保护带外控制分歧时阻挡发布。

## 职责与接口

| 模块 | 职责 |
|---|---|
| `loam_int8_kernels/matrix.py` | 冻结矩形矩阵并检查数值与形状 |
| `loam_int8_kernels/range_estimate.py` | 估计矩阵和每输出列的观测极值 |
| `loam_int8_kernels/qparams.py` | 声明 INT8 范围、比例及零点契约 |
| `loam_int8_kernels/rounding.py` | 对量化格点执行最近整数及限幅 |
| `loam_int8_kernels/affine.py` | 从激活范围推导可表达实数零的仿射参数 |
| `loam_int8_kernels/symmetric.py` | 从各输出列的最大绝对值确定对称权重比例 |
| `loam_int8_kernels/storage.py` | 绑定每个量化矩阵的整数值与逐列或全图参数 |
| `loam_int8_kernels/quantize.py` | 将浮点矩阵转换为共享或逐列仿射 INT8 |
| `loam_int8_kernels/dequantize.py` | 重建量化矩阵的可解释浮点值 |
| `loam_int8_kernels/shape_contract.py` | 校验矩阵内积维度、偏置和量化方向 |
| `loam_int8_kernels/packing.py` | 按列打包权重并保留可用于零点补偿的各列和 |
| `loam_int8_kernels/offsets.py` | 将整数原始点积转换成双零点中心化点积 |
| `loam_int8_kernels/overflow.py` | 用显式边界约束 INT32 累加值 |
| `loam_int8_kernels/integer_dot.py` | 计算普通整数点积供参考内核使用 |
| `loam_int8_kernels/tiling.py` | 将内积按块处理并支持尾块 |
| `loam_int8_kernels/matmul_int.py` | 运行带仿射偏移校正和边界检查的整数矩阵乘法 |
| `loam_int8_kernels/rescale.py` | 在 INT32 输出上应用激活与分列权重比例 |
| `loam_int8_kernels/bias.py` | 给重标定结果添加输出列偏置 |
| `loam_int8_kernels/activations.py` | 实现 CPU 推理中使用的逐元素非线性 |
| `loam_int8_kernels/matmul_float.py` | 计算拥有相同形状规则的浮点对照矩阵乘法 |
| `loam_int8_kernels/layer_spec.py` | 定义输入输出边界明确的 MLP 全连接层 |
| `loam_int8_kernels/float_layer.py` | 串联高精度参考乘加、偏置和激活 |
| `loam_int8_kernels/quant_layer.py` | 按照校准参数执行单层 INT8 推断 |
| `loam_int8_kernels/layout.py` | 校验模型层链的身份及输入输出轴 |
| `loam_int8_kernels/calibrate.py` | 在参考路径上采集各层激活范围并量化权重 |
| `loam_int8_kernels/execution.py` | 为浮点和整数图提供有名称的逐层输出 |
| `loam_int8_kernels/error_summary.py` | 提供逐元素误差、RMSE 与绝对误差极值 |
| `loam_int8_kernels/saturation.py` | 统计量化上下边界与越出训练动态范围的输入 |
| `loam_int8_kernels/audit.py` | 将逐层误差与实际进入该层的激活动态范围关联 |
| `loam_int8_kernels/conformance.py` | 将两种整数内核的累加矩阵逐位置复核 |
| `loam_int8_kernels/release_gate.py` | 逐工况回放 INT8 控制路径与临界浮点复判，定位发布阻挡轨迹 |

用户可通过 `__init__.py` 导出的入口直接组合上述模块。示例数据及调用方式位于 `examples/demo.py`。验证覆盖离线示例的计算结果、边界和拒绝行为。自动化测试套件延后维护。
