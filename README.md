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

## 边缘泵停机模型发布回放

停机阈值由控制策略显式配置。INT8 评分处于阈值保护带时标记为浮点复判，保护带之外逐条检查漏停、误停。每个工况还需满足样本量、量化路径覆盖、误差和逐层超量化范围占比阈值。整体验证只有在所有要求工况达标时才通过。

基线使用生产入口验证，自动化测试套件延后维护。
