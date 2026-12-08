"""在参考路径上采集各层激活范围并量化权重。"""

from .affine import fit_affine
from .float_layer import run
from .layout import validated
from .quant_layer import QuantLayer
from .quantize import quantize
from .range_estimate import activation_range, weight_ranges
from .symmetric import symmetric

def calibrate(layers, representative_inputs):
    reference = representative_inputs
    quantized = []
    for layer in validated(layers):
        input_params = fit_affine(*activation_range(reference))
        weights = quantize(layer.weights, symmetric(weight_ranges(layer.weights)))
        quantized.append(QuantLayer(layer.name, weights, layer.bias, layer.activation, input_params))
        reference = run(layer, reference)
    return tuple(quantized)


# 按工况校准入口在本模块的便捷再导出；实现见 regime_calibration.py。
# 旧的单代表集 calibrate(...) 行为保持不变。
from .regime_calibration import (  # noqa: E402
    COMBINE_BALANCED,
    COMBINE_COVER,
    CONFIG_PER_REGIME,
    CONFIG_SHARED,
    DUPLICATION_TOLERANCE,
    DuplicationInvariance,
    RegimeCohort,
    RegimeCalibration,
    calibrate_by_regime,
    calibrate_per_regime,
    calibrate_regime,
    calibrate_regimes,
    check_duplication_invariance,
    combine_ranges,
    normalize_cohorts,
    replicate_rows,
)
