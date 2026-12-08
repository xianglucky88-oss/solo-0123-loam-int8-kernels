"""发布入口：把按工况校准、留验回放、复制不变性、分布定位与混批/逐条
一致性串成一个可审计的发布判定。

入口默认返回 JSON 友好的报告字典（与既有 ``replay_release`` 一样，不合格
是报告结论而不是异常）；调用方也可以 ``raise_on_blocked=True``，此时会抛
:class:`ReleaseBlocked`，异常消息与 ``report`` 中明确列出涉及的工况、
阻挡代码和轨迹编号。任何工况的样本不足或留验不合格都只定位该工况及其
轨迹，不会用其他工况的样本补足。
"""

from typing import Mapping

from .distribution import first_distribution_divergence, locate_input_divergence
from .regime_calibration import (
    CONFIG_PER_REGIME,
    COMBINE_COVER,
    RegimeCalibration,
    check_duplication_invariance,
    calibrate_regimes,
    normalize_cohorts,
)
from .release_gate import (
    check_batch_row_consistency,
    validate_holdout,
)


class ReleaseBlocked(RuntimeError):
    """发布被阻挡：``report`` 为完整报告字典，消息列出工况与轨迹。"""

    def __init__(self, message: str, report: dict | None = None):
        super().__init__(message)
        self.report = report


def calibration_summary(calibration: RegimeCalibration, cohorts: Mapping) -> dict:
    cohort_map = normalize_cohorts(cohorts)
    regimes = {}
    for regime in calibration.regime_names:
        cohort = cohort_map[regime]
        regimes[regime] = {
            'calibration_cases': cohort.cases,
            'trace_ids': list(cohort.trace_ids),
            'weight': calibration.regime_weights[regime],
            'layer_ranges': {
                layer.name: list(calibration.ranges[regime][index])
                for index, layer in enumerate(calibration.layers)
            },
            'activation_scales': {
                layer.name: layer.input_params.scale
                for layer in calibration.graphs[regime]
            },
        }
    return {
        'combine': calibration.combine,
        'equal_regime_weight': all(abs(weight - 1.0) < 1e-12 for weight in calibration.regime_weights.values()),
        'regime_weights': dict(calibration.regime_weights),
        'regimes': regimes,
        'shared_ranges': {
            layer.name: [low, high]
            for layer, (low, high) in zip(calibration.layers, calibration.shared_ranges, strict=True)
        },
        'shared_activation_scales': {layer.name: layer.input_params.scale for layer in calibration.shared},
    }


def _distribution_check(calibration, spec, config_mode, tile):
    if spec is None:
        return None
    metric = spec.get('metric', 'max_abs')
    threshold = spec.get('threshold')
    if 'reference_outputs' in spec and 'candidate_outputs' in spec:
        divergence = first_distribution_divergence(
            calibration.layers, spec['reference_outputs'], spec['candidate_outputs'],
            metric=metric, threshold=threshold)
        return divergence.to_dict()
    probes = spec['probes']
    if 'graph' in spec:
        graph = spec['graph']
    else:
        regime = spec['regime']
        graph = calibration.graph_for(regime, spec.get('config_mode', config_mode))
    divergence = locate_input_divergence(
        calibration.layers, probes, graph, metric=metric, threshold=threshold, tile=tile)
    return divergence.to_dict()


def release_entry(*, layers, calibration_cohorts, holdout_samples, policies,
                 config_mode: str = CONFIG_PER_REGIME, combine: str = COMBINE_COVER,
                 tile=None, check_consistency: bool = True,
                 duplication_spec: dict | None = None,
                 distribution_spec: dict | None = None,
                 raise_on_blocked: bool = False) -> dict:
    """执行完整发布前核对并返回报告字典。

    参数含义见模块文档与各底层函数；``duplication_spec`` 透传
    :func:`check_duplication_invariance` 的关键字（除 ``layers/cohorts``
    已由本入口提供），例如::

        {'duplicated_regime': 'steady', 'repeats': 32,
         'probe_samples': critical_traces, 'policy': critical_policy}

    ``distribution_spec`` 见 :func:`_distribution_check`。
    """
    cohort_map = normalize_cohorts(calibration_cohorts)
    calibration = calibrate_regimes(layers, cohort_map, combine=combine)
    calibration_trace_ids = tuple(
        trace_id for cohort in cohort_map.values() for trace_id in cohort.trace_ids)

    validation = validate_holdout(
        layers, calibration, holdout_samples, policies,
        calibration_trace_ids=calibration_trace_ids, tile=tile, config_mode=config_mode)

    consistency = None
    if check_consistency:
        consistency = check_batch_row_consistency(
            layers, calibration, holdout_samples, policies, tile=tile, config_mode=config_mode)

    duplication = None
    if duplication_spec is not None:
        duplication_kwargs = dict(duplication_spec)
        duplication_kwargs.setdefault('tile', tile)
        duplication = check_duplication_invariance(layers, cohort_map, **duplication_kwargs)

    distribution = _distribution_check(calibration, distribution_spec, config_mode, tile)

    checks = [
        {'id': 'holdout_gate', 'passed': validation.report.approved,
         'detail': '保留轨迹逐工况回放门槛'},
        {'id': 'holdout_disjoint', 'passed': validation.disjoint,
         'detail': '留验轨迹编号不参与校准'},
    ]
    if consistency is not None:
        checks.append({'id': 'batch_row_consistency', 'passed': consistency.consistent,
                       'detail': f"混批/逐条最大分数差 "
                                 f"float={consistency.max_float_score_diff:.3g} "
                                 f"int8={consistency.max_int8_score_diff:.3g}"})
    if duplication is not None:
        checks.append({'id': 'duplication_invariance', 'passed': duplication.passed,
                       'detail': f"复制稳态组后逐层重标定最大绝对误差 "
                                 f"{duplication.max_layer_output_abs_error:.3e}，"
                                 f"分类稳定={duplication.classification_stable}"})
    if distribution is not None:
        location = (f"层 {distribution['layer']} 列 {distribution['column']} "
                    f"value={distribution['value']:.3e}"
                    if distribution['found'] else '阈值内未发现首次差异')
        checks.append({'id': 'distribution_first_divergence', 'passed': True,
                       'detail': f'分布差异首次位置核对: {location}'})

    approved = all(check['passed'] for check in checks)
    report = {
        'schema': 'loam-pump-regime-release/v1',
        'approved': approved,
        'config_mode': config_mode,
        'combine': combine,
        'calibration': calibration_summary(calibration, cohort_map),
        'holdout_validation': validation.to_dict(),
        'batch_row_consistency': consistency.to_dict() if consistency is not None else None,
        'duplication_invariance': duplication.to_dict() if duplication is not None else None,
        'distribution_first_divergence': distribution,
        'blocked_regimes': {regime: list(ids) for regime, ids in validation.report.blocked_regimes.items()},
        'blocking_codes': {regime: list(codes) for regime, codes in validation.report.blocking_codes.items()},
        'blocking_traces': list(validation.report.blocking_traces),
        'checks': checks,
    }

    if raise_on_blocked and not approved:
        lines = ['发布未通过，涉及工况与轨迹：']
        for regime, codes in report['blocking_codes'].items():
            trace_ids = report['blocked_regimes'].get(regime, [])
            lines.append(f'  - 工况 {regime}: 代码 {",".join(codes) or "无"}; 轨迹 {",".join(trace_ids) or "(无轨迹编号)"}')
        for check in checks:
            if not check['passed']:
                lines.append(f'  - 核对项 {check["id"]} 未通过: {check["detail"]}')
        raise ReleaseBlocked('\n'.join(lines), report=report)
    return report


# 更贴近“发布入口”的别名。
release_entrypoint = release_entry
run_release = release_entry
publish_release = release_entry
run_regime_release = release_entry
regime_release_entry = release_entry
