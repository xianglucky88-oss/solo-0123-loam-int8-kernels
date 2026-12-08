import json
import sys
from loam_int8_kernels import Matrix, Layer, QParams, audit, calibrate, conformance, matmul_int, quantize, run_int8
from dataclasses import asdict
from loam_int8_kernels import ReleasePolicy, ReplaySample, replay_release


def inputs():
    representation = Matrix(((-2, 4, 1), (1, -2, 5), (.7, 0, -3), (2, 3, 1)))
    probes = Matrix(((.3, 2, 3), (-1, 1, -2), (5, -2, 1)))
    layers = (Layer('mix', Matrix(((.6, -.2), (.3, .9), (-.8, .2))), (.1, .3), 'relu'),
              Layer('readout', Matrix(((.6,), (-.7,))), (.2,)))
    return layers, representation, probes


def check_limits():
    left_params, right_params = (QParams(.05, -14),), (QParams(.07, 10),)
    a = quantize(Matrix(((1, 0, -2, 3, 0), (0, 1, 2, 1, -1))), left_params)
    b = quantize(Matrix(((2, 1), (.25, 2), (-1, 1), (1, .2), (.5, -1))), right_params)
    report = conformance(a, b, tile=3)
    count = 33026
    unit = (QParams(1, -128),)
    extreme_left = quantize(Matrix(((255,) * count,)), unit)
    extreme_right = quantize(Matrix(((255,),) * count), unit)
    try:
        matmul_int(extreme_left, extreme_right)
    except OverflowError:
        report['overflow_detected'] = True
    else:
        report['overflow_detected'] = False
    return report


def release_demo():
    """旧版发布回放场景：单一全局校准 + 逐工况策略（保持向后兼容）。"""
    layers = (Layer('features', Matrix(((1.0, 0.0), (0.0, 0.5))), (0.0, 0.0), 'relu'),
              Layer('trip_score', Matrix(((1.0,), (0.2,))), (0.0,)))
    calibration = Matrix(((0.0, 0.0), (0.4, 0.4), (1.0, 1.0), (0.6, 0.2)))
    quantized = calibrate(layers, calibration)
    probes = (ReplaySample('pump-normal-01', 'steady', (0.25, 0.3)),
              ReplaySample('pump-normal-02', 'steady', (0.7, 0.2)),
              ReplaySample('pump-normal-03', 'steady', (0.5, 0.0)),
              ReplaySample('pump-start-01', 'startup', (1.7, 1.5)),
              ReplaySample('pump-start-02', 'startup', (1.2, 0.25)))
    gate = ReleasePolicy(trip_at=0.5, float_guard=0.02, max_score_error=0.03,
                         max_clipped_share=0.1, minimum_cases=2)
    return asdict(replay_release(layers, quantized, probes, {'steady': gate, 'startup': gate}, tile=2))


def pump_release_demo():
    """新版按工况校准 + 留验 + 复制不变性 + 分布定位 + 混批/逐条一致性报告。

    顶层同时保留旧 ``release`` 输出的 ``approved`` / ``regimes`` 键，
    新能力明细放在其余键中；失败工况与轨迹见 ``failure_scenarios`` 与
    主报告的 ``blocked_regimes``。
    """
    from examples import pump_scenario
    scenario = pump_scenario.build_report()
    main = scenario['main_release']
    gate = main['holdout_validation']['release']
    return {
        # 向后兼容的旧 release 顶层结构（主放行场景的逐工况门槛结果）。
        'approved': main['approved'],
        'regimes': gate['regimes'],
        'blocked_regimes': gate['blocked_regimes'],
        'blocking_codes': gate['blocking_codes'],
        'blocking_traces': gate['blocking_traces'],
        # 新验收能力。
        'schema': scenario['schema'],
        'fixed_data': scenario['fixed_data'],
        'calibration': main['calibration'],
        'config_mode': main['config_mode'],
        'holdout_validation': main['holdout_validation'],
        'batch_row_consistency': main['batch_row_consistency'],
        'duplication_invariance': main['duplication_invariance'],
        'distribution_first_divergence': main['distribution_first_divergence'],
        'distribution_plant_check': scenario['distribution_plant_check'],
        'failure_scenarios': scenario['failure_scenarios'],
        'requirement_checks': scenario['requirement_checks'],
        'all_requirement_checks_passed': all(check['passed'] for check in scenario['requirement_checks']),
        # 改造前的旧校准 + 旧回放场景原样保留，便于输出级向后兼容核对。
        'legacy_baseline': release_demo(),
    }


def verify_demo():
    """运行任务要求的全部确定性核对，返回 JSON 友好的检查清单。"""
    from examples import pump_scenario
    checks = pump_scenario.run_requirement_checks()
    return {'all_passed': all(check['passed'] for check in checks), 'checks': checks}


def run(case):
    if case == 'release':
        return pump_release_demo()
    if case == 'legacy-release':
        return release_demo()
    if case == 'verify':
        return verify_demo()
    if case == 'conformance':
        return check_limits()
    layers, calibration, probes = inputs()
    quantized = calibrate(layers, calibration)
    if case == 'infer':
        return {key: grid.rows for key, grid in run_int8(quantized, probes, tile=2).items()}
    if case == 'audit':
        return audit(layers, quantized, probes, tile=2)
    raise ValueError(f'未知演示 {case}')


if __name__ == '__main__':
    case = sys.argv[1] if len(sys.argv) > 1 else 'release'
    if case == 'verify':
        result = verify_demo()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result['all_passed'] else 1)
    print(json.dumps(run(case), ensure_ascii=False, indent=2))
