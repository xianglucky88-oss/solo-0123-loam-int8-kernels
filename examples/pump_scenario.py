"""边缘泵停机模型：按工况校准 + 留验回放的固定确定性场景。

本模块把任务描述的验收场景固化为可重复运行的本地合成数据：

* 固定的 ``steady`` / ``startup`` / ``critical`` 校准样本；
* 一批由稳态样本整组重复复制 ``STEADY_REPEATS`` 份得到的稳态轨迹；
* 保留、不参与校准的逐工况留验轨迹（编号与校准轨迹不重叠）；
* 一个至少两层、输出列尺度刻意不同的确定性分布定位核对模型；
* 三类失败演示：稳态-only 共用配置掩盖启动/临界轨迹（含明确漏停轨迹）、
  工况样本不足、浮点复判比例超限。

运行 ``python3 -m examples.pump_scenario`` 输出完整 JSON 报告；
``python3 -m examples.demo verify`` 运行同样的断言清单。
所有数据均为固定字面量，不使用随机数，结果可逐位复现。
"""

from dataclasses import asdict
import json
import sys

from loam_int8_kernels import (
    CONFIG_PER_REGIME,
    COMBINE_COVER,
    DUPLICATION_TOLERANCE,
    FirstDivergence,
    Layer,
    Matrix,
    ReleasePolicy,
    ReplaySample,
    calibrate_regimes,
    check_batch_row_consistency,
    first_distribution_divergence,
    locate_input_divergence,
    release_entry,
    replay_release,
    replicate_rows,
    RegimeCohort,
)

STEADY = 'steady'
STARTUP = 'startup'
CRITICAL = 'critical'
MAINTENANCE = 'maintenance'
SHUTDOWN = 'shutdown'

#: 稳态整组复制倍数（含原组；4 条固定稳态样本 -> 128 条复制校准行）。
STEADY_REPEATS = 32
#: 复制不变性契约：逐层重标定绝对误差上限（百万分之一）。
INVARIANCE_TOLERANCE = 1e-6

TRIP_AT = 0.9
FLOAT_GUARD = 0.04
MAX_SCORE_ERROR = 0.02
MAX_CLIPPED_SHARE = 0.05
MINIMUM_CASES = 4
MAX_FLOAT_REVIEW_RATIO = 0.5

#: 失败演示“稳态-only 共用配置”使用的控制阈值（故意让被掩盖的陷阱轨迹漏停）。
MASKED_TRIP_AT = 1.0
MASKED_FLOAT_GUARD = 0.05

# ---------------------------------------------------------------------------
# 固定模型：3 个传感器通道 -> 3 个尺度不同的特征列 -> 单个停机评分
# ---------------------------------------------------------------------------

def pump_layers():
    return (
        Layer('features', Matrix((
            (0.50, 0.10, 0.05),   # 压力通道：主导大尺度列
            (0.10, 0.40, 0.02),   # 流量通道：中等尺度列
            (0.20, -0.10, 0.01),  # 振动/温度通道：含小尺度列与负系数
        )), (0.0, 0.0, 0.0), 'relu'),
        Layer('trip_score', Matrix(((1.0,), (0.5,), (0.25,))), (-0.20,), 'identity'),
    )


def main_policy(*, max_float_review_ratio=MAX_FLOAT_REVIEW_RATIO,
                minimum_cases=MINIMUM_CASES,
                max_score_error=MAX_SCORE_ERROR,
                max_clipped_share=MAX_CLIPPED_SHARE,
                float_guard=FLOAT_GUARD,
                trip_at=TRIP_AT) -> ReleasePolicy:
    return ReleasePolicy(
        trip_at=trip_at,
        float_guard=float_guard,
        max_score_error=max_score_error,
        max_clipped_share=max_clipped_share,
        minimum_cases=minimum_cases,
        max_float_review_ratio=max_float_review_ratio,
    )


# ---------------------------------------------------------------------------
# 固定校准样本（参与校准；编号进入校准队列，与留验编号严格分离）
# ---------------------------------------------------------------------------

STEADY_CAL = (
    ('steady-cal-01', (0.30, 1.00, 0.20)),
    ('steady-cal-02', (0.70, 1.60, 0.50)),
    ('steady-cal-03', (0.50, 0.80, 0.10)),
    ('steady-cal-04', (0.90, 1.20, 0.40)),
    # 高负载稳态边界校准点：把稳态工况的逐层范围扩展到阈值保护带附近。
    ('steady-cal-05', (1.10, 1.30, 0.56)),
)

#: 模拟“全天样本绝大多数是稳态”时，错误的共用校准只使用前 4 条基础稳态样本。
STEADY_MAJORITY_ONLY_CAL = STEADY_CAL[:4]

STARTUP_CAL = (
    ('startup-cal-01', (1.60, 2.40, 0.90)),
    ('startup-cal-02', (1.20, 2.00, 0.60)),
    ('startup-cal-03', (1.90, 2.80, 1.10)),
)

# 临界校准样本的极值刻意包住全部临界留验行，使按工况配置在留验上不越界。
CRITICAL_CAL = (
    ('critical-cal-01', (2.20, 1.50, 1.20)),
    ('critical-cal-02', (2.70, 2.00, 1.60)),
)

MAINTENANCE_CAL = (
    ('maintenance-cal-01', (0.10, 0.20, 0.05)),
)

# ---------------------------------------------------------------------------
# 保留的未参与校准轨迹
# ---------------------------------------------------------------------------

STEADY_HOLDOUT = (
    ('steady-h-01', (0.35, 1.10, 0.25)),
    ('steady-h-02', (0.65, 1.40, 0.45)),
    ('steady-h-03', (0.45, 0.90, 0.15)),
    ('steady-h-04', (0.80, 1.30, 0.35)),
    ('steady-h-05', (0.55, 1.00, 0.30)),
    # 高负载稳态边界点：浮点评分贴近阈值，INT8 处于保护带 -> 浮点复判（复判为保持）。
    ('steady-h-guard', (1.08, 1.28, 0.55)),
)

STARTUP_HOLDOUT = (
    ('startup-h-01', (1.50, 2.20, 0.80)),
    ('startup-h-02', (1.30, 1.90, 0.55)),
    ('startup-h-03', (1.80, 2.60, 1.00)),
    ('startup-h-04', (1.10, 1.70, 0.40)),
    # 启动越过阈值的边界点，用于复判比例核对。
    ('startup-h-guard', (1.07, 1.27, 0.56)),
)

CRITICAL_HOLDOUT = (
    ('critical-h-01', (2.10, 1.40, 1.10)),
    ('critical-h-02', (2.40, 1.70, 1.30)),
    ('critical-h-03', (2.00, 1.30, 1.00)),
    ('critical-h-04', (2.60, 1.90, 1.50)),
    # 高压临界边界轨迹：评分贴近保护带，复制稳态组后其复判分类必须不变。
    ('critical-h-guard', (1.12, 1.32, 0.58)),
)

MAINTENANCE_HOLDOUT = (
    ('maintenance-h-01', (0.12, 0.22, 0.06)),
)

#: 稳态-only 错误共用配置下被掩盖的明确漏停轨迹（浮点停机、INT8 漏停）。
MASKED_MISSED_TRACE = ('critical-miss-01', (2.45, 1.75, 1.35))


def _matrix(rows) -> Matrix:
    return Matrix(tuple(row for _, row in rows))


def calibration_cohorts(*, duplicated_steady: bool = False) -> dict[str, RegimeCohort]:
    """构造按声明工况分开的校准队列。

    ``duplicated_steady=True`` 时把整个稳态组复制 ``STEADY_REPEATS`` 份，
    模拟全天样本中绝大多数是重复稳态轨迹的情形。
    """
    steady_inputs = _matrix(STEADY_CAL)
    if duplicated_steady:
        steady_inputs = replicate_rows(steady_inputs, STEADY_REPEATS)
    return {
        STEADY: RegimeCohort(STEADY, steady_inputs, tuple(tid for tid, _ in STEADY_CAL)),
        STARTUP: RegimeCohort(STARTUP, _matrix(STARTUP_CAL), tuple(tid for tid, _ in STARTUP_CAL)),
        CRITICAL: RegimeCohort(CRITICAL, _matrix(CRITICAL_CAL), tuple(tid for tid, _ in CRITICAL_CAL)),
        MAINTENANCE: RegimeCohort(MAINTENANCE, _matrix(MAINTENANCE_CAL),
                                 tuple(tid for tid, _ in MAINTENANCE_CAL)),
    }


def holdout_samples(*, include_maintenance: bool = True, include_masked_trap: bool = False):
    samples = [ReplaySample(tid, STEADY, row) for tid, row in STEADY_HOLDOUT]
    samples += [ReplaySample(tid, STARTUP, row) for tid, row in STARTUP_HOLDOUT]
    samples += [ReplaySample(tid, CRITICAL, row) for tid, row in CRITICAL_HOLDOUT]
    if include_maintenance:
        samples += [ReplaySample(tid, MAINTENANCE, row) for tid, row in MAINTENANCE_HOLDOUT]
    if include_masked_trap:
        tid, row = MASKED_MISSED_TRACE
        samples.append(ReplaySample(tid, CRITICAL, row))
    return tuple(samples)


def required_policies(*, review_cap=None, minimum_cases=MINIMUM_CASES):
    policy = main_policy(max_float_review_ratio=review_cap, minimum_cases=minimum_cases)
    return {STEADY: policy, STARTUP: policy, CRITICAL: policy, MAINTENANCE: policy}


# ---------------------------------------------------------------------------
# 分布差异首次位置的确定性核对模型（两层、输出列尺度相差 1e6 倍）
# ---------------------------------------------------------------------------

def distribution_probe_layers():
    """两层确定性模型。

    第一层 ``probe_in`` 的三个输出列权重峰值分别为 1.0 / 0.5 / 1e-3；
    输入差异只进入 1e-3 的小尺度列（差异 1e-4 -> 层间隙 1e-7），
    第二层 ``probe_out`` 用 1e6 / 1e5 的列把它放大到 0.1 / 0.01，
    因此分布差异首次越过 1e-6 阈值的位置被固定在第二层第 0 列。
    """
    return (
        Layer('probe_in', Matrix((
            (0.0, 0.0, 1e-3),   # 通道 a 的差异只进入小尺度列
            (1.0, 0.5, 0.0),    # 通道 b 进入两个大尺度列
        )), (0.0, 0.0, 0.0), 'identity'),
        Layer('probe_out', Matrix((
            (1.0, 0.0),
            (0.0, 1.0),
            (1e6, 1e5),         # 放大小尺度列携带的首次差异
        )), (0.0, 0.0), 'identity'),
    )


def probe_streams():
    base = ((0.5, 0.2), (1.0, 0.8), (0.25, 0.75), (1.5, 0.1))
    delta = 1e-4
    shifted = tuple((a + delta, b) for a, b in base)
    return Matrix(base), Matrix(shifted)


def distribution_plant_check() -> dict:
    layers = distribution_probe_layers()
    base, shifted = probe_streams()
    from loam_int8_kernels import run_float
    reference = run_float(layers, base)
    candidate = run_float(layers, shifted)
    divergence: FirstDivergence = first_distribution_divergence(
        layers, reference, candidate, metric='max_abs', threshold=1e-6)
    expected_value = 1e-3 * 1e-4 * 1e6  # 0.1
    passed = (divergence.found
              and divergence.layer_index == 1
              and divergence.column == 0
              and divergence.layer == 'probe_out'
              and abs(divergence.value - expected_value) < 1e-12)
    return {
        'passed': passed,
        'expected_location': {'layer_index': 1, 'layer': 'probe_out', 'column': 0},
        'expected_value': expected_value,
        'actual': divergence.to_dict(),
    }


# ---------------------------------------------------------------------------
# 报告组装
# ---------------------------------------------------------------------------

def _gate_summary(report) -> dict:
    return report.to_dict()


def build_main_report():
    """主发布：按工况校准 + 留验 + 复制不变性 + 混批/逐条一致性 + 分布定位。"""
    layers = pump_layers()
    cohorts = calibration_cohorts(duplicated_steady=False)
    # 复制不变性核对使用的探针：全部临界留验轨迹（含边界复判轨迹）。
    critical_probes = tuple(
        ReplaySample(tid, CRITICAL, row) for tid, row in CRITICAL_HOLDOUT)
    policies = required_policies()
    report = release_entry(
        layers=layers,
        calibration_cohorts=cohorts,
        holdout_samples=holdout_samples(include_maintenance=False),
        policies={STEADY: policies[STEADY], STARTUP: policies[STARTUP], CRITICAL: policies[CRITICAL]},
        config_mode=CONFIG_PER_REGIME,
        combine=COMBINE_COVER,
        tile=2,
        duplication_spec={
            'duplicated_regime': STEADY,
            'repeats': STEADY_REPEATS,
            'probe_samples': critical_probes,
            'policy': main_policy(),
            'combine': COMBINE_COVER,
            'tile': 2,
            'tolerance': INVARIANCE_TOLERANCE,
        },
        distribution_spec={
            'probes': Matrix(tuple(row for _, row in CRITICAL_HOLDOUT)),
            'regime': CRITICAL,
            'config_mode': CONFIG_PER_REGIME,
            'metric': 'max_abs',
            'threshold': MAX_SCORE_ERROR,
        },
    )
    report['distribution_plant_check'] = distribution_plant_check()
    return report


def build_masked_shared_scenario():
    """失败场景一：只用基础稳态样本校准一套共用配置，掩盖启动/临界轨迹。"""
    layers = pump_layers()
    # 反模式：共用激活配置只来自数量占多数的基础稳态组（不含边界校准点）。
    steady_only_cohort = RegimeCohort(
        STEADY, _matrix(STEADY_MAJORITY_ONLY_CAL),
        tuple(tid for tid, _ in STEADY_MAJORITY_ONLY_CAL))
    calibration = calibrate_regimes(layers, {STEADY: steady_only_cohort}, combine=COMBINE_COVER)
    samples = holdout_samples(include_maintenance=False, include_masked_trap=True)
    policy = ReleasePolicy(
        trip_at=MASKED_TRIP_AT,
        float_guard=MASKED_FLOAT_GUARD,
        max_score_error=MAX_SCORE_ERROR,
        max_clipped_share=MAX_CLIPPED_SHARE,
        minimum_cases=MINIMUM_CASES,
        max_float_review_ratio=0.5,
    )
    report = replay_release(
        layers, calibration.shared, samples,
        {STEADY: policy, STARTUP: policy, CRITICAL: policy}, tile=2)
    # 对被掩盖的临界轨迹做浮点 vs 错误共用 INT8 的首次分布差异定位。
    critical_rows = Matrix(tuple(row for tid, row in (*CRITICAL_HOLDOUT, MASKED_MISSED_TRACE)))
    localization = locate_input_divergence(
        layers, critical_rows, calibration.shared, metric='max_abs', threshold=0.05, tile=2)
    consistency = check_batch_row_consistency(
        layers, calibration.shared, samples,
        {STEADY: policy, STARTUP: policy, CRITICAL: policy}, tile=2)
    trap_verdict = report.regimes[CRITICAL].verdicts[MASKED_MISSED_TRACE[0]]
    return {
        'scenario': 'steady_only_shared_masking',
        'description': '共用激活配置仅由稳态样本校准，启动与高压临界轨迹被共同范围掩盖',
        'approved': report.approved,
        'report': report.to_dict(),
        'distribution_localization_on_critical': localization.to_dict(),
        'batch_row_consistency': consistency.to_dict(),
        'trap_trace': {
            'trace_id': MASKED_MISSED_TRACE[0],
            'float_score': trap_verdict.float_score,
            'int8_score': trap_verdict.int8_score,
            'review': trap_verdict.review,
            'final_trip': trap_verdict.final_trip,
            'decision_source': trap_verdict.decision_source,
        },
    }


def build_insufficient_scenario():
    """失败场景二：维护工况样本不足，且另有一个完全无样本的声明工况。"""
    layers = pump_layers()
    cohorts = calibration_cohorts()  # 含 maintenance 1 条校准
    samples = holdout_samples(include_maintenance=True)
    policies = required_policies(minimum_cases=4)
    # shutdown 是声明了的必需工况，但既无校准也无留验轨迹。
    policies[SHUTDOWN] = main_policy(minimum_cases=2)
    report = release_entry(
        layers=layers,
        calibration_cohorts=cohorts,
        holdout_samples=samples,
        policies=policies,
        config_mode=CONFIG_PER_REGIME,
        check_consistency=True,
    )
    return {
        'scenario': 'insufficient_regime_samples',
        'description': 'maintenance 仅 1 条轨迹（要求 4），shutdown 无轨迹；不得用其他工况补足',
        'approved': report['approved'],
        'blocked_regimes': report['blocked_regimes'],
        'blocking_codes': report['blocking_codes'],
        'regime_results': {name: {
            'cases': result['cases'],
            'required_cases': result['required_cases'],
            'blockers': result['blockers'],
            'trace_blockers': result['trace_blockers'],
        } for name, result in report['holdout_validation']['release']['regimes'].items()},
        'release_message': _blocked_message(report),
    }


def build_review_cap_scenario():
    """失败场景三：浮点复判比例超过声明上限。"""
    layers = pump_layers()
    cohorts = calibration_cohorts()
    samples = holdout_samples(include_maintenance=False)
    strict_policy = main_policy(max_float_review_ratio=0.0)
    policies = {STEADY: strict_policy, STARTUP: strict_policy, CRITICAL: strict_policy}
    calibration = calibrate_regimes(layers, cohorts)
    report = replay_release(layers, calibration, samples, policies,
                            config_mode=CONFIG_PER_REGIME, tile=2)
    return {
        'scenario': 'float_review_ratio_exceeded',
        'description': '把允许的浮点复判比例设为 0，保护带内轨迹应触发 float_review_ratio 阻挡',
        'approved': report.approved,
        'regime_ratios': {name: {
            'float_review_ratio': result.float_review_ratio,
            'review_traces': result.review_traces,
            'blockers': result.blockers,
            'blocked_traces': list(report.blocked_regimes.get(name, ())),
        } for name, result in report.regimes.items()},
    }


def _blocked_message(report: dict) -> str:
    lines = ['发布未通过，涉及工况与轨迹：']
    for regime, codes in report['blocking_codes'].items():
        trace_ids = report['blocked_regimes'].get(regime, [])
        lines.append(f'  - 工况 {regime}: 代码 {",".join(codes) or "无"}; 轨迹 {",".join(trace_ids) or "(无轨迹编号)"}')
    return '\n'.join(lines)


def build_report() -> dict:
    main_report = build_main_report()
    return {
        'schema': 'pump-regime-release-scenario/v1',
        'fixed_data': {
            'steady_calibration_ids': [tid for tid, _ in STEADY_CAL],
            'startup_calibration_ids': [tid for tid, _ in STARTUP_CAL],
            'critical_calibration_ids': [tid for tid, _ in CRITICAL_CAL],
            'steady_repeats': STEADY_REPEATS,
            'steady_duplicated_rows': len(STEADY_CAL) * STEADY_REPEATS,
            'heldout_ids': [s.trace_id for s in holdout_samples(include_maintenance=False)],
            'invariance_tolerance': INVARIANCE_TOLERANCE,
        },
        'main_release': main_report,
        'distribution_plant_check': main_report['distribution_plant_check'],
        'failure_scenarios': [
            build_masked_shared_scenario(),
            build_insufficient_scenario(),
            build_review_cap_scenario(),
        ],
        'requirement_checks': run_requirement_checks(main_report),
    }


def run_requirement_checks(main_report: dict | None = None) -> list[dict]:
    """按任务逐条核对量化验收项，返回 ``[{id, passed, detail}]``。"""
    if main_report is None:
        main_report = build_main_report()
    checks: list[dict] = []

    inv = main_report['duplication_invariance']
    checks.append({
        'id': 'duplication_invariance_1e-6',
        'passed': inv['passed'] and inv['max_layer_recalibration_abs_error'] <= DUPLICATION_TOLERANCE,
        'detail': f"max_layer_abs={inv['max_layer_recalibration_abs_error']:.3e}, "
                  f"max_scale_abs={inv['max_qparams_scale_abs_error']:.3e}, "
                  f"classification_stable={inv['classification_stable']}",
    })

    plant = main_report['distribution_plant_check']
    checks.append({'id': 'distribution_first_divergence_location', 'passed': plant['passed'],
                   'detail': f"actual={plant['actual']['layer']}#L{plant['actual']['layer_index']}"
                             f":c{plant['actual']['column']} value={plant['actual']['value']:.3g}"})

    consistency = main_report['batch_row_consistency']
    checks.append({
        'id': 'batch_row_consistency',
        'passed': consistency['consistent']
                  and consistency['max_int8_score_diff'] == 0.0
                  and consistency['max_float_score_diff'] == 0.0,
        'detail': f"compared={consistency['compared']}, "
                  f"max_int8_diff={consistency['max_int8_score_diff']:.3e}, "
                  f"max_float_diff={consistency['max_float_score_diff']:.3e}",
    })

    gate = main_report['holdout_validation']['release']
    for regime, result in gate['regimes'].items():
        checks.append({
            'id': f'per_regime_metrics:{regime}',
            'passed': not result['blockers'],
            'detail': f"cases={result['cases']}, peak_error={result['peak_error']:.6f} "
                      f"(limit {MAX_SCORE_ERROR}), clipping={result['layer_clipping']}, "
                      f"float_review_ratio={result['float_review_ratio']:.3f} "
                      f"(cap {MAX_FLOAT_REVIEW_RATIO}), blockers={result['blockers']}",
        })

    checks.append({'id': 'main_release_approved', 'passed': main_report['approved'],
                   'detail': f"approved={main_report['approved']}, blocking_traces={main_report['blocking_traces']}"})

    # 失败场景必须真的被挡住，且指出工况与轨迹。
    masked = build_masked_shared_scenario()
    trap = masked['trap_trace']
    checks.append({
        'id': 'masked_config_blocks_and_names_trap',
        'passed': (not masked['approved']
                   and MASKED_MISSED_TRACE[0] in masked['report']['regimes'][CRITICAL]['missed_trips']
                   and trap['float_score'] >= MASKED_TRIP_AT > trap['int8_score']
                   and not trap['review']),
        'detail': f"trap float={trap['float_score']:.4f} int8={trap['int8_score']:.4f} "
                  f"review={trap['review']} missed={masked['report']['regimes'][CRITICAL]['missed_trips']}",
    })

    insufficient = build_insufficient_scenario()
    maint_codes = insufficient['blocking_codes'].get(MAINTENANCE, [])
    checks.append({
        'id': 'insufficient_samples_named_without_cross_regime_fill',
        'passed': (not insufficient['approved']
                   and 'insufficient_cases' in maint_codes
                   and MAINTENANCE_HOLDOUT[0][0] in insufficient['blocked_regimes'].get(MAINTENANCE, [])
                   and 'insufficient_cases' in insufficient['blocking_codes'].get(SHUTDOWN, [])),
        'detail': insufficient['release_message'].replace('\n', ' | '),
    })

    review_cap = build_review_cap_scenario()
    review_blocked = all(
        'float_review_ratio' in item['blockers']
        for name, item in review_cap['regime_ratios'].items()
        if item['float_review_ratio'] > 0.0)
    checks.append({
        'id': 'float_review_ratio_gate',
        'passed': review_blocked,
        'detail': json.dumps(review_cap['regime_ratios'], ensure_ascii=False),
    })

    # 旧校准/回放仍可复用：旧 demo 场景的关键结论不变。
    from examples.demo import release_demo as legacy_release_demo
    legacy = legacy_release_demo()
    checks.append({
        'id': 'legacy_calibration_replay_reusable',
        'passed': (legacy['regimes']['startup']['blockers'] == ['activation_clipping:features', 'score_error']
                   and legacy['regimes']['steady']['blockers'] == []),
        'detail': '旧 calibrate + replay_release 场景输出保持不变',
    })
    return checks


def main(argv=None) -> int:
    parser_args = sys.argv[1:] if argv is None else argv
    if parser_args and parser_args[0] == 'check':
        checks = run_requirement_checks()
        print(json.dumps({'checks': checks,
                          'all_passed': all(check['passed'] for check in checks)},
                         ensure_ascii=False, indent=2))
        return 0 if all(check['passed'] for check in checks) else 1
    report = build_report()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
