"""壤积泵站按工况 INT8 发布能力的验收测试。

这些用例直接对应任务要求：

* 固定稳态/启动/临界样本 + 整组重复复制的稳态轨迹；
* 每工况同等校准权重下，复制稳态组不改变临界轨迹的停机/复判分类，
  逐层重标定值绝对误差 <= 1e-6；
* 至少两层、不同输出列尺度的确定性模型定位分布差异首次出现的层列；
* 逐工况激活越界比例、最大评分误差、允许浮点复判比例；
* 留验不合格或样本不足时发布入口指出工况与轨迹，不跨工况补足；
* 共用配置或按工况切换；工况只由调用者提供；混批与逐条一致；
* 旧校准与旧回放仍可复用。

可直接运行：``python3 -m unittest tests.test_pump_regime_release -v``
或 ``python3 tests/test_pump_regime_release.py``。
"""

import json
import os
import subprocess
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from loam_int8_kernels import (  # noqa: E402
    CONFIG_PER_REGIME,
    CONFIG_SHARED,
    DUPLICATION_TOLERANCE,
    Layer,
    Matrix,
    ReleaseBlocked,
    ReleasePolicy,
    ReplaySample,
    check_batch_row_consistency,
    check_duplication_invariance,
    calibrate,
    calibrate_regimes,
    first_distribution_divergence,
    release_entry,
    replay_release,
    replicate_rows,
    RegimeCohort,
    run_float,
)

STEADY = 'steady'
STARTUP = 'startup'
CRITICAL = 'critical'


def pump_model():
    """两层确定性控制模型：特征层 3 个输出列尺度不同，末层输出单评分。"""
    return (
        Layer('features', Matrix((
            (0.50, 0.10, 0.05),
            (0.10, 0.40, 0.02),
            (0.20, -0.10, 0.01),
        )), (0.0, 0.0, 0.0), 'relu'),
        Layer('trip_score', Matrix(((1.0,), (0.5,), (0.25,))), (-0.20,), 'identity'),
    )


STEADY_ROWS = (
    (0.30, 1.00, 0.20), (0.70, 1.60, 0.50),
    (0.50, 0.80, 0.10), (0.90, 1.20, 0.40),
    (1.10, 1.30, 0.56),  # 高负载稳态边界校准点，覆盖保护带附近的留验边界
)
STARTUP_ROWS = (
    (1.60, 2.40, 0.90), (1.20, 2.00, 0.60), (1.90, 2.80, 1.10),
)
CRITICAL_ROWS = (
    (2.20, 1.50, 1.20), (2.70, 2.00, 1.60),
)
CRITICAL_PROBES = (
    ReplaySample('crit-probe-01', CRITICAL, (2.10, 1.40, 1.10)),
    ReplaySample('crit-probe-boundary', CRITICAL, (1.12, 1.32, 0.58)),
    ReplaySample('crit-probe-02', CRITICAL, (2.60, 1.90, 1.50)),
)


def cohorts_with(steady_rows=STEADY_ROWS, repeats=1):
    steady_matrix = Matrix(steady_rows)
    if repeats > 1:
        steady_matrix = replicate_rows(steady_matrix, repeats)
    return {
        STEADY: RegimeCohort(STEADY, steady_matrix,
                             tuple(f'steady-cal-{i + 1:02d}' for i in range(len(STEADY_ROWS)))),
        STARTUP: RegimeCohort(STARTUP, Matrix(STARTUP_ROWS),
                              tuple(f'startup-cal-{i + 1:02d}' for i in range(len(STARTUP_ROWS)))),
        CRITICAL: RegimeCohort(CRITICAL, Matrix(CRITICAL_ROWS),
                               tuple(f'critical-cal-{i + 1:02d}' for i in range(len(CRITICAL_ROWS)))),
    }


def policy(**overrides):
    defaults = dict(trip_at=0.9, float_guard=0.04, max_score_error=0.02,
                    max_clipped_share=0.05, minimum_cases=3,
                    max_float_review_ratio=0.5)
    defaults.update(overrides)
    return ReleasePolicy(**defaults)


class DuplicationInvarianceTests(unittest.TestCase):
    def test_replicating_steady_group_is_invariant_with_equal_regime_weight(self):
        layers = pump_model()
        base = cohorts_with(repeats=1)
        duplicated = cohorts_with(repeats=24)

        cal_base = calibrate_regimes(layers, base)
        cal_dup = calibrate_regimes(layers, duplicated)

        # 每工况同等权重：稳态组复制 24 份后，共用聚合参数逐位不变。
        for base_layer, dup_layer in zip(cal_base.shared, cal_dup.shared, strict=True):
            self.assertAlmostEqual(base_layer.input_params.scale,
                                    dup_layer.input_params.scale, delta=1e-12)
            self.assertEqual(base_layer.input_params.zero, dup_layer.input_params.zero)
        # 临界专属图只由临界样本决定，完全不受稳态复制影响。
        for b, d in zip(cal_base.graphs[CRITICAL], cal_dup.graphs[CRITICAL], strict=True):
            self.assertEqual(b.input_params, d.input_params)

        result = check_duplication_invariance(
            layers, base, duplicated_regime=STEADY, repeats=24,
            probe_samples=CRITICAL_PROBES, policy=policy(),
            probe_regime=CRITICAL, tolerance=DUPLICATION_TOLERANCE)

        self.assertTrue(result.passed, msg=result.to_dict())
        self.assertLessEqual(result.max_layer_output_abs_error, 1e-6)
        self.assertLessEqual(result.max_scale_abs_error, 1e-6)
        self.assertEqual(result.max_layer_output_abs_error, 0.0)
        self.assertTrue(result.classification_stable)
        for pair in result.class_pairs:
            self.assertEqual(pair['base'], pair['duplicated'],
                             msg=f"轨迹 {pair['trace_id']} 分类因稳态复制改变")

    def test_critical_decision_and_review_class_unchanged_directly(self):
        layers = pump_model()
        cal_base = calibrate_regimes(layers, cohorts_with(repeats=1))
        cal_dup = calibrate_regimes(layers, cohorts_with(repeats=64))
        rep_base = replay_release(layers, cal_base.shared, CRITICAL_PROBES,
                                  {CRITICAL: policy()})
        rep_dup = replay_release(layers, cal_dup.shared, CRITICAL_PROBES,
                                 {CRITICAL: policy()})
        for sample in CRITICAL_PROBES:
            vb = rep_base.regimes[CRITICAL].verdicts[sample.trace_id]
            vd = rep_dup.regimes[CRITICAL].verdicts[sample.trace_id]
            self.assertEqual((vb.review, vb.final_trip, vb.decision_source),
                             (vd.review, vd.final_trip, vd.decision_source))
            self.assertLessEqual(abs(vb.int8_score - vd.int8_score), 1e-6)


class DistributionLocalizationTests(unittest.TestCase):
    def test_first_divergence_at_planted_layer_column_with_scaled_columns(self):
        # 两层模型；第一层列尺度 1.0 / 0.5 / 1e-3，差异藏在小尺度列，
        # 第二层用 1e6 放大 -> 首次越阈位置固定为第二层第 0 列。
        layers = (
            Layer('probe_in', Matrix(((0.0, 0.0, 1e-3), (1.0, 0.5, 0.0))),
                  (0.0, 0.0, 0.0), 'identity'),
            Layer('probe_out', Matrix(((1.0, 0.0), (0.0, 1.0), (1e6, 1e5))),
                  (0.0, 0.0), 'identity'),
        )
        base = Matrix(((0.5, 0.2), (1.0, 0.8), (0.25, 0.75), (1.5, 0.1)))
        shifted = Matrix(tuple((a + 1e-4, b) for a, b in base.rows))
        ref = run_float(layers, base)
        cand = run_float(layers, shifted)

        divergence = first_distribution_divergence(
            layers, ref, cand, metric='max_abs', threshold=1e-6)
        self.assertTrue(divergence.found)
        self.assertEqual((divergence.layer_index, divergence.layer, divergence.column),
                         (1, 'probe_out', 0))
        self.assertAlmostEqual(divergence.value, 0.1, delta=1e-12)

        # 阈值高于全部间隙时不得误报位置。
        quiet = first_distribution_divergence(
            layers, ref, cand, metric='max_abs', threshold=10.0)
        self.assertFalse(quiet.found)
        self.assertIsNone(quiet.layer_index)

    def test_locator_reports_per_column_gaps_in_order(self):
        layers = pump_model()
        probes = Matrix(CRITICAL_ROWS)
        calibration = calibrate_regimes(layers, cohorts_with())
        from loam_int8_kernels import locate_input_divergence
        divergence = locate_input_divergence(
            layers, probes, calibration.graph_for(CRITICAL),
            metric='max_abs', threshold=1e-3)
        # pump_model 有两层：features 3 列 + trip_score 1 列 = 4 个层列间隙。
        keys = [(g.layer_index, g.column) for g in divergence.gaps]
        self.assertEqual(keys, [(0, 0), (0, 1), (0, 2), (1, 0)])


class PerRegimeMetricsAndGateTests(unittest.TestCase):
    def _holdout(self):
        return (
            ReplaySample('steady-h1', STEADY, (0.35, 1.10, 0.25)),
            ReplaySample('steady-guard', STEADY, (1.08, 1.28, 0.55)),
            ReplaySample('startup-h1', STARTUP, (1.50, 2.20, 0.80)),
            ReplaySample('startup-guard', STARTUP, (1.07, 1.27, 0.56)),
            ReplaySample('critical-h1', CRITICAL, (2.40, 1.70, 1.30)),
            ReplaySample('critical-guard', CRITICAL, (1.12, 1.32, 0.58)),
        )

    def test_per_regime_clipping_error_and_review_ratio(self):
        layers = pump_model()
        calibration = calibrate_regimes(layers, cohorts_with())
        samples = self._holdout()
        policies = {r: policy(minimum_cases=2) for r in (STEADY, STARTUP, CRITICAL)}
        report = replay_release(layers, calibration, samples, policies,
                                config_mode=CONFIG_PER_REGIME, tile=2)
        self.assertTrue(report.approved, msg=report.to_dict())
        for regime, result in report.regimes.items():
            self.assertLessEqual(result.peak_error, policy().max_score_error)
            for share in result.layer_clipping.values():
                self.assertLessEqual(share, policy().max_clipped_share)
            self.assertGreaterEqual(result.float_review_ratio, 0.0)
            self.assertLessEqual(result.float_review_ratio,
                                 policy().max_float_review_ratio)
            # 每条结论都带分数与最终决定，且与统一判定规则一致。
            from loam_int8_kernels import classify_score
            for verdict in result.verdicts.values():
                expected_decision = classify_score(
                    verdict.float_score, verdict.int8_score, policy())
                self.assertEqual(verdict.review, expected_decision['review'])
                self.assertEqual(verdict.final_trip, expected_decision['final_trip'])
                self.assertEqual(verdict.decision_source, expected_decision['decision_source'])

    def test_float_review_ratio_cap_blocks_and_names_traces(self):
        layers = pump_model()
        calibration = calibrate_regimes(layers, cohorts_with())
        samples = self._holdout()
        strict = policy(minimum_cases=2, max_float_review_ratio=0.0)
        report = replay_release(layers, calibration, samples,
                                {r: strict for r in (STEADY, STARTUP, CRITICAL)},
                                config_mode=CONFIG_PER_REGIME)
        self.assertFalse(report.approved)
        review_traces = [s.trace_id for s in samples
                         if report.regimes[s.regime].verdicts[s.trace_id].review]
        self.assertTrue(review_traces, '场景中应至少有保护带复判轨迹')
        for regime in (STEADY, STARTUP, CRITICAL):
            result = report.regimes[regime]
            if result.float_review_ratio > 0:
                self.assertIn('float_review_ratio', result.blockers)
                for trace_id in result.review_traces:
                    self.assertIn('float_review_ratio', result.trace_blockers[trace_id])
                    self.assertIn(trace_id, report.blocked_regimes[regime])

    def test_clipping_blocker_names_specific_trajectory(self):
        layers = pump_model()
        # 只用稳态前两条极窄范围校准一套图，再回放高压轨迹 -> 必然越界。
        narrow = calibrate_regimes(
            layers, {STEADY: RegimeCohort(STEADY, Matrix(STEADY_ROWS[:2]))})
        critical_samples = (ReplaySample('critical-overflow', CRITICAL, (2.6, 1.9, 1.5)),)
        report = replay_release(
            layers, narrow.shared, critical_samples,
            {CRITICAL: policy(minimum_cases=1, max_clipped_share=0.0)},
            config_mode=CONFIG_SHARED)
        self.assertFalse(report.approved)
        codes = report.blocking_codes[CRITICAL]
        self.assertTrue(any(code.startswith('activation_clipping:') for code in codes))
        self.assertIn('critical-overflow', report.blocked_regimes[CRITICAL])


class ReleaseEntryGateTests(unittest.TestCase):
    def test_insufficient_samples_names_regime_and_trace_no_cross_fill(self):
        layers = pump_model()
        cohorts = cohorts_with()
        # maintenance 只有 1 条留验与校准，却要求 4 条；shutdown 完全无样本。
        samples = (
            ReplaySample('steady-h1', STEADY, STEADY_ROWS[0]),
            ReplaySample('maint-h-01', 'maintenance', (0.12, 0.22, 0.06)),
        )
        cohorts['maintenance'] = RegimeCohort(
            'maintenance', Matrix(((0.10, 0.20, 0.05),)), ('maint-cal-01',))
        policies = {
            STEADY: policy(minimum_cases=1),
            'maintenance': policy(minimum_cases=4),
            'shutdown': policy(minimum_cases=2),
        }
        report = release_entry(
            layers=layers, calibration_cohorts=cohorts, holdout_samples=samples,
            policies=policies, config_mode=CONFIG_PER_REGIME, check_consistency=False)
        self.assertFalse(report['approved'])
        self.assertIn('insufficient_cases', report['blocking_codes']['maintenance'])
        self.assertIn('maint-h-01', report['blocked_regimes']['maintenance'])
        self.assertIn('insufficient_cases', report['blocking_codes']['shutdown'])
        self.assertEqual(report['blocked_regimes']['shutdown'], [])
        # 工况样本数就是调用者提供的数量，其他工况再多也不能补足。
        self.assertEqual(
            report['holdout_validation']['release']['regimes']['maintenance']['cases'], 1)

        with self.assertRaises(ReleaseBlocked) as ctx:
            release_entry(
                layers=layers, calibration_cohorts=cohorts, holdout_samples=samples,
                policies=policies, config_mode=CONFIG_PER_REGIME,
                check_consistency=False, raise_on_blocked=True)
        message = str(ctx.exception)
        self.assertIn('maintenance', message)
        self.assertIn('maint-h-01', message)
        self.assertIn('shutdown', message)
        self.assertIsInstance(ctx.exception.report, dict)

    def test_holdout_must_be_disjoint_from_calibration(self):
        layers = pump_model()
        cohorts = cohorts_with()
        overlap = (ReplaySample('steady-cal-01', STEADY, STEADY_ROWS[0]),)
        validation = release_entry(
            layers=layers, calibration_cohorts=cohorts, holdout_samples=overlap,
            policies={STEADY: policy(minimum_cases=1)}, check_consistency=False)
        self.assertFalse(validation['holdout_validation']['disjoint'])
        self.assertFalse(validation['approved'])


class BatchRowConsistencyTests(unittest.TestCase):
    def test_mixed_batch_and_row_replay_match_for_both_config_modes(self):
        layers = pump_model()
        calibration = calibrate_regimes(layers, cohorts_with(repeats=8))
        samples = (
            ReplaySample('s1', STEADY, STEADY_ROWS[0]),
            ReplaySample('s2', STEADY, STEADY_ROWS[2]),
            ReplaySample('u1', STARTUP, STARTUP_ROWS[0]),
            ReplaySample('c1', CRITICAL, CRITICAL_PROBES[1].sensor_row),
            ReplaySample('c2', CRITICAL, CRITICAL_ROWS[1]),
        )
        policies = {r: policy(minimum_cases=1) for r in (STEADY, STARTUP, CRITICAL)}

        for mode in (CONFIG_PER_REGIME, CONFIG_SHARED):
            consistency = check_batch_row_consistency(
                layers, calibration, samples, policies, config_mode=mode, tile=2)
            self.assertTrue(consistency.consistent, msg=consistency.mismatches)
            self.assertEqual(consistency.max_int8_score_diff, 0.0)
            self.assertEqual(consistency.max_float_score_diff, 0.0)
            self.assertEqual(consistency.compared, len(samples))

        # 直接比较 replay_traces 成批与 replay_one 逐条。
        from loam_int8_kernels import replay_one, replay_traces
        for regime in (STEADY, STARTUP, CRITICAL):
            group = [s for s in samples if s.regime == regime]
            graph = calibration.graph_for(regime)
            batch_verdicts = replay_traces(layers, graph, group, policies[regime], tile=1)
            for sample, batch in zip(group, batch_verdicts, strict=True):
                row = replay_one(layers, graph, sample, policies[regime], tile=1)
                self.assertEqual(row.int8_score, batch.int8_score)
                self.assertEqual(row.float_score, batch.float_score)
                self.assertEqual((row.review, row.final_trip),
                                 (batch.review, batch.final_trip))


class ConfigSwitchingAndCompatibilityTests(unittest.TestCase):
    def test_caller_provided_regime_drives_config_and_unknown_regime_rejected(self):
        layers = pump_model()
        calibration = calibrate_regimes(layers, cohorts_with())
        # 不同工况校准出的激活尺度应当不同（范围不同）。
        self.assertNotEqual(
            calibration.graph_for(STEADY)[0].input_params.scale,
            calibration.graph_for(CRITICAL)[0].input_params.scale)
        # 映射式提交同样可用。
        report = replay_release(
            layers, calibration.mapping(CONFIG_PER_REGIME), CRITICAL_PROBES,
            {CRITICAL: policy(minimum_cases=1)})
        self.assertTrue(report.approved, msg=report.to_dict())
        # 工况只来自 ReplaySample.regime：未声明工况直接拒绝，不做数值推断。
        with self.assertRaises(ValueError):
            replay_release(layers, calibration,
                           [ReplaySample('x', 'unknown-regime', CRITICAL_ROWS[0])],
                           {CRITICAL: policy()})

    def test_legacy_calibrate_and_replay_unchanged(self):
        layers = (Layer('features', Matrix(((1.0, 0.0), (0.0, 0.5))), (0.0, 0.0), 'relu'),
                  Layer('trip_score', Matrix(((1.0,), (0.2,))), (0.0,)))
        calibration_matrix = Matrix(((0.0, 0.0), (0.4, 0.4), (1.0, 1.0), (0.6, 0.2)))
        quantized = calibrate(layers, calibration_matrix)
        probes = (
            ReplaySample('pump-normal-01', 'steady', (0.25, 0.3)),
            ReplaySample('pump-normal-02', 'steady', (0.7, 0.2)),
            ReplaySample('pump-normal-03', 'steady', (0.5, 0.0)),
            ReplaySample('pump-start-01', 'startup', (1.7, 1.5)),
            ReplaySample('pump-start-02', 'startup', (1.2, 0.25)),
        )
        gate = ReleasePolicy(0.5, 0.02, 0.03, 0.1, 2)  # 旧的 5 位置参数仍可构造
        report = replay_release(layers, quantized, probes,
                                 {'steady': gate, 'startup': gate}, tile=2)
        self.assertFalse(report.approved)
        self.assertEqual(report.regimes['startup'].blockers,
                         ['activation_clipping:features', 'score_error'])
        self.assertEqual(report.regimes['steady'].blockers, [])


class FacadeAndAliasTests(unittest.TestCase):
    def test_regime_release_facade_and_calibrate_reexports(self):
        from loam_int8_kernels import regime_release
        from loam_int8_kernels.calibrate import calibrate_regimes as via_calibrate
        self.assertIs(regime_release.calibrate_regimes, via_calibrate)
        self.assertIs(regime_release.release_entry, release_entry)
        self.assertTrue(callable(regime_release.check_batch_row_consistency))
        # 根包与门面导出同一实现。
        import loam_int8_kernels as root
        self.assertIs(root.calibrate_per_regime, root.calibrate_regimes)

    def test_regime_calibration_mapping_style_access(self):
        calibration = calibrate_regimes(pump_model(), cohorts_with())
        self.assertIs(calibration['critical'], calibration.graphs['critical'])
        self.assertIs(calibration['shared'], calibration.shared)
        self.assertIn(STEADY, calibration)
        self.assertEqual(len(calibration), 3)
        with self.assertRaises(KeyError):
            calibration['nonexistent']


class IntegratedScenarioTests(unittest.TestCase):
    def test_example_scenario_all_requirement_checks_pass_and_json_serializable(self):
        from examples import pump_scenario
        checks = pump_scenario.run_requirement_checks()
        failed = [c for c in checks if not c['passed']]
        self.assertEqual(failed, [], msg=json.dumps(failed, ensure_ascii=False, indent=2))
        report = pump_scenario.build_report()
        json.dumps(report, ensure_ascii=False)  # 全部可 JSON 序列化
        self.assertTrue(report['main_release']['approved'])
        # 失败场景确实阻挡并点名陷阱轨迹。
        masked = report['failure_scenarios'][0]
        self.assertFalse(masked['approved'])
        self.assertIn('critical-miss-01',
                      masked['report']['regimes']['critical']['missed_trips'])

    def test_demo_cli_release_and_verify_workflow_commands(self):
        env = dict(os.environ, PYTHONPATH=REPO_ROOT)
        for args, expect_exit in (
            (['-m', 'examples.demo', 'release'], 0),
            (['-m', 'examples.demo', 'verify'], 0),
            (['-m', 'examples.demo', 'legacy-release'], 0),
            (['-m', 'examples.demo', 'infer'], 0),
            (['-m', 'examples.demo', 'audit'], 0),
            (['-m', 'examples.demo', 'conformance'], 0),
        ):
            proc = subprocess.run([sys.executable, *args], cwd=REPO_ROOT, env=env,
                                  capture_output=True, text=True, timeout=300)
            self.assertEqual(proc.returncode, expect_exit,
                             msg=f"{' '.join(args)} failed: {proc.stderr[-2000:]}")
            if args[-1] in ('release', 'legacy-release', 'verify', 'infer', 'audit', 'conformance'):
                json.loads(proc.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
