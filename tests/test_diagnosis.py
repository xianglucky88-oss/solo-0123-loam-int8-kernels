"""零位偏移诊断的完整验收测试（仅用标准库，python3 -I 运行）。"""

import json
import os
import random
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loam_diag import (  # noqa: E402
    INT32_MAX,
    INT32_MIN,
    DiagnosticSession,
    diagnose,
    load_case,
)
from loam_diag.diagnosis import build_symbolic  # noqa: E402
from loam_diag.exact_int8 import ClampSpec, Int8Model, LinearSpec  # noqa: E402
from loam_diag.schema import Trajectory  # noqa: E402

CASES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cases')


def load(name):
    with open(os.path.join(CASES, name), encoding='utf-8') as handle:
        return json.load(handle)


class AcceptanceTwoSegments(unittest.TestCase):
    def test_single_trajectory_allows_two_disjoint_segments(self):
        document = load('acceptance_two_segments.json')
        document['trajectories'] = [document['trajectories'][0]]
        report = diagnose(load_case(document))
        self.assertEqual(report['status'], 'multiple')
        intervals = [tuple(iv) for iv in report['feasible_intervals']]
        self.assertEqual(len(intervals), 2)
        # 有序且互不相邻
        self.assertTrue(all(intervals[i][1] + 1 < intervals[i + 1][0]
                            for i in range(len(intervals) - 1)))
        # 每个可行区间两端都有逐条观测核对，且评分落在区间内
        for endpoint in report['endpoint_scores']:
            self.assertTrue(all(check['inside'] for check in endpoint['checks']))

    def test_merging_middle_layer_evidence_shrinks_to_one_candidate(self):
        report = diagnose(load_case(load('acceptance_two_segments.json')))
        self.assertEqual(report['status'], 'unique')
        self.assertEqual(report['feasible_intervals'], [[4, 4]])

    def test_gap_witnesses_name_violated_observation_and_score(self):
        document = load('acceptance_two_segments.json')
        document['trajectories'] = [document['trajectories'][0]]
        report = diagnose(load_case(document))
        self.assertTrue(report['infeasible_witnesses'])
        for witness in report['infeasible_witnesses']:
            self.assertTrue(witness['violations'])
            for violation in witness['violations']:
                self.assertIn('score', violation)
                self.assertIn('bounds', violation)


class AcceptanceContradiction(unittest.TestCase):
    def test_each_trajectory_feasible_alone_but_contradictory_together(self):
        document = load('acceptance_contradiction.json')
        for trajectory in document['trajectories']:
            single = dict(document, trajectories=[trajectory])
            report = diagnose(load_case(single))
            self.assertNotEqual(report['status'], 'contradiction')
            self.assertTrue(report['feasible_intervals'])
        merged = diagnose(load_case(document))
        self.assertEqual(merged['status'], 'contradiction')
        self.assertEqual(merged['feasible_intervals'], [])

    def test_mus_is_irredundant(self):
        report = diagnose(load_case(load('acceptance_contradiction.json')))
        mus = report['contradiction']
        self.assertTrue(mus['irreducible'])
        # 去掉 MUS 中任意一项，剩余观测至少有一个可行偏移
        document = load('acceptance_contradiction.json')
        mus_ids = {(item['trajectory'], item['layer'], item['column'])
                   for item in mus['observations']}
        for dropped in mus_ids:
            kept = [traj for traj in document['trajectories']
                    if (traj['trajectory'], traj['logs'][0]['layer'],
                        traj['logs'][0]['column']) != dropped]
            sub = dict(document, trajectories=kept)
            report = diagnose(load_case(sub))
            self.assertTrue(report['feasible_intervals'],
                            f'删除 {dropped} 后应恢复可行')


class AcceptanceFullInt32(unittest.TestCase):
    def setUp(self):
        self.document = load('acceptance_full_int32.json')
        self.case = load_case(self.document)
        self.report = diagnose(self.case)

    def test_status_and_plateau_endpoints_complete(self):
        self.assertEqual(self.report['status'], 'multiple')
        intervals = [tuple(iv) for iv in self.report['feasible_intervals']]
        self.assertEqual(intervals, [(99, 105)])
        # 两个巨大不可行间隙（正负饱和平台）都有端点见证
        gaps = {tuple(w['gap']) for w in self.report['infeasible_witnesses']}
        self.assertIn((INT32_MIN, 98), gaps)
        self.assertIn((106, INT32_MAX), gaps)

    def test_plateau_extremes_match_exact_engine(self):
        model = self.case.model
        piece = build_symbolic(model, self.case.trajectories[0], self.case.per_grid)
        pc = piece.columns[('probe', 0)]
        for offset in (INT32_MIN, INT32_MIN + 1, INT32_MAX - 1, INT32_MAX,
                       -129, -128, 127, 128):
            self.assertEqual(pc.value_at(offset), model.run((offset,))['probe'][0])

    def test_endpoint_scores_within_one_billionth(self):
        for endpoint in self.report['endpoint_scores']:
            for check in endpoint['checks']:
                score = float(check['score'])
                self.assertGreaterEqual(score + 1e-9, check['bounds'][0])
                self.assertLessEqual(score - 1e-9, check['bounds'][1])


class InputErrors(unittest.TestCase):
    def test_invalid_range_layer_column_and_interval_reported_with_trajectory(self):
        report = diagnose(load_case(load('acceptance_input_errors.json')))
        self.assertEqual(report['status'], 'input_error')
        messages = ' '.join(error['message'] for error in report['errors'])
        self.assertIn('量程', messages)
        self.assertIn('ghost', messages)
        self.assertIn('列 9', messages)
        self.assertIn('下限不得大于上限', messages)
        # 与轨迹相关的错误必须附轨迹编号
        self.assertTrue(all(error.get('trajectory') == 7
                            for error in report['errors'] if '层' in error['message']
                            or '区间' in error['message']))


class NoEvidence(unittest.TestCase):
    def test_marked_independently_and_whole_range_feasible(self):
        case = load_case(load('acceptance_no_evidence.json'))
        report = diagnose(case)
        self.assertEqual(report['status'], 'no_evidence')
        self.assertEqual([tuple(iv) for iv in report['feasible_intervals']],
                         [(case.range_lower, case.range_upper)])


class OrderingAndDuplication(unittest.TestCase):
    def test_batch_shuffled_and_partial_keep_same_intervals(self):
        session = DiagnosticSession(load('acceptance_two_segments.json'))
        full = session.submit_all()
        shuffled = session.submit_shuffled()
        self.assertEqual(full['feasible_intervals'], shuffled['feasible_intervals'])
        self.assertEqual(full['status'], shuffled['status'])
        batches = session.submit_batches(3)
        for partial in batches:
            self.assertIn(partial['status'], {'unique', 'multiple'})
        # 分批累积的最终并集应与整批一致
        self.assertEqual(batches[-1]['feasible_intervals'], full['feasible_intervals'])

    def test_duplicate_trajectory_same_diagnosis(self):
        session = DiagnosticSession(load('acceptance_contradiction.json'))
        baseline = session.submit_all()
        duplicated = session.append_duplicate_trajectory(source_id=1, new_id=99)
        self.assertEqual(duplicated['status'], baseline['status'])
        self.assertEqual(duplicated['feasible_intervals'], baseline['feasible_intervals'])
        self.assertTrue(any(
            entry['trajectory'] == 99
            for entry in duplicated['contradiction']['observations']))


class IntervalAndMusStructure(unittest.TestCase):
    def test_adjacent_feasible_offsets_merge_into_one_closed_interval(self):
        document = {
            "range_lower": -10,
            "range_upper": 10,
            "per_grid": [1],
            "model": {"layers": [{
                "kind": "linear", "name": "score", "weights": [[1]], "weight_scale": [1],
                "bias": [0], "input_scale": 1, "input_zero": 0, "output_scale": 1,
                "output_zero": 0, "round_mode": "half_up", "activation": "identity"}]},
            "trajectories": [{"trajectory": 1, "nominal": [0], "logs": [
                {"layer": "score", "column": 0, "lower": 2, "upper": 5}]}],
        }
        report = diagnose(load_case(document))
        # 2,3,4,5 相邻，必须合并为单个闭区间
        self.assertEqual([tuple(iv) for iv in report['feasible_intervals']], [(2, 5)])

    def test_mus_from_many_observations_is_irredundant_two_set(self):
        # 一维区间系统满足 Helly 性质：若全体交集为空，则必有一对区间互不相交，
        # 因此区间 MUS 的大小恒为 2。即使投入三条互斥观测，求解器也应返回
        # 不可约的二元矛盾集，而非把冗余观测塞入。
        document = {
            "range_lower": -30,
            "range_upper": 30,
            "per_grid": [1],
            "model": {"layers": [{
                "kind": "linear", "name": "score", "weights": [[1]], "weight_scale": [1],
                "bias": [0], "input_scale": 1, "input_zero": 0, "output_scale": 1,
                "output_zero": 0, "round_mode": "half_up", "activation": "identity"}]},
            "trajectories": [
                {"trajectory": 1, "nominal": [0], "logs": [
                    {"layer": "score", "column": 0, "lower": 0, "upper": 4}]},
                {"trajectory": 2, "nominal": [0], "logs": [
                    {"layer": "score", "column": 0, "lower": 8, "upper": 12}]},
                {"trajectory": 3, "nominal": [0], "logs": [
                    {"layer": "score", "column": 0, "lower": 2, "upper": 10}]},
            ],
        }
        report = diagnose(load_case(document))
        self.assertEqual(report['status'], 'contradiction')
        mus = report['contradiction']
        self.assertTrue(mus['irreducible'])
        self.assertEqual(len(mus['observations']), 2)
        # MUS 恰为互相矛盾的观测 1、2；观测 3 与两者都相容，不进入 MUS
        self.assertEqual({item['trajectory'] for item in mus['observations']}, {1, 2})
        # 删除 MUS 中任意一项后整体恢复可行
        for dropped in (1, 2):
            kept = [t for t in document['trajectories'] if t['trajectory'] != dropped]
            sub = dict(document, trajectories=kept)
            self.assertTrue(diagnose(load_case(sub))['feasible_intervals'])


class ExactnessRandomized(unittest.TestCase):
    def test_symbolic_matches_per_grid_int8_across_modes(self):
        random.seed(123)

        def fraction():
            return Fraction(random.randint(1, 5), random.randint(1, 6))

        for _ in range(40):
            mode = random.choice(['half_up', 'half_even'])
            n_in = random.randint(1, 3)
            n_hidden = random.randint(1, 3)
            l1 = LinearSpec(
                'h',
                tuple(tuple(random.randint(-6, 6) for _ in range(n_hidden))
                      for _ in range(n_in)),
                tuple(fraction() for _ in range(n_hidden)),
                tuple(Fraction(random.randint(-2, 2), 7) for _ in range(n_hidden)),
                fraction(), random.randint(-20, 20), fraction(),
                random.randint(-30, 30), mode,
                random.choice(['relu', 'identity']),
                random.randint(-128, -80), random.randint(80, 127))
            l2 = LinearSpec(
                'o',
                tuple(tuple(random.randint(-5, 5) for _ in range(1))
                      for _ in range(n_hidden)),
                (fraction(),), (Fraction(random.randint(-2, 2), 9),),
                fraction(), random.randint(-10, 10), fraction(),
                random.randint(-20, 20), mode, 'identity',
                random.randint(-100, -40), random.randint(40, 100))
            layers = [l1]
            if random.random() < 0.5:
                layers.append(ClampSpec('g', random.randint(-80, -30),
                                        random.randint(30, 80), fraction(), 0))
            layers.append(l2)
            model = Int8Model(tuple(layers))
            nominal = tuple(random.randint(-40, 40) for _ in range(n_in))
            per_grid = tuple(random.choice([-2, -1, 1, 2]) for _ in range(n_in))
            symbolic = build_symbolic(model, Trajectory(1, nominal, ()), per_grid)
            for offset in range(-150, 151):
                values = tuple(a + b * offset for a, b in zip(nominal, per_grid))
                exact = model.run(values)
                for (layer, column), piece in symbolic.columns.items():
                    self.assertEqual(piece.value_at(offset), exact[layer][column])


if __name__ == '__main__':
    unittest.main(verbosity=2)
