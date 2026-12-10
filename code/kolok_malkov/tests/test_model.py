import copy
import json
from pathlib import Path
import unittest
from incident_dss.model import (
    CAUSES, collect_features, crisp, detect_onset, fuzzy, investigate, label, membership,
    valid_deploys, window_delta,
)
from generate_cases import generate
from run_model import summarize


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases, truth = generate()
        cls.cases = {o['id']: o for o in cases}
        cls.truth = {o['id']: o['cause'] for o in truth}

    def test_partition_of_unity(self):
        for i in range(101):
            m = membership(i / 100)
            self.assertAlmostEqual(sum(m), 1)
            self.assertTrue(all(0 <= v <= 1 for v in m))

    def test_membership_endpoints(self):
        self.assertEqual(membership(0), (1, 0, 0))
        self.assertEqual(membership(.5), (0, 1, 0))
        self.assertEqual(membership(1), (0, 0, 1))
        with self.assertRaises(ValueError):
            membership(-.1)

    def test_fuzzy_rule_bounds_and_activation(self):
        for s in (0, .25, .5, .75, 1):
            for c in (0, .25, .5, .75, 1):
                for q in (0, .25, .5, .75, 1):
                    result, rules = fuzzy(s, c, q)
                    self.assertTrue(0 <= result <= .900001)
                    self.assertAlmostEqual(sum(r['activation'] for r in rules), 1)

    def test_fuzzy_monotonicity(self):
        for fixed in (0, .2, .5, .8, 1):
            for other in (0, .2, .5, .8, 1):
                prev = fuzzy(0, fixed, other)[0]
                for i in range(1, 101):
                    current = fuzzy(i / 100, fixed, other)[0]
                    self.assertGreaterEqual(current + 1e-12, prev)
                    prev = current
                prev = fuzzy(fixed, 0, other)[0]
                for i in range(1, 101):
                    current = fuzzy(fixed, i / 100, other)[0]
                    self.assertLessEqual(current, prev + 1e-12)
                    prev = current
                prev = fuzzy(fixed, other, 0)[0]
                for i in range(1, 101):
                    current = fuzzy(fixed, other, i / 100)[0]
                    self.assertGreaterEqual(current + 1e-12, prev)
                    prev = current

    def test_numeric_example(self):
        value, _ = fuzzy(.8, .2, 1)
        self.assertAlmostEqual(value, .748 * .848)

    def test_continuous_vs_hard_transition(self):
        self.assertEqual(crisp(.649, .2, 1), .50)
        self.assertEqual(crisp(.651, .2, 1), .85)
        self.assertLess(abs(fuzzy(.651, .2, 1)[0] - fuzzy(.649, .2, 1)[0]), .002)

    def test_label_boundary(self):
        self.assertEqual(label(.34999), 'LOW')
        self.assertEqual(label(.35), 'MEDIUM')
        self.assertEqual(label(.65), 'HIGH')

    def test_missing_is_not_zero(self):
        case = self.cases['S08']
        f = collect_features(case, {'metrics', 'releases'})
        self.assertIsNone(f['postgres']['supports']['logs'])
        self.assertIsNone(f['postgres']['supports']['dependencies'])
        self.assertEqual(collect_features(self.cases['S01'], {'logs'})['postgres']['supports']['logs'], 0)
        self.assertIsNone(window_delta(case['metrics'][:10], 'rps', 'relative'))

    def test_missing_metrics(self):
        obs = copy.deepcopy(self.cases['S01'])
        for k in ('metrics', 'logs', 'releases', 'dependencies'):
            obs[k] = None
        self.assertTrue(investigate(obs)['abstained'])
        self.assertTrue(investigate(obs, 'metrics')['abstained'])

    def test_future_and_failed_deploy_not_used(self):
        obs = copy.deepcopy(self.cases['S01'])
        event = obs['releases'][0]
        future = {**event, 'minute': 1}
        failed = {**event, 'minute': -1, 'status': 'failed'}
        other = {**event, 'minute': -1, 'environment': 'other'}
        self.assertEqual(valid_deploys(obs, [event, future, failed, other]), [event])
        original = investigate(obs)['hypotheses']
        obs['releases'].extend([future, failed, other])
        for r in ('metrics', 'logs', 'dependencies'):
            obs[r].append({k: (1 if k == 'minute' else 1e6) for k in obs[r][0]})
        self.assertEqual(investigate(obs)['hypotheses'], original)

    def test_deploy_after_onset_is_not_support(self):
        obs = copy.deepcopy(self.cases['S01'])
        self.assertEqual(detect_onset(obs['metrics']), -9)
        obs['releases'][0]['minute'] = -4
        f = collect_features(obs, {'metrics', 'logs', 'releases', 'dependencies'})
        self.assertEqual(f['release']['supports']['releases'], 0)
        self.assertEqual(f['release']['contradictions']['releases'], 1)

    def test_no_truth_leakage_and_no_mutation(self):
        for obs in self.cases.values():
            self.assertNotIn('cause', obs)
            self.assertNotIn('description', obs)
            before = copy.deepcopy(obs)
            report = investigate(obs)
            self.assertEqual(obs, before)
            self.assertEqual(len(report['hypotheses']), len(CAUSES))
            self.assertLessEqual(len(report['trace']), 4)

    def test_coincident_release(self):
        self.assertEqual(investigate(self.cases['S06'])['decision'], 'postgres')
        self.assertEqual(investigate(self.cases['S03'])['decision'], 'redis')

    def test_local_pool(self):
        r = investigate(self.cases['S07'])
        self.assertEqual(r['decision'], 'release')
        self.assertEqual(r['hypotheses'][0]['level'], 'HIGH')
        self.assertIn('config/pool.yaml', r['evidence']['releases']['facts'][0]['changed_files'])

    def test_abstention(self):
        for m in ('metrics', 'crisp', 'fuzzy'):
            self.assertTrue(investigate(self.cases['S08'], m)['abstained'])
            self.assertTrue(investigate(self.cases['S09'], m)['abstained'])

    def test_evidence_only_queried_sources(self):
        r = investigate(self.cases['S01'], 'metrics')
        self.assertEqual(set(r['evidence']), {'metrics'})
        self.assertEqual(len(r['trace']), 1)
        r = investigate(self.cases['S08'])
        self.assertEqual(set(r['evidence']), {'metrics', 'releases'})
        self.assertEqual({q['source'] for q in r['trace'] if q['status'] == 'unavailable'}, {'logs', 'dependencies'})

    def test_reference_summary(self):
        for method, expected in (('metrics', 1), ('crisp', 8), ('fuzzy', 8)):
            results = [investigate(obs, method) for obs in self.cases.values()]
            s = summarize(results, self.truth)
            self.assertEqual(s['known'], 9)
            self.assertEqual(s['correct'], expected)
            self.assertEqual(s['unknown_abstained'], 1)

    def test_reproducibility(self):
        self.assertEqual(generate(), generate())
        path = Path(__file__).resolve().parents[1] / 'data/observations.json'
        self.assertEqual(json.loads(path.read_text(encoding='utf-8')), generate()[0])


if __name__ == '__main__':
    unittest.main()
