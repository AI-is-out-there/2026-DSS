import unittest

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from src.evaluation import coverage_trace, covered_mask, evaluate, jaccard
from src.fuzzy import INPUT_NODES, OUTPUT_NODES, RULES, UNIVERSE, mamdani, membership
from src.optimization import greedy_selection, ranked_selection, weighted_score
from src.preprocessing import sparse_neighbors


class MamdaniTests(unittest.TestCase):
    def test_domain_and_rules(self):
        for nodes in (*INPUT_NODES, *OUTPUT_NODES):
            curve = membership(UNIVERSE, nodes)
            self.assertTrue(((0 <= curve) & (curve <= 1)).all())
        self.assertEqual(len(RULES), 81)
        axis = [0, .20, .25, .45, .50, .55, .75, .80, 1]
        features = np.array(np.meshgrid(axis, axis, axis, axis)).reshape(4, -1).T
        scores = mamdani(features, batch_size=500)
        self.assertTrue((np.isfinite(scores) & (scores > 0) & (scores < 1)).all())
        low, high = mamdani([[0, 0, 0, 0], [1, 0, 0, 1]])
        self.assertLess(low, high)

    def test_linear_criterion_order(self):
        weights = [.35, .20, .15, .30]
        np.testing.assert_allclose(weighted_score(np.eye(4), weights), weights)


class OptimizationTests(unittest.TestCase):
    def test_stable_ranking_and_spacing(self):
        sites = np.array([[0, 0], [200, 0], [201, 0], [450, 0]])
        conflicts = sparse_neighbors(sites, sites, 200)
        selected, reason = ranked_selection(np.ones(4), conflicts, 3)
        self.assertEqual((selected, reason), ([0, 2, 3], "budget_reached"))
        self.assertGreater(cKDTree(sites[selected]).query(sites[selected], k=2)[0][:, 1].min(), 200)

    def test_weighted_union_existing_mask_alpha_zero_and_stop(self):
        coverage = csr_matrix([
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 0],
            [0, 1, 1, 0],
        ])
        weights = np.array([100., 2., 3., 5.])
        baseline = np.array([True, False, False, False])
        conflicts = csr_matrix(np.eye(4))
        suitability = np.array([.7, .1, .9, .1])
        standard = greedy_selection(coverage, weights, baseline, conflicts, 4)
        self.assertEqual(standard, ([1], "no_positive_marginal_gain"))
        self.assertEqual(greedy_selection(coverage, weights, baseline, conflicts, 4, suitability, 0), standard)
        self.assertEqual(greedy_selection(coverage, weights, baseline, conflicts, 4, suitability, 1)[0], [2, 0])
        coords = np.array([[0., 0.], [1., 0.], [2., 0.], [3., 0.]])
        metrics = evaluate([0, 1, 3], coverage, weights, baseline, coords, coords[:1], coords,
                           np.ones((4, 4)), suitability)
        self.assertAlmostEqual(metrics["weighted_coverage"], 105 / 110)
        self.assertAlmostEqual(metrics["weighted_gain"], 5 / 110)
        self.assertAlmostEqual(metrics["point_coverage"], 3 / 4)
        self.assertAlmostEqual(metrics["mean_distance_m"], .25)
        np.testing.assert_array_equal(baseline, [True, False, False, False])
        self.assertEqual(jaccard(["c-1", "c-3"], ["c-2", "c-3"]), 1 / 3)
        self.assertEqual(jaccard([], []), 1)

    def test_trace_counts_baseline_and_overlap_once(self):
        matrix = csr_matrix([[1, 1, 0, 0], [0, 1, 1, 0]])
        baseline = np.array([True, False, False, False])
        weights = np.array([6., 1., 2., 1.])
        trace = coverage_trace([0, 1], matrix, weights, baseline)
        np.testing.assert_allclose(trace, [.6, .7, .9])
        self.assertEqual(np.searchsorted(trace, .6), 0)
        self.assertEqual(np.searchsorted(trace, .7), 1)
        self.assertEqual(np.searchsorted(trace, .95), len(trace))
        np.testing.assert_array_equal(covered_mask([0, 1], matrix, baseline), [True, True, True, False])
        np.testing.assert_array_equal(baseline, [True, False, False, False])


if __name__ == "__main__":
    unittest.main()
