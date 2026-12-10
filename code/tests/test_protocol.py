"""Regression checks for the experiment's graph controls and data boundaries."""

import csv
from pathlib import Path
import unittest

import networkx as nx
import numpy as np
import torch

from colloquium_gnn import GCN, generate, graph_controls, prepare_split, run


class ProtocolTest(unittest.TestCase):
    def test_graphs_and_splits(self):
        path = Path(__file__).resolve().parents[1] / "outputs" / "graphs.csv"
        with path.open(newline="") as stream:
            graphs = list(csv.DictReader(stream))

        for row in graphs:
            graph_seed = int(row["graph_seed"])
            graph, adjacency, features, labels, centers = generate(graph_seed)
            adjacency_before = adjacency.copy()
            features_before = features.copy()
            labels_before = labels.copy()
            self.assertEqual(graph.number_of_edges(), int(row["edges"]))
            self.assertEqual(nx.is_connected(graph), row["connected"] == "True")
            np.testing.assert_array_equal(np.bincount(labels), (120, 120))
            np.testing.assert_array_equal(np.bincount(centers), np.full(8, 30))
            self.assertEqual(features.shape, (240, 6))

            for split_seed in (42, 43, 44):
                with self.subTest(graph=graph_seed, split=split_seed):
                    features_scaled, splits = prepare_split(features, labels, split_seed)
                    train, validation, test = splits
                    np.testing.assert_array_equal(np.sort(np.concatenate(splits)), np.arange(240))
                    for ids, per_class in zip(splits, (72, 24, 24)):
                        np.testing.assert_array_equal(np.bincount(labels[ids]), (per_class, per_class))

                    shifted = features.copy()
                    shifted[np.concatenate((validation, test))] += 10
                    shifted_scaled, shifted_splits = prepare_split(shifted, labels, split_seed)
                    for original_ids, shifted_ids in zip(splits, shifted_splits):
                        np.testing.assert_array_equal(original_ids, shifted_ids)
                    torch.testing.assert_close(features_scaled[train], shifted_scaled[train], rtol=0, atol=0)
                    torch.testing.assert_close(features_scaled[train].mean(0), torch.zeros(6), atol=1e-6, rtol=0)

                    original, only_loops, shuffled = graph_controls(graph, adjacency, graph_seed, split_seed)
                    torch.testing.assert_close(only_loops, torch.eye(240), rtol=0, atol=0)
                    self.assertFalse(torch.equal(original, shuffled))
                    torch.testing.assert_close(shuffled, shuffled.T)
                    # Normalised diagonal entries are each node's inverse degree with its loop.
                    torch.testing.assert_close(original.diag(), shuffled.diag(), rtol=0, atol=0)
                    self.assertEqual(torch.count_nonzero(original), torch.count_nonzero(shuffled))
                    np.testing.assert_array_equal(nx.to_numpy_array(graph, nodelist=range(240)), adjacency_before)
                    np.testing.assert_array_equal(adjacency, adjacency_before)
                    np.testing.assert_array_equal(features, features_before)
                    np.testing.assert_array_equal(labels, labels_before)

    def test_changing_test_labels_preserves_selected_predictions(self):
        class RecordingGCN(GCN):
            def forward(self, x, a):
                logits = super().forward(x, a)
                if not self.training:
                    RecordingGCN.selected_logits = logits.detach().clone()
                return logits

        graph, adjacency, features, labels, _ = generate(2026)
        scaled, splits = prepare_split(features, labels, 42)
        original, _, _ = graph_controls(graph, adjacency, 2026, 42)
        reference = run(RecordingGCN, scaled, torch.tensor(labels), original, splits, 101)
        expected = RecordingGCN.selected_logits
        changed = labels.copy()
        changed[splits[2]] = 1 - changed[splits[2]]
        comparison = run(RecordingGCN, scaled, torch.tensor(changed), original, splits, 101)
        self.assertEqual(reference["best_epoch"], comparison["best_epoch"])
        torch.testing.assert_close(RecordingGCN.selected_logits, expected, rtol=0, atol=0)
        self.assertNotEqual(reference["accuracy"], comparison["accuracy"])


if __name__ == "__main__":
    unittest.main()
