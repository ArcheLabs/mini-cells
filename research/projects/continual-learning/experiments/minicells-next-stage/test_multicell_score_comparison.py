"""Regression coverage for the shared joint read and matched comparison estimators."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import multicell_score_comparison as exp
from test_multicell_developer_mvp import fixture_fusion, open_fixture


class ScoreComparisonTest(unittest.TestCase):
    def test_group_records_both_channels_from_one_forward_per_query(self):
        calls = []
        group = dict(group="731-0", seed=731, facts={label: "fact " + label for label in exp.LABELS[:-1]},
                     queries=[dict(id="731-0-T1", category="T1", prompt="same prompt", relevant=["A"]),
                              dict(id="731-0-T4", category="T4", prompt="unrelated prompt", relevant=[])])

        def observed(reader, tokens, caches, config, gate=None, diagnostics=None, *, preview=False):
            calls.append((len(caches), config.mode, preview))
            for slot in range(len(caches)):
                diagnostics.shared_norm_by_cell(slot, torch.tensor([[slot + 1.]]))
            return fixture_fusion(reader, tokens, caches, config, gate, diagnostics, preview=preview)

        with TemporaryDirectory() as tmp, open_fixture(Path(tmp)) as runtime:
            with patch.object(exp.FusionReader, "step", observed):
                rows = exp.run_group(runtime, group)
            self.assertEqual(runtime.list_cells(), [])
        self.assertEqual(calls, [(6, "hierarchical_equal", True)] * 2)
        self.assertEqual(list(rows[0]["scores"][exp.SHARED].values()), [1., 2., 3., 4., 5., 6.])
        self.assertEqual(set(rows[0]["scores"][exp.ROUTED]), set(exp.LABELS))

    def test_pooled_auc_and_paired_intervals_include_negative_only_queries(self):
        rows = []
        for seed in (731, 1907):
            rows.extend([
                dict(seed=seed, group=f"{seed}-0", relevant=["A"],
                     scores={exp.SHARED: {"A": 1., "B": 1.}, exp.ROUTED: {"A": -1., "B": 0.}}),
                dict(seed=seed, group=f"{seed}-0", relevant=[],
                     scores={exp.SHARED: {"A": 2., "B": 0.}, exp.ROUTED: {"A": 0., "B": -1.}}),
            ])
        shared = exp.summarize(rows, exp.SHARED)
        routed = exp.summarize(rows, exp.ROUTED)
        self.assertEqual(shared["pairwise"], .5)
        self.assertEqual(shared["auroc"], .5)
        self.assertEqual(routed["auroc"], 1 / 6)
        intervals = exp.paired_intervals(rows, repeats=20)
        self.assertEqual(intervals["pairwise"], [.5, .5])
        self.assertEqual(intervals["auroc"], [.5 - 1 / 6] * 2)
        self.assertIsNone(exp.summarize(rows[1::2], exp.SHARED)["auroc"])


if __name__ == "__main__":
    unittest.main()
