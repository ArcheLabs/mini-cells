"""Verify the frozen split, development policy and common-trajectory evaluation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import multicell_generalization as exp
from test_multicell_developer_mvp import fixture_fusion, open_fixture


class GeneralizationTest(unittest.TestCase):
    def test_disjoint_frozen_fixtures_and_two_hop_structure(self):
        splits = {split: exp.fixture(split) for split in exp.SEEDS}
        exp.check_fixtures(splits)
        self.assertEqual([len(rows) for rows in splits.values()], [24, 36])
        for rows in splits.values():
            for group in rows:
                self.assertEqual(set(group["facts"]), set(exp.LABELS))
                single, dual = group["queries"]
                self.assertEqual(len(single["relevant"]), 1)
                self.assertEqual(len(dual["relevant"]), 2)
                link_cell = single["relevant"][0]
                seal_cell, = set(dual["relevant"]) - {link_cell}
                self.assertNotIn(dual["gold"], group["facts"][link_cell].split())
                self.assertIn(dual["gold"], group["facts"][seal_cell].split())

    def test_calibration_uses_only_development_gaps(self):
        dev = [
            dict(scores={"B": .8, "A": 1.}, relevant=["A"]),
            dict(scores={"B": .99, "A": 1.}, relevant=["A", "B"]),
        ]
        policy = exp.calibrate(dev)
        self.assertEqual(policy["development_exact_selection"], 1)
        self.assertEqual(exp.choose({"A": .5, "B": .45}, policy["gap"]), ["A"])
        self.assertEqual(exp.choose({"A": .5, "B": .497}, policy["gap"]), ["A", "B"])

    def test_second_holdout_pass_is_rejected_before_scoring(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "holdout_rows.jsonl").write_text('{"previous": true}\n')
            with patch.object(exp, "run_group") as run:
                with self.assertRaises(FileExistsError):
                    exp.run_split(out, None, exp.fixture("holdout"), "holdout", {"gap": .1})
                run.assert_not_called()
            self.assertEqual((out / "holdout_rows.jsonl").read_text(), '{"previous": true}\n')

    def test_all_three_qa_lanes_share_persisted_state_and_rank_reads_once(self):
        group = exp.fixture("holdout")[0]
        calls = []

        def observed(reader, tokens, caches, config, gate=None, diagnostics=None, *, preview=False):
            hook = getattr(diagnostics, "shared_norm_by_cell", None)
            if hook:
                calls.append((len(caches), config.mode, preview))
                for slot in range(len(caches)):
                    hook(slot, torch.tensor([[5. - slot]]))
            return fixture_fusion(reader, tokens, caches, config, gate, diagnostics, preview=preview)

        with TemporaryDirectory() as tmp, open_fixture(Path(tmp)) as runtime:
            with patch.object(exp.FusionReader, "step", observed), patch.object(exp, "MAX_NEW_TOKENS", 1):
                rows = exp.run_group(runtime, group, {"gap": .1})
            self.assertEqual(runtime.list_cells(), [])
        self.assertEqual(calls, [(5, "hierarchical_equal", True)] * 2)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(tuple(row["lanes"]), exp.LANES)
            self.assertEqual(row["lanes"]["full_read"]["cell_labels"], list(exp.LABELS))
            self.assertEqual(row["lanes"]["oracle"]["cell_labels"], row["relevant"])
            self.assertEqual(row["lanes"]["automatic"]["cell_labels"], ["A"])
            self.assertEqual(len(row["state_hashes"]), 5)
            self.assertTrue(all(len(lane["logp"]) == 4 for lane in row["lanes"].values()))
        self.assertEqual(exp.summarize_qa(rows)["n"], 2)


if __name__ == "__main__":
    unittest.main()
