"""Focused exact-key routing and matched candidate scoring checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import associative_retrieval as exp
from test_multicell_developer_mvp import fixture_fusion, open_fixture


class AssociationTest(unittest.TestCase):
    def setUp(self):
        self.group = exp.fixture("development")[0]
        self.single, self.dual = self.group["queries"]
        self.entry, = self.single["relevant"]
        self.target, = set(self.dual["relevant"]) - {self.entry}
        self.distractors = [label for label in exp.LABELS if label not in (self.entry, self.target)]

    def test_exact_link_recovers_last_ranked_target_without_annotations(self):
        order = [self.entry, *self.distractors, self.target]
        scores = dict(zip(order, (5., 4., 3., 2., 1.), strict=True))
        index = exp.RelationIndex(self.group["facts"])
        with patch.dict(self.dual, relevant=self.distractors[:2], gold="invalid"):
            row = exp.selection_row(self.dual, scores, index)
        self.assertEqual(row["cell_sets"]["baseline"], [self.entry])
        self.assertEqual(row["cell_sets"]["proposed"], [self.entry, self.target])
        self.assertEqual(row["association_status"], "joined")

    def test_relation_and_entry_are_required(self):
        index = exp.RelationIndex(self.group["facts"])
        self.assertEqual(index.route(self.single["prompt"], self.entry).cells, (self.entry,))
        for cell in self.distractors:
            self.assertEqual(index.route(self.dual["prompt"], cell).cells, (cell,))
        facts = dict(self.group["facts"])
        key = facts[self.target].split()[1]
        facts[self.target] = f"Relay {key} emits a blue signal in the evening report."
        missing = exp.RelationIndex(facts).route(self.dual["prompt"], self.entry)
        self.assertEqual(missing.cells, (self.entry,))
        self.assertEqual(missing.status, "missing_or_ambiguous_target")
        facts[self.target] = self.group["facts"][self.target]
        facts[self.distractors[0]] = facts[self.target]
        duplicate = exp.RelationIndex(facts).route(self.dual["prompt"], self.entry)
        self.assertEqual(duplicate.cells, (self.entry,))
        self.assertEqual(duplicate.status, "missing_or_ambiguous_target")
        facts[self.entry] += " " + facts[self.entry].replace(key, key + "-extra")
        ambiguous = exp.RelationIndex(facts).route(self.dual["prompt"], self.entry)
        self.assertEqual(ambiguous.cells, (self.entry,))
        self.assertEqual(ambiguous.status, "missing_or_ambiguous_key")

    def test_joint_ranking_and_isolated_candidate_scoring(self):
        score_reads = []
        order = [self.entry, *self.distractors, self.target]

        def observe(reader, tokens, caches, config, gate=None, diagnostics=None, *, preview=False):
            hook = getattr(diagnostics, "shared_norm_by_cell", None)
            if hook:
                score_reads.append((len(caches), config.mode, preview))
                for i, label in enumerate(exp.LABELS):
                    hook(i, torch.tensor([[5. - order.index(label)]]))
            return fixture_fusion(reader, tokens, caches, config, gate, diagnostics, preview=preview)

        with TemporaryDirectory() as tmp, open_fixture(Path(tmp)) as runtime:
            with patch.object(exp.FusionReader, "step", observe):
                rows = exp.run_group(runtime, self.group)
            self.assertEqual(runtime.list_cells(), [])
        self.assertEqual(score_reads, [(5, "hierarchical_equal", True)] * 2)
        self.assertEqual(rows[1]["candidate"]["proposed"], rows[1]["candidate"]["oracle"])
        self.assertTrue(all(len(lane["logp"]) == 4 for row in rows for lane in row["candidate"].values()))
        self.assertTrue(all(exp.mechanism_checks(exp.summarize_rows(rows)).values()))


if __name__ == "__main__":
    unittest.main()
