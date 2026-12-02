"""CPU regression checks for MCE-002's frozen protocol and real SDK API wiring."""
from pathlib import Path
import tempfile
import os
import unittest
from unittest.mock import patch

from audit import FIELDS, evaluate, prepare_review
from mce002_fast import (
    LANES, RESTORED, expected_records, fixture, generate, identities, read_rows, write_cell,
)


class TestFrozenFast(unittest.TestCase):
    def setUp(self):
        self.cases = [
            dict(id=f"case-{i:02d}", restore=i % 2 == 0, question="Question?", gold="A", aliases=[],
                 target_cell=("cell-a", "cell-b")[i % 2], original_text="Fact A.", kind="direct")
            for i in range(16)
        ]

    @unittest.skipUnless(os.getenv("MCE002_TEST_FIXTURE"), "requires original frozen FAST artifacts")
    def test_fixture_and_shards(self):
        rows, documents = fixture(Path(os.environ["MCE002_TEST_FIXTURE"]))
        self.assertEqual(len(expected_records(rows)), 88)
        self.assertEqual(len(documents["single"].split("\n\n")), 16)
        self.assertEqual([sum(row["restore"] for row in rows[i::2]) for i in range(2)], [4, 4])

    def test_gate_requires_complete_audit_and_paired_gain(self):
        records = [dict(case_id=case["id"], lane=lane, question=case["question"], gold=case["gold"],
                        aliases=[], source_fact=case["original_text"], text="A", finish_reason="length",
                        target_cell=case["target_cell"])
                   for case in self.cases for lane in (LANES + (RESTORED,) if case["restore"] else LANES)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare_review(root, records)
            labels = read_rows(root / "review-template.jsonl")
        by_key = {r["review_id"]: r for r in records}
        for label in labels:
            row = by_key[label["review_id"]]
            usable = row["lane"] != "base"
            label.update(correct=usable, complete=usable, relevant=usable, severe_repetition=False,
                         contradiction=False, note="Reviewed answer and relation.")
        self.assertEqual(evaluate(records, labels)["status"], "PASS_FAST_INTEGRATION")
        with self.assertRaises(ValueError):
            evaluate(records, labels[:-1])
        for label in labels:
            if by_key[label["review_id"]]["lane"] == RESTORED:
                label["correct"] = False
        verdict = evaluate(records, labels)
        self.assertFalse(verdict["gates"]["restore_no_clear_functional_regression"])
        self.assertEqual(verdict["status"], "FAIL_FAST_INTEGRATION")
        self.assertEqual(verdict["paired"]["restored_vs_live"]["losses"], 8)
        self.assertTrue(all(field in labels[0] for field in FIELDS))

    def test_public_sdk_lane_wiring_and_collection_import(self):
        from minicells import MiniCells
        from test_public_sdk import Backbone, Reader

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("minicells_native.query.FusionReader", Reader):
                backbone = Backbone()
                case = self.cases[0]
                with MiniCells._from_backbone(backbone, root / "live", public_sdk=True) as live:
                    a = write_cell(live, "A", "Fact A")
                    b = write_cell(live, "B", "Fact B")
                    generate(live, case, "base", [], [], "live")
                    generate(live, case, "text_oracle", [], [], "live")
                    generate(live, case, "cell_oracle", [a], [a], "live")
                    explicit = generate(live, case, "cell_oracle_2cell", [a, b], [a, b], "live")
                    automatic = generate(live, case, "cell_auto_2cell", "auto", [a, b], "live")
                    self.assertEqual(set(automatic["executed"]), set(explicit["executed"]))
                    self.assertEqual(automatic["independent_work_caches"], 2)
                    self.assertEqual(automatic["finish_reason"], "length")
                    live.cells.export_collection(root / "bundle.zip", cell_ids=[a])
                    identity = identities(live)[a]
                with MiniCells._from_backbone(backbone, root / "fresh", public_sdk=True) as fresh:
                    fresh.cells.import_collection(root / "bundle.zip")
                    self.assertEqual(identities(fresh), {a: identity})
                    generate(fresh, case, RESTORED, [a], [a], "fresh")


if __name__ == "__main__":
    unittest.main()
