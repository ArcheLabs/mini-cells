"""Contract tests for the matched Single-Cell answering experiment."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import natural_answer_generalization as exp
import natural_answer_generalization_fixture as fixtures
from test_multicell_developer_mvp import open_fixture


class NaturalAnswerGeneralizationTest(unittest.TestCase):
    def test_historical_and_independent_panels(self):
        old = fixtures.regenerate_original_holdout()
        self.assertEqual(fixtures.canonical_hash(old), fixtures.OLD_HASHES["holdout"])
        panels = exp.panel_data(fixtures.old_fixture("development"))
        self.assertEqual({k: len(v) for k, v in panels.items()},
                         {"historical_regression": 18, "original_holdout_single": 30, "unseen_holdout": 84})
        unseen = panels["unseen_holdout"]
        self.assertEqual(set(Counter(r["kind"] for r in unseen).values()), {21})
        self.assertEqual(set(Counter(r["answer_type"] for r in unseen).values()), {12})
        self.assertEqual(len({r["group"] for r in unseen}), 84)
        self.assertTrue(all(r["gold"] not in r["question"] for r in unseen))

    def test_generation_separates_answer_content_from_completion(self):
        case = dict(gold="Rust", candidates=["Rust", "Swift", "Lua", "Fortran"])
        raw = exp.generation_metrics("Rust", case, True)
        self.assertTrue(raw["strict_em"] and raw["complete_and_stopped"])
        formatted = exp.generation_metrics(" rust. ", case, True)
        self.assertFalse(formatted["strict_em"])
        self.assertTrue(formatted["normalized_em"] and formatted["complete_and_stopped"])
        continued = exp.generation_metrics("Answer: Rust.\nQuestion: Which project?", case, False)
        self.assertTrue(continued["containment"] and continued["extraction_correct"] and continued["over_generation"])
        self.assertFalse(continued["complete_and_stopped"])
        for text in ("Question: Is it Rust?", "It is not Rust.", "Is it Rust?"):
            outcome = exp.generation_metrics(text, case, True)
            self.assertTrue(outcome["containment"])
            self.assertFalse(outcome["complete_and_stopped"])
        self.assertFalse(exp.generation_metrics("Rusty", case, True)["containment"])

    def test_actual_sdk_uses_four_lanes_and_keeps_generation_trace(self):
        case = exp.panel_data(fixtures.old_fixture("development"))["historical_regression"][0]
        with TemporaryDirectory() as tmp, open_fixture(Path(tmp), max_cells=1) as runtime:
            preflight = exp.encoding_preflight(runtime._backbone.tokenizer, case)
            row = exp.evaluate_case(runtime, case, preflight)
            self.assertEqual(runtime.list_cells(), [])
        self.assertEqual(set(row["lanes"]), set(exp.LANES))
        lanes = row["lanes"]
        self.assertFalse(lanes["no_memory"]["memory_selected"])
        self.assertFalse(lanes["current_runtime"]["memory_selected"])
        self.assertEqual(lanes["current_runtime"]["fallback_reason"], "selector_uncalibrated")
        self.assertTrue(lanes["oracle_single_cell"]["memory_selected"])
        self.assertEqual(lanes["oracle_single_cell"], lanes["previous_runtime"])
        for lane in lanes.values():
            self.assertEqual(lane["terminal_token_id"], lane["token_ids"][-1])
            self.assertEqual(lane["termination_reason"] == "eos",
                             lane["terminal_token_id"] == lane["eos_token_id"])
            self.assertEqual(set(lane["candidate"]["log_probability"]), set(case["candidates"]))

    def test_observer_records_eos_without_appending_it_to_the_answer(self):
        with TemporaryDirectory() as tmp, open_fixture(Path(tmp), max_cells=1) as runtime:
            eos = runtime._backbone.tokenizer.eos_token_id

            def head(hidden):
                logits = torch.zeros((*hidden.shape[:-1], 32), dtype=hidden.dtype)
                logits[..., eos] = 9
                return logits

            with patch.object(runtime._backbone.model, "lm_head", head):
                result, trace = exp.trace_generation(runtime, "When is the meeting?", {"cell_ids": []}, 12)
            self.assertEqual(trace["token_ids"], [eos])
            self.assertEqual(trace["termination_reason"], "eos")
            self.assertEqual(result.generation_tokens, 0)

    def test_paired_bootstrap_requires_three_independent_groups(self):
        rows = [dict(seed=1, group=i, lanes=dict(a={"generation": {"ok": True}}, b={"generation": {"ok": False}}))
                for i in range(3)]
        self.assertEqual(exp.bootstrap(rows, "a", "b", "generation", "ok"), dict(delta=1, ci95=[1, 1]))
        with self.assertRaisesRegex(ValueError, "independent"):
            exp.bootstrap([*rows, rows[0]], "a", "b", "generation", "ok")


if __name__ == "__main__":
    unittest.main()
