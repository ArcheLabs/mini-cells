"""Contract tests for MCE001 design, native read paths, timing and audit."""
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from minicells_native.multicell_fusion import FusionReader

import kaggle_mce001 as launcher
import mce001 as exp
from mce001_dataset import KINDS, documents, load
from mce001_metrics import apply_audit, audit_queue, interval, output_metrics
from test_multicell_developer_mvp import fixture_fusion, open_fixture


def fixture_with_shared(reader, tokens, caches, config, gate=None, diagnostics=None, *, preview=False):
    callback = getattr(diagnostics, "shared_norm_by_cell", None)
    if callback:
        for slot, cache in enumerate(caches):
            value = cache.layers[0]["recurrent_state"][0] if cache.layers else torch.ones(1)
            callback(slot, value.unsqueeze(0))
    return fixture_fusion(reader, tokens, caches, config, gate, diagnostics, preview=preview)


class MCETest(unittest.TestCase):
    def test_frozen_design_disjoint_balanced_and_exhaustive(self):
        panels = {}
        for mode, count, restore, dual, facts in (("fast", 16, 8, 16, 16), ("full", 84, 48, 48, 24)):
            rows, source, manifest = load(mode)
            panels[mode] = set(r["original_text"] for r in rows)
            self.assertEqual((len(rows), len(source)), (count, facts))
            self.assertEqual(sum(r["restore"] for r in rows), restore)
            self.assertEqual(sum(r["dual"] for r in rows), dual)
            self.assertEqual(len(exp.pilot_ids(rows)), 8)
            self.assertEqual(set(Counter(r["fact_id"] for r in rows).values()), {1} if mode == "fast" else {3, 4})
            self.assertEqual(sum(len(part) for part in exp.assignments(rows)), count)
            self.assertTrue(all(len({r["target_cell"] for r in rows if r["fact_id"] == f["fact_id"]}) == 1
                                for f in source))
            docs = documents(source)
            for fact in source:
                self.assertIn(fact["text"], docs["single"])
                self.assertIn(fact["text"], docs[fact["target_cell"]])
                other = "cell-b" if fact["target_cell"] == "cell-a" else "cell-a"
                self.assertNotIn(fact["text"], docs[other])
            self.assertEqual(len(manifest["dataset_sha256"]), 64)
            self.assertTrue(all(not any(x in r["question"] for x in
                                       (*r["candidates"], "cell-a", "cell-b")) for r in rows))
        self.assertFalse(panels["fast"] & panels["full"])

    def test_markup_negation_and_human_audit_keep_official_rows(self):
        case = dict(id="q", fact_id="f", kind=KINDS[0], question="Which language?",
                    gold="Ruby", aliases=[], candidates=["Ruby", "Java", "Go", "Python"])
        self.assertTrue(output_metrics("\n\n*\n\n*The language is Ruby.", case, False)["extraction_correct"])
        self.assertTrue(output_metrics("The language is not Ruby.", case, True)["contradiction"])
        self.assertTrue(output_metrics("Ruby or Java.", case, False)["multiple_candidates"])
        text = "The choice is unknown. Ruby is listed."
        generation = output_metrics(text, case, False)
        candidate = dict(candidate_top1=True, gold_log_probability=-1, candidate_nll=1)
        rows = [dict(case, lanes={"base": dict(text=text, generation=generation, candidate=candidate)})]
        queue = audit_queue(rows)
        self.assertEqual(queue[0]["reason"], "gold_contained_extraction_failed")
        self.assertEqual(apply_audit(rows, queue, [])["status"], "PENDING_HUMAN_REVIEW")
        result = apply_audit(rows, queue, [dict(key="q/base", reviewer="human", category="extractor_miss",
                                               correct=True, reason="review fixture")])
        self.assertEqual(result["statistics"]["lanes"]["base"]["extraction_correct"], 1)
        self.assertFalse(rows[0]["lanes"]["base"]["generation"]["extraction_correct"])

    def test_paired_bootstrap_clusters_repeated_phrasings(self):
        def metrics(ok):
            return {"generation": {"extraction_correct": ok}}
        rows = [dict(fact_id=fact, lanes=dict(left=metrics(1), right=metrics(0))) for fact in ("a", "a", "b")]
        result = interval(rows, "extraction_correct", "left", "right")
        self.assertEqual(result, dict(n=3, facts=2, delta=1, ci95=[1, 1]))

    def test_matched_native_lanes_and_restored_bank(self):
        case = dict(id="one", group="one", text="Ada writes blue.", question="What did Ada write?",
                    candidates=["blue", "red", "green", "white"], gold="blue", aliases=[])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, receipt = root / "bank.zip", root / "bank.json"
            with open_fixture(root / "a", max_cells=2) as runtime, patch.object(FusionReader, "step", fixture_with_shared):
                head_eos = runtime._backbone.tokenizer.eos_token_id
                def stop(hidden):
                    logits = torch.zeros((*hidden.shape[:-1], 32), dtype=hidden.dtype)
                    logits[..., head_eos] = 9
                    return logits
                with patch.object(runtime._backbone.model, "lm_head", stop):
                    base = exp.execute_lane(runtime, case, "base")
                    text = exp.execute_lane(runtime, case, "text_oracle")
                    ids, _ = exp.open_bank(runtime, path, "write", {"cell-a": "blue", "cell-b": "red"}, receipt)
                    before = exp.cell_signature(runtime)
                    single = exp.execute_lane(runtime, case, "cell_oracle", ids["cell-a"])
                    oracle = exp.execute_lane(runtime, case, "cell_oracle_2cell", ids["cell-a"])
                    auto = exp.execute_lane(runtime, case, "cell_auto_2cell", ids["cell-a"])
                    self.assertEqual(before, exp.cell_signature(runtime))
                    self.assertEqual(base["read_cell_count"], 0)
                    self.assertEqual(text["read_cell_count"], 0)
                    self.assertNotEqual(base["prompt_token_ids"], text["prompt_token_ids"])
                    self.assertEqual(single["selected_cell_ids"], oracle["selected_cell_ids"])
                    self.assertEqual(auto["retrieval"]["method"], "shared_norm")
                    self.assertEqual(len(auto["retrieval"]["first_hop_scores"]), 2)
                    other = ids["cell-a"] if auto["selected_cell_ids"] == [ids["cell-b"]] else ids["cell-b"]
                    self.assertFalse(exp.execute_lane(runtime, case, "cell_auto_2cell", other)["routing_correct"])
            with open_fixture(root / "b", max_cells=2) as runtime, patch.object(FusionReader, "step", fixture_with_shared):
                ids2, _ = exp.open_bank(runtime, path, "read", {}, receipt)
                self.assertEqual(ids, ids2)
                with patch.object(runtime._backbone.model, "lm_head", stop):
                    restored = exp.execute_lane(runtime, case, "cell_restored", ids2["cell-a"])
                self.assertEqual(single["token_ids"], restored["token_ids"])
                self.assertEqual(single["candidate"], restored["candidate"])

    def test_resume_requires_exact_identity_and_uses_only_checkpoint_evidence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "initial"
            source.mkdir()
            manifest = {"source_commit": "one", "mode": "fast"}
            (source / "binding.json").write_text(json.dumps(manifest))
            (source / "mce001-fast-0-00-direct_recall-a.json").write_text("{}")
            (source / "unrelated.txt").write_text("ignored")
            result = root / "resume"
            launcher.restore_checkpoint(result, source, manifest)
            self.assertTrue((result / "mce001-fast-0-00-direct_recall-a.json").exists())
            self.assertFalse((result / "unrelated.txt").exists())
            with self.assertRaisesRegex(ValueError, "another frozen protocol"):
                launcher.restore_checkpoint(root / "bad", source, {"source_commit": "two"})

    def test_missing_or_duplicate_checkpoint_rejected(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "checkpoint observations"):
                exp.gather(Path(tmp), "fast", {"source_commit": "one"})
