"""Frozen fixtures, blind routing and class verdict tests."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import unittest
from unittest.mock import patch

import torch

import associative_retrieval_002 as exp
from associative_retrieval_002_fixture import DatasetInvalid, audit, fixture_hashes, generate
from associative_retrieval_002_metrics import gates, summarize, verdict
from kaggle_associative_retrieval_002 import immutable_version
from test_multicell_developer_mvp import fixture_fusion, open_fixture


class FrozenFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.gold, cls.audit = exp.preflight_fixtures()

    def test_determinism_integrity_and_disjoint_ids(self):
        first = generate()
        self.assertEqual(first, (self.data, self.gold))
        self.assertEqual(fixture_hashes(*first), exp.FROZEN_HASHES)
        self.assertEqual([len(self.data[c]) for c in ("A", "B")], [60, 30])
        self.assertEqual(self.audit["unique_entities_and_keys"], 360)
        self.assertEqual(self.audit["unique_facts"], 450)
        self.assertEqual(self.audit["unique_queries"], 180)
        for group in self.data["B"]:
            ids = {match for fact in group["facts"].values() for match in exp.reference.USES.findall(fact)}
            for subject, key in ids:
                self.assertRegex(subject, r"^[a-z0-9]{3}(?:-[a-z0-9]{3}){2}$")
                self.assertRegex(key, r"^[a-z0-9]{3}(?:-[a-z0-9]{3}){2}$")

    def test_audit_rejects_duplicate_or_gold_in_runtime_payload(self):
        data = deepcopy(self.data)
        data["B"][1]["facts"] = data["B"][0]["facts"]
        with self.assertRaisesRegex(DatasetInvalid, "Repeated or incomplete"):
            audit(data, self.gold, {}, expected_hashes=fixture_hashes(data, self.gold))
        data = deepcopy(self.data)
        data["A"][0]["queries"][0]["gold_answer"] = "brown"
        with self.assertRaisesRegex(DatasetInvalid, "Unexpected runtime query"):
            audit(data, self.gold, {}, expected_hashes=fixture_hashes(data, self.gold))
        sample = data["A"][0]
        historical = {"old": [dict(seed=5, facts=sample["facts"])]}
        with self.assertRaisesRegex(DatasetInvalid, "Repeated or incomplete"):
            audit(self.data, self.gold, historical)

    def test_single_dual_exact_key_and_label_permutation(self):
        permutation = dict(zip(exp.LABELS, reversed(exp.LABELS), strict=True))
        for label in ("A", "B"):
            group = self.data[label][0]
            remapped = {permutation[k]: v for k, v in group["facts"].items()}
            for query in group["queries"]:
                ann = self.gold[query["query_id"]]
                expected = permutation[ann["expected_first"]]
                scores = {k: 5. if k == expected else 1. for k in exp.LABELS}
                outcome = exp.select_unguided(query["prompt"], scores, exp.reference.RelationIndex(remapped))
                self.assertEqual(set(outcome["proposed_selected"]), {permutation[k] for k in ann["gold_cell_set"]})
                self.assertEqual(outcome["extracted_association_key"], ann["gold_association_key"])

    def test_distinct_fallbacks_and_relation_types(self):
        group = self.data["B"][0]
        query = group["queries"][1]
        ann = self.gold[query["query_id"]]
        first, second, key = (ann[name] for name in ("expected_first", "expected_second", "gold_association_key"))
        foil = next(label for label in exp.LABELS if label not in (first, second))

        def select(facts, entry=first, prompt=query["prompt"]):
            scores = {label: 5. if label == entry else 1. for label in exp.LABELS}
            outcome = exp.select_unguided(prompt, scores, exp.reference.RelationIndex(facts))
            self.assertEqual(outcome["proposed_selected"], [entry])
            return outcome["association_status"]

        original = group["facts"]
        self.assertEqual(select(original, second), "key_missing")
        wrong_relation = dict(original, **{second: f"Relay {key} emits a gold signal in the evening report."})
        self.assertEqual(select(wrong_relation), "target_missing")
        duplicate = dict(original, **{foil: original[second]})
        self.assertEqual(select(duplicate), "target_ambiguous")
        alternate = dict(original, **{first: original[first] + " " + original[first].replace(key, key + "-other")})
        self.assertEqual(select(alternate), "key_ambiguous")
        self.assertEqual(select(original, prompt=query["prompt"].replace("morning", "evening")), "unsupported_relation")

    def test_both_selections_precede_candidates_and_annotations_and_leave_state_intact(self):
        source = self.data["A"][1]
        events = []

        class Query(dict):
            def __getitem__(self, key):
                if key != "prompt":
                    self.assert_blind_finished()
                return super().__getitem__(key)

            def assert_blind_finished(self):
                if events != ["rank", "rank"]:
                    raise AssertionError("The selector accessed candidates or query ID")

        class Annotations(dict):
            def __getitem__(self, key):
                if events != ["rank", "rank"]:
                    raise AssertionError("The selector accessed annotations")
                return super().__getitem__(key)

        def observe(reader, tokens, caches, config, gate=None, diagnostics=None, *, preview=False):
            hook = getattr(diagnostics, "shared_norm_by_cell", None)
            if hook:
                self.assertEqual((len(caches), config.mode, preview), (5, "hierarchical_equal", True))
                events.append("rank")
                for i in range(5):
                    hook(i, torch.tensor([[5. - i]]))
            return fixture_fusion(reader, tokens, caches, config, gate, diagnostics, preview=preview)

        expected_order = source["write_order"]
        group = dict(source, queries=[Query(q) for q in source["queries"]])
        with TemporaryDirectory() as tmp, open_fixture(Path(tmp)) as runtime:
            with (patch.object(exp.FusionReader, "step", observe),
                  patch.object(runtime, "write", wraps=runtime.write) as writes):
                rows = exp.run_group(runtime, group, Annotations(self.gold))
            self.assertEqual(runtime.list_cells(), [])
            self.assertEqual([call.args[1] for call in writes.call_args_list], [source["facts"][k] for k in expected_order])
        self.assertEqual([len(row["state_hashes"]) for row in rows], [5, 5])
        for row in rows:
            self.assertEqual(len(row["candidate_scores"]), 3)
            for lane in row["candidate_scores"].values():
                self.assertTrue(all(len(tokens) == 1 for tokens in lane["token_logp"].values()))

    def test_preflight_requires_single_token_candidates(self):
        with TemporaryDirectory() as tmp, open_fixture(Path(tmp)) as runtime:
            passed = exp.verify_tokenizer(runtime._backbone.tokenizer, self.data)
        self.assertEqual([passed[c]["queries"] for c in ("A", "B")], [120, 60])
        with patch.object(exp, "encode_query", return_value=([1, 2], 2)):
            with self.assertRaisesRegex(DatasetInvalid, "single-token"):
                exp.verify_tokenizer(None, self.data)

    def test_repeat_evaluation_is_rejected_before_ranking(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "holdout_rows.jsonl").write_text("previous\n", encoding="utf-8")
            with patch.object(exp, "run_group") as run:
                with self.assertRaises(FileExistsError):
                    exp.evaluate(out, None, self.data, self.gold)
                run.assert_not_called()


class GatesTest(unittest.TestCase):
    def test_bootstrap_uses_paired_groups_and_conditional_denominators(self):
        def row(group, kind, first_correct):
            dual = kind == "dual"
            gold = ["A", "B"] if dual else ["A"]
            selected = gold if first_correct else ["C"]
            return dict(query_type=kind, group_id=group, seed=804271, expected_first="A", expected_second="B",
                        entry_cell=selected[0], gold_cell_set=gold, gold_association_key="key" if dual else None,
                        extracted_association_key="key" if first_correct and dual else None, association_status="joined",
                        second_hop_cell="B" if first_correct and dual else None, baseline_selected=["A"],
                        proposed_selected=selected, oracle_selected=gold, candidate_scores={
                            lane: dict(candidate_correct=lane != "baseline" and first_correct, margin=.5)
                            for lane in ("baseline", "proposed", "oracle")})
        rows = [row(f"g{i}", kind, i != 0) for i in range(10) for kind in ("single", "dual")]
        metrics = summarize(rows, repeats=200)
        self.assertEqual(metrics["association"]["key_accuracy"]["denominator"], 9)
        self.assertEqual(metrics["association"]["second_hop_recall"]["successes"], 9)
        self.assertEqual(metrics["single"]["first_hop"]["ci95"], metrics["dual"]["first_hop"]["ci95"])
        self.assertEqual(metrics["miss"]["overall"]["proposed_cell"]["denominator"], 30)
        self.assertTrue(gates("A", metrics, same_ranking=True)["dual_first_hop"])
        metrics["dual"]["first_hop"]["numerator"] = 8
        self.assertFalse(gates("A", metrics, same_ranking=True)["dual_first_hop"])
        self.assertEqual([verdict(a, b) for a, b in ((True, True), (True, False), (False, True), (False, False))],
                         ["PASS", "PARTIAL_PASS", "FAIL", "FAIL"])

    def test_version_id_must_be_positive_and_agree_with_kaggle(self):
        self.assertEqual(immutable_version(None, "373123456")[0], "373123456")
        self.assertEqual(immutable_version("373123456", None)[0], "373123456")
        for supplied, environment in ((None, None), ("0", None), ("notebook-v7", None), ("373123456", "373123457")):
            with self.assertRaises(ValueError):
                immutable_version(supplied, environment)


if __name__ == "__main__":
    unittest.main()
