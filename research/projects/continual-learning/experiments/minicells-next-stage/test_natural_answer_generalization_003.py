"""Contract coverage for frozen NAG003 inference and publication inputs."""
from collections import Counter
import json
import sys
from hashlib import sha256
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from zipfile import ZipFile

import torch

import natural_answer_generalization_003 as exp
import natural_answer_generalization_003_fixture as fixtures
import kaggle_natural_answer_generalization_003 as launch
from test_multicell_developer_mvp import open_fixture


class NAG003Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels, cls.manifest = fixtures.load_frozen()
        cls.case = cls.panels["independent_holdout"][0]

    def test_frozen_and_independent(self):
        old, new = (self.panels[key] for key in fixtures.SPLITS)
        self.assertEqual(len(old), 84)
        self.assertEqual(len(new), 84)
        self.assertEqual(Counter(r["kind"] for r in new), dict.fromkeys(fixtures.KINDS, 21))
        for key in ("id", "group", "subject", "question", "text", "gold"):
            self.assertFalse({r[key] for r in old} & {r[key] for r in new})
        picked = set(self.manifest["restart_ids"])
        self.assertEqual(Counter(r["kind"] for r in new if r["id"] in picked), dict.fromkeys(fixtures.KINDS, 6))
        shards = [r["id"] for i in range(exp.SHARD_COUNT) for r in exp.shard_cases(new, i)]
        self.assertCountEqual(shards, [r["id"] for r in new])
        self.assertEqual(launch.SHARDS, exp.SHARD_COUNT)

    def test_deterministic_answer_scoring(self):
        case = dict(question="What is the final quantity?", gold="11", aliases=["eleven"],
                    candidates=["11", "14", "16", "19"])
        score = exp.answer_metrics("The final quantity is eleven.", case, True)
        self.assertTrue(score["complete_and_stopped"])
        self.assertEqual(score["extracted_answer"], "eleven")
        continued = exp.answer_metrics("The final quantity is 11.\nQuestion: Where?", case, False)
        self.assertTrue(continued["extraction_correct"] and continued["over_generation"] and continued["question_echo"])
        self.assertFalse(continued["answer_correct_and_terminated"])
        for text in ("It is not 11.", "Is it 11?", "Question: Is it 11?\nAnswer: 11.", "It is 14. Then 11."):
            self.assertFalse(exp.answer_metrics(text, case, True)["extraction_correct"], text)
        echo = "What is the final quantity?\nAnswer: 11."
        self.assertTrue(exp.answer_metrics(echo, case, True)["question_echo"])
        self.assertFalse(exp.answer_metrics(echo, case, True)["extraction_correct"])

    def oracle_fixture(self, runtime):
        # Distinct plausible labels are all one token on the stateful CPU fixture.
        case = dict(self.case, text="Ada writes blue.", question="What did Ada write?",
                    candidates=["blue", "red", "green", "white"], gold="blue")
        eos = runtime._backbone.tokenizer.eos_token_id

        def head(hidden):
            logits = torch.zeros((*hidden.shape[:-1], 32), dtype=hidden.dtype)
            logits[..., eos] = 9
            return logits

        return case, head, eos

    def test_four_lanes_use_real_sdk_and_matched_scores(self):
        with TemporaryDirectory() as tmp, open_fixture(Path(tmp), max_cells=1) as runtime:
            case, head, eos = self.oracle_fixture(runtime)
            with patch.object(runtime._backbone.model, "lm_head", head):
                row = exp.run_lanes(runtime, case)
            self.assertEqual(runtime.list_cells(), [])
        lanes = row["lanes"]
        self.assertEqual(set(lanes), set(exp.LANES))
        self.assertEqual(lanes["base"]["read_cell_count"], 0)
        self.assertEqual(lanes["text_oracle"]["read_cell_count"], 0)
        self.assertNotEqual(lanes["base"]["prompt_token_ids"], lanes["text_oracle"]["prompt_token_ids"])
        self.assertEqual(lanes["cell_oracle"]["selected_cell_ids"], [row["cell_id"]])
        self.assertEqual(lanes["cell_oracle"]["cell_state_hash"], row["state"]["state_hash"])
        self.assertEqual(lanes["cell_auto"]["fallback_reason"], "selector_uncalibrated")
        for name, lane in lanes.items():
            self.assertEqual(lane["token_ids"], [eos], name)
            self.assertEqual(lane["termination_reason"], "eos")
            self.assertEqual(lane["prompt_token_ids"], lane["candidate_prompt_token_ids"])
            self.assertEqual(lane["selected_cell_ids"], lane["candidate_selected_cell_ids"])
            self.assertEqual(set(lane["candidate"]["token_log_probability"]), set(case["candidates"]))

    def test_96_192_prefix_and_budget_with_actual_observer(self):
        with TemporaryDirectory() as tmp, open_fixture(Path(tmp), max_cells=1) as runtime:
            case, _, eos = self.oracle_fixture(runtime)
            token = (eos + 1) % 32

            def head(hidden):
                logits = torch.zeros((*hidden.shape[:-1], 32), dtype=hidden.dtype)
                logits[..., token] = 9
                return logits

            with patch.object(runtime._backbone.model, "lm_head", head):
                row = exp.observe(runtime, case, "base", None)
        self.assertEqual(row["generated_token_count"], 96)
        self.assertEqual(row["extended"]["generated_token_count"], 192)
        self.assertTrue(row["extended"]["prefix_consistent"])
        self.assertEqual(row["extended"]["termination_reason"], "MAX_TOKEN_LIMIT_REACHED")
        self.assertIsNone(row["extended"]["eos_window"])

    def test_restart_import_matches_original_state_and_configuration(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "check.cell"
            with open_fixture(root / "original", max_cells=1) as runtime:
                case, head, _ = self.oracle_fixture(runtime)
                with patch.object(runtime._backbone.model, "lm_head", head):
                    first = exp.run_lanes(runtime, case, bundle=bundle)
            with open_fixture(root / "restored", max_cells=1) as runtime:
                with patch.object(runtime._backbone.model, "lm_head", head):
                    second = exp.run_lanes(runtime, case, restored=bundle)
            with self.assertRaisesRegex(RuntimeError, "fresh process"):
                exp.restart_compare(first, second)
            for row in (first, second):
                row.update(fingerprints={"model": "same"}, runtime={"seed": 1})
            second["pid"] += 1
            pair = exp.restart_compare(first, second)
            self.assertTrue(pair["same_state"] and pair["same_environment"])
            self.assertTrue(all(block["tokens_equal"] for block in pair["lanes"].values()))
            second["bundle_sha256"] = "bad"
            with self.assertRaisesRegex(RuntimeError, "bundle bytes"):
                exp.restart_compare(first, second)

    def test_bootstrap_and_independent_gate_decisions(self):
        entries = {lane: {"generation": dict(extraction_correct=1.0, complete_and_stopped=0.0,
                                             question_echo=0.0, repetition=0.0),
                          "selection_status": {"selector_uncalibrated": 2}, "correct_cell_selected": 0}
                   for lane in exp.LANES}
        paired = {f"{a}_minus_{b}": {"extraction_correct": {"ci95": [0.20, 1.0]}}
                  for a, b in exp.PAIRS}
        metrics = dict(n=2, lanes=entries, paired=paired, text_oracle_extraction_ci95=[.80, 1.])
        gates = exp.evaluate_decisions(metrics, True)
        self.assertEqual(gates["native_state_transfer"], "PASS")
        self.assertTrue(gates["content_pass_generation_fail"])
        self.assertEqual(gates["automatic_utilization"], "NOT_EVALUABLE_SELECTOR_UNCALIBRATED")
        row = dict(seed=1, group="test", lanes={"a": {"generation": {"k": 1}}, "b": {"generation": {"k": 0}}})
        self.assertEqual(exp.bootstrap([row], "a", "b", "generation", "k")["ci95"], [1, 1])
        with self.assertRaises(ValueError):
            exp.bootstrap([row, row], "a", "b", "generation", "k")

    def test_collect_all_frozen_shards_in_fixture_order(self):
        evidence = {f"panels/{name}.jsonl": (fixtures.FIXTURES / f"{name}.jsonl").read_bytes()
                    for name in fixtures.SPLITS}
        evidence.update({
            "dataset_manifest.json": (fixtures.FIXTURES / "dataset_manifest.json").read_bytes(),
            "generation_protocol.json": b"{}",
            "tokenizer_preflight.json": b"{}",
            "environment.json": b"{}",
            "source_comparison.json": b"{}",
        })

        def recover(_repo, _source, index, _record):
            history, holdout = (exp.shard_cases(self.panels[s], index) for s in fixtures.SPLITS)
            restart = [case for case in holdout if case["id"] in self.manifest["restart_ids"]]
            return {**evidence, **dict(zip(launch.ROWS, map(fixtures.jsonl_bytes, (history, holdout, restart)),
                                          strict=True))}, {"index": index}

        with TemporaryDirectory() as tmp, patch.object(launch, "recover_shard", side_effect=recover):
            root = Path(tmp)
            launch.collect(None, root, "source", dict.fromkeys(range(exp.SHARD_COUNT)))
            actual = exp.read_rows(root / launch.ROWS[1])
            self.assertEqual(actual, self.panels[fixtures.SPLITS[1]])
            self.assertEqual(len(exp.read_rows(root / launch.ROWS[2])), 24)
            self.assertEqual(len(json.loads((root / "shard_receipts.json").read_bytes())), exp.SHARD_COUNT)

    def test_launcher_dispatches_shard_then_aggregate(self):
        source = "a" * 40
        dispatched = []

        def run_logged(args, log, *, env, cwd, timeout):
            self.assertGreater(timeout, 0)
            log.write_text("fixture")
            if "wheel" in args:
                (cwd / "minicells_native_sdk-0.1.0-fixture.whl").touch()
            if any(part.endswith(launch.MODULE) for part in args):
                out = log.parent
                dispatched.append((args, cwd, env))
                (out / "decision.json").write_text(json.dumps({"status": "fixture"}))

        publisher = MagicMock()
        initial = {i: () for i in range(launch.SHARDS - 1)}
        complete = {**initial, launch.SHARDS - 1: ()}
        with (TemporaryDirectory() as tmp,
              patch.object(launch, "checked_source", return_value="tree"),
              patch.object(launch, "digest", return_value="hash"),
              patch.object(launch, "version", return_value="fixture"),
              patch.object(launch, "t4_properties", return_value={"gpu_uuid": "GPU-fixture"}),
              patch.object(launch, "run"),
              patch.object(launch, "run_and_log", side_effect=run_logged),
              patch.object(launch, "completed_refs", side_effect=[(initial, None), (complete, None)]),
              patch.object(launch, "collect") as collect,
              patch.object(launch, "publish") as publish,
              patch.object(sys, "path", sys.path.copy()),
              patch.dict(sys.modules, {"scripts.research.publish_experiment_results": publisher})):
            launch.main(["--source-commit", source], work=Path(tmp))
        self.assertEqual(publish.call_count, 2)
        collect.assert_called_once()
        self.assertEqual(len(dispatched), 2)
        shard, final = dispatched
        self.assertEqual(shard[0][-2:], ["--shard", str(launch.SHARDS - 1)])
        self.assertEqual(shard[2]["CUDA_VISIBLE_DEVICES"], "GPU-fixture")
        self.assertEqual(final[0][-1], "--aggregate-only")
        for args, cwd, _ in dispatched:
            self.assertEqual(Path(args[2]), cwd / launch.ROOT / launch.MODULE)

    def test_publication_rows_survive_repository_ignore_rule(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / ".gitignore").write_text("results/\n")
            for logical in launch.ROWS:
                remote = root / "artifacts" / "shard" / launch.published_name(logical)
                remote.parent.mkdir(parents=True, exist_ok=True)
                remote.write_text("{}\n")
                ignored = root / "artifacts" / "shard" / logical
                ignored.parent.mkdir(parents=True, exist_ok=True)
                ignored.write_text("{}\n")
            subprocess.run(["git", "add", "--", "artifacts"], cwd=root, check=True)
            staged = subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
        self.assertCountEqual(staged, ["artifacts/shard/" + launch.published_name(r) for r in launch.ROWS])

    def test_recover_original_zip_validates_all_evidence(self):
        source = "a" * 40
        decision = json.dumps({"status": "SHARD_COMPLETE", "shard": 0, "source_commit": source}).encode()
        files = dict.fromkeys(launch.EVIDENCE, b"raw fixture")
        files.update({"decision.json": decision, "result.json": decision})
        manifest = json.dumps({"source_commit": source, "publication_branch": "kaggle/" + launch.INCOMPLETE_LABEL,
                                "artifacts_sha256": {k: sha256(v).hexdigest() for k, v in files.items()}}).encode()
        with TemporaryDirectory() as tmp, patch.object(launch, "ORIGINAL_MANIFEST_SHA", sha256(manifest).hexdigest()):
            root = Path(tmp)
            archive = root / "test.zip"
            prefix = launch.INCOMPLETE_LABEL + "/"
            for corrupt in (False, True):
                with ZipFile(archive, "w") as saved:
                    saved.writestr(prefix + "manifest.json", manifest)
                    for name, raw in files.items():
                        saved.writestr(prefix + name, b"changed" if corrupt and name == launch.ROWS[2] else raw)
                if corrupt:
                    with self.assertRaisesRegex(RuntimeError, "Saved shard evidence differs"):
                        launch.unpack_original(archive, root / "corrupt", source)
                else:
                    recovered = launch.unpack_original(archive, root / "saved", source)
                    self.assertEqual(recovered["shard"], 0)
                    self.assertEqual((root / "saved" / launch.ROWS[2]).read_bytes(), files[launch.ROWS[2]])

    def test_published_shard_discovery_rejects_duplicates_and_failed_attempts(self):
        stem = "minicells-natural-answer-generalization-003-example"
        prefix = "refs/heads/kaggle/" + stem + "-"
        ok = f"sha\t{prefix}s0-0123456789ab\n"
        failed = f"sha\t{prefix}s1-0123456789ab-failed\n"
        incomplete = f"sha\trefs/heads/kaggle/{launch.INCOMPLETE_LABEL}\n"
        with patch.object(launch, "git_output", return_value=failed + incomplete + ok):
            shards, final = launch.completed_refs(None, stem)
        self.assertEqual(list(shards), [0])
        self.assertIsNone(final)
        with patch.object(launch, "git_output", return_value=ok + ok):
            with self.assertRaisesRegex(RuntimeError, "Multiple"):
                launch.completed_refs(None, stem)


if __name__ == "__main__":
    unittest.main()
