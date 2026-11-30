"""Contract tests for the opt-in natural-language reader on the SDK fixture."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from minicells_native import NativeRetrieval
from minicells_native.multicell_fusion import FusionReader
from minicells_native.native_memory import METHODS
from minicells_native.query import new_query_cache
from multicell_developer_mvp import cell_signature
import native_natural_memory as experiment
import kaggle_native_natural_memory as launcher
from native_natural_memory_fixture import audit, fixture, SEEDS
from test_multicell_developer_mvp import fixture_fusion, open_fixture


def observed_fusion(reader, tokens, caches, config, gate=None, diagnostics=None, *, preview=False):
    context = getattr(diagnostics, "layer_context", None)
    hidden = torch.full((1, len(tokens), 3), float(len(caches)))
    if context:
        hidden = context(0, hidden)
    observe = getattr(diagnostics, "shared_norm_by_cell", None)
    if observe:
        for pos, cache in enumerate(caches):
            existing = len(cache.layers)
            observe(pos, hidden + (len(caches) - pos) + existing)
    return fixture_fusion(reader, tokens, caches, config, gate, diagnostics, preview=preview)


class NativeNaturalMemoryTest(unittest.TestCase):
    def test_split_families_entities_and_prompt_isolation(self):
        data = {name: fixture(name) for name in SEEDS}
        audit(data)
        self.assertEqual([len(data[name]) for name in SEEDS], [12, 18, 30])
        self.assertEqual(data["development"], fixture("development"))

    def test_three_paths_share_first_hop_query_and_candidate_entry_points(self):
        group = fixture("development")[0]
        with (TemporaryDirectory() as tmp, open_fixture(Path(tmp), max_cells=5) as runtime,
              patch.object(FusionReader, "step", observed_fusion)):
            slots, _ = experiment.write_group(runtime, group)
            snapshot = cell_signature(runtime)
            prompt = group["queries"][1]["prompt"]
            rankings = []
            for name in METHODS:
                config = NativeRetrieval(name, max_hops=1 if name == "shared_norm" else 2)
                routes = runtime.retrieve_memory(prompt, retrieval=config)
                rankings.append(routes["first_hop_ranking"])
                self.assertEqual(routes["hop_count"], config.max_hops)
                answer = runtime.query(prompt, retrieval=config, max_new_tokens=2)
                candidate = runtime.score_candidates(prompt, ["gold", "gray"], retrieval=config)
                self.assertEqual(answer.selected_cells, candidate.selected_cells)
                self.assertEqual(answer.selected_cells, routes["selected_cells"])
                self.assertIn("eos_terminated", answer.diagnostics)
                self.assertEqual(answer.diagnostics["scoring_method"], "shared_read_output_norm")
            self.assertTrue(all(value == rankings[0] for value in rankings))
            self.assertEqual(snapshot, cell_signature(runtime))
            self.assertEqual(len(slots), 5)

    def test_continuation_carries_only_entry_working_state(self):
        group = fixture("training")[0]
        with TemporaryDirectory() as tmp, open_fixture(Path(tmp), max_cells=5) as runtime:
            experiment.write_group(runtime, group)
            seen = []

            def trace(reader, tokens, caches, config, **options):
                seen.append((len(tokens), [len(cache.layers) for cache in caches]))
                return observed_fusion(reader, tokens, caches, config, **options)

            with patch.object(FusionReader, "step", trace):
                retrieved = runtime.retrieve_memory(group["queries"][1]["prompt"],
                    retrieval=NativeRetrieval("recurrent_continuation", max_hops=2))
            self.assertEqual([len(states) for _, states in seen], [5, 1, 5])
            # Restored Cells already have banks. Only the anchor cache's cursor advances.
            self.assertEqual(len(retrieved["second_hop_scores"]), 4)
            with patch.object(FusionReader, "step", observed_fusion):
                with self.assertRaisesRegex(ValueError, "budget"):
                    runtime.retrieve_memory(group["queries"][1]["prompt"], retrieval=NativeRetrieval(max_query_compute=1))
                capped = runtime.retrieve_memory(group["queries"][1]["prompt"],
                    retrieval=NativeRetrieval("joint_rerank", max_hops=2, min_second_hop_margin=100.))
            self.assertEqual(capped["hop_count"], 1)
            self.assertEqual(len(capped["second_hop_ranking"]), 4)

    def test_text_only_append_fork_export_import_preserve_rankings(self):
        group = fixture("training")[0]
        with TemporaryDirectory() as tmp, patch.object(FusionReader, "step", observed_fusion):
            root = Path(tmp)
            with open_fixture(root / "origin", max_cells=6) as runtime:
                with patch.object(FusionReader, "step", observed_fusion):
                    slots, _ = experiment.write_group(runtime, group)
                    original = runtime.get_cell(slots["A"])
                    fork = runtime.fork_cell(original.id)
                    changed = runtime.write(fork.id, "A note for the fork.")
                    self.assertEqual(runtime.get_cell(original.id).state_hash, original.state_hash)
                    self.assertGreater(changed.revision, fork.revision)
                    runtime.delete_cell(fork.id)
                    runtime.export_bundle(root / "all.zip")
                    proof = experiment.restore_proof(runtime, group["queries"][1]["prompt"])
            with (open_fixture(root / "restored", max_cells=5) as runtime,
                  patch.object(FusionReader, "step", observed_fusion)):
                runtime.import_bundle(root / "all.zip")
                self.assertEqual(experiment.restore_proof(runtime, group["queries"][1]["prompt"]), proof)


class NativeMemoryPublicationTest(unittest.TestCase):
    def test_stage_and_recovery_exclude_checkpoint_and_undeclared_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "saved"
            out.mkdir()
            source, version = "a" * 40, "375815375"
            decision = dict(format=launcher.FORMAT, engineering_status="PASS", holdout_status="NOT_EVALUATED",
                            source_commit=source, script_version_id=version,
                            publication_branch=f"kaggle/{launcher.NAME}-001122aabbcc")
            for name in launcher.REQUIRED - {"manifest.json"}:
                (out / name).write_text("{}\n", encoding="utf-8")
            for name in ("decision.json", "result.json"):
                launcher.write(out / name, decision)
            for split, size in (("training", 24), ("development", 36)):
                text = "\n".join(json.dumps(dict(group=i // 2, kind=("single", "dual")[i % 2])) for i in range(size))
                (out / f"{split}_rows.jsonl").write_text(text + "\n", encoding="utf-8")
            for name in ("restore.bundle", "unexpected.txt"):
                (out / name).write_bytes(b"local-only")
            (out / "registry").mkdir()
            original = out / "manifest.json"
            launcher.write(original, dict(source_commit=source, script_version_id=version, artifacts_sha256={
                path.name: launcher.digest(path) for path in out.iterdir() if path.is_file()}))
            self.assertEqual(launcher.verify_saved_run(out, source, version), decision)
            staged = root / "published"
            hashes, manifest = launcher.stage_artifacts(
                out, staged, source_commit=source, script_version=version, original_manifest=original)
            self.assertEqual(set(hashes), launcher.REQUIRED - {"manifest.json"})
            self.assertEqual({p.name for p in staged.iterdir()}, launcher.REQUIRED)
            self.assertEqual(json.loads(manifest.read_bytes())["recovered_from_manifest_sha256"], launcher.digest(original))
            (out / "metrics.json").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                launcher.verify_saved_run(out, source, version)


if __name__ == "__main__":
    unittest.main()
