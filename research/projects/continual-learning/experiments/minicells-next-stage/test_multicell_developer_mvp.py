"""Exercise the MVP contract with a stateful CPU fixture and the native fusion wrapper."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zipfile
from contextlib import contextmanager
from unittest.mock import patch

import torch

from minicells_native import MiniCells
from minicells_native.backend import fused_attention
from minicells_native.errors import CellArchiveCorruptedError, CellWriteError, IncompatibleModelError
from minicells_native.selection import calibrate, select_ranked
from minicells_native.multicell_fusion import CellReadResult, FusionConfig, FusionReader, fuse
from minicells_native.residual_diagnostic import JointResidual, relative_residual
from multicell_developer_mvp import retrieval_metrics
from test_full_state import FixtureCache
from test_next_stage import TinyBackbone


class ProductBackbone(TinyBackbone):
    cache_type = FixtureCache
    runtime_dtype = torch.float16
    portable_conv_shapes = (((2, 1, 4), (1, 1, 4)),) * 3

    def __init__(self):
        super().__init__()
        self.calls = []

    def step(self, ids, caches, weights, *, shared_observer=None, fusion_measure=None):
        entry = []
        scope = fusion_measure() if fusion_measure else None
        for cache in caches:
            layers = cache.layers
            old = layers[0]["recurrent_state"][0] if layers else torch.zeros(self.recurrent_shape)
            previous = layers[0]["conv_state"][0][0] if layers else None
            entry.append((float(old.flatten()[0]), cache.position, previous is None))
            updated = old + sum(ids)
            conv = tuple([torch.ones((2, 1, 4), dtype=self.runtime_dtype),
                          torch.ones((1, 1, 4), dtype=self.runtime_dtype)] for _ in range(3))
            cache.layers = [dict(recurrent_state=[updated, updated.clone()], conv_state=conv,
                                 attn_state=None, ffn_state=None)]
            cache.position += len(ids)
            if shared_observer:
                shared_observer(updated)
        self.calls.append((entry, tuple(weights), shared_observer is not None))
        if scope:
            with scope:
                pass
        return torch.arange(256, dtype=torch.float32).repeat(1, len(ids), 1)


def fixture_fusion(reader, tokens, caches, config, gate=None, diagnostics=None, *, preview=False):
    assert preview and config.mode == "hierarchical_equal"
    backbone = reader.backbone
    scoring = getattr(diagnostics, "residual", None)
    if scoring:
        values = [float(cache.layers[0]["recurrent_state"][0].flatten()[0]) if cache.layers else 0
                  for cache in caches]
        scoring.layers.append(torch.tensor([1 / (1 + value) for value in values]))
    weights = config.cell_weights or [1 / len(caches)] * len(caches)
    measure = (lambda: diagnostics.measure("fusion_seconds", "cpu")) if diagnostics and not scoring else None
    hidden = backbone.step(tokens, caches, weights, fusion_measure=measure)
    prior = backbone.calls[-1]
    backbone.calls[-1] = (*prior[:2], bool(scoring))
    return hidden


@contextmanager
def open_fixture(path, **options):
    with (patch.object(FusionReader, "step", fixture_fusion),
          MiniCells._from_backbone(ProductBackbone(), path, developer_mvp=True, **options) as runtime):
        yield runtime


def child(root):
    with open_fixture(root / "fresh") as mc:
        cells = mc.import_bundle(root / "all.zip")
        result = mc.query("query", cell_ids=[cell.id for cell in cells], max_new_tokens=1)
        (root / "receipt.json").write_text(json.dumps(dict(
            pid=os.getpid(), hashes={cell.id: cell.state_hash for cell in cells}, output=result.text)))


class DeveloperMVPTest(unittest.TestCase):
    def test_document_boundaries_resume_and_cross_process_collection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with open_fixture(root / "original") as mc:
                a, b, c = [mc.create_cell(name) for name in "ABC"]
                self.assertEqual(len({cell.id for cell in (a, b, c)}), 3)
                self.assertEqual(a.state_schema_version, 2)
                mc.write(a.id, "first document", chunk_size=1)
                self.assertEqual(mc._backbone.calls[-2][0][0][1:], (0, True))
                self.assertEqual(mc._backbone.calls[-1][0][0][1:], (1, False))
                self.assertEqual(mc.get_cell(b.id).state_hash, b.state_hash)
                self.assertEqual(mc.get_cell(c.id).state_hash, c.state_hash)
                doc = "second independent document"
                cancellation = iter([False, True])
                self.assertIsNone(mc.write(a.id, doc, chunk_size=1, cancelled=lambda: next(cancellation)))
                self.assertEqual(mc.get_cell(a.id).revision, 1)
                self.assertEqual(mc._backbone.calls[-1][0][0][1:], (0, True))
                written = mc.write(a.id, doc, chunk_size=1, expected_revision=1)
                self.assertEqual(mc._backbone.calls[-2][0][0][1:], (1, False))
                self.assertEqual(written.write_diagnostics["new_revision"], 2)
                with self.assertRaises(CellWriteError):
                    mc.write(a.id, doc, expected_revision=1)
                fork = mc.clone_cell(a.id, "branch")
                self.assertEqual((fork.parent_cell_id, fork.state_hash), (a.id, written.state_hash))
                mc.write(fork.id, "fork only")
                self.assertEqual(mc.get_cell(a.id).state_hash, written.state_hash)
                mc.delete_cell(fork.id)
                self.assertEqual(mc.get_cell(c.id).state_hash, c.state_hash)
                mc.write(b.id, "second Cell")
                mc.write(c.id, "third Cell")
                hashes = {cell.id: cell.state_hash for cell in mc.list_cells()}
                mc.export_bundle(root / "all.zip")
                with zipfile.ZipFile(root / "all.zip") as f:
                    manifest = json.loads(f.read("manifest.json"))
                self.assertEqual(manifest["model_fingerprint"], a.model_fingerprint)
                self.assertEqual({v["cell_id"]: v["state_hash"] for v in manifest["cells"]}, hashes)
                reference = mc.query("query", cell_ids=list(hashes), max_new_tokens=1)
            subprocess.run([sys.executable, __file__, tmp], check=True, timeout=60)
            saved = json.loads((root / "receipt.json").read_text())
            self.assertNotEqual(saved["pid"], os.getpid())
            self.assertEqual(saved["hashes"], hashes)
            self.assertEqual(saved["output"], reference.text)

    def test_two_pass_selection_empty_list_and_weight_order(self):
        with TemporaryDirectory() as tmp, open_fixture(tmp) as mc:
            cells = [mc.write(mc.create_cell(name).id, name * writes)
                     for name, writes in zip("abc", [2, 5, 8], strict=True)]
            ids = [cell.id for cell in cells]
            hashes = {cell.id: cell.state_hash for cell in cells}
            mc._backbone.calls.clear()
            closed = mc.query("query", max_new_tokens=1)
            self.assertEqual(set(closed.cell_scores), set(ids))
            self.assertEqual(closed.fallback_reason, "selector_uncalibrated")
            self.assertEqual(closed.selected_cells, [])
            self.assertFalse(closed.no_match)
            standalone = mc.query("query", cell_ids=[], max_new_tokens=1)
            self.assertEqual(standalone.fallback_reason, "explicit_no_cells")
            self.assertEqual(standalone.response, closed.response)
            scores = closed.cell_scores
            artifact = calibrate([dict(scores=scores, relevant=ids[-2:]),
                                  dict(scores=dict.fromkeys(ids, -1), relevant=[])],
                                 mc._backbone.identity, 2, development_id="cpu-dev")
            self.assertEqual(mc.configure_selector(artifact), "calibrated")
            mc._backbone.calls.clear()
            result = mc.query("query", max_new_tokens=1)
            self.assertEqual(result.selected_cells, ids[-1:-3:-1])
            self.assertEqual(result.fusion_mode, "hierarchical_equal")
            self.assertEqual(len(mc._backbone.calls), 2)
            self.assertTrue(mc._backbone.calls[0][2])
            self.assertEqual(len(mc._backbone.calls[0][0]), 3)
            self.assertTrue(all(entry[1:] == (0, True) for entry in mc._backbone.calls[-1][0]))
            first = mc.query("query", cell_ids=ids, weights=[1, 2, 3], max_new_tokens=1)
            second = mc.query("query", cell_ids=ids[::-1], weights=[3, 2, 1], max_new_tokens=1)
            self.assertEqual(first.diagnostics["fusion_execution_order"], second.diagnostics["fusion_execution_order"])
            self.assertEqual(first.diagnostics["fusion_weights"], second.diagnostics["fusion_weights"])
            self.assertEqual(first.response, second.response)
            rejected = calibrate([dict(scores=scores, relevant=[]),
                                  dict(scores={key: value * .1 for key, value in scores.items()},
                                       relevant=ids[-2:])], mc._backbone.identity, 2, development_id="cpu-dev-2")
            mc.configure_selector(rejected)
            self.assertTrue(mc.query("query", max_new_tokens=1).no_match)
            mc.configure_selector(dict(artifact, model_fingerprint="different"))
            self.assertEqual(mc.query("query", max_new_tokens=1).fallback_reason, "selector_calibration_mismatch")
            self.assertEqual({cell.id: cell.state_hash for cell in mc.list_cells()}, hashes)

    def test_conflicting_writes_and_concurrent_reads(self):
        with TemporaryDirectory() as tmp, open_fixture(tmp) as mc, ThreadPoolExecutor(3) as pool:
            a, b = [mc.create_cell(name) for name in "AB"]

            def write_update(cell):
                try:
                    return mc.write(cell.id, "update", expected_revision=0).revision
                except CellWriteError:
                    return "stale"

            outcomes = list(pool.map(write_update, [a, a, b]))
            self.assertEqual(outcomes.count("stale"), 1)
            self.assertEqual(outcomes.count(1), 2)
            self.assertEqual(list(pool.map(lambda cell: mc.query(
                "query", cell_ids=[cell.id], max_new_tokens=1).cell_revisions[cell.id], [a, b, a])), [1, 1, 1])

    def test_import_fail_closed_for_wrong_model_and_corrupt_collection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with open_fixture(root / "source") as mc:
                a, b = [mc.write(mc.create_cell(name).id, name) for name in "AB"]
                mc.export_cell(a.id, root / "cell")
                mc.export_bundle(root / "all.zip")
            backbone = ProductBackbone()
            backbone.identity = dict(backbone.identity, model_revision="other")
            with MiniCells._from_backbone(backbone, root / "other", developer_mvp=True) as mc:
                with self.assertRaises(IncompatibleModelError):
                    mc.import_cell(root / "cell")
                with self.assertRaises(IncompatibleModelError):
                    mc.import_bundle(root / "all.zip")
                self.assertEqual(mc.list_cells(), [])
            with zipfile.ZipFile(root / "all.zip") as original, zipfile.ZipFile(root / "bad.zip", "w") as broken:
                for path in original.namelist():
                    broken.writestr(path, b"broken" if path == f"cells/{b.id}.zip" else original.read(path))
            with open_fixture(root / "target") as mc:
                with self.assertRaises(CellArchiveCorruptedError):
                    mc.import_bundle(root / "bad.zip")
                self.assertEqual(mc.list_cells(), [])

    def test_working_state_aliasing_and_portable_tensor_validation(self):
        with TemporaryDirectory() as tmp, open_fixture(tmp) as mc:
            cell = mc.write(mc.create_cell("A").id, "fact")
            fork = mc.fork_cell(cell.id)
            state = mc.cells._state(cell.id)
            fork_state = mc.cells._state(fork.id)
            first = state.restore(mc._backbone, conv=False, cursor=False)
            second = fork_state.restore(mc._backbone, conv=False, cursor=False)
            key = "0.recurrent_state.0"
            first.layers[0]["recurrent_state"][0].zero_()
            self.assertNotEqual(second.layers[0]["recurrent_state"][0].count_nonzero(), 0)
            self.assertNotEqual(state.tensors[key].count_nonzero(), 0)
            state.tensors[key].fill_(float("nan"))
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                state.validate(mc._backbone, portable=True)
            conv = "0.conv_state.0.0"
            old_tensor = fork_state.tensors[conv]
            fork_state.tensors[conv] = old_tensor.float()
            fork_state.structure["layers"][0]["conv_state"]["items"][0]["items"][0]["dtype"] = "torch.float32"
            with self.assertRaisesRegex(ValueError, "Invalid native Conv tensor"):
                fork_state.validate(mc._backbone, portable=True)

    def test_candidate_cache_isolation_and_cross_chunk_scoring(self):
        with TemporaryDirectory() as tmp, open_fixture(tmp) as mc:
            cell = mc.write(mc.create_cell("A").id, "fact")
            mc._backbone.calls.clear()
            result = mc.score_candidates(" ".join(["word"] * 63), ["red", "blue green"],
                                         cell_ids=[cell.id])
            self.assertEqual(result.selected_cells, [cell.id])
            self.assertEqual([len(x) for x in result.candidate_token_logp.values()], [1, 2])
            self.assertEqual(len(mc._backbone.calls), 4)
            self.assertEqual(mc._backbone.calls[0], mc._backbone.calls[2])
            self.assertEqual(mc._backbone.calls[0][0][0][1:], (0, True))
            self.assertEqual(result.candidate_logp["blue green"], sum(result.candidate_token_logp["blue green"]))
            baseline = mc.score_candidates("query", ["red", "blue"], cell_ids=[])
            self.assertEqual(baseline.selected_cells, [])
            self.assertEqual(mc.get_cell(cell.id).state_hash, cell.state_hash)

    def test_relative_residual_measures_prior_prediction_without_mutating_state(self):
        keys = torch.ones(1, 2, 1, 1)
        values = torch.tensor([2., 4.]).reshape_as(keys)
        decay, beta = torch.zeros(1, 2, 1), torch.ones(1, 2, 1)
        state = torch.ones(1, 1, 1, 1)
        residual = relative_residual(keys, values, decay, beta, state)
        torch.testing.assert_close(residual.flatten(), torch.tensor([.5, .5]))
        torch.testing.assert_close(state, torch.ones_like(state))

    def test_routed_score_tracks_token_bank_mean_and_calibration_is_separate(self):
        trace = JointResidual(2)
        chosen = torch.tensor([[[0, 1], [0, 2]]])
        packed = torch.tensor([[0, 1], [-1, 0], [-1, 1]])
        trace.begin_layer(0, torch.empty(1, 2, 3), chosen, None, packed)
        for slot in range(2):
            observer = trace.for_cell(slot)
            observer.after(0, torch.tensor([[.1], [.3]]) + slot)
            observer.after(1, torch.tensor([[10.], [.5]]) + slot)
            observer.after(2, torch.tensor([[10.], [.7]]) + slot)
        torch.testing.assert_close(torch.tensor(trace.scores()), torch.tensor([-.4, -1.4]))
        policy = {"abstain_threshold": -.95, "cardinality_gap": .1}
        self.assertEqual(select_ranked({"a": -.2, "b": -.5}, ["a", "b"], policy, 2), ["a"])
        self.assertEqual(select_ranked({"a": -.2, "b": -.25}, ["a", "b"], policy, 2), ["a", "b"])
        self.assertEqual(select_ranked({"a": -.98, "b": -.99}, ["a", "b"], policy, 2), [])

    def test_joint_audit_records_per_head_and_reports_native_parity_failure(self):
        records = []
        trace = JointResidual(2, audit=records)
        selected = torch.tensor([[[0, 1], [1, 2]]])
        trace.begin_layer(7, torch.zeros(1, 2, 3), selected, None,
                          torch.tensor([[-1, 0], [0, 1], [-1, 1]]))
        residual = torch.ones(2, 2)
        expected = torch.ones(1)
        incorrect_state = torch.zeros(1)
        for slot in range(2):
            for bank in range(3):
                trace.for_cell(slot).after(bank, (residual, expected, expected), expected, expected)
            sidecar_output = expected if slot == 0 else torch.tensor([1.002503])
            trace.for_cell(slot, shared=True).after(
                0, (residual, sidecar_output, expected), expected, incorrect_state)
        self.assertEqual(trace.scores(), [-1.0, -1.0])
        self.assertEqual(records[-1], {"layer": 7, "top2": [[0, 1], [1, 2]]})
        self.assertEqual(len(records), 9)
        shared = [row for row in records if row.get("shared")]
        # The historical relative limit is scaled by the native result.
        self.assertEqual([row["native_output"]["passed"] for row in shared], [True, False])
        self.assertTrue(all(not row["native_final_state"]["passed"] for row in shared))
        self.assertEqual(shared[0]["relative_residual"], [[1., 1.], [1., 1.]])

    def test_rank_metrics_are_independent_of_acceptance_and_account_for_ties(self):
        rows = [
            {"gold": ["b"], "scores": {"a": 1., "b": 1., "c": 0.}},
            {"gold": [], "scores": {"d": 2., "e": 0., "f": 0.}},
        ]
        metrics = retrieval_metrics(rows)
        self.assertEqual(metrics["auroc"], .7)
        self.assertEqual(metrics["pairwise_accuracy"], .75)
        self.assertEqual(metrics["recall_at_1"], 0.)
        self.assertEqual(metrics["recall_at_2"], 1.)
        self.assertEqual(metrics["mrr"], .5)

    def test_hierarchical_forward_fuses_raw_routed_and_shared_outputs(self):
        def read(first, second, shared):
            return CellReadResult(torch.tensor([first, second]).reshape(1, 1, 2, 1, 2), None, None,
                                  torch.tensor([[[.75, .25]]]), torch.tensor(shared).reshape(1, 1, 1, 2))
        reads = [read([1., 0.], [0., 2.], [0., 1.]), read([4., 2.], [0., 3.], [2., 0.])]
        raw, _, _ = fuse(torch.zeros(1,1,2), reads, FusionConfig("hierarchical_equal", cell_weights=(.25,.75)))
        expected = (.25 * torch.tensor([.75, 1.5]) + .75 * torch.tensor([5., 2.25]))
        torch.testing.assert_close(raw.flatten(), expected)
        legacy = .25 * torch.nn.functional.normalize(torch.tensor([.75,1.5]),dim=0)
        legacy += .75 * torch.nn.functional.normalize(torch.tensor([5.,2.25]),dim=0)
        self.assertFalse(torch.allclose(torch.nn.functional.normalize(raw.flatten(),dim=0), legacy))

    def test_native_attention_has_one_full_output_per_parallel_cache(self):
        outputs = [torch.tensor([2.0]), torch.tensor([7.0]), torch.tensor([11.0])]
        observed = []

        class Attention:
            def forward(self, hidden, *, past_key_values):
                observed.append((hidden, past_key_values))
                return outputs[past_key_values], None, past_key_values, None

        attn = Attention()
        block = SimpleNamespace(attn=attn)
        with fused_attention([block], [0, 1, 2], [.25, .5, .25]):
            result, _, returned, _ = attn.forward("same hidden", past_key_values="outer")
        self.assertEqual(result.item(), 6.75)
        self.assertEqual(returned, "outer")
        self.assertEqual(observed, [("same hidden", i) for i in range(3)])
        self.assertNotIn("forward", vars(attn))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        child(Path(sys.argv[1]))
    else:
        unittest.main()
