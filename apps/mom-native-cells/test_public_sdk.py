"""Deterministic CPU checks for the public SDK transaction boundary."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from minicells_native import Cell, MiniCells, QueryResult
from minicells_native.cells import model_fingerprint
from minicells_native.errors import CellStateIncompleteError, CellTransactionError, CellWriteError, GenerationError
from minicells_native.full_state import FullState
from minicells_native.selection import SHARED_SELECTOR


class Cache:
    def __init__(self):
        self.position, self.layers = 0, []

    def __len__(self):
        return len(self.layers)

    def get_seq_length(self, layer_idx=0):
        return self.position

    def to_legacy_cache(self):
        return self.layers

    @classmethod
    def from_legacy_cache(cls, layers, seen_tokens):
        cache = cls()
        cache.position, cache.layers = seen_tokens, list(layers)
        return cache


class Backbone:
    identity = {"model_id": "fixture", "execution_profile": "test"}
    layer_count = bank_count = 1
    recurrent_shape = (1, 1, 1, 1)
    cache_type = Cache
    device = "cpu"

    def __init__(self):
        self.model = SimpleNamespace(lm_head=lambda hidden: hidden)
        self.tokenizer = SimpleNamespace(encode=lambda text, **_: [ord(c) for c in text],
                                         decode=lambda tokens, **_: str(tokens), eos_token_id=0)

    def stream(self, state):
        if isinstance(state, FullState):
            return state.restore(self)
        if not state:
            return Cache()
        return Cache.from_legacy_cache([self.layer(state["0.0"])], 1)

    def step(self, tokens, caches, weights):
        for cache in caches:
            previous = cache.layers[0]["recurrent_state"][0] if cache.layers else torch.zeros(self.recurrent_shape)
            cache.layers = [self.layer(previous + sum(tokens))]
            cache.position += len(tokens)
        return torch.tensor([[[0., 1.]]]).expand(1, len(tokens), 2)

    @staticmethod
    def layer(state):
        return dict(recurrent_state=[state], conv_state=([None, None],) * 3,
                    attn_state=None, ffn_state=None)

    def persistent(self, cache):
        return {"0.0": cache.layers[0]["recurrent_state"][0]}


class Reader:
    def __init__(self, backbone):
        self.backbone = backbone

    def start(self, states):
        return [self.backbone.stream(state) for state in states]

    def step(self, tokens, caches, config, diagnostics=None, *, preview=False):
        if diagnostics:
            assert len({id(cache) for cache in caches}) == len(caches)
            for slot, cache in enumerate(caches):
                diagnostics.shared_norm_by_cell(slot, cache.layers[0]["recurrent_state"][0])
        return self.backbone.step(tokens, caches, None)


@pytest.fixture
def opened(tmp_path):
    with patch("minicells_native.loader.load_backbone", return_value=Backbone()), (
            patch("minicells_native.query.FusionReader", Reader)):
        with MiniCells.open(storage=tmp_path / "registry") as runtime:
            yield runtime


def test_public_query_commits_exact_user_tokens_and_isolates_generation(opened):
    runtime = opened
    a, b, c = [runtime.cells.create(name) for name in "abc"]
    assert isinstance(a, Cell) and a.state_schema_version == 2
    original = runtime.cells.write(a.id, "A")
    runtime.cells.write(b.id, "B")
    runtime.cells.write(c.id, "C")
    before = {cell.id: cell for cell in runtime.cells.list()}
    result = runtime.query("input", max_new_tokens=3)
    assert isinstance(result, QueryResult)
    assert result.diagnostics["selector_status"] == "uncalibrated"
    assert result.selected_cell_ids == result.updated_cell_ids == [c.id, b.id]
    assert result.finish_reason == "length" and result.generation_tokens == 3
    assert result.update_committed and result.cell_revisions == result.cell_revisions_after
    assert runtime.cells.get(a.id).state_hash == original.state_hash
    documents = {b.id: "B", c.id: "C"}
    for cell_id in result.updated_cell_ids:
        item = runtime.cells.get(cell_id)
        assert item.revision == before[cell_id].revision + 1
        assert item.tokens_written == before[cell_id].tokens_written + len("input")
        persisted = runtime.cells._state(cell_id)
        assert persisted.structure["sequence_length"] == len("input")
        assert persisted.tensors["0.recurrent_state.0"].item() == sum(map(ord, "input" + documents[cell_id]))
        assert result.state_hashes_after[cell_id] == item.state_hash
    with patch.object(runtime._backbone.model, "lm_head", side_effect=lambda h: -h):
        same = runtime.query("read", [b.id, c.id], update=False, max_new_tokens=3)
    assert same.finish_reason == "eos" and same.generation_tokens == 0
    assert same.state_hashes_after == {cell: result.state_hashes_after[cell] for cell in [b.id, c.id]}
    assert not same.update_committed
    assert runtime.query("read", [], max_new_tokens=1).fallback_reason == "explicit_no_cells"


def test_public_rollback_inference_and_partial_commit(opened):
    runtime = opened
    ids = [runtime.cells.create(name).id for name in "ab"]
    paths = [runtime.cells._store.path(cell_id) for cell_id in ids]
    prior = [path.read_bytes() for path in paths]
    with patch.object(runtime._backbone.model, "lm_head", side_effect=RuntimeError("injected generation")):
        with pytest.raises(GenerationError):
            runtime.query("input", ids)
    replace = Path.replace
    installs = []

    def fail_second_install(source, target):
        if source.parent.name == ".minicells-update" and source.suffix == ".zip":
            installs.append(target)
            if len(installs) == 2:
                raise OSError("injected install failure")
        return replace(source, target)

    with patch.object(Path, "replace", fail_second_install):
        with pytest.raises(CellTransactionError):
            runtime.query("input", ids, max_new_tokens=2)
    assert len(installs) == 2
    assert prior == [path.read_bytes() for path in paths]
    assert [runtime.cells.get(cell).revision for cell in ids] == [0, 0]
    assert not runtime.cells._updates.exists()
    assert runtime.query("input", ids, max_new_tokens=1).update_committed


def test_public_legacy_read_and_selector_calibration(opened, tmp_path):
    assert opened.query("input", max_new_tokens=1).fallback_reason == "no_registered_cells"
    a = opened.cells.create("a")
    assert opened.query("input", max_new_tokens=1).fallback_reason == "no_written_cells"
    with MiniCells._from_backbone(opened._backbone, tmp_path / "old") as old:
        item = old.cells.create("legacy")
        old.cells.write(item.id, "historical")
        old.cells.export(item.id, tmp_path / "old.zip")
    legacy = opened.cells.import_cell(tmp_path / "old.zip")
    assert legacy.state_schema_version == 1
    assert opened.query("input", [legacy.id], update=False, max_new_tokens=1).text
    with pytest.raises(CellStateIncompleteError):
        opened.query("input", [legacy.id])
    with pytest.raises(CellStateIncompleteError):
        opened.cells.write(legacy.id, "update")
    assert opened.cells.fork(a.id).parent_cell_id == a.id
    calibration = dict(selector_version=SHARED_SELECTOR, model_fingerprint=model_fingerprint(opened.model_info),
                       top_k=2, abstain_threshold=1e9, development_id="dummy")
    assert opened.configure_selector(calibration) == "calibration_mismatch"
    calibration["model_fingerprint"] = model_fingerprint(opened._backbone.identity)
    assert opened.configure_selector(calibration) == "calibrated"
    assert opened.query("input", max_new_tokens=1).fallback_reason == "selector_rejected"


def test_reopen_recovers_interrupted_transaction(opened):
    cell = opened.cells.create("entry")
    path = opened.cells._store.path(cell.id)
    prior = path.read_bytes()
    transaction = opened.cells._updates
    transaction.mkdir()
    (transaction / f"{cell.id}.old").write_bytes(prior)
    opened.cells._update_marker.write_text(json.dumps([cell.id]))
    path.write_bytes(b"incomplete replacement")
    storage = path.parent
    opened.close()
    with MiniCells.open(storage=storage) as reopened:
        assert reopened.cells.get(cell.id) == cell
    assert path.read_bytes() == prior


def test_full_state_write_resume_fork_and_transfer(opened, tmp_path):
    a = opened.cells.create("article")
    stop = False
    offsets = []

    def progress(done, total):
        nonlocal stop
        assert total == 5
        offsets.append(done)
        stop = True

    assert opened.cells.write(a.id, "abcde", chunk_size=2, progress=progress,
                              cancelled=lambda: stop, expected_revision=0) is None
    assert offsets == [2] and opened.cells.get(a.id) == a
    committed = opened.cells.append(a.id, "abcde", chunk_size=2, expected_revision=0)
    assert committed.revision == 1 and committed.write_diagnostics["token_count"] == 5
    assert opened.cells._state(a.id).tensors["0.recurrent_state.0"].item() == sum(map(ord, "abcde"))
    with pytest.raises(CellWriteError, match="Stale"):
        opened.cells.write(a.id, "another", expected_revision=0)
    fork = opened.cells.fork(a.id)
    assert fork.state_hash == committed.state_hash and fork.parent_cell_id == a.id
    assert [entry["revision"] for entry in opened.cells.revisions(a.id)] == [0, 1]
    opened.query("modify", [fork.id], max_new_tokens=1)
    assert opened.cells.get(a.id).state_hash == committed.state_hash
    archive = opened.cells.export_collection(tmp_path / "bundle.zip")
    with MiniCells.open(storage=tmp_path / "destination") as target:
        imported = {cell.id: cell for cell in target.cells.import_collection(archive)}
        assert imported.keys() == {a.id, fork.id}
        assert imported[a.id].state_hash == committed.state_hash
        assert imported[fork.id].state_hash != committed.state_hash
        target.cells.delete(a.id)
        assert target.cells.get(fork.id) == imported[fork.id]
