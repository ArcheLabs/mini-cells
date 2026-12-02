"""Validate standalone distribution and fresh-process recovery."""
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from minicells_native import CandidateResult, Cell, MiniCells, NativeRetrieval, QueryResult, query
from minicells_native.errors import CellNotFoundError, InvalidCellSelectionError
from test_public_sdk import Backbone, Reader


class PopulatedConvReader(Reader):
    def step(self, tokens, caches, config, diagnostics=None, *, preview=False):
        output = super().step(tokens, caches, config, diagnostics=diagnostics, preview=preview)
        for cache in caches:
            cache.layers[0]["conv_state"] = tuple([torch.ones(1, 1, 2), torch.ones(1, 1, 2)] for _ in range(3))
        return output

def open_fixture(path):
    with patch("minicells_native.loader.load_backbone", return_value=Backbone()):
        return MiniCells.open(storage=path)


def test_standalone_public_imports_are_installed():
    import minicells_native

    dist = metadata.distribution("minicells-native-sdk")
    assert Path(minicells_native.__file__).resolve() == Path(
        dist.locate_file("minicells_native/__init__.py")).resolve()
    assert set(minicells_native.__all__) == {"Cell", "MiniCells", "NativeRetrieval", "QueryResult", "CandidateResult"}
    assert issubclass(CandidateResult, QueryResult)
    assert Cell and NativeRetrieval


def test_working_reset_and_selection_preserve_committed_cells(tmp_path):
    with patch.object(query, "FusionReader", PopulatedConvReader), open_fixture(tmp_path) as sdk:
        a, b = [sdk.create_cell(name) for name in ("A", "B")]
        before = {c.id: sdk.write(c.id, c.name).state_hash for c in (a, b)}
        state = sdk.cells._state(a.id)
        assert state.structure["sequence_length"] == 1
        assert torch.count_nonzero(state.tensors["0.conv_state.0.0"]).item() == 2
        cache = query.new_query_cache(sdk, Reader(sdk._backbone), a.id)
        assert cache.get_seq_length() == 0
        assert all(item is None for branch in cache.layers[0]["conv_state"] for item in branch)
        torch.testing.assert_close(cache.layers[0]["recurrent_state"][0],
                                   state.tensors["0.recurrent_state.0"], rtol=0, atol=0)
        single = sdk.query("Read", cells=[a.id], update=False, max_new_tokens=2)
        auto = [sdk.query("Read", cells="auto", update=False, max_new_tokens=2) for _ in range(2)]
        assert single.selected_cell_ids == [a.id]
        assert auto[0].selected_cell_ids == auto[1].selected_cell_ids
        assert set(auto[0].selected_cell_ids) == {a.id, b.id}
        assert before == {c.id: sdk.get_cell(c.id).state_hash for c in (a, b)}
        with pytest.raises(CellNotFoundError):
            sdk.query("Read", cells=["missing"], update=False)
        with pytest.raises(InvalidCellSelectionError):
            sdk.query("Read", cells=[a.id, a.id], update=False)
        sdk.delete_cell(b.id)
        with pytest.raises(CellNotFoundError):
            sdk.get_cell(b.id)


def test_fresh_process_restore_then_read_write_and_reopen(tmp_path):
    with patch.object(query, "FusionReader", Reader), open_fixture(tmp_path / "sender") as sdk:
        cell = sdk.create_cell("notes")
        committed = sdk.write(cell.id, "Paris.")
        initial = sdk.query("City?", [cell.id], update=False, max_new_tokens=2)
        sdk.export_cell(cell.id, tmp_path / "cell.zip")
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
                          check=True, capture_output=True, text=True, timeout=60)
    restored = json.loads(proc.stdout)
    assert restored["id"] == committed.id
    assert restored["initial_hash"] == committed.state_hash
    assert restored["tokens"] == initial.diagnostics["output_token_ids"]
    assert restored["final_revision"] == committed.revision + 1
    assert restored["final_hash"] != committed.state_hash


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with patch.object(query, "FusionReader", Reader):
        with open_fixture(root / "receiver") as sdk:
            cell = sdk.import_cell(root / "cell.zip")
            result = sdk.query("City?", cells=[cell.id], update=False, max_new_tokens=2)
            final = sdk.write(cell.id, "Lyon.")
        with open_fixture(root / "receiver") as sdk:
            reopened = sdk.get_cell(cell.id)
            assert reopened.state_hash == final.state_hash
            assert sdk.query("City?", [cell.id], update=False, max_new_tokens=2).selected_cell_ids == [cell.id]
    print(json.dumps(dict(id=cell.id, initial_hash=cell.state_hash, tokens=result.diagnostics["output_token_ids"],
                          final_revision=reopened.revision, final_hash=reopened.state_hash)))
