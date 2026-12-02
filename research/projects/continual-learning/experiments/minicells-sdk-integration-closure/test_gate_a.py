from types import SimpleNamespace
from unittest.mock import patch

from test_public_sdk import opened  # noqa: F401

import gate_a
import sdk_generation_parity


def test_gate_a_pairs_public_with_runtime(opened):
    backbone = opened._backbone
    backbone.model.config = backbone.model.generation_config = SimpleNamespace(eos_token_id=0)
    backbone.tokenizer.all_special_ids = [0]
    prompt = "fixture"
    groups = [[1] * 9, [1] * 5]
    tokens = {prompt: groups[0], gate_a.CUE: groups[1],
              gate_a.CUE + " Gold": groups[1] + [1],
              gate_a.CUE + " Distractor": groups[1] + [0, 1]}
    original = backbone.tokenizer.encode
    backbone.tokenizer.encode = lambda text, **kwargs: (tokens[text] if text in tokens
                                                       else original(text, **kwargs))
    cell = opened.cells.create("memory")
    opened.cells.write(cell.id, "Retained text.")
    before = opened.cells.get(cell.id)
    for cells in ([], [cell.id]):
        with patch.object(gate_a, "BUDGET", 3), patch.object(sdk_generation_parity, "BUDGET", 3):
            row, a, b = gate_a.compare_generation(opened, {"prompt": prompt}, groups, cells)
        assert row["same_tokens"] and row["same_text"] and row["same_finish"]
        assert row["first_step_max_abs"] == 0
        assert a.shape == b.shape == (3, 2)
        scores = gate_a.compare_candidates(opened, prompt, groups, cells, ["Gold", "Distractor"])
        assert scores["same_ranking"] and scores["same_margin_sign"]
        assert len(scores["cache_paths"]) == 4
    assert opened.cells.get(cell.id) == before
