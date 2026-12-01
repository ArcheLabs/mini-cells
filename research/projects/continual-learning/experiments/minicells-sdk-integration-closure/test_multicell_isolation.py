from types import SimpleNamespace

import pytest
from test_public_sdk import opened  # noqa: F401

from gate_a import query
from multicell_isolation import case_score, encode, history_passes


def test_same_tokens_in_both_candidate_schedules(opened):
    legacy = SimpleNamespace(FusionReader=query.FusionReader, working_step=query.working_step,
                             candidate_scores=query.candidate_scores)
    inputs = dict(input_ids=[1, 1, 1], groups=[[1, 1], [1]],
                  targets={"gold": [1, 1], "distractor": [0, 1, 0]})
    cell = opened.cells.write(opened.cells.create("existing").id, "existing")
    a = case_score(opened, legacy, inputs, "historical", [cell.id], "gold", state_trace=True)
    b = case_score(opened, legacy, inputs, "public", [cell.id], "gold", state_trace=True)
    assert a["token_logp"] == b["token_logp"]
    assert len(a["trace"]["distractor"]) == 1
    assert len(b["trace"]["distractor"]) == 4
    assert a["trace"]["distractor"][0]["initial_cache"] == b["trace"]["distractor"][0]["initial_cache"]
    assert a["trace"]["distractor"][-1]["cache_after"] == b["trace"]["distractor"][-1]["cache_after"]
    assert opened.cells.get(cell.id).state_hash == cell.state_hash


def test_encoding_checks_candidate_boundary():
    fixture = SimpleNamespace(encode=lambda s, **_: list(s.encode()))
    historical = encode(fixture, "Prompt", ["Right", "Wrong"], "historical")
    public = encode(fixture, "Prompt", ["Right", "Wrong"], "public")
    assert historical["input_ids"] != public["input_ids"]
    assert sum(historical["groups"], []) == historical["input_ids"]
    assert historical["targets"] == public["targets"]
    fixture.encode = lambda s, **_: [len(s)]
    with pytest.raises(ValueError, match="Candidate boundary"):
        encode(fixture, "Prompt", ["Right", "Wrong"], "historical")


def test_historical_gate_rejects_sign_swaps_hidden_by_aggregate():
    def row(margin, historic):
        return dict(gold_cells=["a"], ranking=["a", "b"], kind="single", oracle_margin=margin,
                    previous_positive=historic)

    rows = [row(1, True), row(-1, False)]
    baseline = dict(retrieval=dict(recall_at_1=1, recall_at_2=1, full_coverage_at_2=1),
                    candidate_probability={kind: {"oracle_correct": int(kind == "single")}
                                           for kind in ("single", "cross", "distractor")})
    assert history_passes(rows, baseline)
    assert not history_passes([row(-1, True), row(1, False)], baseline)
