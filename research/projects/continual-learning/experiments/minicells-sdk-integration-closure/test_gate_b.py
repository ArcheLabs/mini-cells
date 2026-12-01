import pytest
from test_public_sdk import opened  # noqa: F401

from gate_b import bridge_score, current_lanes, record_text, retrieval


def test_bridge_uses_mean_logp_and_independent_candidate_caches(opened):
    model = opened._backbone
    caches = []

    def make_cache():
        cache = model.stream({})
        caches.append(cache)
        return cache

    result = bridge_score(model, make_cache, [1, 1], {"gold": [1], "distractor": [0, 1]})
    assert result["margin"] == pytest.approx(0.5)
    assert result["candidates"]["distractor"]["total_logp"] < result["candidates"]["gold"]["total_logp"]
    assert caches[0] is not caches[1]
    assert [c.get_seq_length() for c in caches] == [2, 3]


def test_historical_retrieval_formula_uses_fractional_multicell_recall():
    rows = [dict(gold_cells=["a", "c"], auto={"ranking": ["a", "b", "c"]}),
            dict(gold_cells=["b"], auto={"ranking": ["b", "a", "c"]})]
    assert retrieval(rows) == dict(recall_at_1=1, recall_at_2=0.75, full_coverage_at_2=0.5)


def test_public_generation_records_the_exact_selected_cells(opened):
    model = opened._backbone
    original = model.tokenizer.encode
    from gate_a import CUE
    tokens = {CUE: [1], CUE + " Gold": [1, 1], CUE + " Distractor": [1, 0]}
    model.tokenizer.encode = lambda text, **kw: tokens[text] if text in tokens else original(text, **kw)
    cells = [opened.cells.write(opened.cells.create(name).id, name) for name in ("first", "second")]
    explicit = current_lanes(opened, "question", ["Gold", "Distractor"], [cells[0].id], 2)
    auto = current_lanes(opened, "question", ["Gold", "Distractor"], "auto", 2)
    assert explicit["execution"]["cells"] == [cells[0].id]
    assert set(auto["execution"]["cells"]) == {cell.id for cell in cells}
    assert explicit["margin"] == pytest.approx(1.0)
    assert [opened.cells.get(cell.id).revision for cell in cells] == [1, 1]


def test_original_bridge_record_format():
    assert record_text({"case": {"domain": "minijam", "index": 0,
                                 "label": "test gateway alias", "gold": "veka-27"}}) == (
        "Memory:\n[Cell: minijam]\n[Record: 0]\nThe test gateway alias for the current study is veka-27."
    )
