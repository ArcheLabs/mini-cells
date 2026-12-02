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


def test_bridge_checkpoint_uses_registry_mount_and_restores(opened, tmp_path):
    from gate_b import bridge_checkpoint
    from minicells_native.full_state import metadata

    store = opened.cells._store
    cell = opened.cells.write(opened.cells.create("bridge").id, "original write")
    cache = opened.cells._state(cell.id).restore(opened._backbone)
    output = tmp_path / "publish"
    output.mkdir()
    checkpoint = bridge_checkpoint(store)
    assert checkpoint.parent == store.root and checkpoint.parent != output
    identity = {"test": "bridge"}
    store.save_stream(checkpoint, identity, cache, cell.tokens_written, full_state=True)
    restored, offset = store.load_stream(checkpoint, identity)
    assert metadata(restored) == metadata(cache)
    assert offset == cell.tokens_written


def test_bridge_retry_preserves_measured_multicell_failure(monkeypatch, tmp_path):
    import sys
    import gate_b

    prior = dict(format=gate_b.FORMAT, source_commit=gate_b.BRIDGE_RETRY_SOURCE,
                 gates={"B": "INCOMPLETE"})
    receipts = {id(gate_b.GATE_A): dict(status="INTEGRATION_PASS", gates={"A": "PASS"}),
                id(gate_b.BRIDGE_RETRY_EVIDENCE["decision"]): prior,
                id(gate_b.BRIDGE_RETRY_EVIDENCE["summary"]): dict(
                    results={"restore": {"passed": True}, "multicell": {"passed": False}},
                    errors={"bridge": "OSError: [Errno 18] Invalid cross-device link"})}
    used = []

    def fake_operation(label, fn, out, scratch):
        used.append(label)
        return dict(passed=True, positive_margins={"B_live_exact": 9})

    output, scratch = tmp_path / "retry", tmp_path / "scratch"
    monkeypatch.setattr(gate_b, "historical_record", lambda spec: receipts[id(spec)])
    monkeypatch.setattr(gate_b, "operation", fake_operation)
    monkeypatch.setattr(sys, "argv", ["gate_b.py", str(output), str(scratch), "--bridge-retry"])
    gate_b.main()
    assert used == ["bridge"]
    decision = gate_b.read_json(output / "decision.json")
    assert decision["status"] == "BLOCKED_MEMORY_REGRESSION"
    assert decision["gates"] == dict(A="PASS", B="FAIL", C="WAIT_GATE_B", D="WAIT_GATE_C")
    assert gate_b.read_json(output / "reused-results.json")["multicell"]["passed"] is False
