"""Gate B uses only frozen Bridge and Developer MVP Repair inputs."""
import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gate_a import (CUE, MiniCells, candidate_ids, historical_record, query, read_json,
                    state_digest, validate_environment, write_json)

FORMAT = "minicells.sdk.integration-closure.gate-b.v1"
GATE_A = dict(commit="ff4f0de62810cb1d8ea4723bed4a1c1f389dc1bd",
              path="artifacts/experiments/minicells-sdk-integration-closure-239cdbddd8c2/decision.json",
              bytes=429, sha256="f8434cd5f5b9e239db891ff820039d34b938e3670497c3a6d50d6123f35eed4c")
BRIDGE_RETRY_EVIDENCE = {
    "decision": {
        "commit": "900251c3824c7ed87a1012cfda5dee8bf8e476e6",
        "path": "artifacts/experiments/minicells-sdk-memory-regression-24430f560079/decision.json",
        "bytes": 418,
        "sha256": "3c8fdc940eb02605a8c9c156490a308c30ae738b8c8ea1a6d0ac9913797d6834"
    },
    "summary": {
        "commit": "900251c3824c7ed87a1012cfda5dee8bf8e476e6",
        "path": "artifacts/experiments/minicells-sdk-memory-regression-24430f560079/summary.json",
        "bytes": 1416,
        "sha256": "3720ac34e3f9d6c13d1a703a9e3b8a837447ef0637903fe6675c6da9441e9368"
    }
}
BRIDGE_RETRY_SOURCE = "99a08f6494df09e5aea467160ca47c41ff364762"
ARMS = ("A_empty", "B_live_exact", "C_recurrent_exact", "D_full_exact")
RETRIEVAL = ("recall_at_1", "recall_at_2", "full_coverage_at_2")


def frozen_data(*names):
    manifest = read_json(HERE / "dataset-manifest.json")["artifacts"]
    return [historical_record(manifest[name]) for name in names]


def operation(label, fn, out, scratch):
    from fla.modules import l2norm

    sys.path.insert(0, str(HERE.parent / "minicells-next-stage"))
    from m1_l2norm_fixed_e2e import fixed_forward

    env = read_json(HERE / "environment-manifest.json")
    launches = Counter()
    with fixed_forward(l2norm, launches, lambda: label) as policy:
        if any(policy[key] != val for key, val in env["fixed_l2norm"].items()):
            raise RuntimeError(f"Unexpected fixed L2 Norm policy: {policy}")
        with MiniCells.open(model=env["model_id"], storage=scratch / f"{label}-registry", dtype="fp16") as mc:
            write_json(out / f"{label}-identity.json", validate_environment(mc, env))
            result = fn(mc)
    if not launches:
        raise RuntimeError(f"No verified L2 Norm calls for {label}")
    write_json(out / f"{label}-policy.json", dict(policy=policy, launch_count=sum(launches.values())))
    return result


def record_text(historical):
    case = historical["case"]
    return (f"Memory:\n[Cell: {case['domain']}]\n[Record: {2 * case['index']}]\n"
            f"The {case['label']} for the current study is {case['gold']}.")


@torch.inference_mode()
def bridge_score(backbone, make_cache, query_ids, targets):
    candidates = {}
    for label, ids in targets.items():
        cache = make_cache()
        before = cache.get_seq_length()
        feeds = query_ids + ids[:-1]
        if len(feeds) > 64:
            raise ValueError("Frozen Bridge scorer expects one prefill")
        hidden = backbone.step(feeds, [cache], [1.0])
        logits = backbone.model.lm_head(hidden[:, len(query_ids)-1:]).float()
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite Bridge logits")
        values = logits.log_softmax(-1)[0, list(range(len(ids))), ids].tolist()
        candidates[label] = dict(token_logp=values, mean_logp=mean(values), total_logp=sum(values),
                                 start_cursor=before, end_cursor=cache.get_seq_length())
    return dict(candidates=candidates,
                margin=candidates["gold"]["mean_logp"] - candidates["distractor"]["mean_logp"])



def bridge_checkpoint(store):
    # save_stream atomically replaces a temporary file created in store.root.
    return store.root / "bridge.stream"


def bridge(mc, out):
    historical, = frozen_data("bridge")
    if len(historical["rows"]) != 9:
        raise ValueError("Expected nine original Memory Bridge rows")
    backbone, store = mc._backbone, mc.cells._store
    rows = []
    for original in historical["rows"]:
        text = record_text(original)
        write_ids = original["exact"]["write_tokens"]
        prompt_ids, targets = original["query_ids"], original["targets"]
        encode = backbone.tokenizer.encode
        if (encode(text, add_special_tokens=False) != write_ids
                or encode(original["question"], add_special_tokens=False) != prompt_ids
                or any(encode(original["question"] + " " + original["case"][label],
                              add_special_tokens=False) != prompt_ids + ids for label, ids in targets.items())):
            raise ValueError("Original Memory Bridge token IDs changed")
        cell = mc.cells.write(mc.cells.create("bridge").id, text, resume=False)
        state = mc.cells._state(cell.id)

        def continuous():
            cache = backbone.stream({})
            for start in range(0, len(write_ids), 64):
                backbone.step(write_ids[start:start+64], [cache], [1.0])
            return cache

        checkpoint = bridge_checkpoint(store)
        source = continuous()
        identity = dict(case=original["case"]["index"], text_sha256=sha256(text.encode()).hexdigest())
        store.save_stream(checkpoint, identity, source, len(write_ids), full_state=True)

        def restored():
            cache, offset = store.load_stream(checkpoint, identity)
            if offset != len(write_ids) or cache.get_seq_length() != source.get_seq_length():
                raise RuntimeError("Full-cache bridge changed write offset or cursor")
            return cache

        factories = (lambda: backbone.stream({}), continuous,
                     lambda: state.restore(backbone, conv=False, cursor=False), restored)
        row = dict(case=original["case"], write_text=text, write_ids=write_ids,
                   query=original["question"], query_ids=prompt_ids, target_ids=targets, arms={})
        for arm, make_cache in zip(ARMS, factories, strict=True):
            item = bridge_score(backbone, make_cache, prompt_ids, targets)
            item["historical_margin"] = original["arms"][arm]["margin"]
            item["delta_margin"] = item["margin"] - item["historical_margin"]
            row["arms"][arm] = item
        rows.append(row)
        write_json(out / "bridge-cases.json", rows)
        mc.cells.delete(cell.id)
        checkpoint.unlink()
        print(f"SDK_GATE_B_BRIDGE {len(rows)}/9", flush=True)
    counts = {arm: sum(r["arms"][arm]["margin"] > 0 for r in rows) for arm in ARMS}
    return dict(positive_margins=counts, passed=all(counts[arm] == 9 for arm in ARMS[1:]))


def current_lanes(mc, prompt, choices, cell_ids, budget):
    backend = mc._backbone
    forwarded = []
    step = query.working_step

    def observe(runtime, reader, selected, *args, **kwargs):
        feeds = []
        forwarded.append(dict(cells=list(selected), feeds=feeds))
        forward, caches = step(runtime, reader, selected, *args, **kwargs)

        def infer(ids):
            feeds.append(list(ids))
            return forward(ids)

        return infer, caches

    with patch.object(query, "working_step", observe):
        result = mc.query(prompt, cells=cell_ids, update=False, max_new_tokens=budget)
    if len(forwarded) != 1 or forwarded[0]["cells"] != result.selected_cell_ids:
        raise RuntimeError("Execution used a different Cell set")
    if isinstance(cell_ids, list) and result.selected_cell_ids != cell_ids:
        raise RuntimeError("Explicit read expanded or changed the requested Cells")
    target_ids = dict(candidate_ids(backend.tokenizer, backend.tokenizer.encode(CUE, add_special_tokens=False),
                                    choices))
    score = mc.score_candidates(prompt, choices, cell_ids=result.selected_cell_ids)
    return dict(prompt=prompt, target_ids=target_ids, selected=result.selected_cell_ids,
                ranking=result.diagnostics["ranked_cell_ids"], cell_scores=result.cell_scores,
                fallback=result.fallback_reason, text=result.text, finish=result.finish_reason,
                output_ids=result.diagnostics["output_token_ids"], execution=forwarded[0],
                candidate_logp=score.candidate_logp, token_logp=score.candidate_token_logp,
                margin=score.candidate_logp[choices[0]] - score.candidate_logp[choices[1]])


def restore_probe(mc, cell, original):
    question = original["question"].removeprefix("\nQuestion: ").removesuffix("\nAnswer:")
    case = original["case"]
    return current_lanes(mc, question, [case["gold"], case["distractor"]], [cell.id], 24)


def author(mc, out, scratch):
    original, = frozen_data("bridge")
    first = original["rows"][0]
    text = record_text(first)
    cell = mc.cells.write(mc.cells.create("restore").id, text, resume=False)
    initial = restore_probe(mc, cell, first)
    bundle = mc.cells.export(cell.id, scratch / "restore.cell.zip")
    state = mc.cells._state(cell.id)
    write_json(out / "restore-author.json", dict(
        cell_id=cell.id, revision=cell.revision, state_hash=cell.state_hash,
        bundle_sha256=sha256(bundle.read_bytes()).hexdigest(),
        model_revision=mc.model_info["model_revision"], tokenizer_revision=mc.model_info["tokenizer_revision"],
        schema=cell.state_schema_version, tensor_shapes={k: list(v.shape) for k, v in state.tensors.items()},
        cache_structure=state.structure, write_text=text, write_ids=first["exact"]["write_tokens"],
        before_export=initial, pid=os.getpid()))


def continuation(mc, out, scratch):
    original, = frozen_data("bridge")
    first, second = original["rows"][:2]
    reference = read_json(out / "restore-author.json")
    bundle = scratch / "restore.cell.zip"
    if reference["pid"] == os.getpid() or sha256(bundle.read_bytes()).hexdigest() != reference["bundle_sha256"]:
        raise RuntimeError("Expected an intact Bundle from a separate process")
    cell = mc.cells.import_cell(bundle)
    state = mc.cells._state(cell.id)
    shapes = {k: list(v.shape) for k, v in state.tensors.items()}
    complete = (
        cell.id == reference["cell_id"] and cell.revision == reference["revision"]
        and cell.state_hash == reference["state_hash"] and cell.state_schema_version == reference["schema"] == 2
        and shapes == reference["tensor_shapes"] and state.structure == reference["cache_structure"]
        and any(".recurrent_state." in k for k in shapes) and any(".conv_state." in k for k in shapes)
        and mc.model_info["model_revision"] == reference["model_revision"]
        and mc.model_info["tokenizer_revision"] == reference["tokenizer_revision"])
    if not complete:
        raise RuntimeError("Imported Cell did not retain Full-State identity and fields")
    working = state_digest(state.restore(mc._backbone, conv=False, cursor=False))
    after_import = restore_probe(mc, cell, first)
    text = record_text(second)
    advanced = mc.cells.write(cell.id, text, expected_revision=cell.revision, resume=False)
    old_after_write = restore_probe(mc, advanced, first)
    new_after_write = restore_probe(mc, advanced, second)
    probes = dict(before_export=reference["before_export"], after_import=after_import,
                  old_after_write=old_after_write, new_after_write=new_after_write)
    result = dict(bundle_integrity=complete, restored_working_state=working, pid=os.getpid(),
                  before_revision=cell.revision, after_revision=advanced.revision,
                  continued_write_text=text, continued_write_ids=second["exact"]["write_tokens"],
                  probes=probes, passed=(advanced.revision == cell.revision + 1
                                        and all(row["margin"] > 0 for row in probes.values())))
    write_json(out / "restore-reader.json", result)
    return {k: result[k] for k in ("bundle_integrity", "before_revision", "after_revision", "passed")}


def retrieval(rows):
    pairs = [(row["auto"]["ranking"], set(row["gold_cells"])) for row in rows]
    if not pairs or any(not rank or not gold for rank, gold in pairs):
        raise ValueError("Missing ranking or original relevance labels")
    return dict(recall_at_1=mean(rank[0] in gold for rank, gold in pairs),
                recall_at_2=mean(len(gold.intersection(rank[:2])) / len(gold) for rank, gold in pairs),
                full_coverage_at_2=mean(gold.issubset(rank[:2]) for rank, gold in pairs))


def multicell(mc, out):
    fixture, historical, metrics = frozen_data("multi_fixture", "multi_queries", "multi_metrics")
    original = {(r["seed"], r["prompt"]): r for r in historical if r["gold"]}
    rows = []
    for group in fixture["holdout"]:
        cells = {key: mc.cells.write(mc.cells.create(key).id, text, resume=False).id
                 for key, text in group["facts"].items()}
        stamps = {cell.id: (cell.revision, cell.state_hash) for cell in mc.cells.list()}
        for case in group["queries"]:
            if not case["relevant"]:
                continue
            h = original.pop((group["seed"], case["prompt"]))
            if (case["kind"], case["answer"], case["relevant"]) != (h["kind"], h["answer"], h["relevant"]):
                raise ValueError("Original Repair labels differ")
            history = h["candidate_control"]
            gold = case["answer"]
            distractors = [candidate for candidate in history["base"]["logp"] if candidate != gold]
            if len(distractors) != 1:
                raise ValueError("Missing original Repair distractor")
            choices = [gold, *distractors]
            wanted = [cells[key] for key in case["relevant"]]
            prompt = case["prompt"]
            row = dict(source=case, seed=group["seed"], documents=group["facts"],
                       write_ids={key: mc._backbone.tokenizer.encode(text, add_special_tokens=False)
                                  for key, text in group["facts"].items()},
                       gold_cells=wanted, historical_oracle_positive=history["oracle"]["correct"],
                       base=current_lanes(mc, prompt, choices, [], 24),
                       explicit=current_lanes(mc, prompt, choices, wanted, 24),
                       auto=current_lanes(mc, prompt, choices, "auto", 24))
            rows.append(row)
            write_json(out / "multicell-cases.json", rows)
            print(f"SDK_GATE_B_MULTICELL {len(rows)}/18", flush=True)
        if {cell.id: (cell.revision, cell.state_hash) for cell in mc.cells.list()} != stamps:
            raise RuntimeError("Read-only regression changed a Cell")
        for cell in cells.values():
            mc.cells.delete(cell)
    if original or len(rows) != 18:
        raise RuntimeError("Original Repair answerable sample coverage changed")
    found = retrieval(rows)
    baseline = {key: metrics["retrieval"][key] for key in RETRIEVAL}
    lane_valid = all(row["auto"]["selected"] and set(row["auto"]["selected"]) <= set(row["auto"]["ranking"])
                     for row in rows)
    by_kind = {}
    for kind in metrics["candidate_probability"]:
        subset = [row for row in rows if row["source"]["kind"] == kind]
        by_kind[kind] = dict(count=len(subset),
                             historical_oracle_positive=sum(row["historical_oracle_positive"] for row in subset),
                             explicit_positive=sum(row["explicit"]["margin"] > 0 for row in subset),
                             auto_positive=sum(row["auto"]["margin"] > 0 for row in subset))
    return dict(retrieval=found, historical_retrieval=baseline,
                scorer="public joint Shared Read Output Norm",
                historical_scorer="Routed Relative Residual", lane_valid=lane_valid, candidate_results=by_kind,
                passed=(lane_valid and all(found[key] + 1e-12 >= baseline[key] for key in RETRIEVAL)
                        and all(r["explicit_positive"] >= r["historical_oracle_positive"]
                                for r in by_kind.values())))



def previous_regressions():
    prior = historical_record(BRIDGE_RETRY_EVIDENCE["decision"])
    summary = historical_record(BRIDGE_RETRY_EVIDENCE["summary"])
    reused = summary["results"]
    errors = summary["errors"]
    if (prior.get("source_commit") != BRIDGE_RETRY_SOURCE
            or prior.get("format") != FORMAT or prior.get("gates", {}).get("B") != "INCOMPLETE"
            or set(reused) != {"restore", "multicell"} or set(errors) != {"bridge"}
            or "[Errno 18]" not in errors["bridge"]
            or not all(type(result.get("passed")) is bool for result in reused.values())):
        raise ValueError("Expected exactly the completed restore and multi-Cell lanes from the Bridge EXDEV run")
    return reused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("scratch", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--worker", choices=("author", "reader"))
    mode.add_argument("--bridge-retry", action="store_true")
    args = parser.parse_args()
    out, scratch = args.output, args.scratch
    if args.worker == "author":
        operation("restore-author", lambda mc: author(mc, out, scratch), out, scratch)
        return
    if args.worker == "reader":
        result = operation("restore-reader", lambda mc: continuation(mc, out, scratch), out, scratch)
        write_json(out / "restore-summary.json", result)
        return
    out.mkdir(parents=True, exist_ok=False)
    decision = dict(format=FORMAT, status="BLOCKED_MEMORY_REGRESSION",
                    source_commit=os.getenv("SDK_CLOSURE_SOURCE_COMMIT"),
                    scientific_status="DEVELOPMENT_ONLY",
                    gates=dict(A="UNVERIFIED", B="INCOMPLETE", C="WAIT_GATE_B", D="WAIT_GATE_C"))
    errors, results = {}, {}
    try:
        receipt = historical_record(GATE_A)
        if receipt["status"] != "INTEGRATION_PASS" or receipt["gates"]["A"] != "PASS":
            raise RuntimeError("Gate A has no verified passing receipt")
        decision["gates"]["A"] = "PASS"
        write_json(out / "gate-a-receipt.json", dict(provenance=GATE_A, decision=receipt))
        for name in ("dataset-manifest.json", "environment-manifest.json"):
            (out / name).write_bytes((HERE / name).read_bytes())

        def attempt(name, fn):
            try:
                results[name] = fn()
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
                print(f"SDK_GATE_B {name} {errors[name]}", flush=True)

        if args.bridge_retry:
            results.update(previous_regressions())
            decision["reused_evidence"] = BRIDGE_RETRY_EVIDENCE
            write_json(out / "reused-results.json", results)
        attempt("bridge", lambda: operation("bridge", lambda mc: bridge(mc, out), out, scratch))

        def restore_pair():
            for worker in ("author", "reader"):
                subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()),
                                str(out), str(scratch), "--worker", worker], check=True, timeout=600)
            return read_json(out / "restore-summary.json")

        if not args.bridge_retry:
            attempt("restore", restore_pair)
            attempt("multicell", lambda: operation("multicell", lambda mc: multicell(mc, out), out, scratch))
        if errors:
            decision.update(diagnosis="One or more functional regression checks were incomplete.")
        elif all(result["passed"] for result in results.values()):
            decision.update(status="MEMORY_REGRESSION_PASS", diagnosis="All three Gate B checks passed.")
            decision["gates"].update(B="PASS", C="READY_FOR_SEPARATE_QUALITY_GATE")
        else:
            decision.update(diagnosis="One or more historical functional thresholds were missed.")
            decision["gates"]["B"] = "FAIL"
    except Exception as exc:
        decision["diagnosis"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(out / "summary.json", dict(results=results, errors=errors))
        write_json(out / "decision.json", decision)


if __name__ == "__main__":
    main()
