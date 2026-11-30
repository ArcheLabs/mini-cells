"""Development vertical slice for Native Natural Memory 001."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import re
import resource
from statistics import mean, median, quantiles
import time

import torch
from minicells_native import MiniCells, NativeRetrieval
from minicells_native.multicell_fusion import FusionReader
from minicells_native.native_memory import METHODS

from associative_retrieval_002_fixture import generate as historical_fixtures
from common import canonical_hash, write
from m1_full_state_bridge import check_environment
from multicell_developer_mvp import cell_signature, normalized
from multicell_generalization import encode_query, shared_scores
from multicell_score_comparison import summarize as ranking_metrics
from native_natural_memory_fixture import audit, fixture, FIXTURE_HASHES, SEEDS

EXPERIMENT = "MINICELLS-NATIVE-NATURAL-MEMORY-001"
FORMAT = "minicells.native-natural-memory-001.v1"
MAX_GENERATION = 12
BOOTSTRAP_SEED = 997057
BOOTSTRAP_REPEATS = 2000
OBJECTIVE = {"first_hop": .85, "dual_exact": .80, "conditional_second": .90, "single_extra": .02, "dual_extra": .05}


def policies():
    return {name: NativeRetrieval(name, max_hops=1 if name == "shared_norm" else 2) for name in METHODS}


def write_group(runtime, group):
    ids = sorted(runtime.create_cell("Native memory experiment").id for _ in group["facts"])
    slots = dict(zip(sorted(group["facts"]), ids, strict=True))
    durations = []
    for label in group["write_order"]:
        receipt = runtime.write(slots[label], group["facts"][label], chunk_size=32, resume=False)
        durations.append(receipt.write_diagnostics["write_latency"])
    return slots, durations


def restore_proof(runtime, prompt):
    signature = cell_signature(runtime)
    result = {}
    for name, policy in policies().items():
        retrieval = runtime.retrieve_memory(prompt, retrieval=policy)
        result[name] = {key: retrieval[key] for key in ("selected_cells", "first_hop_ranking", "second_hop_ranking")}
    if cell_signature(runtime) != signature:
        raise RuntimeError("Query modified persisted state")
    return dict(signature=signature, retrieval=result)


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    group = fixture("development")[0]
    with MiniCells.load(storage=out / "registry", max_cells=6) as runtime:
        write(out / "environment.json", check_environment(runtime))
        if any(parameter.requires_grad for parameter in runtime._backbone.model.parameters()):
            raise RuntimeError("The backbone is not frozen")
        slots, _ = write_group(runtime, group)
        cell = runtime.get_cell(slots[group["queries"][1]["first"]])
        fork = runtime.fork_cell(cell.id)
        if fork.state_hash != cell.state_hash or fork.id == cell.id:
            raise RuntimeError("Fork did not preserve independent Full-State identity")
        changed = runtime.write(fork.id, "This additional record belongs only to the fork.", resume=False)
        if (runtime.get_cell(cell.id) != cell or changed.state_hash == fork.state_hash
                or changed.revision <= fork.revision or not runtime.cells.revisions(fork.id)):
            raise RuntimeError("Append, revision or fork isolation failed")
        runtime.delete_cell(fork.id)
        prompt = group["queries"][1]["prompt"]
        proof = restore_proof(runtime, prompt)
        runtime.export_bundle(out / "restore.bundle")
        write(out / "restore_reference.json", dict(proof, prompt=prompt, producer_pid=os.getpid()))
    print("NATIVE_MEMORY_PREPARE_PASS", flush=True)


def verify_restore(out, *, require_fresh=False):
    saved = json.loads((out / "restore_reference.json").read_text(encoding="utf-8"))
    with MiniCells.load(storage=out / "imported", max_cells=5) as runtime:
        imported = runtime.import_bundle(out / "restore.bundle")
        after = restore_proof(runtime, saved["prompt"])
        checks = {key: after[key] == saved[key] for key in ("signature", "retrieval")}
        checks["imported_five_cells"] = len(imported) == 5
        distinct_processes = saved["producer_pid"] != os.getpid()
        if require_fresh:
            checks["fresh_process"] = distinct_processes
        write(out / "restore_result.json", dict(checks=checks, after=after,
                                                producer_pid=saved["producer_pid"], consumer_pid=os.getpid()))
        if not all(checks.values()):
            raise RuntimeError("Fresh-process Full-State export/import and ranking parity failed")


def ar002_shared_parity(runtime):
    fixtures, _ = historical_fixtures()
    traces = []
    for kind, groups in fixtures.items():
        group = groups[0]
        slots, _ = write_group(runtime, group)
        try:
            for query in group["queries"]:
                prompt = query["prompt"]
                tokenizer = runtime._backbone.tokenizer
                tokens = tokenizer.encode(f"Question: {prompt}\nAnswer:", add_special_tokens=False)
                ref = shared_scores(runtime, FusionReader(runtime._backbone), tokens, slots)
                current = runtime.retrieve_memory(prompt, retrieval=NativeRetrieval())["first_hop_scores"]
                delta = max(abs(value - current[slots[label]]) for label, value in ref.items())
                ranks_equal = sorted(ref, key=lambda key: (-ref[key], key)) == sorted(
                    ref, key=lambda key: (-current[slots[key]], key))
                traces.append(dict(dataset_class=kind, query_id=query["query_id"], max_abs=delta, ranking_equal=ranks_equal))
                if delta != 0 or not ranks_equal:
                    raise RuntimeError("SDK Shared Norm differs from the AR002 reference trajectory")
        finally:
            for cell in slots.values():
                runtime.delete_cell(cell)
    return traces


def select(route, threshold):
    first = route["first_hop_ranking"][:1]
    margin = route["second_hop_margin"]
    return list(first) + (route["second_hop_ranking"][:1] if margin is not None and margin >= threshold else [])


def fit_policy(rows):
    thresholds = {}
    for name in METHODS[1:]:
        margins = sorted({row["routes"][name]["second_hop_margin"] for row in rows})
        if None in margins:
            raise ValueError("Training did not rank enough candidates")

        def balanced(cut):
            return mean(mean(set(select(row["routes"][name], cut)) == set(row["gold_cells"])
                             for row in rows if row["kind"] == kind) for kind in ("single", "dual"))

        thresholds[name] = max([*margins, math.nextafter(margins[-1], math.inf)], key=lambda cut: (balanced(cut), cut))
    return thresholds


def score_route(runtime, prompt, slots, policy):
    route = runtime.retrieve_memory(prompt, retrieval=policy, cell_ids=list(slots.values()))
    labels = {cell: label for label, cell in slots.items()}
    for key in ("first_hop_scores", "second_hop_scores"):
        route[key] = {labels[cell]: value for cell, value in route[key].items()}
    for key in ("first_hop_ranking", "second_hop_ranking", "selected_cells"):
        route[key] = [labels[cell] for cell in route[key]]
    return route


def answer_lanes(runtime, prompt, query, slots, auto):
    gold = query["gold"]
    selected = {name: [slots[label] for label in labels] for name, labels in (
        ("no_memory", ()), ("full_read", sorted(slots)), ("automatic", auto), ("oracle", query["gold_cells"]))}
    lanes, cached = {}, {}
    for name, cells in selected.items():
        key = tuple(sorted(cells))
        if key not in cached:
            score = runtime.score_candidates(prompt, query["answers"], cell_ids=list(key))
            result = runtime.query(prompt, cell_ids=list(key), temperature=0, max_new_tokens=MAX_GENERATION)
            words = re.findall(r"\b[^\W_]+\b", result.response.casefold())
            extracted = next((word for word in words if word in query["answers"]), None)
            margin = score.candidate_logp[gold] - max(v for candidate, v in score.candidate_logp.items() if candidate != gold)
            cached[key] = dict(logp=score.candidate_logp, token_logp=score.candidate_token_logp, margin=margin,
                               candidate_correct=margin > 0, text=result.response,
                               exact_match=normalized(result.response) == normalized(gold),
                               containment=gold in words, extraction_correct=extracted == gold,
                               eos_terminated=result.diagnostics["eos_terminated"],
                               excessive_continuation=extracted == gold and len(words) > words.index(gold) + 1,
                               joint_read_seconds=result.diagnostics["fusion_seconds"],
                               generation_seconds=result.diagnostics["generation_seconds"],
                               peak_vram=result.diagnostics["peak_gpu_bytes"])
        lanes[name] = cached[key]
    return lanes


def collect(runtime, groups, split, path, thresholds=None, method=None):
    rows = []
    with path.open("x", encoding="utf-8") as stream:
        for i, group in enumerate(groups, 1):
            slots, write_latencies = write_group(runtime, group)
            try:
                signature = cell_signature(runtime)
                for query in group["queries"]:
                    prompt = query["prompt"]
                    tokens, width = encode_query(runtime._backbone.tokenizer,
                                                 dict(query, id=group["group"], candidates=query["answers"]))
                    if width != 1:
                        raise ValueError("Candidate preflight requires equal single-token answers")
                    routes = {name: score_route(runtime, prompt, slots, pol) for name, pol in policies().items()}
                    baseline = routes["shared_norm"]
                    if any(route["first_hop_ranking"] != baseline["first_hop_ranking"] for route in routes.values()):
                        raise RuntimeError("A method changed the first-hop trajectory")
                    gold = [query["first"], query["second"]] if query["second"] else [query["first"]]
                    row = dict(group=group["group"], family=group["family"], seed=group["seed"], kind=query["kind"],
                               prompt_tokens=len(tokens), routes=routes, write_seconds=write_latencies,
                               persisted_bytes=sum(runtime.cells._store.path(cell).stat().st_size for cell in slots.values()),
                               gold_cells=gold, gold=query["gold"], answers=query["answers"])
                    if thresholds is not None:
                        row["selected"] = {name: select(routes[name], thresholds.get(name, 0.)) for name in METHODS}
                    if method is not None:
                        row["answer_lanes"] = answer_lanes(runtime, prompt, row, slots, row["selected"][method])
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                if signature != cell_signature(runtime):
                    raise RuntimeError("An evaluation modified persisted Cell revisions")
            finally:
                for cell in slots.values():
                    runtime.delete_cell(cell)
            print(f"NATIVE_MEMORY_GROUP {split} {i}/{len(groups)}", flush=True)
    return rows


def retrieval_summary(rows):
    by_method = {}
    for method in METHODS:
        first = [dict(relevant=[row["gold_cells"][0]], scores={"first": row["routes"][method]["first_hop_scores"]})
                 for row in rows]
        dual = [row for row in rows if row["kind"] == "dual"]
        admitted = [row for row in dual if row["routes"][method]["first_hop_ranking"][0] == row["gold_cells"][0]]

        def exact(row):
            return set(row["selected"][method]) == set(row["gold_cells"])

        def extra(row):
            return bool(set(row["selected"][method]) - set(row["gold_cells"]))

        single = [row for row in rows if row["kind"] == "single"]
        by_method[method] = dict(
            examples=len(rows), first_hop=ranking_metrics(first, "first"),
            single_exact=sum(map(exact, single)) / len(single), dual_exact=sum(map(exact, dual)) / len(dual),
            exact_count=sum(map(exact, rows)), conditional_entry=len(admitted),
            conditional_second_top1=sum(row["routes"][method]["second_hop_ranking"][:1] == row["gold_cells"][1:]
                                        for row in admitted),
            conditional_second_selected=sum(row["gold_cells"][1] in row["selected"][method] for row in admitted),
            single_extra=sum(map(extra, single)) / len(single), dual_extra=sum(map(extra, dual)) / len(dual),
            miss_rate=mean(bool(set(row["gold_cells"]) - set(row["selected"][method])) for row in rows))
    return by_method


def bootstrap_interval(rows, kind, measure):
    groups_by_seed = defaultdict(dict)
    for row in rows:
        if row["kind"] == kind:
            groups_by_seed[row["seed"]][row["group"]] = measure(row)
    groups = [list(stratum.values()) for stratum in groups_by_seed.values()]
    rng = random.Random(BOOTSTRAP_SEED)
    estimates = sorted(mean(v for stratum in groups for v in rng.choices(stratum, k=len(stratum)))
                       for _ in range(BOOTSTRAP_REPEATS))
    return [estimates[int((len(estimates) - 1) * p)] for p in (.025, .975)]


def intervals(rows):
    retrieval, qa = {}, {}
    for kind in ("single", "dual"):
        retrieval[kind] = {method: {
            "first_hop": bootstrap_interval(rows, kind, lambda row: row["routes"][method]["first_hop_ranking"][0] ==
                                             row["gold_cells"][0]),
            "exact_cell_set": bootstrap_interval(rows, kind, lambda row: set(row["selected"][method]) ==
                                                 set(row["gold_cells"]))}
            for method in METHODS}
        qa[kind] = {f"{left}_minus_{right}": {field: bootstrap_interval(
            rows, kind, lambda row: row["answer_lanes"][left][field] - row["answer_lanes"][right][field])
            for field in ("candidate_correct", "margin", "exact_match")}
            for left, right in (("automatic", "no_memory"), ("automatic", "oracle"),
                                ("oracle", "no_memory"), ("full_read", "no_memory"))}
    return dict(retrieval=retrieval, paired_answer_quality=qa)


def development(out, *, require_fresh=False):
    verify_restore(out, require_fresh=require_fresh)
    splits = {name: fixture(name) for name in SEEDS}
    audit(splits)
    hashes = {name: canonical_hash(groups) for name, groups in splits.items()}
    if hashes != FIXTURE_HASHES:
        raise ValueError("The frozen fixture hashes differ")
    write(out / "fixture_manifest.json", hashes)
    with MiniCells.load(storage=out / "evaluation", max_cells=5) as runtime:
        for name in ("training", "development"):
            write(out / f"{name}_fixture.json", splits[name])
            for group in splits[name]:
                for query in group["queries"]:
                    _, width = encode_query(runtime._backbone.tokenizer,
                                            dict(query, id=group["group"], candidates=query["answers"]))
                    if width != 1:
                        raise ValueError("Frozen candidates are not single-token")
        write(out / "ar002_shared_parity.json", ar002_shared_parity(runtime))
        training = collect(runtime, splits["training"], "training", out / "training_rows.jsonl")
        thresholds = fit_policy(training)
        selected_method = max(METHODS[1:], key=lambda method: mean(
            set(select(row["routes"][method], thresholds[method])) == set(row["gold_cells"]) for row in training))
        write(out / "development_policy.json", dict(thresholds=thresholds, answer_method=selected_method,
                                                    objective=OBJECTIVE, scope="development_only"))
        dev = collect(runtime, splits["development"], "development", out / "development_rows.jsonl", thresholds, selected_method)
    metrics = retrieval_summary(dev)
    scores = metrics[selected_method]
    denominator = scores["conditional_entry"]
    tests = dict(first_hop=scores["first_hop"]["recall_at_1"] >= OBJECTIVE["first_hop"],
                 dual_exact=scores["dual_exact"] >= OBJECTIVE["dual_exact"],
                 conditional_second=denominator > 0 and scores["conditional_second_selected"] / denominator >= OBJECTIVE["conditional_second"],
                 single_extra=scores["single_extra"] <= OBJECTIVE["single_extra"],
                 dual_extra=scores["dual_extra"] <= OBJECTIVE["dual_extra"])
    by_family = {family: retrieval_summary([row for row in dev if row["family"] == family])
                 for family in sorted({row["family"] for row in dev})}
    answer = {}
    for kind in ("single", "dual"):
        rows = [row for row in dev if row["kind"] == kind]
        answer[kind] = {name: {key: mean(row["answer_lanes"][name][key] for row in rows) for key in (
            "candidate_correct", "margin", "exact_match", "containment", "extraction_correct", "eos_terminated",
            "excessive_continuation")} for name in rows[0]["answer_lanes"]}
    lanes = [lane for row in dev for lane in row["answer_lanes"].values()]
    samples = dict(write=[latency for row in dev if row["kind"] == "single" for latency in row["write_seconds"]],
                   first_hop=[row["routes"][selected_method]["first_hop_seconds"] for row in dev],
                   second_hop=[row["routes"][selected_method]["second_hop_seconds"] for row in dev],
                   joint_read=[lane["joint_read_seconds"] for lane in lanes],
                   generation=[lane["generation_seconds"] for lane in lanes],
                   working_cache_bytes=[row["routes"][selected_method]["working_cache_peak_bytes"] for row in dev],
                   persisted_cell_bytes=[row["persisted_bytes"] for row in dev])
    performance = {name: dict(p50=median(values), p95=quantiles(values, n=100, method="inclusive")[94])
                   for name, values in samples.items()}
    gpu = [lane["peak_vram"] for lane in lanes if lane["peak_vram"] is not None]
    performance.update(peak_vram_bytes=max(gpu, default=None),
                       peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       candidate_cells=5, larger_capacity_status="NOT_EVALUATED")
    write(out / "metrics.json", dict(retrieval=metrics, by_family=by_family, performance=performance,
                                    by_seed={seed: retrieval_summary([row for row in dev if row["seed"] == seed])
                                             for seed in SEEDS["development"]},
                                    answer_quality=answer, bootstrap_seed=BOOTSTRAP_SEED,
                                    bootstrap_repeats=BOOTSTRAP_REPEATS, confidence_intervals=intervals(dev)))
    return dict(status="LIMITATIONS_OBSERVED" if not all(tests.values()) else "DEVELOPMENT_GATES_MET",
                engineering_status="PASS", scientific_status="DEVELOPMENT_ONLY", development_gates=tests,
                chosen_on_training=selected_method, holdout_status="NOT_EVALUATED",
                diagnosis="Completed development on new natural-language families with frozen model weights.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "development"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    args = parser.parse_args()
    identity = json.loads(args.provenance.read_text())
    required = ("script_version_id", "source_commit", "wheel_sha256", "execution_bundle_sha256")
    if not all(identity.get(key) for key in required):
        parser.error("The production launcher must supply a complete execution identity")
    if args.stage == "prepare":
        prepare(args.output)
        return
    started = time.monotonic()
    result = dict(identity, experiment=EXPERIMENT, format=FORMAT, status="INCONCLUSIVE",
                  engineering_status="FAIL", scientific_status="NOT_EVALUATED", holdout_status="NOT_EVALUATED")
    try:
        result.update(development(args.output, require_fresh=True))
        environment = json.loads((args.output / "environment.json").read_text())
        model = environment["model"]
        result.update(model_fingerprint=model["weights_sha256"], tokenizer_fingerprint=model["tokenizer_hash"],
                      config_sha256=model["config_hash"], fixture_hashes=FIXTURE_HASHES)
    except Exception as exc:
        result["diagnosis"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        write(args.output / "decision.json", result)
        write(args.output / "result.json", result)
        (args.output / "report.md").write_text(
            f"# {EXPERIMENT}\n\n**{result['status']}**\n\n{result.get('diagnosis', '')}\n\n"
            "The independent holdout was reserved. See metrics.json for development retrieval and QA.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
