"""T4 engineering and held-out functional acceptance for the Multi-Cell SDK."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from statistics import mean
import time
from urllib.request import urlopen

import torch
from minicells_native import MiniCells
from minicells_native.selection import calibrate, ranking
from minicells_native.query import score_cells
from minicells_native.multicell_fusion import FusionReader

from common import canonical_hash, publishable, write
from m1_full_state_bridge import check_environment
from m1_reference_capacity import digest_file
from r1_equivalence import live

FORMAT = "minicells.multicell.developer-mvp-parity.v3"
SEEDS = (104729, 130363, 155921)
# Separate facts and entities across splits. This is a frozen small development
# benchmark, with a holdout reserved for one evaluation after fitting the threshold.
WORLDS = {
    "development": (
        ("Alicia", "geologist", "Python", "Darton", "Rust", "distributed indexing",
         "Pellis", "Go", "network observability"),
        ("Malik", "surveyor", "Lua", "Sorin", "Scala", "cloud scheduling",
         "Wexley", "Julia", "reliability modeling"),
        ("Priya", "biologist", "Perl", "Fennel", "Kotlin", "packet monitoring",
         "Clyne", "Ruby", "data cataloging"),
    ),
    "holdout": (
        ("Nadia", "architect", "Julia", "Vesper", "Zig", "fault containment",
         "Kestrel", "Elixir", "traffic analysis"),
        ("Hugo", "chemist", "R", "Norvan", "Swift", "distributed mapping",
         "Ternix", "Dart", "secure messaging"),
        ("Sofia", "statistician", "Python", "Ulmar", "OCaml", "queue monitoring",
         "Bexar", "Haskell", "data quality"),
    ),
}
REFERENCE_EVIDENCE = {
    "m1_002b": ("6ceab994ab4201da26eaac5086c90b30341c19b0", "minicells-m1-002b-reference-capacity", "7f4181ce38e1"),
    "a3_4": ("16104cb09716320c76c0af4618395bb4f2d7c7d0", "minicells-m1-002a-r1-a3-4-functional-impact", "2fbb4dad15ef"),
}
TOP_K = 2
GENERATION_LIMIT = 24
SMOKE_QUESTION = "What languages are the Alder and Birch projects written in?"


def fixtures():
    cases = {}
    for split, worlds in WORLDS.items():
        cases[split] = []
        for seed, (person, job, tool, x, xlang, xwork, y, ylang, ywork) in zip(SEEDS, worlds, strict=True):
            facts = dict(
                personal=f"{person} is a {job}. {person} uses {tool}.",
                project_x=f"The {x} project is written in {xlang}. It provides {xwork}.",
                project_y=f"The {y} project is written in {ylang}. It provides {ywork}.",
            )
            if split == "development":
                prompts = (
                    ("single", f"What language does {person} use?", ["personal"], tool),
                    ("single", f"What language is {x} written in?", ["project_x"], xlang),
                    ("single", f"What language is {y} written in?", ["project_y"], ylang),
                    ("cross", f"What is {person}'s occupation and what language does {x} use?",
                     ["personal", "project_x"], f"{job} and {xlang}"),
                    ("cross", f"Which implementation languages do {x} and {y} use, in that order?",
                     ["project_x", "project_y"], f"{xlang} and {ylang}"),
                    ("distractor", f"Among the projects, what language is used for {ywork}?", ["project_y"], ylang),
                    ("no_answer", f"Who approved the budget for {x}?", [], None),
                    ("no_answer", "How long does a solar eclipse last?", [], None),
                )
            else:
                prompts = (
                    ("single", f"Name the programming language associated with {person}.", ["personal"], tool),
                    ("single", f"In which programming language was {x} implemented?", ["project_x"], xlang),
                    ("single", f"Name the implementation language of {y}.", ["project_y"], ylang),
                    ("cross", f"Give the profession of {person} followed by the programming language of {x}.",
                     ["personal", "project_x"], f"{job} and {xlang}"),
                    ("cross", f"List the programming languages of {x}, then {y}.",
                     ["project_x", "project_y"], f"{xlang} and {ylang}"),
                    ("distractor", f"Ignore {x}. What is the implementation language of the {ywork} project?",
                     ["project_y"], ylang),
                    ("no_answer", f"In which year was {y} founded?", [], None),
                    ("no_answer", "What is the freezing point of mercury?", [], None),
                )
            cases[split].append(dict(seed=seed, facts=facts, queries=[
                dict(kind=kind, prompt=prompt, relevant=labels, answer=answer)
                for kind, prompt, labels, answer in prompts]))
    return cases


def history(out):
    records = {}
    fields = {"m1_002b": ("decision.json",), "a3_4": ("decision.json", "functional_bridge_statistics.json")}
    for name, (commit, slug, run) in REFERENCE_EVIDENCE.items():
        base = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{commit}/artifacts/experiments/{slug}/{run}/"
        receipts = {}
        for field in fields[name]:
            with urlopen(base + field, timeout=30) as response:
                data = response.read()
            receipt = json.loads(data)
            receipts[field] = dict(sha256=hashlib.sha256(data).hexdigest(), value=receipt)
        records[name] = dict(commit=commit, url=base, receipts=receipts)
    capacity = records["m1_002b"]["receipts"]["decision.json"]["value"]
    a34 = records["a3_4"]["receipts"]
    if (capacity["status"] != "PASS"
            or a34["decision.json"]["value"]["functional_status"] != "NO_FUNCTIONAL_EFFECT_OBSERVED"
            or any(lane["combined"]["successes"] != 6
                   for lane in a34["functional_bridge_statistics.json"]["value"]["lanes"].values())):
        raise RuntimeError("Frozen historical regression evidence did not match")
    write(out / "historical_regressions.json", records)


def cell_signature(runtime):
    return {cell.id: dict(
        revision=cell.revision, state_hash=cell.state_hash,
        archive_sha256=digest_file(runtime.cells._store.path(cell.id)),
        checkpoint_bytes=runtime.cells._store.path(cell.id).stat().st_size)
        for cell in runtime.list_cells()}


def output(value):
    return dict(response=value.response, used=value.selected_cells, scores=value.cell_scores,
                fallback=value.fallback_reason, generated=value.generation_tokens, diagnostics=value.diagnostics)


def smoke_queries(runtime, ids):
    cases = dict(single=ids[:1], two=ids[:2], three=ids,
                 reversed=ids[::-1], weighted=ids, no_memory=[])
    rows = {name: output(runtime.query(
        SMOKE_QUESTION, cell_ids=selected, weights=[1, 2, 3] if name == "weighted" else None,
        max_new_tokens=16)) for name, selected in cases.items()}
    for name, selected in cases.items():
        if rows[name]["used"] != selected:
            raise AssertionError(f"Unexpected contributors for {name}")
    if (rows["three"]["diagnostics"]["fusion_execution_order"]
            != rows["reversed"]["diagnostics"]["fusion_execution_order"]):
        raise AssertionError("Fusion used a noncanonical Cell order")
    scored = runtime.score_candidates(SMOKE_QUESTION, ["Rust and Go", "Python and C"],
                                      cell_ids=ids[:2])
    rows["candidate_scoring"] = dict(
        **output(scored), candidate_logp=scored.candidate_logp,
        token_counts={key: len(values) for key, values in scored.candidate_token_logp.items()})
    rows["auto_without_calibration"] = output(runtime.query(SMOKE_QUESTION, max_new_tokens=2))
    auto = rows["auto_without_calibration"]
    if set(auto["scores"]) != set(ids) or auto["used"] or auto["fallback"] != "selector_uncalibrated":
        raise AssertionError("Uncalibrated Read All did not fail closed")
    return rows


@torch.inference_mode()
def live_restore_probe(runtime, cell, document):
    backbone = runtime._backbone
    tokenizer = backbone.tokenizer
    prefix = tokenizer.encode(document, add_special_tokens=False)
    query = tokenizer.encode("Question: What language does Cedar use?\nAnswer:", add_special_tokens=False)
    native = live(backbone, [prefix])
    # Match the MVP's new query boundary on both paths. The native path keeps
    # its live recurrent tensors while the other path loads the persisted Cell.
    layers = [dict(layer, conv_state=tuple([None, None] for _ in range(3)))
              for layer in native.to_legacy_cache()]
    caches = (backbone.cache_type.from_legacy_cache(layers, seen_tokens=0),
              runtime.cells._state(cell).restore(backbone, conv=False, cursor=False))
    hidden = [backbone.step(query, [cache], [1.0]) for cache in caches]
    logits = [backbone.model.lm_head(value[:, -1]).float() for value in hidden]
    if not all(bool(torch.isfinite(x).all()) for x in logits):
        raise FloatingPointError("Nonfinite logits in the Live/Full-State probe")
    return dict(max_hidden_abs=float((hidden[0].float() - hidden[1].float()).abs().max()),
                max_logit_abs=float((logits[0] - logits[1]).abs().max()),
                greedy_token_ids=[int(x.argmax()) for x in logits])


def writer(out, runtime, env):
    work = out / "work"
    a, b, c = [runtime.create_cell(name) for name in ("alder", "birch", "cedar")]
    before = cell_signature(runtime)
    runtime.write(a.id, "The Alder project is implemented in Rust.", chunk_size=4, resume=True)
    runtime.write(a.id, "Alder provides distributed computation.", expected_revision=1)
    current = cell_signature(runtime)
    if any(current[cell.id] != before[cell.id] for cell in (b, c)):
        raise AssertionError("Writing Alder changed an independent Cell")
    fork = runtime.fork_cell(a.id, "alder-branch")
    runtime.write(fork.id, "The branch targets embedded systems.")
    if cell_signature(runtime)[a.id] != current[a.id]:
        raise AssertionError("The fork changed its parent")
    runtime.delete_cell(fork.id)
    runtime.write(b.id, "The Birch project is implemented in Go.")
    cedar_document = "The Cedar project is implemented in Python."
    runtime.write(c.id, cedar_document)
    signature = cell_signature(runtime)
    runtime.export_bundle(work / "cells.bundle")
    rows = smoke_queries(runtime, [a.id, b.id, c.id])
    live_vs_full = live_restore_probe(runtime, c.id, cedar_document)
    if cell_signature(runtime) != signature:
        raise AssertionError("The write-process queries changed committed state")
    write(out / "writer.json", dict(pid=os.getpid(), env=env, ids=[a.id, b.id, c.id], states=signature,
                                    collection_bytes=(work / "cells.bundle").stat().st_size, outputs=rows,
                                    live_vs_restored=live_vs_full))
    print("MVP_WRITER_COMPLETE", flush=True)


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def candidate_control(runtime, case, gold):
    answer = case["answer"]
    if answer is None:
        return None
    if case["kind"] == "cross":
        foil = "developer and Java" if "occupation" in case["prompt"] or "profession" in case["prompt"] else "Java and C"
    else:
        foil = "Java"
    candidates = sorted([answer, foil])
    lanes = {}
    for lane, cells in (("base", []), ("oracle", gold)):
        result = runtime.score_candidates(case["prompt"], candidates, cell_ids=cells)
        values = result.candidate_logp
        lanes[lane] = dict(logp=values, token_logp=result.candidate_token_logp,
                           margin=values[answer] - values[foil],
                           correct=values[answer] > values[foil])
    return lanes


def benchmark(runtime, groups, *, development):
    rows = []
    for group in groups:
        torch.manual_seed(group["seed"])
        cells = {label: runtime.write(runtime.create_cell(label).id, text).id
                 for label, text in group["facts"].items()}
        before = cell_signature(runtime)
        try:
            for case in group["queries"]:
                gold = [cells[label] for label in case["relevant"]]
                auto = runtime.query(case["prompt"], max_new_tokens=1 if development else GENERATION_LIMIT)
                if set(auto.cell_scores) != set(cells.values()):
                    raise AssertionError("Read All did not independently score all three Cells")
                row = dict(seed=group["seed"], **case, gold=gold, scores=auto.cell_scores)
                if not development:
                    manual = runtime.query(case["prompt"], cell_ids=gold, max_new_tokens=GENERATION_LIMIT)
                    row.update(auto=output(auto), manual=output(manual),
                               candidate_control=candidate_control(runtime, case, gold),
                               selection_exact=set(auto.selected_cells) == set(gold),
                               automatic_em=case["answer"] is not None and normalized(auto.response) == normalized(case["answer"]),
                               manual_em=case["answer"] is not None and normalized(manual.response) == normalized(case["answer"]))
                rows.append(row)
            if cell_signature(runtime) != before:
                raise AssertionError("Benchmark queries changed committed Cells")
        finally:
            for cell in cells.values():
                runtime.delete_cell(cell)
        split = "development" if development else "holdout"
        print(f"MVP_SEED_COMPLETE {split} {group['seed']}", flush=True)
    return rows


def retrieval_metrics(rows):
    """Historical pooled AUROC and within-query pairwise accuracy, with tie half-credit."""
    answerable = [row for row in rows if row["gold"]]
    positives, negatives, pairs = [], [], []
    ranks = []
    for row in rows:
        scores, gold = row["scores"], set(row["gold"])
        pos = [score for key, score in scores.items() if key in gold]
        neg = [score for key, score in scores.items() if key not in gold]
        positives.extend(pos)
        negatives.extend(neg)
        if gold:
            pairs.extend(compare_scores(p, n) for p in pos for n in neg)
            ranks.append((ranking(scores), gold))

    def distribution(values):
        return dict(n=len(values), minimum=min(values), maximum=max(values), mean=mean(values))

    return dict(
        auroc=mean(compare_scores(p, n) for p in positives for n in negatives),
        pairwise_accuracy=mean(pairs), pairwise_comparisons=len(pairs),
        recall_at_1=mean(rank[0] in gold for rank, gold in ranks),
        recall_at_2=mean(len(gold.intersection(rank[:2])) / len(gold) for rank, gold in ranks),
        full_coverage_at_2=mean(gold.issubset(rank[:2]) for rank, gold in ranks),
        mrr=mean(1 / next(i for i, cell in enumerate(rank, 1) if cell in gold) for rank, gold in ranks),
        n=len(answerable), score_distribution=dict(relevant=distribution(positives), other=distribution(negatives)),
    )


def compare_scores(positive, negative):
    return float(positive > negative) + .5 * (positive == negative)


def metrics(rows):
    answerable = [r for r in rows if r["gold"]]
    negative = [r for r in rows if not r["gold"]]
    by_kind = {}
    for kind in ("single", "cross", "distractor"):
        subset = [row for row in answerable if row["kind"] == kind]
        by_kind[kind] = dict(n=len(subset), automatic_em=sum(r["automatic_em"] for r in subset),
                             manual_em=sum(r["manual_em"] for r in subset))
    candidate_metrics = {}
    for kind in ("single", "cross", "distractor"):
        controls = [row["candidate_control"] for row in answerable if row["kind"] == kind]
        candidate_metrics[kind] = dict(n=len(controls),
                                       base_correct=sum(c["base"]["correct"] for c in controls),
                                       oracle_correct=sum(c["oracle"]["correct"] for c in controls),
                                       mean_margin_delta=mean(c["oracle"]["margin"] - c["base"]["margin"]
                                                              for c in controls))
    accepted = [r for r in answerable if r["auto"]["used"]]
    return dict(
        candidate_probability=candidate_metrics,
        retrieval=retrieval_metrics(rows),
        selection=dict(exact=mean(r["selection_exact"] for r in rows),
                       no_answer_rejection=mean(not r["auto"]["used"] for r in negative),
                       no_answer_false_acceptance=mean(bool(r["auto"]["used"]) for r in negative), n=len(rows),
                       positive_n=len(answerable), no_answer_n=len(negative),
                       answerable_acceptance=len(accepted) / len(answerable),
                       cardinality_exact_when_accepted=mean(len(r["auto"]["used"]) == len(r["gold"])
                                                            for r in accepted) if accepted else None),
        composition=by_kind["cross"], generation=by_kind,
    )


def residual_audit(out, runtime, ids):
    # A bounded fixture spans a fresh query and at least one continued chunk.
    backbone = runtime._backbone
    tokenizer = backbone.tokenizer
    prompt = "Question: " + " ".join([SMOKE_QUESTION] * 6) + "\nAnswer:"
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if len(tokens) <= 64:
        raise AssertionError("Residual audit did not reach a second recurrent chunk")
    chunks = []
    shared_scores = {}
    with runtime._operation():
        scores = score_cells(runtime, FusionReader(backbone), tokens, ids,
                             shared_scores=shared_scores, audit=chunks)
    parity_records = [row for chunk in chunks for row in chunk["entries"] if "slot" in row]
    summary = {}
    for field in ("native_output", "native_final_state"):
        results = [row[field] for row in parity_records]
        summary[field] = dict(calls=len(results), failed=sum(not row["passed"] for row in results),
                              max_abs=max((row.get("max_abs", 0.0) for row in results), default=0.0))
    for chunk in chunks:
        if chunk["layer_count"] != backbone.layer_count:
            raise AssertionError("Residual audit did not cover every backbone layer")
        shared = {(row["layer"], row["slot"]) for row in chunk["entries"] if row.get("shared")}
        if len(shared) != backbone.layer_count * len(ids):
            raise AssertionError("Residual audit did not cover the shared Bank for every layer and Cell")
    write(out / "residual_parity_trace.json", dict(
        summary=summary, chunks=chunks, routed_residual_scores=scores, shared_read_output_norm=shared_scores))
    if not parity_records or any(entry["failed"] for entry in summary.values()):
        raise AssertionError("Native-to-sidecar parity gate failed. See residual_parity_trace.json")
    print("MVP_NATIVE_RESIDUAL_PARITY_PASS", flush=True)


def reader(out, runtime, env):
    original = load(out / "writer.json")
    if original["pid"] == os.getpid() or original["env"] != env:
        raise AssertionError("The reader must use a fresh process and the audited runtime")
    restored = runtime.import_bundle(out / "work" / "cells.bundle")
    if {cell.id for cell in restored} != set(original["ids"]) or cell_signature(runtime) != original["states"]:
        raise AssertionError("The restored collection differs from the writer")
    smoke = smoke_queries(runtime, original["ids"])
    residual_audit(out, runtime, original["ids"])
    if cell_signature(runtime) != original["states"]:
        raise AssertionError("Restore-process queries changed committed state")
    baseline = original["outputs"]
    score_deltas = {key: smoke["auto_without_calibration"]["scores"][key] - score
                    for key, score in baseline["auto_without_calibration"]["scores"].items()}
    write(out / "reader.json", dict(pid=os.getpid(), states=original["states"], outputs=smoke,
          same_generation={key: value["response"] == baseline[key]["response"] for key, value in smoke.items()
                           if key != "candidate_scoring"},
          candidate_logp_deltas={key: value - baseline["candidate_scoring"]["candidate_logp"][key]
                                 for key, value in smoke["candidate_scoring"]["candidate_logp"].items()},
          score_deltas=score_deltas,
          permutation_match=smoke["three"]["response"] == smoke["reversed"]["response"]))
    print("MVP_FRESH_READER_RESTORED", flush=True)
    for cell in restored:
        runtime.delete_cell(cell.id)
    fixtures_by_split = load(out / "fixture.json")
    dev = benchmark(runtime, fixtures_by_split["development"], development=True)
    write(out / "development_scores.json", dev)
    artifact = calibrate([dict(scores=row["scores"], relevant=row["gold"]) for row in dev],
                         runtime._backbone.identity, TOP_K,
                         development_id=canonical_hash(fixtures_by_split["development"]))
    write(out / "selection_calibration.json", artifact)
    if runtime.configure_selector(artifact) != "calibrated":
        raise AssertionError("Threshold artifact did not bind to the benchmark model")
    # The original holdout has already been observed. Replay it only for regression.
    holdout = benchmark(runtime, fixtures_by_split["holdout"], development=False)
    write(out / "holdout_queries.json", holdout)
    rows = [r["auto"] for r in holdout]
    metric = metrics(holdout)
    metric["evaluation_scope"] = "HISTORICAL_DEVELOPMENT_REPLAY"
    metric["development_retrieval"] = retrieval_metrics(dev)
    metric["per_seed"] = {seed: metrics([r for r in holdout if r["seed"] == seed]) for seed in SEEDS}
    queries_per_second = len(rows) / sum(row["diagnostics"]["total_seconds"] for row in rows)
    metric["performance"] = dict(
        checkpoint_bytes={key: state["checkpoint_bytes"] for key, state in original["states"].items()},
        serialized_working_state_bytes=sum(state["checkpoint_bytes"] for state in original["states"].values()),
        mean_read_all_seconds=mean(r["diagnostics"]["scoring_seconds"] for r in rows),
        mean_query_seconds=mean(r["diagnostics"]["total_seconds"] for r in rows),
        two_cell_fusion_seconds=smoke["two"]["diagnostics"]["fusion_seconds"],
        peak_gpu_bytes=max(r["diagnostics"]["peak_gpu_bytes"] for r in rows),
        peak_query_working_gpu_bytes=max(r["diagnostics"]["working_peak_gpu_bytes"] for r in rows),
        generation_tokens_per_second=sum(r["generated"] for r in rows) /
        sum(r["diagnostics"]["generation_seconds"] for r in rows),
        queries_per_second=queries_per_second,
    )
    write(out / "metrics.json", metric)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", choices=("writer", "reader"))
    args = parser.parse_args()
    out = args.output.resolve()
    if args.worker:
        with MiniCells.load(storage=out / "work" / args.worker, selection_top_k=TOP_K) as runtime:
            env = check_environment(runtime)
            {"writer": writer, "reader": reader}[args.worker](out, runtime, env)
        return
    (out / "work").mkdir(parents=True)
    started = time.monotonic()
    result = dict(experiment="MiniCells Multi-Cell Developer MVP", status="FAIL", engineering_status="FAIL",
                  functional_status="NOT_RUN", scientific_status="DEVELOPMENT_ONLY",
                  r1_a_status="NOT_PASSED", r1_b_status="NOT_AUTHORIZED", capacity_status="NOT_RUN_BY_SCOPE")
    try:
        frozen = fixtures()
        write(out / "fixture.json", frozen)
        result["fixture_sha256"] = canonical_hash(frozen)
        history(out)
        for worker in ("writer", "reader"):
            subprocess.run([sys.executable, "-u", __file__, str(out), "--worker", worker], check=True)
        score = load(out / "metrics.json")
        quality_complete = (score["selection"]["exact"] == 1
                            and all(row["automatic_em"] == row["manual_em"] == row["n"]
                                    for row in score["generation"].values()))
        functional_status = "ALL_TEST_CASES_MET" if quality_complete else "LIMITATIONS_OBSERVED"
        result.update(status="PASS", engineering_status="PASS", functional_status=functional_status,
                      diagnosis="Three native Cells were independently written, queried and restored in a fresh process.",
                      next_action="Review ranking, rejection, cardinality, candidate probability and free generation separately.",
                      holdout=score)
    except Exception as exc:
        result.update(diagnosis=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        publishable(out, FORMAT, result, started)
        decision = load(out / "decision.json")
        write(out / "decision.json", dict(decision, **{key: result[key] for key in (
            "functional_status", "scientific_status", "r1_a_status", "r1_b_status", "capacity_status")}))
        if result["engineering_status"] == "PASS":
            with (out / "report.md").open("a", encoding="utf-8") as stream:
                stream.write("\n## Historical development replay metrics\n\n")
                stream.write("\n".join(f"- {key} — {value}" for key, value in result["holdout"].items()
                                       if key != "per_seed") + "\n")


if __name__ == "__main__":
    main()
