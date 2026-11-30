"""MINICELLS-MULTICELL-GENERALIZATION-001 on the frozen joint Shared reader."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
from statistics import mean
import time
from types import SimpleNamespace

import torch
from minicells_native import MiniCells
from minicells_native.multicell_fusion import FusionReader
from minicells_native.query import SELECTIVE, SharedNorm, new_query_cache
from minicells_native.selection import ranking

from common import canonical_hash, publishable, write
from m1_full_state_bridge import check_environment
from multicell_developer_mvp import cell_signature, normalized
from multicell_score_comparison import summarize

FORMAT = "minicells.multicell.generalization-001.v1"
SCORE = "shared_read_output_norm"
LANES = ("full_read", "oracle", "automatic")
LABELS = ("A", "B", "C", "D", "E")
SEEDS = {"development": (438311, 438523, 438701), "holdout": (629281, 629467, 629719)}
GROUPS_PER_SEED = {"development": 8, "holdout": 12}
FIXTURE_HASHES = {
    "development": "ff348a4a3e8587f59b7b61567b74d75c18980ce79ba2aa2508a7c34355600656",
    "holdout": "54b4ba19c79e19c35c33e6c10e781393e5bd5dc46d47bc626e12b90b3a964a70",
}
MAX_NEW_TOKENS = 16


def fixture(split):
    """Deterministic recipes with separate domains, entity namespaces and query templates."""
    data = []
    for seed in SEEDS[split]:
        rng = random.Random(seed)
        for index in range(GROUPS_PER_SEED[split]):
            dev = split == "development"
            prefix = "Devon" if dev else "Ravelle"
            uid = f"{prefix}-{seed}-{index:02}"
            subjects = [f"{uid}-K", f"{uid}-M"]
            links = [f"{uid}-S4", f"{uid}-S5"]
            assignment = random.Random(f"{seed}:{index}:roles")
            assignment.shuffle(subjects)
            assignment.shuffle(links)
            subject, peer = subjects
            link, foil_link = links
            colors = ["red", "green", "blue", "yellow"] if dev else ["black", "white", "pink", "orange"]
            rng.shuffle(colors)
            marker, answer, near, foil = colors
            if dev:
                texts = (
                    f"Field station {subject} uses relay {link}. Its inspection stripe is {marker}.",
                    f"Relay {link} emits a {answer} signal in the morning report.",
                    f"Field station {peer} uses relay {foil_link}. Its inspection stripe is {near}.",
                    f"Relay {foil_link} emits a {foil} signal in the morning report.",
                    f"Field station {subject} has a {near} service tag on the spare battery.",
                )
                single = f"What color is the inspection stripe at field station {subject}? Give the color only."
                dual = f"Find the relay used by field station {subject}. What signal color does it emit in the morning report?"
            else:
                texts = (
                    f"Museum object {subject} is assigned to cabinet {link}. The display placard is {marker}.",
                    f"Cabinet {link} is secured by a {answer} seal during transit.",
                    f"Museum object {peer} is assigned to cabinet {foil_link}. The display placard is {near}.",
                    f"Cabinet {foil_link} is secured by a {foil} seal during transit.",
                    f"Museum object {subject} has a {near} protective sleeve during transit.",
                )
                single = f"State the color shown on the display placard for museum object {subject}."
                dual = f"For the cabinet assigned to museum object {subject}, name the seal color used during transit."
            labels = list(LABELS)
            rng.shuffle(labels)
            queries = [
                dict(id=f"{uid}-single", kind="single", prompt=single,
                     relevant=[labels[0]], gold=marker, candidates=sorted(colors)),
                dict(id=f"{uid}-dual", kind="dual", prompt=dual,
                     relevant=sorted(labels[:2]), gold=answer, candidates=sorted(colors)),
            ]
            data.append(dict(group=uid, seed=seed, facts=dict(zip(labels, texts, strict=True)), queries=queries))
    return data


def check_fixtures(fixtures):
    if {key: canonical_hash(value) for key, value in fixtures.items()} != FIXTURE_HASHES:
        raise ValueError("Frozen fixture identity differed from the protocol")
    dev, holdout = (fixtures[key] for key in ("development", "holdout"))
    for key, values in fixtures.items():
        if Counter(group["seed"] for group in values) != dict.fromkeys(SEEDS[key], GROUPS_PER_SEED[key]):
            raise ValueError("Unexpected seed distribution")
    for make_set in (
        lambda rows: {g["group"] for g in rows},
        lambda rows: {q["prompt"] for g in rows for q in g["queries"]},
        lambda rows: {t for g in rows for t in g["facts"].values()},
        lambda rows: {a for g in rows for q in g["queries"] for a in q["candidates"]},
    ):
        if make_set(dev) & make_set(holdout):
            raise ValueError("Development and holdout fixtures overlap")


def encode_query(tokenizer, query):
    text = f"Question: {query['prompt']}\nAnswer:"
    ids = tokenizer.encode(text, add_special_tokens=False)
    counts = set()
    for answer in query["candidates"]:
        full = tokenizer.encode(text + " " + answer, add_special_tokens=False)
        if full[:len(ids)] != ids:
            raise ValueError(f"Candidate changed prompt token boundary for {query['id']}")
        counts.add(len(full) - len(ids))
    if len(counts) != 1 or min(counts) < 1 or not 1 <= len(ids) <= 64:
        raise ValueError(f"Candidate length or historical read envelope mismatch for {query['id']}")
    return ids, counts.pop()


@torch.inference_mode()
def shared_scores(runtime, reader, ids, slots):
    order = sorted(slots, key=slots.__getitem__)
    norms = [SharedNorm() for _ in order]
    with runtime._operation():
        caches = [new_query_cache(runtime, reader, slots[label]) for label in order]
        diagnostics = SimpleNamespace(shared_norm_by_cell=lambda i, value: norms[i].shared_norm(value),
                                      timing=True, removed_unit=None, measure=lambda *_: nullcontext())
        hidden = reader.step(ids, caches, SELECTIVE, diagnostics=diagnostics, preview=True)
        if not bool(torch.isfinite(hidden).all()):
            raise FloatingPointError("Nonfinite joint Shared hidden state")
        scores = {label: norm.score() for label, norm in zip(order, norms, strict=True)}
    return scores


def top_gap(scores, ranked):
    first, second = (scores[cell] for cell in ranked[:2])
    return 0.0 if first == 0 else (first - second) / first


def choose(scores, gap):
    ranked = ranking(scores)
    return ranked[:2] if top_gap(scores, ranked) <= gap else ranked[:1]


def calibrate(dev):
    gaps = sorted({top_gap(row["scores"], ranking(row["scores"])) for row in dev})

    def successes(gap):
        return mean(set(choose(row["scores"], gap)) == set(row["relevant"]) for row in dev)

    candidates = [math.nextafter(gaps[0], -math.inf), *gaps]
    score, neg_gap = max((successes(gap), -gap) for gap in candidates)
    return dict(score=SCORE, comparison="relative_top_two_gap_lte", gap=-neg_gap, max_cells=2,
                development_exact_selection=score, development_count=len(dev))


def evaluate_lane(runtime, query, cells):
    scores = runtime.score_candidates(query["prompt"], query["candidates"], cell_ids=cells)
    answer = query["gold"]
    logp = scores.candidate_logp
    margin = logp[answer] - max(value for key, value in logp.items() if key != answer)
    generation = runtime.query(query["prompt"], cell_ids=cells, temperature=0, max_new_tokens=MAX_NEW_TOKENS)
    return dict(logp=logp, token_logp=scores.candidate_token_logp, margin=margin, candidate_correct=margin > 0,
                generation=generation.response,
                generation_exact_match=normalized(generation.response) == normalized(answer))


def run_group(runtime, group, policy=None):
    reader = FusionReader(runtime._backbone)
    ids = sorted(runtime.create_cell("Generalization fixture").id for _ in LABELS)
    slots = dict(zip(LABELS, ids, strict=True))
    try:
        for label in LABELS:
            runtime.write(slots[label], group["facts"][label], chunk_size=32, resume=False)
        state = cell_signature(runtime)
        rows = []
        for query in group["queries"]:
            tokens, candidate_length = encode_query(runtime._backbone.tokenizer, query)
            scores = shared_scores(runtime, reader, tokens, slots)
            row = dict(id=query["id"], seed=group["seed"], group=group["group"], kind=query["kind"],
                       relevant=query["relevant"], gold=query["gold"], scores=scores, ranked=ranking(scores),
                       state_hashes={label: state[cell]["state_hash"] for label, cell in slots.items()},
                       candidate_token_count=candidate_length)
            if policy is not None:
                selected = choose(scores, policy["gap"])
                lane_cells = dict(full_read=list(LABELS), oracle=query["relevant"], automatic=selected)
                row["selection_exact"] = set(selected) == set(query["relevant"])
                row["lanes"] = {lane: dict(cell_labels=labels, **evaluate_lane(
                    runtime, query, [slots[label] for label in labels])) for lane, labels in lane_cells.items()}
            rows.append(row)
        if cell_signature(runtime) != state:
            raise RuntimeError("A ranking or QA lane modified the committed Cell state")
        return rows
    finally:
        for cell in ids:
            runtime.delete_cell(cell)


def summarize_qa(rows):
    retrieval_rows = [dict(relevant=row["relevant"], scores={SCORE: row["scores"]}) for row in rows]
    return dict(n=len(rows), retrieval=summarize(retrieval_rows, SCORE),
                exact_selection=sum(row["selection_exact"] for row in rows),
                cardinality_correct=sum(len(row["lanes"]["automatic"]["cell_labels"]) == len(row["relevant"])
                                        for row in rows),
                lanes={lane: dict(candidate_top1=sum(row["lanes"][lane]["candidate_correct"] for row in rows),
                                 mean_candidate_margin=mean(row["lanes"][lane]["margin"] for row in rows),
                                 free_generation_em=sum(row["lanes"][lane]["generation_exact_match"]
                                                        for row in rows)) for lane in LANES})


def paired_qa(rows):
    """Group-paired point estimates plus seed-stratified percentile intervals."""
    contrasts = (("oracle", "full_read"), ("automatic", "oracle"), ("automatic", "full_read"))
    fields = ("candidate_correct", "margin", "generation_exact_match")
    by_seed = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_seed[row["seed"]][row["group"]].append(row)
    strata = [list(groups.values()) for _, groups in sorted(by_seed.items())]

    def deltas(sample):
        return {f"{left}_minus_{right}": {
            field: mean(row["lanes"][left][field] - row["lanes"][right][field] for row in sample)
            for field in fields} for left, right in contrasts}

    rng = random.Random(629281)
    point = deltas(rows)
    intervals = {key: {field: [] for field in fields} for key in point}
    repeats = 2000
    for _ in range(repeats):
        sample = [row for groups in strata for group in rng.choices(groups, k=len(groups)) for row in group]
        for key, values in deltas(sample).items():
            for field, estimate in values.items():
                intervals[key][field].append(estimate)
    return {key: {field: dict(delta=value, paired_group_ci95=[
        sorted(intervals[key][field])[math.floor((repeats - 1) * q)] for q in (.025, .975)])
        for field, value in values.items()} for key, values in point.items()}


def run_split(out, runtime, groups, split, policy=None):
    rows = []
    with (out / f"{split}_rows.jsonl").open("x", encoding="utf-8") as stream:
        for i, group in enumerate(groups, 1):
            evaluated = run_group(runtime, group, policy)
            rows.extend(evaluated)
            for row in evaluated:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(f"GENERALIZATION_GROUP {split} {i}/{len(groups)} {group['group']}", flush=True)
    if len(rows) != 2 * len(groups) or len({row["id"] for row in rows}) != len(rows):
        raise RuntimeError("Incomplete split evaluation")
    return rows


def report_metrics(metrics):
    lines = ["", "## Frozen holdout", "",
             "| Query type | N | Exact automatic selection | Recall@1 | Recall@2 | Full Coverage@2 | "
             "Candidate Top-1 Full / Oracle / Auto | Free-generation EM Full / Oracle / Auto |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ("overall", "single", "dual"):
        row = metrics[key]
        scores = row["retrieval"]
        n = row["n"]
        candidate = " / ".join(str(row["lanes"][lane]["candidate_top1"]) for lane in LANES)
        generated = " / ".join(str(row["lanes"][lane]["free_generation_em"]) for lane in LANES)
        lines.append(f"| {key} | {n} | {row['exact_selection']}/{n} | {scores['recall_at_1']:.1%} | "
                     f"{scores['recall_at_2']:.1%} | {scores['full_coverage_at_2']:.1%} | {candidate} | {generated} |")
    return "\n".join([*lines, "", "QA counts use the row's denominator. Paired contrasts are in metrics.json.", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = dict(experiment="MINICELLS-MULTICELL-GENERALIZATION-001", status="FAIL", engineering_status="FAIL",
                  functional_status="NOT_EVALUATED", scientific_status="DEVELOPMENT_ONLY")
    try:
        fixtures = {split: fixture(split) for split in SEEDS}
        check_fixtures(fixtures)
        for split, groups in fixtures.items():
            write(out / f"{split}_fixture.json", groups)
        write(out / "fixture_manifest.json", dict(canonical_sha256=FIXTURE_HASHES, seeds=SEEDS,
                                                 groups_per_seed=GROUPS_PER_SEED, scorer=SCORE))
        torch.set_num_threads(2)
        with MiniCells.load(storage=out / "work" / "registry", max_cells=5) as runtime:
            identity = check_environment(runtime)
            if any(parameter.requires_grad for parameter in runtime._backbone.model.parameters()):
                raise RuntimeError("The backbone is not frozen")
            tokenizer = runtime._backbone.tokenizer
            lengths = {}
            for split, groups in fixtures.items():
                encoded = [encode_query(tokenizer, q) for group in groups for q in group["queries"]]
                if {count for _, count in encoded} != {1}:
                    raise RuntimeError(f"{split} does not match the frozen single-token candidate contract")
                lengths[split] = dict(queries=len(encoded), min_prompt=min(len(ids) for ids, _ in encoded),
                                      max_prompt=max(len(ids) for ids, _ in encoded), candidate_tokens=1)
            write(out / "tokenizer_preflight.json", lengths)
            write(out / "environment.json", identity)
            dev = run_split(out, runtime, fixtures["development"], "development")
            policy = dict(calibrate(dev), fixture_sha256=FIXTURE_HASHES["development"], identity=identity["model"])
            write(out / "selection_policy.json", policy)
            print("GENERALIZATION_SELECTION_FROZEN", flush=True)
            held = run_split(out, runtime, fixtures["holdout"], "holdout", policy)
        metrics = dict(overall=summarize_qa(held), paired_qa=paired_qa(held))
        for kind in ("single", "dual"):
            subset = [row for row in held if row["kind"] == kind]
            metrics[kind] = summarize_qa(subset)
            metrics[kind]["paired_qa"] = paired_qa(subset)
        metrics["by_seed"] = {seed: summarize_qa([row for row in held if row["seed"] == seed])
                              for seed in SEEDS["holdout"]}
        write(out / "metrics.json", metrics)
        result.update(status="PASS", engineering_status="PASS", functional_status="HELDOUT_EVALUATED",
                      diagnosis="Completed one frozen holdout pass with Full Read, Oracle and Automatic.",
                      next_action="Interpret selection, candidate discrimination and generation separately.")
    except Exception as exc:
        result.update(diagnosis=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        publishable(out, FORMAT, result, started)
        decision = out / "decision.json"
        record = json.loads(decision.read_text(encoding="utf-8"))
        write(decision, dict(record, functional_status=result["functional_status"],
                             scientific_status=result["scientific_status"], fixture_sha256=FIXTURE_HASHES,
                             abstention="OUT_OF_SCOPE"))
        if result["engineering_status"] == "PASS":
            with (out / "report.md").open("a", encoding="utf-8") as stream:
                stream.write(report_metrics(metrics))


if __name__ == "__main__":
    main()
