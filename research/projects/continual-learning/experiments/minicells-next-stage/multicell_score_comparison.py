"""Matched 1.3B joint-read comparison of the two historical routing scores."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean
import time
from urllib.request import urlopen

import torch
from minicells_native import MiniCells
from minicells_native.multicell_fusion import FusionReader
from minicells_native.query import score_cells

from common import publishable, write
from m1_full_state_bridge import check_environment
from multicell_developer_mvp import cell_signature, compare_scores

FORMAT = "minicells.multicell.score-comparison.v1"
HISTORICAL_COMMIT = "2a5ffb6821060cb5894287dedb9be45e77c3f0eb"
HISTORICAL = (
    f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{HISTORICAL_COMMIT}/"
    "artifacts/experiments/mom-multicell-residual-001-9faa43648f9a/experiment/"
)
DATASET_HASH = "b213b124db800572caaf37809f615a0a39cd6c08ddbdb3ecfddce38837429592"
SHARED = "shared_read_output_norm"
ROUTED = "routed_relative_residual_norm"
METHODS = (SHARED, ROUTED)
PRIMARY = ("pairwise", "auroc")
LABELS = ("A", "B", "C", "D", "random", "empty")
SEEDS = (731, 1907, 3001)
STRATA = ("T1", "T2", "T3", "T4", "T5")
BOOTSTRAP_REPEATS = 2000


def historical_assets(out):
    def asset(name):
        with urlopen(HISTORICAL + name, timeout=30) as response:
            return response.read()

    raw = asset("dataset.json")
    if sha256(raw).hexdigest() != DATASET_HASH:
        raise ValueError("Historical dataset SHA-256 differs from the published receipt")
    data = json.loads(raw)
    ranking_raw = asset("retrieval-metrics.json")
    ranking = json.loads(ranking_raw)
    if ranking["expansion"] != "COMPLETE":
        raise ValueError("Historical 340M reference does not include the complete expansion")
    historical = {name: ranking["final"]["methods"][name] for name in METHODS}
    if any(row["queries"] != 384 or row["no_answer_queries"] != 96 for row in historical.values()):
        raise ValueError("Historical metrics use a different evaluation budget")
    groups = data["pilot"] + data["expansion"]
    if (len({g["group"] for g in groups}) != 96 or len(groups) != 96
            or Counter(g["seed"] for g in groups) != dict.fromkeys(SEEDS, 32)):
        raise ValueError("Unexpected historical fact groups or seed distribution")
    query_ids = [q["id"] for group in groups for q in group["queries"]]
    if len(query_ids) != 480 or len(set(query_ids)) != 480:
        raise ValueError("Invalid or repeated query IDs in the historical fixture")
    for group in [*data["smoke"], *groups]:
        if set(group["facts"]) != set(LABELS[:-1]):
            raise ValueError("Mismatched historical Cell labels")
        if tuple(query["category"] for query in group["queries"]) != STRATA:
            raise ValueError("Unexpected query categories")
        for query in group["queries"]:
            count = 0 if query["category"] == "T4" else 2 if query["category"] == "T5" else 1
            relevant = query["relevant"]
            if len(set(relevant)) != count or len(relevant) != count or not set(relevant) <= set(LABELS[:-2]):
                raise ValueError("Invalid relevance labels")
    (out / "fixture.json").write_bytes(raw)
    write(out / "historical_340m.json", dict(
        commit=HISTORICAL_COMMIT, dataset_sha256=DATASET_HASH,
        retrieval_metrics_sha256=sha256(ranking_raw).hexdigest(), metrics=historical))
    return data, groups, historical


def prepare_group(runtime, group):
    # Map sorted UUIDs to fixed logical slots so native summation order is stable.
    cells = sorted(runtime.create_cell("Historical fixture").id for _ in LABELS)
    slots = dict(zip(LABELS, cells, strict=True))
    for label, text in group["facts"].items():
        runtime.write(slots[label], text, chunk_size=32, resume=False)
    return slots


def run_group(runtime, group):
    slots = prepare_group(runtime, group)
    before = cell_signature(runtime)
    reader = FusionReader(runtime._backbone)
    tokenizer = runtime._backbone.tokenizer
    rows = []
    try:
        for query in group["queries"]:
            tokens = tokenizer.encode(query["prompt"], add_special_tokens=False)
            if not 1 <= len(tokens) <= 64:
                raise ValueError(f"{query['id']} changed the historical single-chunk query envelope")
            shared = {}
            started = time.perf_counter()
            with runtime._operation():
                routed = score_cells(runtime, reader, tokens, list(slots.values()), shared_scores=shared)
            if routed.keys() != shared.keys() or set(routed) != set(slots.values()):
                raise RuntimeError("Joint read did not observe both signals for all Cells")
            rows.append(dict(
                id=query["id"], group=group["group"], seed=group["seed"], category=query["category"],
                relevant=query["relevant"], tokens=len(tokens), read_seconds=time.perf_counter() - started,
                scores={method: {label: values[cell] for label, cell in slots.items()}
                        for method, values in ((SHARED, shared), (ROUTED, routed))}))
        if cell_signature(runtime) != before:
            raise RuntimeError("Joint scoring changed a persisted Cell")
    finally:
        for cell in slots.values():
            runtime.delete_cell(cell)
    return rows


def auc_from_counts(counts):
    positives = negatives = favorable = 0
    for score in sorted(counts):
        neg, pos = counts[score]
        favorable += pos * (negatives + .5 * neg)
        positives += pos
        negatives += neg
    return favorable / (positives * negatives) if positives and negatives else None


def summarize(rows, method):
    counts = defaultdict(lambda: [0, 0])
    ranked = []
    pairs = []
    positive, negative = [], []
    for row in rows:
        scores, gold = row["scores"][method], set(row["relevant"])
        for label, score in scores.items():
            if not math.isfinite(score):
                raise ValueError("Nonfinite Cell score")
            counts[score][int(label in gold)] += 1
            (positive if label in gold else negative).append(score)
        if gold:
            ranked.append((sorted(scores, key=lambda key: (-scores[key], key)), gold))
            pairs.extend(compare_scores(scores[p], scores[n]) for p in gold for n in scores.keys() - gold)

    def avg(values):
        values = list(values)
        return mean(values) if values else None

    def distribution(values):
        return dict(n=len(values), mean=avg(values),
                    minimum=min(values, default=None), maximum=max(values, default=None))

    return dict(auroc=auc_from_counts(counts), pairwise=avg(pairs), pairwise_comparisons=len(pairs),
                recall_at_1=avg(rank[0] in gold for rank, gold in ranked),
                recall_at_2=avg(len(gold.intersection(rank[:2])) / len(gold) for rank, gold in ranked),
                full_coverage_at_2=avg(gold.issubset(rank[:2]) for rank, gold in ranked),
                mrr=avg(1 / next(i for i, key in enumerate(rank, 1) if key in gold) for rank, gold in ranked),
                queries=len(ranked), no_answer_queries=len(rows) - len(ranked),
                score_distribution=dict(relevant=distribution(positive), other=distribution(negative)))


def primary_totals(rows, method):
    """Cache the sufficient statistics for a fact-group bootstrap."""
    pos, neg = Counter(), Counter()
    wins, comparisons = 0., 0
    for row in rows:
        gold, scores = set(row["relevant"]), row["scores"][method]
        p = [scores[key] for key in sorted(gold)]
        n = [scores[key] for key in sorted(scores.keys() - gold)]
        pos.update(p)
        neg.update(n)
        wins += sum(compare_scores(a, b) for a in p for b in n)
        comparisons += len(p) * len(n)
    return pos, neg, wins, comparisons


def primary_resample(sample, method):
    pos, neg = Counter(), Counter()
    wins = comparisons = 0
    for group in sample:
        p, n, w, c = group[method]
        pos.update(p)
        neg.update(n)
        wins += w
        comparisons += c
    counts = {score: (neg[score], pos[score]) for score in pos.keys() | neg.keys()}
    return dict(pairwise=wins / comparisons, auroc=auc_from_counts(counts))


def paired_intervals(rows, repeats=BOOTSTRAP_REPEATS):
    by_seed = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_seed[row["seed"]][row["group"]].append(row)
    blocks = [[{method: primary_totals(group, method) for method in METHODS}
               for _, group in sorted(groups.items())] for _, groups in sorted(by_seed.items())]
    rng = random.Random(10117)
    deltas = {key: [] for key in PRIMARY}
    for _ in range(repeats):
        sample = [group for stratum in blocks for group in rng.choices(stratum, k=len(stratum))]
        shared, routed = (primary_resample(sample, method) for method in METHODS)
        for key in PRIMARY:
            deltas[key].append(shared[key] - routed[key])
    return {key: [sorted(values)[math.floor((repeats - 1) * q)] for q in (.025, .975)]
            for key, values in deltas.items()}


def compare(rows):
    metrics = {method: summarize(rows, method) for method in METHODS}
    intervals = paired_intervals(rows)
    primary = {key: dict(delta=metrics[SHARED][key] - metrics[ROUTED][key],
                         paired_group_ci95=intervals[key]) for key in PRIMARY}
    lo = [intervals[key][0] for key in PRIMARY]
    hi = [intervals[key][1] for key in PRIMARY]
    if all(value > 0 for value in lo):
        decision = "SHARED_ADVANTAGE_REPRODUCED"
    elif all(value < 0 for value in hi):
        decision = "ROUTED_ADVANTAGE_OBSERVED"
    elif any(value < 0 for value in hi):
        decision = "SHARED_ADVANTAGE_NOT_REPRODUCED"
    else:
        decision = "SHARED_ADVANTAGE_INCONCLUSIVE"
    return dict(
        outcome=decision, primary=primary, metrics=metrics, bootstrap_repeats=BOOTSTRAP_REPEATS,
        paired=True, by_seed={seed: {method: summarize([row for row in rows if row["seed"] == seed], method)
                                     for method in METHODS} for seed in SEEDS},
        by_category={kind: {method: summarize([row for row in rows if row["category"] == kind], method)
                           for method in METHODS} for kind in STRATA},
        abstention="NOT_EVALUATED", cardinality="NOT_EVALUATED", generation="NOT_EVALUATED",
    )


def report_text(summary, historical):
    titles = dict(auroc="Pooled AUROC", pairwise="Within-query pairwise", recall_at_1="Recall@1",
                  recall_at_2="Recall@2", full_coverage_at_2="Full coverage@2", mrr="MRR")
    lines = ["", "## Matched scoring results", "",
             "| Metric | 340M Shared | 340M Routed | 1.3B Shared | 1.3B Routed | Shared − Routed, 1.3B |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, title in titles.items():
        a, b = (summary["metrics"][method][key] for method in METHODS)
        h1, h2 = (historical[method][key] for method in METHODS)
        lines.append(f"| {title} | {h1:.4f} | {h2:.4f} | {a:.4f} | {b:.4f} | {a-b:+.4f} |")
    lines += ["", *(f"- {titles[key]} paired fact-group 95% CI — "
                    f"{summary['primary'][key]['paired_group_ci95']}" for key in PRIMARY),
              "", "Ranking uses the already observed 340M fixture as a 1.3B transfer replay.",
              "The 96 no-answer queries contribute negative labels to pooled AUROC.",
              "Abstention, cardinality, and generation were not evaluated. No selector was calibrated.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = dict(experiment="MoM 1.3B Matched Cell Scoring", status="FAIL", engineering_status="FAIL",
                  functional_status="NOT_EVALUATED", scientific_status="DEVELOPMENT_ONLY",
                  dataset_sha256=DATASET_HASH)
    try:
        data, groups, historical = historical_assets(out)
        all_rows = []
        torch.set_num_threads(2)
        with MiniCells.load(storage=out / "work" / "registry", max_cells=6) as runtime:
            identity = check_environment(runtime)
            if any(parameter.requires_grad for parameter in runtime._backbone.model.parameters()):
                raise RuntimeError("The 1.3B backbone is not frozen")
            write(out / "environment.json", identity)
            smoke = run_group(runtime, data["smoke"][0])
            write(out / "smoke.json", smoke)
            print("MATCHED_SCORE_SMOKE_PASS", flush=True)
            with (out / "paired_scores.jsonl").open("w", encoding="utf-8") as stream:
                for index, group in enumerate(groups, 1):
                    rows = run_group(runtime, group)
                    all_rows.extend(rows)
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    print(f"MATCHED_SCORE_GROUP {index}/{len(groups)} {group['group']}", flush=True)
        if len(all_rows) != 480:
            raise RuntimeError("Incomplete matched evaluation")
        summary = compare(all_rows)
        write(out / "metrics.json", summary)
        result.update(status="PASS", engineering_status="PASS", functional_status=summary["outcome"],
                      diagnosis=f"{summary['outcome']} on a frozen 96-group transfer replay.",
                      next_action="Review the paired ranking effects before considering a separate calibration study.")
    except Exception as exc:
        result.update(diagnosis=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        publishable(out, FORMAT, result, started)
        decision_path = out / "decision.json"
        decision = json.loads(decision_path.read_text())
        write(decision_path, dict(decision, functional_status=result["functional_status"],
                                  scientific_status=result["scientific_status"], dataset_sha256=DATASET_HASH))
        if result["engineering_status"] == "PASS":
            with (out / "report.md").open("a", encoding="utf-8") as stream:
                stream.write(report_text(summary, historical))


if __name__ == "__main__":
    main()
