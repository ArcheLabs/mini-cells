"""Independent class gates and paired group statistics for the frozen holdout."""
from collections import defaultdict

import numpy as np

LANES = ("baseline", "proposed", "oracle")
BOOTSTRAP_SEED = 804367
BOOTSTRAP_REPEATS = 2000
THRESHOLDS = {
    "A": dict(single_exact=90, dual_first=90, key=95, second=95, dual_exact=85, dual_over=5),
    "B": dict(single_exact=85, dual_first=85, key=90, second=90, dual_exact=80, dual_over=5),
}
ASSOCIATION_FAILURES = ("key_missing", "key_ambiguous", "key_incorrect", "target_missing",
                        "target_ambiguous", "unsupported_relation")


def measurements(row):
    """Map each query to additive numerators and denominators."""
    kind = row["query_type"]
    dual = kind == "dual"
    first = row["entry_cell"] == row["expected_first"]
    gold = set(row["gold_cell_set"])
    status = "key_incorrect" if row["extracted_association_key"] and (
        row["extracted_association_key"] != row["gold_association_key"]) else row["association_status"]
    values = {f"{kind}.first_hop": (first, 1)}
    if dual:
        values["association.first_hop_miss"] = (not first, 1)
        values["association.key_accuracy"] = (first and row["extracted_association_key"] == row["gold_association_key"], first)
        values["association.second_hop_recall"] = (first and row["second_hop_cell"] == row["expected_second"], first)
        values["association.second_hop_miss_given_entry"] = (first and row["second_hop_cell"] != row["expected_second"], first)
        for failure in ASSOCIATION_FAILURES:
            values[f"association.{failure}"] = (status == failure, 1)
            values[f"association.{failure}_given_entry"] = (first and status == failure, first)
    for lane in LANES:
        chosen = set(row[f"{lane}_selected"])
        extra, missing = len(chosen - gold), len(gold - chosen)
        values[f"{kind}.{lane}_exact"] = (chosen == gold, 1)
        values[f"over_expansion.{kind}.{lane}"] = (len(chosen) > 1 if not dual else extra > 0, 1)
        values[f"over_expansion.extra_cells_per_query.{lane}"] = (extra, 1)
        values[f"miss.{kind}.{lane}_query"] = (missing > 0, 1)
        values[f"miss.{kind}.{lane}_cell"] = (missing, len(gold))
        values[f"miss.overall.{lane}_query"] = (missing > 0, 1)
        values[f"miss.overall.{lane}_cell"] = (missing, len(gold))
        if dual:
            values[f"miss.dual.{lane}_second_hop"] = (row["expected_second"] not in chosen, 1)
        candidate = row["candidate_scores"][lane]
        values[f"candidate_qa.{kind}.{lane}.top1"] = (candidate["candidate_correct"], 1)
        values[f"candidate_qa.{kind}.{lane}.mean_margin"] = (candidate["margin"], 1)
    for left, right in (("proposed", "baseline"), ("proposed", "oracle"), ("oracle", "baseline")):
        comparison = f"{left}_minus_{right}"
        a, b = (row["candidate_scores"][lane] for lane in (left, right))
        top1 = float(a["candidate_correct"]) - float(b["candidate_correct"])
        values[f"paired_qa.{kind}.{comparison}.top1"] = (top1, 1)
        values[f"paired_qa.{kind}.{comparison}.mean_margin"] = (a["margin"] - b["margin"], 1)
        for name, delta in (("wrong_to_right", 1), ("right_to_wrong", -1), ("unchanged", 0)):
            values[f"paired_transitions.{kind}.{comparison}.{name}"] = (top1 == delta, 1)
    return values


def count_record(key, numerator, denominator, interval=None):
    mean_metric = "mean_margin" in key or "extra_cells_per_query" in key
    delta = key.startswith("paired_qa.")
    num = float(numerator) if mean_metric else int(numerator)
    den = int(denominator)
    record = dict(numerator=num, denominator=den, estimate=num / den if den else None, ci95=interval)
    if not (mean_metric or delta):
        record.update(successes=num, failures=den - num)
    return record


def pack(values):
    output = {}
    for key, record in values.items():
        *parts, field = key.split(".")
        node = output
        for part in parts:
            node = node.setdefault(part, {})
        node[field] = record
    return output


def group_arrays(rows):
    per_group = defaultdict(list)
    for row in rows:
        per_group[row["seed"], row["group_id"]].append(measurements(row))
    paths = sorted({key for group in per_group.values() for query in group for key in query})
    strata = defaultdict(list)
    for (seed, _), group in sorted(per_group.items()):
        strata[seed].append(np.array([[sum(q.get(key, (0, 0))[i] for q in group)
                                       for i in range(2)] for key in paths]))
    return paths, {seed: np.stack(groups) for seed, groups in strata.items()}


def summarize(rows, *, bootstrap_seed=BOOTSTRAP_SEED, repeats=BOOTSTRAP_REPEATS):
    paths, strata = group_arrays(rows)
    rng = np.random.default_rng(bootstrap_seed)
    point = np.zeros((len(paths), 2))
    samples = np.zeros((repeats, len(paths), 2))
    by_seed = {}
    for seed, groups in strata.items():
        totals = groups.sum(axis=0)
        point += totals
        if repeats:
            indices = rng.integers(len(groups), size=(repeats, len(groups)))
            samples += groups[indices].sum(axis=1)
        by_seed[str(seed)] = pack({key: count_record(key, *pair) for key, pair in zip(paths, totals, strict=True)})
    records = {}
    for i, (key, pair) in enumerate(zip(paths, point, strict=True)):
        numerator, denominator = samples[:, i, :].T
        valid = denominator > 0
        interval = np.quantile(numerator[valid] / denominator[valid], (.025, .975)).tolist() if valid.any() else None
        records[key] = count_record(key, *pair, interval)
    output = pack(records)
    output.update(by_seed=by_seed, confidence_intervals=dict(method="group-paired seed-stratified percentile",
                                                             seed=bootstrap_seed, repeats=repeats, level=.95))
    return output


def gates(dataset_class, result, *, same_ranking):
    t = THRESHOLDS[dataset_class]
    single, dual, assoc = (result[key] for key in ("single", "dual", "association"))
    over = result["over_expansion"]

    def at_least(metric, percent):
        return metric["denominator"] > 0 and 100 * metric["numerator"] >= percent * metric["denominator"]

    def at_most(metric, percent):
        return metric["denominator"] > 0 and 100 * metric["numerator"] <= percent * metric["denominator"]

    return dict(single_exact=at_least(single["proposed_exact"], t["single_exact"]),
                zero_single_over_expansion=at_most(over["single"]["proposed"], 0),
                dual_first_hop=at_least(dual["first_hop"], t["dual_first"]),
                conditional_key_accuracy=at_least(assoc["key_accuracy"], t["key"]),
                conditional_second_hop_recall=at_least(assoc["second_hop_recall"], t["second"]),
                dual_exact=at_least(dual["proposed_exact"], t["dual_exact"]),
                dual_over_expansion=at_most(over["dual"]["proposed"], t["dual_over"]),
                same_first_hop_ranking=same_ranking,
                single_no_regression=single["proposed_exact"]["numerator"] >= single["baseline_exact"]["numerator"],
                dual_no_regression=dual["proposed_exact"]["numerator"] >= dual["baseline_exact"]["numerator"])


def verdict(a_pass, b_pass):
    return ("PASS" if b_pass else "PARTIAL_PASS") if a_pass else "FAIL"
