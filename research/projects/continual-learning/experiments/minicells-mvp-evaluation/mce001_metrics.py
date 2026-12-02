"""Paired metrics and reproducible human review queue for MCE001."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import random
import re
from statistics import mean

from natural_answer_generalization import normalize, phrase
from natural_answer_generalization_003 import answer_metrics

LANES = ("base", "text_oracle", "cell_oracle", "cell_restored", "cell_oracle_2cell", "cell_auto_2cell")
PAIRS = (("text_oracle", "base"), ("cell_oracle", "base"), ("cell_oracle", "text_oracle"),
         ("cell_restored", "cell_oracle"), ("cell_auto_2cell", "cell_oracle_2cell"))
SEED = 1340923
BOOTSTRAPS = 2000
MARKDOWN = re.compile(r"(?m)^\s*(?:[*+-]|\d+[.)])\s+")
LEADING_MARKDOWN = re.compile(r"\A(?:\s*[*+#>-]+\s*)+")


def output_metrics(text, case, eos):
    # Strip leading structural markup before evaluating the first answer segment.
    cleaned = LEADING_MARKDOWN.sub("", MARKDOWN.sub("", text).lstrip())
    metrics = answer_metrics(cleaned, case, eos)
    metrics["strict_em"] = text in (case["gold"], *case["aliases"])
    metrics["normalized_em"] = normalize(text) in {normalize(a) for a in (case["gold"], *case["aliases"])}
    candidates = [value for value in case["candidates"] if phrase(normalize(text), value)]
    first = re.split(r"\n|(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
    first_candidates = [value for value in case["candidates"] if phrase(normalize(first), value)]
    contradiction = len(first_candidates) > 1 or bool(
        any(phrase(normalize(first), v) for v in case["candidates"])
        and re.search(r"\b(?:not|never|rather than)\b", first, re.I))
    metrics.update(multiple_candidates=len(candidates) > 1, candidates_contained=candidates,
                   contradiction=contradiction, completeness=metrics["extraction_correct"] and not contradiction)
    return metrics


def interval(rows, field, left, right):
    groups = defaultdict(list)
    for row in rows:
        a, b = row["lanes"][left], row["lanes"][right]
        av = a["generation"][field] if field in a["generation"] else a["candidate"][field]
        bv = b["generation"][field] if field in b["generation"] else b["candidate"][field]
        groups[row["fact_id"]].append(av - bv)
    blocks = list(groups.values())
    rng = random.Random(SEED)
    dist = sorted(mean(v for block in rng.choices(blocks, k=len(blocks)) for v in block)
                  for _ in range(BOOTSTRAPS))
    return dict(n=len(rows), facts=len(blocks), delta=mean(v for block in blocks for v in block),
                ci95=[dist[int((BOOTSTRAPS - 1) * p)] for p in (.025, .975)])


def statistics(rows):
    rates = {}
    for lane in LANES:
        obs = [row["lanes"][lane] for row in rows if lane in row["lanes"]]
        if not obs:
            continue
        first = obs[0]["generation"]
        values = dict(n=len(obs), **{k: mean(a["generation"][k] for a in obs)
                                    for k in first if isinstance(first[k], bool)})
        values.update({k: mean(a["candidate"][k] for a in obs)
                       for k in ("candidate_top1", "gold_log_probability", "candidate_nll")})
        if lane == "cell_auto_2cell":
            good = [a for a in obs if a["routing_correct"]]
            values.update(routing_accuracy=len(good) / len(obs), correctly_routed=len(good),
                          conditional_answer_accuracy=mean(a["generation"]["extraction_correct"] for a in good)
                          if good else None, end_to_end_answer_accuracy=values["extraction_correct"])
        rates[lane] = values
    pairs = {}
    for left, right in PAIRS:
        matched = [row for row in rows if left in row["lanes"] and right in row["lanes"]]
        if matched:
            pairs[f"{left}_minus_{right}"] = {key: interval(matched, key, left, right)
                                             for key in ("extraction_correct", "candidate_top1",
                                                         "gold_log_probability", "candidate_nll")}
    return dict(lanes=rates, paired=pairs)


def audit_queue(rows):
    review, others = [], []
    for row in rows:
        for lane, obs in row["lanes"].items():
            m = obs["generation"]
            item = dict(key=row["id"] + "/" + lane, id=row["id"], lane=lane, fact_id=row["fact_id"],
                        question=row["question"], gold=row["gold"], aliases=row["aliases"],
                        text=obs["text"], automated=m)
            (review if m["containment"] and not m["extraction_correct"] else others).append(item)
    count = math.ceil(len(others) / 10)
    sample = random.Random(SEED).sample(sorted(others, key=lambda x: x["key"]), count)
    return [dict(item, reason=reason) for rows_, reason in
            ((review, "gold_contained_extraction_failed"), (sample, "random_control")) for item in rows_]


AUDIT_CLASSES = {"correct_single", "correct_then_continued", "multiple_candidates",
                 "contradictory_answers", "wrong_answer", "no_answer", "extractor_miss"}


def apply_audit(rows, queue, reviewed):
    expected = {item["key"]: item for item in queue}
    decisions = {}
    for entry in reviewed:
        key = entry["key"]
        if (key in decisions or key not in expected or entry["category"] not in AUDIT_CLASSES
                or type(entry["correct"]) is not bool or not entry.get("reviewer") or not entry.get("reason")):
            raise ValueError("Invalid or duplicate manual adjudication")
        decisions[key] = entry["correct"]
    if set(decisions) != set(expected):
        return dict(status="PENDING_HUMAN_REVIEW", required=len(expected), reviewed=len(decisions))
    audited = [{**row, "lanes": {
        lane: {**obs, "generation": {**obs["generation"],
                                     "extraction_correct": decisions.get(
                                         row["id"] + "/" + lane, obs["generation"]["extraction_correct"])}}
        for lane, obs in row["lanes"].items()}} for row in rows]
    return dict(status="COMPLETE", required=len(expected), reviewed=len(decisions),
                sampled_overrides=sum(decisions[k] != expected[k]["automated"]["extraction_correct"] for k in decisions),
                statistics=statistics(audited), by_kind=by_kind(audited))


def by_kind(rows):
    return {kind: statistics([r for r in rows if r["kind"] == kind])
            for kind in sorted({r["kind"] for r in rows})}


def gate(stats, categories, state_equal, mode):
    if mode == "pilot":
        return dict(native_memory="NOT_EVALUATED", portability="NOT_EVALUATED", addressing="NOT_EVALUATED")
    pairs = stats["paired"]
    native = pairs["cell_oracle_minus_base"]["extraction_correct"]
    restored = pairs["cell_restored_minus_cell_oracle"]["extraction_correct"]
    auto = pairs["cell_auto_2cell_minus_cell_oracle_2cell"]["extraction_correct"]
    routing = stats["lanes"]["cell_auto_2cell"]["routing_accuracy"]
    positive = [v["paired"]["cell_oracle_minus_base"]["extraction_correct"]["delta"] for v in categories.values()]
    checks = dict(native_memory=native["delta"] >= .10 and native["ci95"][0] > 0
                  and sum(v > 0 for v in positive) >= 3 and min(positive) >= -.10,
                  portability=state_equal and restored["ci95"][0] >= -.10
                  and stats["lanes"]["cell_restored"]["extraction_correct"] > 0,
                  addressing=routing >= .90 and auto["delta"] >= -.10)
    return {k: ("PASS" if v else "INCONCLUSIVE") if mode == "full" else
            ("DEVELOPMENT_SIGNAL" if v else "DEVELOPMENT_LIMITATION") for k, v in checks.items()}
