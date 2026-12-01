"""One calibration artifact with separate abstention and cardinality decisions."""
import json
import math
from pathlib import Path
from statistics import mean

from .cells import model_fingerprint

FORMAT = "minicells-routed-residual-calibration-v2"
SCORE = "routed_relative_residual_norm"
QUERY_PROFILE = "qa-no-bos-fresh-conv-cursor64-joint-hierarchical-v2"


def ranking(scores):
    return sorted(scores, key=lambda cell_id: (-scores[cell_id], cell_id))


def select_ranked(scores, ranked, calibration, top_k):
    if not ranked or scores[ranked[0]] < calibration["abstain_threshold"]:
        return []
    best = scores[ranked[0]]
    return [key for key in ranked[:top_k] if best - scores[key] <= calibration["cardinality_gap"]]


def calibrate(cases, identity, top_k, *, development_id):
    """Fit no-answer rejection on top scores and set size on answerable rank gaps."""
    if type(top_k) is not int or top_k < 1 or not development_id:
        raise ValueError("A positive top_k and development fixture identity are required")
    positives, negatives = [], []
    for case in cases:
        scores, gold = case["scores"], set(case["relevant"])
        if not scores or not gold <= scores.keys() or any(
                not math.isfinite(value) or value > 0 for value in scores.values()):
            raise ValueError("Invalid development case for routed residual scoring")
        rank = ranking(scores)[:top_k]
        (positives if gold else negatives).append((scores, rank, gold))
    if not positives or not negatives:
        raise ValueError("Calibration requires both answerable and no-answer examples")
    positive_top = [s[r[0]] for s, r, _ in positives]
    negative_top = [s[r[0]] for s, r, _ in negatives]
    seen = sorted(set(positive_top + negative_top))
    gates = [*seen, math.nextafter(seen[-1], math.inf)]

    def discrimination(cut):
        recall = mean(score >= cut for score in positive_top)
        rejection = mean(score < cut for score in negative_top)
        return (recall + rejection) / 2, recall, rejection

    (balanced, recall, rejection), threshold = max((discrimination(t), t) for t in gates)
    gaps = {s[r[0]] - s[cell] for s, r, _ in positives for cell in r}

    def cardinality_accuracy(gap):
        return mean({cell for cell in rank if scores[rank[0]] - scores[cell] <= gap} == gold
                    for scores, rank, gold in positives)

    exact, minus_gap = max((cardinality_accuracy(gap), -gap) for gap in gaps)
    return dict(format=FORMAT, scorer=SCORE, query_profile=QUERY_PROFILE,
                model_fingerprint=model_fingerprint(identity), top_k=top_k,
                abstain_threshold=threshold, cardinality_gap=-minus_gap,
                development_id=development_id, development_count=len(positives) + len(negatives),
                balanced_answerability=balanced, answerable_acceptance=recall, no_answer_rejection=rejection,
                answerable_exact_selection_before_abstention=exact)


def calibrated_threshold(artifact, identity, top_k):
    if artifact is None:
        return None, "selector_uncalibrated"
    if isinstance(artifact, (str, Path)):
        artifact = json.loads(Path(artifact).read_text(encoding="utf-8"))
    if not isinstance(artifact, dict):
        raise ValueError("Invalid selector calibration artifact")
    if (artifact.get("format"), artifact.get("scorer"), artifact.get("query_profile"),
            artifact.get("model_fingerprint"), artifact.get("top_k")) != (
                FORMAT, SCORE, QUERY_PROFILE, model_fingerprint(identity), top_k):
        return None, "selector_calibration_mismatch"
    threshold, gap = artifact.get("abstain_threshold"), artifact.get("cardinality_gap")
    if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (threshold, gap))
            or gap < 0 or not artifact.get("development_id")
            or type(artifact.get("development_count")) is not int or artifact["development_count"] < 2):
        raise ValueError("Invalid fitted selector or development provenance")
    return dict(abstain_threshold=float(threshold), cardinality_gap=float(gap)), "calibrated"


SHARED_SELECTOR = "shared-read-output-norm-joint-v1"


def shared_calibration(artifact, identity, top_k):
    if artifact is None:
        return None, "uncalibrated"
    if isinstance(artifact, (str, Path)):
        artifact = json.loads(Path(artifact).read_text(encoding="utf-8"))
    if not isinstance(artifact, dict):
        raise ValueError("Invalid selector calibration artifact")
    if (artifact.get("selector_version"), artifact.get("model_fingerprint"), artifact.get("top_k")) != (
            SHARED_SELECTOR, model_fingerprint(identity), top_k):
        return None, "calibration_mismatch"
    threshold = artifact.get("abstain_threshold")
    if (type(threshold) not in (int, float) or not math.isfinite(threshold)
            or threshold < 0 or not artifact.get("development_id")):
        raise ValueError("Invalid Shared Read Output Norm calibration")
    return float(threshold), "calibrated"
