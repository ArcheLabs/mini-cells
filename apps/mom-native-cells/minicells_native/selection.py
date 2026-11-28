"""Identity-scoped calibration for the existing Shared Read Output Norm."""
import json
import math
from pathlib import Path
from statistics import mean

from .cells import model_fingerprint

FORMAT = "minicells-shared-norm-calibration-v1"
SCORE = "shared_read_output_norm"
QUERY_PROFILE = "qa-no-bos-fresh-conv-cursor64-v1"


def ranking(scores):
    return sorted(scores, key=lambda cell_id: (-scores[cell_id], cell_id))


def calibrate(cases, identity, top_k, *, development_id):
    """Fit one threshold on labeled development data, balancing answerable and no-answer queries."""
    if type(top_k) is not int or top_k < 1 or not development_id:
        raise ValueError("A positive top_k and development fixture identity are required")
    prepared = []
    for case in cases:
        scores = case["scores"]
        gold = set(case["relevant"])
        if not scores or not gold <= scores.keys() or any(
                not math.isfinite(value) or value < 0 for value in scores.values()):
            raise ValueError("Invalid development case for Shared Read Output Norm")
        prepared.append(([(cell, scores[cell]) for cell in ranking(scores)[:top_k]], gold))
    values = sorted({score for rank, _ in prepared for _, score in rank})
    if not any(gold for _, gold in prepared) or not any(not gold for _, gold in prepared):
        raise ValueError("Calibration requires both answerable and no-answer examples")

    def effectiveness(threshold):
        positive, negative = [], []
        for rank, gold in prepared:
            choices = {cell for cell, score in rank if score >= threshold}
            (positive if gold else negative).append(choices == gold)
        return (mean(positive) + mean(negative)) / 2, mean(positive), mean(negative)

    candidates = [*values, math.nextafter(values[-1], math.inf)]
    score, threshold = max((effectiveness(t), t) for t in candidates if math.isfinite(t))
    return dict(format=FORMAT, scorer=SCORE, query_profile=QUERY_PROFILE,
                model_fingerprint=model_fingerprint(identity), top_k=top_k, threshold=threshold,
                development_id=development_id, development_count=len(prepared),
                balanced_exact_selection=score[0], answerable_exact_selection=score[1], no_answer_rejection=score[2])


def calibrated_threshold(artifact, identity, top_k):
    if artifact is None:
        return None, "selector_uncalibrated"
    if isinstance(artifact, (str, Path)):
        artifact = json.loads(Path(artifact).read_text(encoding="utf-8"))
    if not isinstance(artifact, dict) or (
            artifact.get("format"), artifact.get("scorer"), artifact.get("query_profile")
    ) != (FORMAT, SCORE, QUERY_PROFILE):
        raise ValueError("Invalid Shared Read Output Norm calibration artifact")
    if artifact.get("model_fingerprint") != model_fingerprint(identity) or artifact.get("top_k") != top_k:
        return None, "selector_calibration_mismatch"
    threshold = artifact.get("threshold")
    if (type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0
            or not artifact.get("development_id") or type(artifact.get("development_count")) is not int
            or artifact["development_count"] < 2):
        raise ValueError("Invalid fitted threshold or development provenance")
    return float(threshold), "calibrated"
