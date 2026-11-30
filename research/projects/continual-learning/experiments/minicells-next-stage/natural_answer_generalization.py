"""Run matched Single-Cell natural answering with frozen history and independent panels."""
import argparse
from collections import defaultdict
from functools import wraps
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import mean
import subprocess
import time
import unicodedata
from unittest.mock import patch

import torch
from minicells_native import MiniCells
import minicells_native.query as native_query

from common import write
from m1_full_state_bridge import check_environment
from multicell_developer_mvp import cell_signature
from native_natural_memory_fixture import FIXTURE_HASHES as OLD_HASHES, fixture as old_fixture
from natural_answer_generalization_fixture import (
    FROZEN_HOLDOUT_SHA256, HISTORICAL_SDK, canonical_hash, historical_single, independent_holdout,
    regenerate_original_holdout, validate_unseen,
)

EXPERIMENT = "MINICELLS-NATURAL-ANSWER-GENERALIZATION-002"
FORMAT = "minicells.natural-answer-generalization-002.v1"
OLD_RESULT = "896fbf5073a042a9f7cb04ccf0c1db46a1c42156"
OLD_FOLDER = "artifacts/experiments/minicells-native-natural-memory-001/224b05868aa6"
OLD_MANIFEST = "89eb44124a121bb7610ecb5c59f5a7e3c62223c12d8f5dc32f38101038d2abcf"
LANES = ("no_memory", "oracle_single_cell", "current_runtime", "previous_runtime")
GENERATION = ("strict_em", "normalized_em", "extraction_correct", "containment", "eos_termination",
              "over_generation", "complete_and_stopped")
CANDIDATE = ("candidate_top1", "candidate_mean_token_top1", "gold_log_probability", "candidate_margin",
             "candidate_nll", "gold_mean_token_nll")
BOOTSTRAP_SEED = 1340923
REPEATS = 2000
DIALOGUE = re.compile(r"\b(?:Question|Answer)\s*:", re.IGNORECASE)


def load_history(repo):
    def read(name):
        return subprocess.check_output(["git", "show", f"{OLD_RESULT}:{OLD_FOLDER}/{name}"], cwd=repo, timeout=60)

    manifest = read("manifest.json")
    if sha256(manifest).hexdigest() != OLD_MANIFEST:
        raise ValueError("NNM001 archived manifest hash mismatch")
    hashes = json.loads(manifest)["artifacts_sha256"]
    contents = {}
    for name in ("development_fixture.json", "development_rows.jsonl", "fixture_manifest.json"):
        contents[name] = read(name)
        if sha256(contents[name]).hexdigest() != hashes[name]:
            raise ValueError(f"NNM001 archived evidence hash mismatch: {name}")
    if json.loads(contents["fixture_manifest.json"]) != OLD_HASHES:
        raise ValueError("NNM001 archived fixture identity differs from the frozen generator")
    development = json.loads(contents["development_fixture.json"])
    if canonical_hash(development) != OLD_HASHES["development"]:
        raise ValueError("NNM001 archived development fixture changed")
    recorded = {r["group"]: r["answer_lanes"]["oracle"]
                for r in map(json.loads, contents["development_rows.jsonl"].splitlines()) if r["kind"] == "single"}
    if len(recorded) != 18:
        raise ValueError("Expected 18 historical Oracle single-Cell records")
    return development, recorded


def panel_data(development):
    old = regenerate_original_holdout()
    new = independent_holdout()
    validate_unseen(new, (old_fixture("training"), development, old))
    return {
        "historical_regression": historical_single(development, "historical_regression"),
        "original_holdout_single": historical_single(old, "original_holdout_single"),
        "unseen_holdout": new,
    }


def sdk_identity(repo, source):
    observed = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if observed != source:
        raise RuntimeError("Source checkout differs from the launch provenance")

    def sdk_tree(commit):
        return subprocess.check_output(["git", "rev-parse", f"{commit}:apps/mom-native-cells"], cwd=repo, text=True).strip()

    current, previous = sdk_tree(observed), sdk_tree(HISTORICAL_SDK)
    if current != previous:
        raise RuntimeError("Current and historical SDK bytes differ. A separate historical execution is required.")
    repo_sdk = repo / "apps" / "mom-native-cells" / "minicells_native"
    active = Path(native_query.__file__).resolve().parent
    files = sorted(path.name for path in repo_sdk.glob("*.py"))
    if (files != sorted(path.name for path in active.glob("*.py")) or
            any((active / name).read_bytes() != (repo_sdk / name).read_bytes() for name in files)):
        raise RuntimeError("The imported SDK does not match the verified Git source")
    return dict(current_source=observed, previous_source=HISTORICAL_SDK, current_sdk_tree=current,
                previous_sdk_tree=previous, same_sdk_bytes=True, previous_path="NNM001 actual explicit Oracle single read",
                comparison_scope="single Cell only; historical multi-Cell automatic routing is out of scope")


def normalize(value):
    folded = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[^\W_]+", folded))


def phrase(text, answer):
    return re.search(rf"(?<!\w){re.escape(normalize(answer))}(?!\w)", text)


def generation_metrics(text, case, eos):
    gold = case["gold"]
    # Avoid crediting answers quoted only inside a newly generated QA turn.
    body = re.sub(r"^\s*Answer\s*:\s*", "", text, flags=re.IGNORECASE)
    turn = DIALOGUE.search(body)
    first_turn = body[:turn.start()] if turn else body
    sentence = re.split(r"(?<=[.!?])\s+|\n", first_turn.lstrip(), maxsplit=1)
    first_span = sentence[0]
    normalized_span = normalize(first_span)
    seen = [(match.start(), -len(normalize(option)), option)
            for option in case["candidates"] if (match := phrase(normalized_span, option)) is not None]
    choice = min(seen) if seen and not first_span.rstrip().endswith("?") else None
    extracted = choice[2] if choice is not None else None
    if choice is not None and re.search(r"\b(?:not|never|except|rather than|instead of)\b",
                                       normalized_span[:choice[0]]):
        extracted = None
    correct = extracted == gold
    follows = bool(turn or (len(sentence) == 2 and normalize(sentence[1])) or len(seen) > 1)
    if correct:
        follows = follows or len(list(re.finditer(rf"(?<!\w){re.escape(normalize(gold))}(?!\w)", normalized_span))) > 1
    over = correct and follows
    return dict(strict_em=text == gold, normalized_em=normalize(text) == normalize(gold),
                extracted_answer=extracted, extraction_correct=correct,
                containment=phrase(normalize(text), gold) is not None,
                eos_termination=eos, over_generation=over,
                complete_and_stopped=correct and not over and eos)


def trace_generation(runtime, question, options, budget):
    original = native_query.generate
    tokens = []

    @wraps(original)
    def traced(*args, **kwargs):
        prior = kwargs.get("observe")

        def record(logits, token):
            tokens.append(token)
            if prior is not None:
                prior(logits, token)

        kwargs["observe"] = record
        return original(*args, **kwargs)

    with patch.object(native_query, "generate", traced):
        result = runtime.query(question, max_new_tokens=budget, temperature=0, **options)
    tokenizer = runtime._backbone.tokenizer
    eos = bool(tokens) and tokens[-1] == tokenizer.eos_token_id
    preserved = len(tokens) - int(eos)
    if not tokens or preserved != result.generation_tokens or (not eos and len(tokens) != budget):
        raise RuntimeError("Generation token trace and SDK output disagree")
    if eos != result.diagnostics["eos_terminated"]:
        raise RuntimeError("EOS trace and native runtime diagnostics disagree")
    return result, dict(token_ids=tokens, eos_token_id=tokenizer.eos_token_id,
                        terminal_token_id=tokens[-1], termination_reason="eos" if eos else "max_new_tokens")


def evaluate_lane(runtime, case, options, token_counts):
    prompt, choices = case["question"], case["candidates"]
    result, trace = trace_generation(runtime, prompt, options, case["max_new_tokens"])
    score = runtime.score_candidates(prompt, choices, **options)
    if result.selected_cells != score.selected_cells:
        raise RuntimeError("Candidate scoring and generation used different Cell selections")
    logp = score.candidate_logp
    per_token = score.candidate_token_logp
    if (set(logp) != set(choices) or set(per_token) != set(choices)
            or not all(math.isfinite(v) for values in per_token.values() for v in values)
            or any(len(per_token[key]) != token_counts[key] or not math.isfinite(logp[key]) for key in choices)):
        raise RuntimeError("Invalid diagnostic candidate scores")
    gold = case["gold"]
    margin = logp[gold] - max(val for key, val in logp.items() if key != gold)
    average = {key: logp[key] / token_counts[key] for key in choices}
    eos = trace["termination_reason"] == "eos"
    return dict(text=result.response, **trace, memory_selected=bool(result.selected_cells),
                selection_mode=result.selection_mode, fallback_reason=result.fallback_reason,
                generation=generation_metrics(result.response, case, eos),
                candidate=dict(candidate_top1=margin > 0,
                               candidate_mean_token_top1=average[gold] > max(v for k, v in average.items() if k != gold),
                               gold_log_probability=logp[gold], candidate_margin=margin, candidate_nll=-logp[gold],
                               gold_mean_token_nll=-average[gold], log_probability=logp, token_log_probability=per_token))


def encoding_preflight(tokenizer, case):
    prompt = f"Question: {case['question']}\nAnswer:"
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    counts = {}
    for answer in case["candidates"]:
        tokens = tokenizer.encode(prompt + " " + answer, add_special_tokens=False)
        if tokens[:len(prefix)] != prefix or len(tokens) <= len(prefix) or len(tokens) > 2048:
            raise ValueError(f"Unstable candidate boundary in {case['id']}")
        counts[answer] = len(tokens) - len(prefix)
    if not prefix or len(prefix) + case["max_new_tokens"] > 2048:
        raise ValueError(f"Prompt does not fit in {case['id']}")
    if len(set(counts.values())) != 1:
        raise ValueError(f"Candidate lengths differ in {case['id']}")
    return dict(prompt_token_ids=prefix, candidate_token_counts=counts, equal_candidate_lengths=True)


def evaluate_case(runtime, case, preflight, historic=None):
    cell = runtime.create_cell("Single answering context")
    try:
        committed = runtime.write(cell.id, case["text"], chunk_size=32, resume=False)
        before = cell_signature(runtime)
        if len(before) != 1:
            raise RuntimeError("Single-Cell experiment contains another committed Cell")
        arguments = {"no_memory": {"cell_ids": []}, "oracle_single_cell": {"cell_ids": [cell.id]},
                     "current_runtime": {}, "previous_runtime": {"cell_ids": [cell.id]}}
        lanes = {name: evaluate_lane(runtime, case, options, preflight["candidate_token_counts"])
                 for name, options in arguments.items()}
        if before != cell_signature(runtime):
            raise RuntimeError("Answer evaluation modified persistent Cell state")
        if (lanes["no_memory"]["memory_selected"] or not lanes["oracle_single_cell"]["memory_selected"]
                or not lanes["previous_runtime"]["memory_selected"]):
            raise RuntimeError("The pinned single-Cell/empty read contract was violated")
        result = {**case, **preflight, "lanes": lanes, "state_sha256": committed.state_hash}
        if historic is not None:
            previous = lanes["previous_runtime"]
            result["archived_oracle"] = dict(
                text=historic["text"], candidate_top1=historic["candidate_correct"],
                same_text=historic["text"] == previous["text"],
                same_candidate_top1=historic["candidate_correct"] == previous["candidate"]["candidate_top1"],
                max_abs_candidate_logp=max(abs(previous["candidate"]["log_probability"][answer] - old)
                                           for answer, old in historic["logp"].items()))
        return result
    finally:
        runtime.delete_cell(cell.id)


def bootstrap(rows, left, right, block, field, rng_seed=BOOTSTRAP_SEED):
    strata = defaultdict(dict)
    for row in rows:
        lanes = row["lanes"]
        delta = lanes[left][block][field] - lanes[right][block][field]
        strata[row["seed"]][row["group"]] = delta
    if sum(len(groups) for groups in strata.values()) != len(rows):
        raise ValueError("Paired bootstrap requires one independent group per row")
    groups = [list(sub.values()) for _, sub in sorted(strata.items())]
    rng = random.Random(rng_seed)
    samples = sorted(mean(v for sub in groups for v in rng.choices(sub, k=len(sub))) for _ in range(REPEATS))
    observed = mean(v for sub in groups for v in sub)
    return dict(delta=observed, ci95=[samples[int((REPEATS - 1) * p)] for p in (.025, .975)])


def summary(rows):
    metrics = {}
    for name in LANES:
        outputs = [row["lanes"][name] for row in rows]
        metrics[name] = dict(
            memory_selected=sum(item["memory_selected"] for item in outputs),
            selection_reasons=dict((reason, sum((item["fallback_reason"] or "selected") == reason for item in outputs))
                                   for reason in sorted({item["fallback_reason"] or "selected" for item in outputs})),
            generation={key: dict(correct=sum(item["generation"][key] for item in outputs), n=len(outputs),
                                  rate=mean(item["generation"][key] for item in outputs)) for key in GENERATION},
            candidate={key: mean(item["candidate"][key] for item in outputs) for key in CANDIDATE})
    paired = {}
    for left, right in (("oracle_single_cell", "no_memory"), ("current_runtime", "no_memory"),
                        ("current_runtime", "previous_runtime"), ("oracle_single_cell", "previous_runtime")):
        paired[f"{left}_minus_{right}"] = {key: bootstrap(rows, left, right, "generation", key) for key in GENERATION}
        paired[f"{left}_minus_{right}"].update({
            key: bootstrap(rows, left, right, "candidate", key) for key in CANDIDATE})
    return dict(n=len(rows), lanes=metrics, paired=paired)


def run(out, provenance, repo):
    comparison = sdk_identity(repo, provenance["source_commit"])
    archived, recorded = load_history(repo)
    datasets = panel_data(archived)
    manifests = dict(
        datasets={name: canonical_hash(cases) for name, cases in datasets.items()},
        original_nnm001_complete_fixture_sha256=OLD_HASHES["holdout"],
        independent_confirmation_sha256=FROZEN_HOLDOUT_SHA256,
        historical_artifact_commit=OLD_RESULT, historical_manifest_sha256=OLD_MANIFEST,
        original_holdout_scope="Exact regeneration from the frozen NNM001 generator. Only its single-Cell items are evaluated.")
    write(out / "source_comparison.json", comparison)
    write(out / "fixture_manifest.json", manifests)
    write(out / "panels.json", datasets)
    with MiniCells.load(storage=out / "work" / "registry", max_cells=1) as runtime:
        environment = check_environment(runtime)
        if any(p.requires_grad for p in runtime._backbone.model.parameters()):
            raise RuntimeError("Backbone weights are not frozen")
        write(out / "environment.json", environment)
        inputs = {case["id"]: encoding_preflight(runtime._backbone.tokenizer, case)
                  for cases in datasets.values() for case in cases}
        write(out / "tokenizer_preflight.json", inputs)
        write(out / "generation_protocol.json", dict(prompt="Question: {question}\nAnswer:", max_new_tokens=12,
              temperature=0, writes=dict(chunk_size=32, document_writes_per_case=1),
              bootstrap_seed=BOOTSTRAP_SEED, bootstrap_repeats=REPEATS, native_model_frozen=True,
              primary="complete_and_stopped", current_default_selector_status=runtime._selector_status,
              candidate_length_normalization="total and mean token values, both diagnostic"))
        measured = {}
        for panel, cases in datasets.items():
            rows = []
            with (out / f"{panel}_rows.jsonl").open("x", encoding="utf-8") as stream:
                for count, case in enumerate(cases, 1):
                    arch = recorded[case["group"]] if panel == "historical_regression" else None
                    row = evaluate_case(runtime, case, inputs[case["id"]], arch)
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    print(f"NAG002_CASE {panel} {count}/{len(cases)} {case['id']}", flush=True)
            measured[panel] = rows

    metrics = {}
    for panel, rows in measured.items():
        metrics[panel] = summary(rows)
        for field in ("kind", "answer_type", "seed"):
            metrics[panel][f"by_{field}"] = {str(value): summary([r for r in rows if r[field] == value])
                                            for value in sorted({r[field] for r in rows})}
    replay = [row["archived_oracle"] for row in measured["historical_regression"]]
    metrics["historical_archive_regression"] = dict(n=len(replay), identical_text=sum(r["same_text"] for r in replay),
        identical_candidate_top1=sum(r["same_candidate_top1"] for r in replay),
        max_abs_candidate_logp=max(r["max_abs_candidate_logp"] for r in replay))
    write(out / "metrics.json", metrics)
    formal = metrics["unseen_holdout"]["paired"]
    oracle = formal["oracle_single_cell_minus_no_memory"]["complete_and_stopped"]
    current = formal["current_runtime_minus_no_memory"]["complete_and_stopped"]
    gates = dict(correct_memory_answering=oracle["ci95"][0] > 0, product_default_answering=current["ci95"][0] > 0)
    return dict(status="PASS" if all(gates.values()) else "LIMITATIONS_OBSERVED",
                engineering_status="PASS", scientific_status="INDEPENDENT_HOLDOUT_EVALUATED", gates=gates,
                primary_interval=dict(oracle_minus_no_memory=oracle, current_minus_no_memory=current),
                diagnosis="Completed historical regression, original single-Cell holdout subset, and independent answering holdout.",
                source_comparison=comparison, fixture_hashes=manifests,
                model_fingerprint=environment["model"]["weights_sha256"],
                tokenizer_fingerprint=environment["model"]["tokenizer_hash"],
                config_sha256=environment["model"]["config_hash"])


def render_report(out, result):
    lines = [f"# {EXPERIMENT}", "", f"**{result['status']}**", "", result.get("diagnosis", "")]
    file = out / "metrics.json"
    if result["engineering_status"] != "PASS" or not file.is_file():
        return "\n".join(lines) + "\n"
    metrics = json.loads(file.read_bytes())
    lines += ["", "## Execution identity", "",
              *[f"- {key} — {result[key]}" for key in (
                  "source_commit", "script_version_id", "wheel_sha256", "model_fingerprint",
                  "tokenizer_fingerprint", "config_sha256")],
              "", "See fixture_manifest.json for each frozen dataset fingerprint and source_comparison.json for the SDK trees."]
    for panel in ("historical_regression", "original_holdout_single", "unseen_holdout"):
        block = metrics[panel]
        lines += ["", f"## {panel}", "",
                  "| Lane | Memory used | Strict EM | Normalized EM | Extraction | Containment | EOS | Over-generation | Complete and stopped |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for lane, values in block["lanes"].items():
            cells = " | ".join(f"{values['generation'][key]['correct']}/{block['n']}" for key in GENERATION)
            lines.append(f"| {lane} | {values['memory_selected']}/{block['n']} | {cells} |")
        lines += ["", "| Lane | Candidate Top-1 | Gold logp | Gold NLL | Margin |",
                  "|---|---:|---:|---:|---:|"]
        for lane, values in block["lanes"].items():
            scores = values["candidate"]
            lines.append(f"| {lane} | {scores['candidate_top1']:.1%} | {scores['gold_log_probability']:.3f} | "
                         f"{scores['candidate_nll']:.3f} | {scores['candidate_margin']:.3f} |")
    replay = metrics["historical_archive_regression"]
    lines += ["", "## Archived Oracle comparison", "",
              f"Identical raw output {replay['identical_text']}/{replay['n']}. "
              f"Identical candidate Top-1 verdict {replay['identical_candidate_top1']}/{replay['n']}. "
              f"Maximum absolute difference in candidate log probability {replay['max_abs_candidate_logp']:.6g}.",
              "", "## Independent holdout by question category", "",
              "| Category | N | No Memory | Oracle Single-Cell | Current Runtime | Previous Runtime |",
              "|---|---:|---:|---:|---:|---:|"]
    for kind, counts in metrics["unseen_holdout"]["by_kind"].items():
        totals = [counts["lanes"][lane]["generation"]["complete_and_stopped"]["correct"] for lane in LANES]
        lines.append(f"| {kind} | {counts['n']} | " + " | ".join(f"{n}/{counts['n']}" for n in totals) + " |")
    lines += ["", "## Primary paired outcome", ""]
    for name, result_pair in result["primary_interval"].items():
        low, high = result_pair["ci95"]
        lines.append(f"- {name} — {result_pair['delta']:+.1%}, 95% CI [{low:+.1%}, {high:+.1%}]")
    lines += ["", "See metrics.json for the full paired intervals by panel, question category, answer type and seed.",
              "The three row files include raw output, candidate scores, token IDs and termination reason."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()
    identity = json.loads(args.provenance.read_text())
    if not all(identity.get(k) for k in ("source_commit", "script_version_id", "wheel_sha256", "execution_bundle_sha256")):
        parser.error("The launch must provide the full saved execution identity")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    result = dict(identity, experiment=EXPERIMENT, format=FORMAT, status="INCONCLUSIVE",
                  engineering_status="FAIL", scientific_status="NOT_EVALUATED")
    started = time.monotonic()
    try:
        result.update(run(out, identity, args.repo))
    except Exception as exc:
        result["diagnosis"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        write(out / "decision.json", result)
        write(out / "result.json", result)
        (out / "report.md").write_text(render_report(out, result), encoding="utf-8")


if __name__ == "__main__":
    main()
