"""Independent, frozen T4 confirmation of the already developed typed association."""
import argparse
import json
import math
import os
import platform
from pathlib import Path
import time

import numpy as np
import torch
from minicells_native import MiniCells
from minicells_native.model_assets import ASSETS_13B, MODEL_13B, REVISION_13B, TOKENIZER_FILES_13B, sha, tokenizer_hash
from minicells_native.model_registry import MODELS, load_tokenizer
from minicells_native.multicell_fusion import FusionReader
from minicells_native.selection import ranking

import associative_retrieval as reference
from associative_retrieval_002_fixture import (
    COLORS, FROZEN_HASHES, GENERATOR_VERSION, LABELS, SEEDS, DatasetInvalid, audit, canonical_hash, generate,
)
from associative_retrieval_002_metrics import BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, LANES, THRESHOLDS, gates, summarize, verdict
from common import write
from m1_full_state_bridge import IDENTITY, check_environment
from multicell_developer_mvp import cell_signature
from multicell_generalization import FIXTURE_HASHES as OLD_HASHES, SCORE, choose, encode_query, fixture, shared_scores

EXPERIMENT = "MINICELLS-ASSOCIATIVE-RETRIEVAL-002"
FORMAT = "minicells.associative-retrieval-002.v1"
PARENT_SOURCE = "c9e79c2146977f738927c40eba8cc100cbb26fbb"
PARENT_ARTIFACT = "95096902efd161f83ae108564464576d65af346f"
PARENT_WHEEL = "a4c5080faf918cba23ddea35ed1a1961e1eeaf3a4dc8593a96cb804e5f6bcee6"
RUN_LIMIT_SECONDS = 21600


def baseline_policy():
    return dict(scorer=SCORE, source_experiment=reference.EXPERIMENT, historical_source=PARENT_SOURCE,
                historical_artifact=PARENT_ARTIFACT, historical_wheel_sha256=PARENT_WHEEL,
                comparison="relative_top_two_gap_lte", gap=reference.BASELINE_GAP, max_cells=2)


def detailed_status(index, prompt, entry, route):
    """Split the unchanged 001 fallback statuses for measurement."""
    outgoing, incoming = reference.RELATION_PATH
    if route.status == "missing_or_ambiguous_key":
        subject = reference.SIGNAL.fullmatch(prompt)["subject"]
        return "key_ambiguous" if index.links.get((entry, subject, outgoing)) else "key_missing"
    if route.status == "missing_or_ambiguous_target":
        targets = index.targets.get((route.key, incoming), set()) - {entry}
        return "target_ambiguous" if targets else "target_missing"
    return route.status


def select_unguided(prompt, scores, index):
    order = ranking(scores)
    entry = order[0]
    route = index.route(prompt, entry)
    return dict(ranked_cells=order, shared_scores=scores, entry_cell=entry,
                baseline_selected=choose(scores, reference.BASELINE_GAP), proposed_selected=list(route.cells),
                extracted_association_key=route.key, association_status=detailed_status(index, prompt, entry, route),
                second_hop_cell=route.cells[1] if len(route.cells) == 2 else None)


def preflight_fixtures():
    historical = {split: fixture(split) for split in OLD_HASHES}
    if {name: canonical_hash(groups) for name, groups in historical.items()} != OLD_HASHES:
        raise DatasetInvalid("Historical overlap audit inputs failed their frozen hashes")
    datasets, annotations = generate()
    audit_report = audit(datasets, annotations, historical)
    # This integrity audit checks the dataset after generation. The runtime selector never receives these labels.
    for groups in datasets.values():
        for group in groups:
            for query in group["queries"]:
                gold = annotations[query["query_id"]]
                dual = gold["query_type"] == "dual"
                prompt = (reference.SIGNAL if dual else reference.STRIPE).fullmatch(query["prompt"])
                entry = reference.USES.search(group["facts"][gold["expected_first"]])
                if prompt is None or entry is None or entry["subject"] != prompt["subject"]:
                    raise DatasetInvalid("Fixture entry fact and query entities disagree")
                if dual:
                    target = reference.EMITS.fullmatch(group["facts"][gold["expected_second"]])
                    if target is None or entry["key"] != target["key"] or target["key"] != gold["gold_association_key"]:
                        raise DatasetInvalid("Fixture relation facts and annotation keys disagree")
    return datasets, annotations, audit_report


def verify_tokenizer(tokenizer, datasets):
    result = {}
    for label, groups in datasets.items():
        lengths = []
        for group in groups:
            for query in group["queries"]:
                try:
                    prompt_ids, width = encode_query(tokenizer, dict(query, id=query["query_id"]))
                except ValueError as exc:
                    raise DatasetInvalid(f"Tokenizer boundary rejected {query['query_id']}") from exc
                if width != 1:
                    raise DatasetInvalid(f"Expected single-token candidates in {query['query_id']}")
                lengths.append(len(prompt_ids))
        result[label] = dict(queries=len(lengths), min_prompt_tokens=min(lengths), max_prompt_tokens=max(lengths),
                             candidate_tokens=1)
    return result


def verified_tokenizer():
    from huggingface_hub import snapshot_download

    expected = {**TOKENIZER_FILES_13B, "config.json": ASSETS_13B["config.json"]}
    snapshot = Path(snapshot_download(MODEL_13B, revision=REVISION_13B, allow_patterns=list(expected)))
    if snapshot.name != REVISION_13B or {name: sha(snapshot / name) for name in expected} != expected:
        raise RuntimeError("Tokenizer or model configuration asset fingerprint mismatch")
    return load_tokenizer(MODELS[MODEL_13B], snapshot)


def run_group(runtime, group, annotations):
    """Complete both blind selections before accessing their matching annotations."""
    cells = []
    try:
        for _ in LABELS:
            cells.append(runtime.create_cell("Frozen association group").id)
        labels = dict(zip(LABELS, sorted(cells), strict=True))
        for label in group["write_order"]:
            runtime.write(labels[label], group["facts"][label], chunk_size=32, resume=False)
        signature = cell_signature(runtime)
        index = reference.RelationIndex(group["facts"])
        reader = FusionReader(runtime._backbone)
        selections = []
        for query in group["queries"]:
            prompt = query["prompt"]
            tokens = runtime._backbone.tokenizer.encode(f"Question: {prompt}\nAnswer:", add_special_tokens=False)
            scores = shared_scores(runtime, reader, tokens, labels)
            if set(scores) != set(labels) or not all(math.isfinite(s) for s in scores.values()):
                raise RuntimeError("Incomplete or non-finite Shared Norm scores")
            selections.append(select_unguided(prompt, scores, index))

        rows = []
        for query, selection in zip(group["queries"], selections, strict=True):
            annotation = annotations[query["query_id"]]
            row = dict(query_id=query["query_id"], group_id=group["group_id"], dataset_class=group["dataset_class"],
                       seed=group["seed"], **selection, **annotation,
                       oracle_selected=annotation["gold_cell_set"],
                       state_hashes={label: signature[cell]["state_hash"] for label, cell in labels.items()})
            evaluations = {}
            row["candidate_scores"] = {}
            for lane in LANES:
                chosen = tuple(sorted(row[f"{lane}_selected"]))
                if chosen not in evaluations:
                    eval_query = dict(prompt=query["prompt"], candidates=query["candidates"], gold=annotation["gold_answer"])
                    evaluations[chosen] = reference.evaluate_candidate(runtime, eval_query, [labels[key] for key in chosen])
                row["candidate_scores"][lane] = evaluations[chosen]
            rows.append(row)
        if cell_signature(runtime) != signature:
            raise RuntimeError("Ranking or candidate scoring modified the committed Cell state")
        return rows
    finally:
        for cell in cells:
            runtime.delete_cell(cell)


def evaluate(out, runtime, datasets, annotations):
    rows = []
    with (out / "holdout_rows.jsonl").open("x", encoding="utf-8") as stream:
        for label, groups in datasets.items():
            for i, group in enumerate(groups, 1):
                measured = run_group(runtime, group, annotations)
                rows.extend(measured)
                for row in measured:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(f"ASSOCIATIVE_002_GROUP {label} {i}/{len(groups)} {group['group_id']}", flush=True)
    if len(rows) != 180 or {row["query_id"] for row in rows} != set(annotations):
        raise RuntimeError("Incomplete or duplicate holdout evaluation")
    return rows


def metric_bundle(rows):
    summary = {label: summarize([row for row in rows if row["dataset_class"] == label]) for label in SEEDS}
    for label, result in summary.items():
        consistent = all(
            row["entry_cell"] == row["ranked_cells"][0] == row["baseline_selected"][0] == row["proposed_selected"][0]
            for row in rows if row["dataset_class"] == label)
        result["gate_results"] = gates(label, result, same_ranking=consistent)
    summary["gate_results"] = {label: summary[label]["gate_results"] for label in SEEDS}
    summary["paired_transitions"] = {label: summary[label]["paired_transitions"] for label in SEEDS}
    summary["integrity_gates"] = dict(frozen_fixture=True, separate_runtime_and_annotations=True,
                                       runtime_identity=True, state_isolation=True, complete_180_queries=True)
    return summary


def show(record):
    num, den, estimate, interval = (record[k] for k in ("numerator", "denominator", "estimate", "ci95"))
    if estimate is None:
        return f"{num}/{den} (undefined)"
    delta_or_mean = not isinstance(num, int) or record.get("failures") is None
    scale, suffix = (1, "") if delta_or_mean else (100, "%")
    band = f" [{scale * interval[0]:.3g}{suffix}, {scale * interval[1]:.3g}{suffix}]" if interval else ""
    return f"{num:.6g}/{den} ({scale * estimate:.3g}{suffix}){band}"


def render_report(result, metrics=None):
    headings = (
        ("Executive Summary", f"Status **{result['status']}**. {result['diagnosis']}"),
        ("Experiment Identity", "\n".join(f"- {key} — {result[key]}" for key in (
            "source_commit", "script_version_id", "execution_bundle_sha256", "experiment_script_sha256",
            "dataset_generator_sha256", "wheel_sha256", "A_fixture_sha256", "B_fixture_sha256", "annotations_sha256")
            if key in result)),
        ("Dataset Independence", "See fixture_manifest.json for the audit of canonical fixtures, entity IDs, keys and facts."),
        ("Model and Environment", "MoM 1.3B FP16 on one Tesla T4. See environment.json and tokenizer_preflight.json."),
        ("Frozen Retrieval Protocol", "Joint Shared Read Output Norm, the 001 Top-2 gap baseline and the 001 exact typed relation path."),
        ("A Dataset Results", ""), ("B Dataset Results", ""), ("First-hop Analysis", ""), ("Association Key Analysis", ""),
        ("Second-hop Analysis", ""), ("Exact Cell-set Accuracy", ""), ("Over-expansion and Miss Analysis", ""),
        ("Candidate QA", ""), ("Per-seed Results", ""), ("Confidence Intervals", ""), ("Gate Results", ""),
        ("Limitations", "The experiment covers five candidate Cells, explicit association keys, known relation templates and candidate QA."),
        ("Final Decision", f"A {result['A_status']}, B {result['B_status']}. {result['next_action']}"),
    )
    sections = dict(headings)
    if metrics:
        for label in SEEDS:
            m = metrics[label]
            sections[f"{label} Dataset Results"] = (
                f"Class verdict **{result[label + '_status']}**. "
                f"Proposed single exact {show(m['single']['proposed_exact'])}. "
                f"Proposed dual exact {show(m['dual']['proposed_exact'])}.")
        for title, paths in {
            "First-hop Analysis": ("single.first_hop", "dual.first_hop", "association.first_hop_miss"),
            "Association Key Analysis": ("association.key_accuracy", "association.key_missing",
                                         "association.key_ambiguous", "association.key_incorrect"),
            "Second-hop Analysis": ("association.second_hop_recall", "association.second_hop_miss_given_entry",
                                    "association.target_missing", "association.target_ambiguous"),
            "Exact Cell-set Accuracy": tuple(f"{kind}.{lane}_exact" for kind in ("single", "dual") for lane in LANES),
        }.items():
            lines = ["| Metric | A | B |", "|---|---:|---:|"]
            for path in paths:
                entries = []
                for label in SEEDS:
                    node = metrics[label]
                    for key in path.split("."):
                        node = node[key]
                    entries.append(show(node))
                lines.append(f"| {path} | {' | '.join(entries)} |")
            sections[title] = "\n".join(lines)

        lines = ["| Class / lane | Single over | Dual over | Extra cells per query | Single query / cell miss | Dual query / cell miss |",
                 "|---|---:|---:|---:|---:|---:|"]
        for label in SEEDS:
            m = metrics[label]
            for lane in LANES:
                over = m["over_expansion"]
                misses = [f"{show(m['miss'][kind][lane + '_query'])} / {show(m['miss'][kind][lane + '_cell'])}"
                          for kind in ("single", "dual")]
                lines.append(f"| {label} / {lane} | {show(over['single'][lane])} | {show(over['dual'][lane])} | "
                             f"{show(over['extra_cells_per_query'][lane])} | {' | '.join(misses)} |")
        sections["Over-expansion and Miss Analysis"] = "\n".join(lines)

        qa = ["| Class / query / lane | Candidate Top-1 | Mean margin |", "|---|---:|---:|"]
        seeds = ["| Class / seed | Single exact | Dual exact | Key given correct entry | Second hop given correct entry |",
                 "|---|---:|---:|---:|---:|"]
        for label in SEEDS:
            for kind, results in metrics[label]["candidate_qa"].items():
                for lane, scores in results.items():
                    qa.append(f"| {label} / {kind} / {lane} | {show(scores['top1'])} | {show(scores['mean_margin'])} |")
            for seed, results in metrics[label]["by_seed"].items():
                seeds.append(f"| {label} / {seed} | {show(results['single']['proposed_exact'])} | "
                             f"{show(results['dual']['proposed_exact'])} | {show(results['association']['key_accuracy'])} | "
                             f"{show(results['association']['second_hop_recall'])} |")
        sections["Candidate QA"] = "\n".join(qa) + "\n\nSee metrics.json for paired contrasts and individual rows for log probabilities."
        sections["Per-seed Results"] = "\n".join(seeds)
        sections["Confidence Intervals"] = (
            f"95% percentile intervals use {BOOTSTRAP_REPEATS:,} seed-stratified group resamples "
            f"with bootstrap seed {BOOTSTRAP_SEED}. Single and dual queries are sampled together.")
        sections["Gate Results"] = "\n".join(
            f"- {label} {gate} — {'PASS' if passed else 'FAIL'}"
            for label in SEEDS for gate, passed in metrics["gate_results"][label].items())
    return f"# {EXPERIMENT}\n\n" + "\n\n".join(f"## {key}\n\n{value or 'Unavailable.'}" for key, value in sections.items()) + "\n"


def initial_result(provenance):
    return dict(provenance, format=FORMAT, experiment=EXPERIMENT, status="INCONCLUSIVE",
                engineering_status="ENGINEERING_FAIL", functional_status="NOT_EVALUATED",
                scientific_status="NOT_EVALUATED", A_status="NOT_EVALUATED", B_status="NOT_EVALUATED",
                diagnosis="Execution did not complete.", next_action="Inspect the execution log before using this result.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    scope = json.loads(args.provenance.read_text(encoding="utf-8"))
    result = initial_result(scope)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    metrics = None
    try:
        version = scope["script_version_id"]
        if not isinstance(version, str) or not version.isascii() or not version.isdecimal() or int(version) <= 0:
            raise RuntimeError("A positive Kaggle scriptVersionId is required before evaluation")
        if ((out / "holdout_rows.jsonl").exists() or (out / "decision.json").exists()
                or sha(Path(__file__)) != scope["experiment_script_sha256"]
                or sha(Path(__file__).with_name("associative_retrieval_002_fixture.py")) != scope["dataset_generator_sha256"]):
            raise RuntimeError("Output already used or executed source hash mismatch")
        datasets, annotations, fixture_audit = preflight_fixtures()
        fixture_audit.update(scope="independent fixtures within the frozen relation templates")
        result.update(FROZEN_HASHES, model_fingerprint=IDENTITY["weights_sha256"],
                      tokenizer_fingerprint=IDENTITY["tokenizer_hash"], config_sha256=ASSETS_13B["config.json"])
        write(out / "holdout_runtime_fixture.json", datasets)
        write(out / "holdout_annotations.json", annotations)
        write(out / "fixture_manifest.json", fixture_audit)
        write(out / "baseline_policy.json", baseline_policy())
        tokenizer = verified_tokenizer()
        lengths = verify_tokenizer(tokenizer, datasets)
        write(out / "tokenizer_preflight.json", dict(lengths, vocabulary=COLORS,
                                                     tokenizer_sha256=tokenizer_hash(TOKENIZER_FILES_13B)))
        fingerprints = {key: result[key] for key in (*FROZEN_HASHES, "model_fingerprint", "tokenizer_fingerprint", "config_sha256")}
        write(out / "protocol_identity.json", dict(scope, **fingerprints, experiment=EXPERIMENT, protocol_version="v1.0",
                                                   baseline=baseline_policy(), generator=GENERATOR_VERSION,
                                                   relation_path=reference.RELATION_PATH, thresholds=THRESHOLDS,
                                                   bootstrap_seed=BOOTSTRAP_SEED, bootstrap_repeats=BOOTSTRAP_REPEATS,
                                                   run_limit_seconds=RUN_LIMIT_SECONDS))
        torch.set_num_threads(2)
        with MiniCells.load(storage=out / "work" / "registry", max_cells=5) as runtime:
            env = check_environment(runtime)
            frozen = not any(parameter.requires_grad for parameter in runtime._backbone.model.parameters())
            if not frozen or env["model"]["config_hash"] != ASSETS_13B["config.json"]:
                raise RuntimeError("Backbone freeze or configuration verification failed")
            if verify_tokenizer(runtime._backbone.tokenizer, datasets) != lengths:
                raise RuntimeError("Native runtime tokenizer preflight did not match")
            write(out / "environment.json", dict(env, gpu_uuid=scope["gpu_uuid"], driver_version=scope["driver_version"],
                                                 numpy=np.__version__, model_frozen=frozen, platform=platform.platform(),
                                                 kaggle_run_type=os.getenv("KAGGLE_KERNEL_RUN_TYPE")))
            print("ASSOCIATIVE_002_PREFLIGHT_PASS", flush=True)
            rows = evaluate(out, runtime, datasets, annotations)
        metrics = metric_bundle(rows)
        write(out / "metrics.json", metrics)
        statuses = {label: all(metrics["gate_results"][label].values()) for label in SEEDS}
        status = verdict(statuses["A"], statuses["B"])
        action = {
            "PASS": "Record limited-scope independent evidence for exact typed association and report candidate QA separately.",
            "PARTIAL_PASS": "Record Class A acceptance and investigate the opaque-ID failures on independent development data.",
            "FAIL": "Use the observed failures to design a separate development diagnosis.",
        }
        result.update(status=status, engineering_status="PASS", functional_status=status,
                      scientific_status="LIMITED_SCOPE_HOLDOUT_EVIDENCE",
                      A_status="PASS" if statuses["A"] else "FAIL", B_status="PASS" if statuses["B"] else "FAIL",
                      diagnosis="Completed all 180 frozen holdout queries.", next_action=action[status])
    except DatasetInvalid as exc:
        result.update(engineering_status="PRE_FLIGHT_STOPPED", functional_status="DATASET_INVALID",
                      diagnosis=f"DATASET_INVALID — {exc}")
        raise
    except Exception as exc:
        result["diagnosis"] = f"ENGINEERING_FAIL — {type(exc).__name__}: {exc}"
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        write(out / "result.json", result)
        write(out / "decision.json", result)
        (out / "report.md").write_text(render_report(result, metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
