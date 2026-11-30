"""NAG003 four-way matched native answering and a separate restart probe."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import torch
from minicells_native import MiniCells
import minicells_native.query as native

from common import write
from m1_full_state_bridge import check_environment
from multicell_developer_mvp import cell_signature
from natural_answer_generalization import (
    CANDIDATE, GENERATION, bootstrap, generation_metrics, normalize, phrase, trace_generation,
)
from natural_answer_generalization_003_fixture import FIXTURES, SPLITS, load_frozen

NAME = "minicells-natural-answer-generalization-003"
FORMAT = "minicells.natural-answer-generalization-003.v1"
LANES = ("base", "text_oracle", "cell_oracle", "cell_auto")
PAIRS = (("text_oracle", "base"), ("cell_oracle", "base"),
         ("cell_oracle", "text_oracle"), ("cell_auto", "cell_oracle"))
HISTORY_COMMIT = "8e9d54663be2a0ce7793677accf17971ee38ddec"
HISTORY_PATH = "artifacts/experiments/minicells-natural-answer-generalization-002/dee02dcb3a84"
HISTORY_MANIFEST = "e43d92f7277ce3771bdd3a61b5f2328a340ba9ea59a665ccf0d065c06c7f9f72"
RUNTIME_SEED = 1340923
SHARD_COUNT = 8
SDK_TREE = "5668109874023f4c0db21237943d5031067493b4"
PRIMARY = 96
EXTENDED = 192
NONINFERIORITY = -0.10
PLAIN_PROMPT = "Question: {question}\nAnswer:"
TEXT_PROMPT = "Context:\n{text}\n\n" + PLAIN_PROMPT
GEN_FIELDS = GENERATION + ("answer_correct_and_terminated", "question_echo", "repetition", "max_token_reached")
NEGATION = re.compile(r"\b(?:not|no|never|neither|isn[’']?t|wasn[’']?t|cannot|can[’']?t|unclear|unknown|rather than|instead of)\b", re.I)
REPETITION = re.compile(r"\b((?:\w+\s+){2,7}\w+)(?:\s+\1){2}\b", re.I)
TURN = re.compile(r"\b(?:Question|Answer)\s*:", re.I)


def answer_metrics(text, case, eos):
    labels = [*case["candidates"], *case.get("aliases", ())]
    known = {normalize(a): a for a in labels}
    gold_labels = {normalize(a) for a in (case["gold"], *case.get("aliases", ()))}
    body = re.sub(r"^\s*Answer\s*:\s*", "", text, flags=re.I).strip()
    turn = TURN.search(body)
    first_turn = body[:turn.start()] if turn else body
    first, *tail = re.split(r"(?<=[.!?])\s+|\n", first_turn, maxsplit=1)
    normalized = normalize(first)
    echo = (bool(re.search(r"\bQuestion\s*:", body, re.I))
            or phrase(normalize(body), case["question"]) is not None)
    wins = sorted((m.start(), -len(label), label) for label in known
                  if (m := phrase(normalized, label)))
    descriptive_question = bool(re.match(r"^(who|what|which|where|when|how|why|did|does|is|are|can)\b", normalized))
    extracted = wins[0][2] if wins and not (first.endswith("?") or descriptive_question
                                          or NEGATION.search(first)) else None
    correct = extracted in gold_labels
    repeated = REPETITION.search(normalize(body)) is not None
    if extracted:
        repeated |= len(re.findall(rf"(?<!\w){re.escape(extracted)}(?!\w)", normalized)) > 1
    over = bool(correct and (turn or echo or any(normalize(t) for t in tail)
                            or len(wins) > 1 or repeated))
    return dict(strict_em=text in (case["gold"], *case.get("aliases", ())),
                normalized_em=normalize(text) in gold_labels,
                extracted_answer=known.get(extracted), extraction_correct=correct,
                containment=any(phrase(normalize(text), a) is not None for a in gold_labels),
                eos_termination=eos, over_generation=over, question_echo=echo,
                repetition=repeated, max_token_reached=not eos,
                answer_correct_and_terminated=correct and eos,
                complete_and_stopped=correct and eos and not over)


def encoding(tokenizer, case, lane):
    text = (TEXT_PROMPT if lane == "text_oracle" else PLAIN_PROMPT).format(**case)
    tokens = tokenizer.encode(text, add_special_tokens=False)
    lengths = {}
    candidates = {}
    for answer in case["candidates"]:
        full = tokenizer.encode(text + " " + answer, add_special_tokens=False)
        if full[:len(tokens)] != tokens or len(full) <= len(tokens) or len(full) > 2048:
            raise ValueError(f"Unstable token boundary {case['id']} {lane}")
        candidates[answer] = full[len(tokens):]
        lengths[answer] = len(candidates[answer])
    if not tokens or len(tokens) + EXTENDED > 2048 or len(set(lengths.values())) != 1:
        raise ValueError(f"Invalid prompt budget or unequal candidates {case['id']} {lane}")
    return tokens, candidates


class ExplicitTokenQuery:
    """Run the SDK's unchanged empty-cache kernel with the exact Text Oracle IDs."""

    def __init__(self, runtime, tokens):
        self.runtime = runtime
        self.tokens = tokens
        self._backbone = runtime._backbone

    def query(self, question, *, max_new_tokens, temperature):
        with self.runtime._operation():
            return native.run_query(self.runtime, question, [], max_new_tokens, temperature,
                                    token_ids=self.tokens)

    @torch.inference_mode()
    def score(self, candidates):
        with self.runtime._operation():
            reader = native.FusionReader(self._backbone)
            return native.candidate_scores(self._backbone, self.tokens, candidates,
                                           lambda: native.working_step(self.runtime, reader, [], None))


def selection(result, expected):
    chosen = list(result.selected_cells)
    if (expected is not None and chosen != expected) or len(chosen) > 1:
        raise RuntimeError("Lane selected an unexpected Cell")
    if expected == [] and result.diagnostics.get("read_cell_count", 0) != 0:
        raise RuntimeError("Empty-memory lane read a Cell")
    return dict(selected_cell_ids=chosen, selector_status=result.diagnostics["selection_status"],
                selection_mode=result.selection_mode, fallback_reason=result.fallback_reason,
                selection_reason=result.diagnostics.get("selection_reason"),
                selected_count=len(chosen), candidate_cell_ids=list(result.candidate_cell_ids),
                read_cell_count=result.diagnostics["read_cell_count"])


def candidate_metrics(logps, case, encoded):
    if set(logps) != set(encoded) or any(len(v) != len(encoded[k]) or not all(map(math.isfinite, v))
                                           for k, v in logps.items()):
        raise RuntimeError("Invalid candidate scores")
    gold = case["gold"]
    totals = {key: sum(value) for key, value in logps.items()}
    means = {key: mean(value) for key, value in logps.items()}
    margin = totals[gold] - max(v for k, v in totals.items() if k != gold)
    return dict(candidate_top1=margin > 0, candidate_mean_token_top1=means[gold] >
                max(v for k, v in means.items() if k != gold), gold_log_probability=totals[gold],
                candidate_margin=margin, candidate_nll=-totals[gold], gold_mean_token_nll=-means[gold],
                log_probability=totals, token_log_probability=logps)


def observe(runtime, case, lane, cell_id, budget=PRIMARY):
    tokens, candidates = encoding(runtime._backbone.tokenizer, case, lane)
    if lane == "text_oracle":
        target, options, expected = ExplicitTokenQuery(runtime, tokens), {}, []
    elif lane == "base":
        target, options, expected = runtime, {"cell_ids": []}, []
    elif lane == "cell_oracle":
        target, options, expected = runtime, {"cell_ids": [cell_id]}, [cell_id]
    else:
        target, options, expected = runtime, {}, None

    def generate(limit):
        result, trace = trace_generation(target, case["question"], options, limit)
        selected = selection(result, expected)
        eos = trace["termination_reason"] == "eos"
        if result.diagnostics["query_token_count"] != len(tokens):
            raise RuntimeError("Generation did not consume the expected prompt length")
        decoded = runtime._backbone.tokenizer.decode(trace["token_ids"][:-1] if eos else trace["token_ids"],
                                                     skip_special_tokens=True)
        if decoded != result.response:
            raise RuntimeError("Generated Token IDs do not decode to the SDK output")
        if not eos:
            trace["termination_reason"] = "MAX_TOKEN_LIMIT_REACHED"
        count = len(trace["token_ids"])
        return dict(text=result.response, **trace, **selected, eos=eos, generated_token_count=count,
                    budget=limit, generation=answer_metrics(result.response, case, eos))

    primary = generate(budget)
    extended = generate(EXTENDED) if budget == PRIMARY and not primary["eos"] else None
    if extended is not None:
        same_prefix = extended["token_ids"][:budget] == primary["token_ids"]
        same_selection = all(extended[field] == primary[field] for field in
                             ("selected_cell_ids", "selector_status", "fallback_reason"))
        extended.update(prefix_consistent=same_prefix, selection_consistent=same_selection,
                        eos_window=("1-96" if extended["generated_token_count"] <= PRIMARY else "97-192")
                        if extended["eos"] else None)
    if lane == "text_oracle":
        logps = target.score(candidates)
        scored_selection = []
    else:
        scored = runtime.score_candidates(case["question"], case["candidates"],
                                          cell_ids=primary["selected_cell_ids"])
        scored_selection = list(scored.selected_cells)
        if scored.diagnostics["query_token_count"] != len(tokens):
            raise RuntimeError("Candidate scores used an unexpected prompt length")
        logps = scored.candidate_token_logp
    if scored_selection != primary["selected_cell_ids"]:
        raise RuntimeError("Candidate scoring and generation selected different Cells")
    return dict(**primary, prompt_token_ids=tokens, extended=extended,
                candidate_prompt_token_ids=tokens, candidate_selected_cell_ids=scored_selection,
                candidate=candidate_metrics(logps, case, candidates),
                correct_cell_selected=cell_id is not None and primary["selected_cell_ids"] == [cell_id])


def run_lanes(runtime, case, *, restored=None, bundle=None, history=False):
    if runtime.list_cells():
        raise RuntimeError("Each case requires an empty registry")
    controls = {lane: observe(runtime, case, lane, None) for lane in LANES[:2]}
    if runtime.list_cells():
        raise RuntimeError("No-memory controls changed the registry")
    old_base = observe(runtime, case, "base", None, 12) if history else None
    if restored is None:
        created = runtime.create_cell("Single answering context")
        cell = runtime.write(created.id, case["text"], chunk_size=32, resume=False)
        if cell.revision != 1 or not cell.state_hash:
            raise RuntimeError("Expected one committed document write")
    else:
        cell = runtime.import_cell(restored)
    try:
        before = cell_signature(runtime)
        if set(before) != {cell.id}:
            raise RuntimeError("Expected one persistent Cell")
        controls.update((lane, observe(runtime, case, lane, cell.id)) for lane in LANES[2:])
        legacy = {}
        if history:
            old_oracle = observe(runtime, case, "cell_oracle", cell.id, 12)
            legacy = {lane: {**row, "nag002_generation": generation_metrics(row["text"], case, row["eos"])}
                      for lane, row in (("base", old_base), ("cell_oracle", old_oracle))}
        if before != cell_signature(runtime):
            raise RuntimeError("Queries modified the persistent Cell archive")
        if bundle is not None:
            runtime.export_cell(cell.id, bundle)
        bundle_path = bundle if bundle is not None else restored
        bundle_hash = None
        if bundle_path is not None:
            with bundle_path.open("rb") as source:
                bundle_hash = sha256()
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    bundle_hash.update(block)
                bundle_hash = bundle_hash.hexdigest()
        for row in (*controls.values(), *legacy.values()):
            row["cell_state_hash"] = cell.state_hash if row["selected_cell_ids"] else None
        return dict(**case, lanes=controls, legacy_12=legacy, state=before[cell.id], cell_id=cell.id,
                    pid=os.getpid(), bundle_sha256=bundle_hash)
    finally:
        runtime.delete_cell(cell.id)


def archive_history(repo):
    def read(name):
        return subprocess.check_output(["git", "show", f"{HISTORY_COMMIT}:{HISTORY_PATH}/{name}"],
                                       cwd=repo, timeout=120)

    manifest = read("manifest.json")
    if sha256(manifest).hexdigest() != HISTORY_MANIFEST:
        raise ValueError("Historical NAG002 manifest checksum mismatch")
    raw = read("unseen_holdout_rows.jsonl")
    if sha256(raw).hexdigest() != json.loads(manifest)["artifacts_sha256"]["unseen_holdout_rows.jsonl"]:
        raise ValueError("Historical NAG002 raw rows checksum mismatch")
    return {row["id"]: row for row in map(json.loads, raw.splitlines())}


def replay_check(row, old):
    if any(row[k] != old[k] for k in ("id", "text", "question", "gold", "candidates")):
        raise ValueError("Historical replay fixture differs from NAG002 archive")
    output = {}
    for lane, old_lane in (("base", "no_memory"), ("cell_oracle", "oracle_single_cell")):
        new = row["legacy_12"][lane]
        prior = old["lanes"][old_lane]
        output[lane] = dict(tokens_equal=new["token_ids"] == prior["token_ids"],
                            same_extraction=new["nag002_generation"]["extraction_correct"] ==
                            prior["generation"]["extraction_correct"],
                            same_candidate_top1=new["candidate"]["candidate_top1"] ==
                            prior["candidate"]["candidate_top1"],
                            max_candidate_logp_delta=logp_delta(new, prior))
    return output


def logp_delta(a, b):
    aa = a["candidate"]["log_probability"]
    bb = b["candidate"]["log_probability"]
    if set(aa) != set(bb):
        raise ValueError("Candidate sets differ")
    return max(abs(aa[k] - bb[k]) for k in aa)


def restart_compare(a, b):
    same_state = all(a["state"][key] == b["state"][key] for key in ("state_hash", "revision"))
    if not a["bundle_sha256"] or a["bundle_sha256"] != b["bundle_sha256"]:
        raise RuntimeError("Restart bundle bytes changed")
    if a["pid"] == b["pid"] or a["cell_id"] != b["cell_id"]:
        raise RuntimeError("Restart must use a fresh process and recover the original Cell ID")
    same_env = a["fingerprints"] == b["fingerprints"] and a["runtime"] == b["runtime"]
    lanes = {}
    for lane in LANES:
        left, right = a["lanes"][lane], b["lanes"][lane]
        lanes[lane] = dict(tokens_equal=left["token_ids"] == right["token_ids"],
                           prompt_equal=left["prompt_token_ids"] == right["prompt_token_ids"],
                           selection_equal=all(left[k] == right[k] for k in
                                               ("selected_cell_ids", "selector_status", "fallback_reason")),
                           candidate_logp_max_abs=logp_delta(left, right),
                           candidate_top1_equal=left["candidate"]["candidate_top1"] ==
                           right["candidate"]["candidate_top1"],
                           extraction_equal=left["generation"]["extraction_correct"] ==
                           right["generation"]["extraction_correct"],
                           termination_equal=left["termination_reason"] == right["termination_reason"])
    return dict(id=a["id"], same_state=same_state, same_environment=same_env, lanes=lanes, before=a, after=b)


def write_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()


def read_rows(path):
    return list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))


def source_check(repo, identity):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True, timeout=60).strip()

    head = git("rev-parse", "HEAD")
    if head != identity["source_commit"]:
        raise RuntimeError("Source checkout differs from launch provenance")
    if git("rev-parse", f"{head}:apps/mom-native-cells") != SDK_TREE:
        raise RuntimeError("Frozen NAG003 SDK app tree changed")
    active = Path(native.__file__).resolve().parent
    pinned = repo / "apps/mom-native-cells/minicells_native"
    files = sorted(p.name for p in pinned.glob("*.py"))
    if (files != sorted(p.name for p in active.glob("*.py")) or
            any((active / name).read_bytes() != (pinned / name).read_bytes() for name in files)):
        raise RuntimeError("Active package does not match the frozen SDK source")
    return dict(source_commit=head, sdk_tree=git("rev-parse", f"{head}:apps/mom-native-cells"),
                nag002_artifact_commit=HISTORY_COMMIT, nag002_manifest_sha256=HISTORY_MANIFEST,
                text_oracle_path="Native empty-cache forward with explicit context token IDs")


def shard_cases(cases, index):
    return cases[index::SHARD_COUNT] if index is not None else cases


def stage(which, out, work, repo, identity, shard):
    source = source_check(repo, identity)
    panels, manifest = load_frozen()
    restart = set(manifest["restart_ids"])
    random.seed(RUNTIME_SEED)
    torch.manual_seed(RUNTIME_SEED)
    with MiniCells.load(storage=work / ("registry-" + which), max_cells=1) as runtime:
        env = check_environment(runtime)
        if any(param.requires_grad for param in runtime._backbone.model.parameters()):
            raise RuntimeError("Model weights must be frozen")
        fingerprints = dict(model_fingerprint=env["model"]["weights_sha256"],
                            tokenizer_fingerprint=env["model"]["tokenizer_hash"],
                            config_sha256=env["model"]["config_hash"])
        runtime_info = dict(environment=env["runtime"], selector=runtime._selector_status,
                            temperature=0, primary_budget=PRIMARY, extended_budget=EXTENDED, chunk_size=32,
                            gpu_uuid=identity.get("gpu_uuid"), runtime_seed=RUNTIME_SEED)

        def record(case, **kwargs):
            row = run_lanes(runtime, case, **kwargs)
            row.update(fingerprints=fingerprints, runtime=runtime_info)
            for lane in (*row["lanes"].values(), *row["legacy_12"].values()):
                lane.update(fingerprints)
            return row

        if which == "a":
            write(out / "source_comparison.json", source)
            write(out / "environment.json", env)
            archive = archive_history(repo)
            if set(archive) != {row["id"] for row in panels[SPLITS[0]]}:
                raise ValueError("Historical published panel differs from frozen replay")
            preflight = {}
            for rows in panels.values():
                for case in rows:
                    preflight[case["id"]] = {}
                    for lane in LANES[:2]:
                        tokens, choices = encoding(runtime._backbone.tokenizer, case, lane)
                        preflight[case["id"]][lane] = dict(prompt_count=len(tokens),
                            candidate_counts={key: len(ids) for key, ids in choices.items()})
            write(out / "tokenizer_preflight.json", preflight)
            # Preserve the exact fixtures before collecting any scientific observations.
            (out / "panels").mkdir()
            for panel in SPLITS:
                (out / "panels" / f"{panel}.jsonl").write_bytes((FIXTURES / f"{panel}.jsonl").read_bytes())
            write(out / "dataset_manifest.json", manifest)
            write(out / "generation_protocol.json", protocol())
            history = SPLITS[0]
            for panel, all_cases in panels.items():
                cases = shard_cases(all_cases, shard)
                with (out / "results" / f"{panel}_rows.jsonl").open("x", encoding="utf-8") as stream:
                    for index, case in enumerate(cases, 1):
                        bundle = work / (case["id"] + ".cell") if case["id"] in restart else None
                        row = record(case, bundle=bundle, history=panel == history)
                        if panel == history:
                            row["nag002_archive_comparison"] = replay_check(row, archive[case["id"]])
                        write_row(stream, row)
                        print(f"NAG003_CASE {panel} {index}/{len(cases)} {case['id']}", flush=True)
        else:
            rows_a = {r["id"]: r for r in read_rows(out / "results" / f"{SPLITS[1]}_rows.jsonl")}
            with (out / "results" / "restart_probe_rows.jsonl").open("x", encoding="utf-8") as stream:
                selected = [c for c in shard_cases(panels[SPLITS[1]], shard) if c["id"] in restart]
                for index, case in enumerate(selected, 1):
                    bundle = work / (case["id"] + ".cell")
                    before = rows_a[case["id"]]
                    try:
                        restored = record(case, restored=bundle)
                        comparison = restart_compare(before, restored)
                    except (ValueError, RuntimeError, OSError) as exc:
                        comparison = dict(id=case["id"], before=before, after=None, same_state=False,
                                          same_environment=False, lanes={}, pid=os.getpid(),
                                          error=f"{type(exc).__name__}: {exc}")
                    write_row(stream, comparison)
                    print(f"NAG003_RESTART {index}/{len(selected)} {case['id']}", flush=True)


def protocol():
    return dict(plain_prompt=PLAIN_PROMPT, text_oracle_prompt=TEXT_PROMPT, primary_budget=PRIMARY,
                extended_budget=EXTENDED, historical_budget=12, chunk_size=32, temperature=0,
                runtime_seed=RUNTIME_SEED, bootstrap_seed=1340923, bootstrap_repeats=2000,
                noninferiority_margin=NONINFERIORITY, text_oracle_floor=.80, text_oracle_ci_floor=.70,
                generation_target=.90, primary_metric="extraction_correct",
                generation_question_echo_ceiling=.10, generation_repetition_ceiling=.10,
                automatic_correct_selection_floor=.90, eos_source="Observed emitted token ID", restart_candidates=24,
                retraining=False, selector="native_default")


def summary(rows):
    fields = {"generation": GEN_FIELDS, "candidate": CANDIDATE}
    lanes = {}
    for lane in LANES:
        block = [r["lanes"][lane] for r in rows]
        lanes[lane] = {kind: {key: mean(obs[kind][key] for obs in block) for key in keys}
                       for kind, keys in fields.items()}
        lanes[lane].update(selection_status=dict(Counter(r["selector_status"] for r in block)),
                           fallback=dict(Counter(r["fallback_reason"] or "selected" for r in block)),
                           correct_cell_selected=sum(r["correct_cell_selected"] for r in block),
                           selected_count=dict(Counter(r["selected_count"] for r in block)),
                           generated_tokens_mean=mean(r["generated_token_count"] for r in block),
                           extended_diagnostic=dict(Counter(
                               (r["extended"]["eos_window"] or "MAX_TOKEN_LIMIT_REACHED")
                               if r["extended"] else "primary_eos" for r in block)),
                           extension_prefix_anomalies=sum(r["extended"] is not None and
                               (not r["extended"]["prefix_consistent"] or not r["extended"]["selection_consistent"])
                               for r in block))
    paired = {f"{a}_minus_{b}": {k: bootstrap(rows, a, b, block, k)
                                for block, keys in fields.items() for k in keys} for a, b in PAIRS}
    # Bootstrap the absolute Text Oracle rate by comparing with a constant-zero lane.
    augmented = [{**r, "lanes": {**r["lanes"], "zero": {"generation": {"extraction_correct": 0}}}} for r in rows]
    absolute = bootstrap(augmented, "text_oracle", "zero", "generation", "extraction_correct")
    return dict(n=len(rows), lanes=lanes, paired=paired, text_oracle_extraction_ci95=absolute["ci95"])


def evaluate_decisions(metrics, engineering):
    entries = metrics["lanes"]
    paired = metrics["paired"]

    def lower(pair):
        return paired[pair]["extraction_correct"]["ci95"][0]

    text = entries["text_oracle"]["generation"]["extraction_correct"]
    backbone = text >= .80 and metrics["text_oracle_extraction_ci95"][0] >= .70
    improvement = lower("cell_oracle_minus_base") > 0
    comparable = lower("cell_oracle_minus_text_oracle") > NONINFERIORITY
    transfer = backbone and improvement and comparable
    status = entries["cell_auto"]["selection_status"]
    no_selector = ("NOT_EVALUABLE_SELECTOR_UNCALIBRATED"
                   if "selector_uncalibrated" in entries["cell_auto"].get("fallback", {})
                   or set(status) & {"uncalibrated", "selector_uncalibrated"}
                   else "NOT_EVALUABLE_SELECTOR_NOT_READY")
    mean_rates = {lane: entries[lane]["generation"] for lane in LANES}
    automatic = (no_selector if set(status) != {"calibrated"} else
                 "PASS" if transfer and entries["cell_auto"]["correct_cell_selected"] / metrics["n"] >= .90
                 and lower("cell_auto_minus_cell_oracle") > NONINFERIORITY else "FAIL")
    control = {}
    for lane, rates in mean_rates.items():
        answered = rates["extraction_correct"]
        rate = rates["complete_and_stopped"] / answered if answered else None
        control[lane] = dict(correct_and_clean_stop_among_correct=rate,
                             status="PASS" if rate is not None and rate >= .90
                             and rates["question_echo"] < .10 and rates["repetition"] < .10
                             else "NOT_EVALUABLE_NO_CORRECT_ANSWERS" if rate is None else "FAIL")
    if not engineering:
        priority = "Investigate reproducibility of matched decoding before interpreting scientific results."
    elif not backbone:
        priority = "Investigate Backbone, Text Oracle prompt, and generation on development data."
    elif not transfer:
        priority = "Investigate Native Cell state-to-Backbone information transfer."
    elif automatic != "PASS":
        priority = "Investigate Selector readiness and automatic memory utilization."
    elif control["cell_oracle"]["status"] != "PASS":
        priority = "Investigate generation termination and answer boundaries."
    else:
        priority = "All frozen gates passed for this protocol."
    return dict(backbone_capability="PASS" if backbone else "FAIL",
                native_state_transfer="PASS" if transfer else "FAIL",
                cell_oracle_improves_over_base=improvement,
                cell_oracle_noninferior_to_text=comparable, automatic_utilization=automatic,
                generation_control=control, priority=priority,
                content_pass_generation_fail=transfer and control["cell_oracle"]["status"] == "FAIL")


def summarize_restart(rows):
    valid = [row for row in rows if row["lanes"]]
    fields = ("tokens_equal", "prompt_equal", "selection_equal", "extraction_equal",
              "termination_equal", "candidate_top1_equal")
    state_equal = sum(row["same_state"] for row in rows)
    environment_equal = sum(row["same_environment"] for row in rows)
    lanes = {}
    for lane in LANES:
        matches = {key: sum(row["lanes"][lane][key] for row in valid) for key in fields}
        maximum = max((row["lanes"][lane]["candidate_logp_max_abs"] for row in valid), default=None)
        lanes[lane] = {**matches, "max_candidate_logp_delta": maximum}
    if len(valid) != len(rows):
        status = "PROBE_ERROR"
    elif state_equal != len(rows):
        status = "STATE_MISMATCH"
    elif environment_equal != len(rows) or any(v["prompt_equal"] != len(rows) or v["selection_equal"] != len(rows)
                                               for v in lanes.values()):
        status = "CONTROL_MISMATCH"
    elif any(v["tokens_equal"] != len(rows) or v["max_candidate_logp_delta"] != 0 for v in lanes.values()):
        status = "OUTPUT_OR_PROBABILITY_MISMATCH"
    else:
        status = "MATCH"
    return dict(status=status, n=len(rows), evaluated=len(valid), state_equal=state_equal,
                environment_equal=environment_equal, errors=[row["id"] for row in rows if "error" in row],
                lanes=lanes)


def aggregate(out):
    metrics = {}
    fingerprints_seen = []
    for panel in SPLITS:
        rows = read_rows(out / "results" / f"{panel}_rows.jsonl")
        if len(rows) != 84 or len({r["id"] for r in rows}) != 84:
            raise ValueError(f"Incomplete panel {panel}")
        fingerprints_seen.extend(row["fingerprints"] for row in rows)
        metrics[panel] = summary(rows)
        for field in ("kind", "answer_type", "seed"):
            groups = defaultdict(list)
            for row in rows:
                groups[str(row[field])].append(row)
            metrics[panel]["by_" + field] = {name: summary(group) for name, group in sorted(groups.items())}
        if panel == SPLITS[0]:
            metrics["historical_nag002_replay"] = {
                lane: {key: sum(r["nag002_archive_comparison"][lane][key] for r in rows)
                       for key in ("tokens_equal", "same_extraction", "same_candidate_top1")}
                | {"max_candidate_logp_delta": max(r["nag002_archive_comparison"][lane]["max_candidate_logp_delta"]
                                                  for r in rows)}
                for lane in ("base", "cell_oracle")}
    if any(fp != fingerprints_seen[0] for fp in fingerprints_seen):
        raise RuntimeError("Model fingerprints differ across primary cases")
    restarted = read_rows(out / "results" / "restart_probe_rows.jsonl")
    if len(restarted) != 24 or len({r["id"] for r in restarted}) != 24:
        raise ValueError("Restart panel is incomplete")
    metrics["restart_probe"] = summarize_restart(restarted)
    anomalies = sum(lane["extension_prefix_anomalies"] for panel in SPLITS
                    for lane in metrics[panel]["lanes"].values())
    engineering = anomalies == 0
    evidence = evaluate_decisions(metrics[SPLITS[1]], engineering)
    write(out / "metrics.json", metrics)
    status = "INCONCLUSIVE" if not engineering else "PASS" if (
        all(evidence[k] == "PASS" for k in ("backbone_capability", "native_state_transfer", "automatic_utilization"))
        and evidence["generation_control"]["cell_auto"]["status"] == "PASS") else "LIMITATIONS_OBSERVED"
    return dict(**fingerprints_seen[0], status=status, engineering_status="PASS" if engineering else "FAIL",
                scientific_status="INDEPENDENT_HOLDOUT_EVALUATED" if engineering else "NOT_EVALUATED",
                diagnosis=evidence["priority"], gates=evidence if engineering else None,
                decoding_prefix_anomalies=anomalies, restart_probe=metrics["restart_probe"])


def report(out, decision):
    lines = [f"# {NAME.upper()}", "", f"**{decision['status']}**", "",
             decision.get("diagnosis", ""), "", f"- Engineering — {decision['engineering_status']}",
             f"- Scientific — {decision['scientific_status']}"]
    path = out / "metrics.json"
    if decision["engineering_status"] != "PASS" or not path.exists():
        return "\n".join(lines) + "\n"
    m = json.loads(path.read_bytes())
    gates = decision["gates"]
    for panel in SPLITS:
        data = m[panel]
        lines += ["", f"## {panel}", "",
                  "| Lane | Extraction | Strict EM | Candidate Top-1 | EOS | Over-generation | Complete and stopped |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for lane, values in data["lanes"].items():
            g, c = values["generation"], values["candidate"]
            cells = [g["extraction_correct"], g["strict_em"], c["candidate_top1"], g["eos_termination"],
                     g["over_generation"], g["complete_and_stopped"]]
            lines.append("| " + " | ".join([lane, *(f"{v:.1%}" for v in cells)]) + " |")
        lines += ["", "| Paired extraction comparison | Delta | Bootstrap 95% CI |", "|---|---:|---:|"]
        for label, fields in data["paired"].items():
            stats = fields["extraction_correct"]
            low, high = stats["ci95"]
            lines.append(f"| {label} | {stats['delta']:+.1%} | [{low:+.1%}, {high:+.1%}] |")
    independent = m[SPLITS[1]]
    lines += ["", "## Root cause assessment", "",
              f"1. Text Oracle content capability — {gates['backbone_capability']}.",
              f"2. Native Cell information transfer — {gates['native_state_transfer']}. "
              f"Improvement over Base [{gates['cell_oracle_improves_over_base']}].",
              f"3. Cell Oracle non-inferiority to Text Oracle — {gates['cell_oracle_noninferior_to_text']}. "
              "The paired difference uses the pre-registered -10 pp margin.",
              f"4. Automatic utilization — {gates['automatic_utilization']}. "
              f"Correct Cell selected {independent['lanes']['cell_auto']['correct_cell_selected']}/{independent['n']}.",
              f"5. Restart Probe — {m['restart_probe']['status']}. {m['restart_probe']['state_equal']}/{m['restart_probe']['n']} retained the same state hash, "
              f"and {m['restart_probe']['lanes']['cell_oracle']['tokens_equal']}/{m['restart_probe']['n']} matched Oracle tokens. "
              "See the paired runtime and probability records.",
              f"6. Generation control — {gates['generation_control']['cell_oracle']['status']} for Cell Oracle.",
              *(["CONTENT_CAPABILITY_PASS_GENERATION_CONTROL_FAIL"] if gates["content_pass_generation_fail"] else []),
              f"7. Priority — {gates['priority']}", "",
              "The contrasts isolate text access, Cell access, and automatic selection. The Cell/Text contrast "
              "alone cannot localize a defect within state writing or reading.", "",
              "See metrics.json for per-kind, answer-type and seed results, the 12-token archive replay, "
              "selection and fallback counts, and the extended decoding diagnostic."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--stage", choices=("a", "b"))
    parser.add_argument("--work", type=Path)
    parser.add_argument("--shard", type=int, choices=range(SHARD_COUNT))
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    identity = json.loads(args.provenance.read_bytes())
    if args.stage:
        stage(args.stage, args.output, args.work, args.repo, identity, args.shard)
        return
    out = args.output
    (out / "results").mkdir(parents=True, exist_ok=args.aggregate_only)
    decision = dict(identity, experiment=NAME.upper(), format=FORMAT, status="INCONCLUSIVE",
                    engineering_status="FAIL", scientific_status="NOT_EVALUATED")
    started = time.monotonic()
    try:
        if not args.aggregate_only:
            with TemporaryDirectory(prefix="nag003-state-", dir=out.parent) as path:
                args_base = [sys.executable, "-u", str(Path(__file__).resolve()), str(out),
                             "--repo", str(args.repo), "--provenance", str(args.provenance), "--work", path]
                if args.shard is not None:
                    args_base.extend(("--shard", str(args.shard)))
                for phase in ("a", "b"):
                    subprocess.run([*args_base, "--stage", phase], check=True)
        if args.shard is not None:
            decision.update(status="SHARD_COMPLETE", engineering_status="SHARD_COMPLETE",
                            shard=args.shard, diagnosis="Frozen shard and its restart cases were recorded.")
        else:
            decision.update(aggregate(out))
    except Exception as exc:
        decision["diagnosis"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        decision["elapsed_seconds"] = time.monotonic() - started
        write(out / "decision.json", decision)
        write(out / "result.json", decision)
        (out / "report.md").write_text(report(out, decision), encoding="utf-8")


if __name__ == "__main__":
    main()
