"""Single-pass NAG003 measurement with isolated per-GPU workers."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
from statistics import mean

import torch
from minicells_native import MiniCells

from common import write
from m1_full_state_bridge import check_environment
from multicell_developer_mvp import cell_signature
from natural_answer_generalization import CANDIDATE, bootstrap, trace_generation
from natural_answer_generalization_003 import (
    ExplicitTokenQuery, RUNTIME_SEED, answer_metrics, encoding, logp_delta, observe,
    read_rows, source_check, write_row,
)
from nag003_fast_fixture import panels

ACTIVE = ("base", "text_oracle", "cell_oracle", "cell_auto")
AUTO_DISABLED = "NOT_EVALUABLE_SELECTOR_UNCALIBRATED"
BUDGETS = (96, 192)
GEN_FIELDS = ("strict_em", "normalized_em", "extraction_correct", "containment", "eos_termination",
              "over_generation", "answer_correct_and_terminated", "complete_and_stopped",
              "question_echo", "repetition", "max_token_reached")


def schedule(cases, restart):
    # Balance the expensive restart jobs separately from the other questions.
    ordered = [case for case in cases if case["id"] in restart]
    ordered += [case for case in cases if case["id"] not in restart]
    return (ordered[::2], ordered[1::2])


def slice_96(tokenizer, lane, case):
    ids = lane["token_ids"][:96]
    eos = bool(ids) and ids[-1] == lane["eos_token_id"]
    text = tokenizer.decode(ids[:-1] if eos else ids, skip_special_tokens=True)
    return dict(token_ids=ids, text=text, eos=eos,
                generated_token_count=len(ids), eos_token_id=lane["eos_token_id"],
                termination_reason="eos" if eos else "MAX_TOKEN_LIMIT_REACHED",
                generation=answer_metrics(text, case, eos), scope="prefix_of_192")


def check_96(runtime, case, lane, cell, expected):
    if lane == "text_oracle":
        tokens, _ = encoding(runtime._backbone.tokenizer, case, lane)
        target, kwargs = ExplicitTokenQuery(runtime, tokens), {}
    elif lane == "cell_oracle":
        target, kwargs = runtime, {"cell_ids": [cell]}
    elif lane == "base":
        target, kwargs = runtime, {"cell_ids": []}
    else:
        target, kwargs = runtime, {}
    result, trace = trace_generation(target, case["question"], kwargs, 96)
    return dict(token_ids=trace["token_ids"], selected_cell_ids=list(result.selected_cells),
                token_match=trace["token_ids"] == expected["prefix_96"]["token_ids"],
                selection_match=list(result.selected_cells) == expected["selected_cell_ids"])


def measure(runtime, case, lane, cell=None, *, verify=False):
    # observe only extends a generation when budget == 96. Requesting 192 takes one path.
    extended = observe(runtime, case, lane, cell, budget=192)
    extended["prefix_96"] = slice_96(runtime._backbone.tokenizer, extended, case)
    extended["answer_emerged_after_96"] = (not extended["prefix_96"]["generation"]["extraction_correct"]
                                            and extended["generation"]["extraction_correct"])
    if verify:
        extended["independent_96"] = check_96(runtime, case, lane, cell, extended)
    return extended


def run_case(runtime, case, auto, *, verify=False, restore=None, save=None):
    if runtime.list_cells():
        raise RuntimeError("A worker has a Cell left over from a different question")
    lanes = {lane: measure(runtime, case, lane, verify=verify) for lane in ACTIVE[:2]}
    if restore is not None:
        cell = runtime.import_cell(restore)
    else:
        created = runtime.create_cell("Single answering context")
        cell = runtime.write(created.id, case["text"], chunk_size=32, resume=False)
        if cell.revision != 1 or not cell.state_hash:
            raise RuntimeError("Missing committed single document write")
    try:
        before = cell_signature(runtime)
        if set(before) != {cell.id}:
            raise RuntimeError("Unexpected Cell registry contents")
        lanes["cell_oracle"] = measure(runtime, case, "cell_oracle", cell.id, verify=verify)
        if auto:
            lanes["cell_auto"] = measure(runtime, case, "cell_auto", cell.id, verify=verify)
        if before != cell_signature(runtime):
            raise RuntimeError("Read-only evaluation modified the committed Cell")
        if save is not None:
            runtime.export_cell(cell.id, save)
        return dict(**case, lanes=lanes, cell_id=cell.id, state=before[cell.id],
                    selector_status=runtime._selector_status, auto_status="EVALUATED" if auto else AUTO_DISABLED,
                    pid=os.getpid())
    finally:
        runtime.delete_cell(cell.id)


def worker(args):
    identity = json.loads(args.identity.read_bytes())
    source = source_check(args.repo, identity)
    cases, restart = panels(args.mode)
    assigned = schedule(cases, restart)[args.worker]
    if args.phase == "b":
        assigned = [case for case in assigned if case["id"] in restart]
    random.seed(RUNTIME_SEED)
    torch.manual_seed(RUNTIME_SEED)
    with MiniCells.load(storage=args.work / f"registry-{args.worker}-{args.phase}", max_cells=1) as runtime:
        env = check_environment(runtime)
        if any(w.requires_grad for w in runtime._backbone.model.parameters()):
            raise RuntimeError("Model weights must be frozen")
        status = runtime._selector_status
        auto = status == "calibrated"
        meta = dict(worker=args.worker, phase=args.phase, environment=env, identity=source,
                    gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"], selector_status=status,
                    auto_status="EVALUATED" if auto else AUTO_DISABLED,
                    case_ids=[case["id"] for case in assigned], pid=os.getpid())
        write(args.output / f"worker-{args.worker}-{args.phase}.json", meta)
        print(f"NAG003_{args.mode.upper()}_SELECTOR worker={args.worker} phase={args.phase} status={meta['auto_status']}", flush=True)
        for case in assigned:
            for lane in ACTIVE[:2]:
                encoding(runtime._backbone.tokenizer, case, lane)
        with (args.output / f"worker-{args.worker}-{args.phase}.jsonl").open("x", encoding="utf-8") as stream:
            for index, case in enumerate(assigned, 1):
                bundle = args.work / (case["id"] + ".cell")
                row = run_case(runtime, case, auto, verify=args.phase == "a" and index == 1,
                               restore=bundle if args.phase == "b" else None,
                               save=bundle if args.phase == "a" and case["id"] in restart else None)
                write_row(stream, row)
                print(f"NAG003_{args.mode.upper()}_CASE worker={args.worker} phase={args.phase} {index}/{len(assigned)} {case['id']}", flush=True)
                checks = [v["independent_96"] for v in row["lanes"].values() if "independent_96" in v]
                if any(not (v["token_match"] and v["selection_match"]) for v in checks):
                    raise RuntimeError("Independent 96-token run disagrees with the 192-token prefix")


def compare_restart(before, after):
    if before["pid"] == after["pid"] or before["cell_id"] != after["cell_id"]:
        raise RuntimeError("Restart must execute in a new process and preserve Cell identity")
    if before["selector_status"] != after["selector_status"] or set(before["lanes"]) != set(after["lanes"]):
        raise RuntimeError("Restart selector differs from original execution")
    state = all(before["state"][k] == after["state"][k] for k in ("state_hash", "revision"))
    return dict(id=before["id"], same_state=state, before_pid=before["pid"], after_pid=after["pid"],
                lanes={lane: dict(tokens_equal=a["token_ids"] == b["token_ids"],
                                  prompt_equal=a["prompt_token_ids"] == b["prompt_token_ids"],
                                  selection_equal=a["selected_cell_ids"] == b["selected_cell_ids"],
                                  same_extraction=a["generation"]["extraction_correct"] == b["generation"]["extraction_correct"],
                                  same_termination=a["termination_reason"] == b["termination_reason"],
                                  candidate_logp_max_abs=logp_delta(a, b))
                       for lane, a in before["lanes"].items() for b in [after["lanes"][lane]]})


def summarize(rows):
    lanes = tuple(rows[0]["lanes"])
    if any(tuple(row["lanes"]) != lanes for row in rows):
        raise RuntimeError("Lane availability differs across questions")
    comparisons = [("text_oracle", "base"), ("cell_oracle", "base"), ("cell_oracle", "text_oracle")]
    if "cell_auto" in lanes:
        comparisons.append(("cell_auto", "cell_oracle"))
    primary = {}
    for lane in lanes:
        observations = [row["lanes"][lane] for row in rows]
        primary[lane] = dict(
            at_96={key: mean(o["prefix_96"]["generation"][key] for o in observations) for key in GEN_FIELDS},
            at_192={key: mean(o["generation"][key] for o in observations) for key in GEN_FIELDS},
            emergence_after_96=mean(o["answer_emerged_after_96"] for o in observations),
            candidate={key: mean(o["candidate"][key] for o in observations) for key in CANDIDATE},
            correct_cell_selected=sum(o["correct_cell_selected"] for o in observations))
    paired = {f"{a}_minus_{b}": {key: bootstrap(rows, a, b, group, key)
                                for group, fields in (("generation", GEN_FIELDS), ("candidate", CANDIDATE))
                                for key in fields} for a, b in comparisons}
    prefix_rows = [{**row, "lanes": {k: dict(v, generation=v["prefix_96"]["generation"])
                                    for k, v in row["lanes"].items()}} for row in rows]
    prefix = {f"{a}_minus_{b}": {key: bootstrap(prefix_rows, a, b, "generation", key) for key in GEN_FIELDS}
              for a, b in comparisons}
    zero = [{**r, "lanes": {**r["lanes"], "zero": {"generation": {"extraction_correct": 0}}}} for r in rows]
    return dict(n=len(rows), lanes=primary, paired_192=paired, paired_96=prefix,
                text_extraction_ci95=bootstrap(zero, "text_oracle", "zero", "generation", "extraction_correct")["ci95"])


def aggregate(args):
    cases, restart = panels(args.mode)
    assigned = schedule(cases, restart)
    outcomes, probes, metadata = {}, {}, []
    for index, group in enumerate(assigned):
        baseline = None
        for phase in ("a", "b"):
            path = args.output / f"worker-{index}-{phase}"
            meta = json.loads(path.with_suffix(".json").read_bytes())
            rows = read_rows(path.with_suffix(".jsonl"))
            expected = group if phase == "a" else [r for r in group if r["id"] in restart]
            ids = [r["id"] for r in expected]
            if [r["id"] for r in rows] != ids or meta["case_ids"] != ids:
                raise RuntimeError(f"Missing, duplicate or misplaced rows in worker {index} {phase}")
            if any(any(actual[key] != frozen[key] for key in frozen) for actual, frozen in zip(rows, expected, strict=True)):
                raise RuntimeError("Worker rows do not match frozen fixture")
            metadata.append(meta)
            if phase == "a":
                baseline = meta
                outcomes.update((r["id"], r) for r in rows)
                checks = [v["independent_96"] for v in rows[0]["lanes"].values()]
                if any(not (c["token_match"] and c["selection_match"]) for c in checks):
                    raise RuntimeError("96-token prefix preflight failed")
            else:
                for field in ("gpu_uuid", "environment", "identity", "auto_status"):
                    if baseline[field] != meta[field]:
                        raise RuntimeError(f"Restart controls differ for worker {index} ({field})")
                probes.update((r["id"], compare_restart(outcomes[r["id"]], r)) for r in rows)
    if len({m["gpu_uuid"] for m in metadata}) != 2 or any(
            m["environment"]["model"] != metadata[0]["environment"]["model"] or
            m["identity"] != metadata[0]["identity"] for m in metadata):
        raise RuntimeError("Worker GPU allocation or frozen model and source identity differs")
    rows = [outcomes[r["id"]] for r in cases]
    data = summarize(rows)
    data["by_kind"] = {k: summarize([r for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})}
    data["by_answer_type"] = {k: summarize([r for r in rows if r["answer_type"] == k])
                             for k in sorted({r["answer_type"] for r in rows})}
    data["restart"] = dict(n=len(probes), state_match=sum(v["same_state"] for v in probes.values()), rows=probes)
    data["auto_status"] = metadata[0]["auto_status"]
    metrics = data["lanes"]
    def lower(pair):
        return data["paired_192"][pair]["extraction_correct"]["ci95"][0]
    def clean_stop(lane):
        rate = metrics[lane]["at_192"]
        return (rate["extraction_correct"] > 0
                and rate["complete_and_stopped"] / rate["extraction_correct"] >= .90
                and rate["question_echo"] < .10 and rate["repetition"] < .10)

    text = metrics["text_oracle"]["at_192"]["extraction_correct"] >= .80 and data["text_extraction_ci95"][0] >= .70
    transfer = text and lower("cell_oracle_minus_base") > 0 and lower("cell_oracle_minus_text_oracle") > -.10
    auto = ("PASS" if transfer and lower("cell_auto_minus_cell_oracle") > -.10
            and metrics["cell_auto"]["correct_cell_selected"] / len(rows) >= .90 else "FAIL"
            ) if "cell_auto" in metrics else AUTO_DISABLED
    control = "PASS" if clean_stop("cell_oracle") else "FAIL"
    gates = dict(text_oracle=text, state_transfer=transfer, automatic=auto, generation_control=control)
    if not text:
        priority = "Investigate the Backbone's answer generation with direct text evidence."
    elif not transfer:
        priority = "Investigate Native Cell state-to-Backbone information transfer."
    elif auto != "PASS":
        priority = "Investigate Selector readiness and automatic memory utilization."
    elif control != "PASS":
        priority = "Investigate generation termination and answer boundaries."
    else:
        priority = "All evaluated gates passed."
    write(args.output / "metrics.json", data)
    return dict(status="DIAGNOSTIC_COMPLETE" if args.mode == "fast" else "FULL_EVALUATED",
                engineering_status="PASS", scientific_status="DEVELOPMENT_ONLY" if args.mode == "fast" else
                "INDEPENDENT_HOLDOUT_EVALUATED", gates=gates, diagnosis=priority, questions=len(rows),
                restart_cases=len(probes), auto_status=data["auto_status"], workers=metadata,
                product_gate="PASS" if args.mode == "full" and text and transfer and auto == "PASS"
                and control == "PASS" and clean_stop("cell_auto") else "NOT_PASSED")


def report(out, decision):
    lines = ["# NAG003 " + decision["mode"].upper(), "", f"**{decision['status']}**",
             "", decision["diagnosis"]]
    path = out / "metrics.json"
    if path.is_file():
        data = json.loads(path.read_bytes())
        lines += ["", "| Lane | Extraction at 96 | Extraction at 192 | EOS at 96 | EOS at 192 | New correct after 96 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for lane, rates in data["lanes"].items():
            a, b = rates["at_96"], rates["at_192"]
            values = [a["extraction_correct"], b["extraction_correct"], a["eos_termination"],
                      b["eos_termination"], rates["emergence_after_96"]]
            lines.append("| " + " | ".join([lane, *(f"{v:.1%}" for v in values)]) + " |")
        lines += ["", f"Cell Auto — {data['auto_status']}.",
                  f"Restart state matches — {data['restart']['state_match']}/{data['restart']['n']}.",
                  "", "The 96-token metrics describe a prefix of the 192-token trace. "
                  "Two independently executed 96-token checks per active lane are saved in the worker rows.",
                  "The archived NAG002 rows provide historical reference. See metrics.json for paired intervals."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--mode", choices=("fast", "full"), required=True)
    parser.add_argument("--worker", type=int, choices=(0, 1), required=True)
    parser.add_argument("--phase", choices=("a", "b"), required=True)
    worker(parser.parse_args())


if __name__ == "__main__":
    main()
