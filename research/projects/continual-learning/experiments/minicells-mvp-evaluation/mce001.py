"""MCE001 six-lane worker and deterministic checkpoint aggregation."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch
from minicells_native import MiniCells
from minicells_native.native_memory import NativeRetrieval

from common import write
from m1_full_state_bridge import check_environment
from multicell_developer_mvp import cell_signature
from natural_answer_generalization import trace_generation
from natural_answer_generalization_003 import (
    ExplicitTokenQuery, candidate_metrics, encoding, logp_delta, selection, source_check,
)
from mce001_dataset import KINDS, documents, load
from mce001_metrics import LANES, apply_audit, audit_queue, by_kind, gate, output_metrics, statistics

NAME = "minicells-mvp-evaluation-001"
FORMAT = "minicells.mce001.v1"
BUDGET = 96
ROUTER = NativeRetrieval(method="shared_norm", max_hops=1, max_cells=2)
LIMITS = {"fast": 3600, "full": 14400}
LIMITATIONS = [
    dict(issue="Prefill/decode, ShortConvolution and expert packing scheduling differences",
         evidence="MINICELLS-ROOT-CAUSE-001 phases A.1 through A.4",
         lanes=list(LANES), possible_effect="Output tokens, log probability and state continuation",
         treatment="Use one pinned SDK/runtime, preserve comparison evidence"),
    dict(issue="Little or no EOS, question echoes and continuing text",
         evidence="NAG002 and NAG003-FAST",
         lanes=list(LANES), possible_effect="Complete-output exact match and answer boundaries",
         treatment="Preserve raw traces, review extraction. EOS is diagnostic."),
    dict(issue="Candidate log probabilities can drift despite matching generated tokens across restart",
         evidence="NAG003-FAST, eight restored queries",
         lanes=["cell_oracle", "cell_restored"], possible_effect="Candidate probability deltas",
         treatment="Compare recorded restored and original states, tokens and log probabilities"),
]


def atomic(path, data):
    scratch = path.with_name(path.name + ".tmp")
    write(scratch, data)
    scratch.replace(path)


def execute_lane(runtime, case, lane, target=None):
    started = time.monotonic()
    ids, encoded = encoding(runtime._backbone.tokenizer, case, lane)
    if lane == "text_oracle":
        wrapper = ExplicitTokenQuery(runtime, ids)
        result, trace = trace_generation(wrapper, case["question"], {}, BUDGET)
        started_score = time.monotonic()
        logp = wrapper.score(encoded)
        routed = selection(result, [])
    else:
        kwargs = {"retrieval": ROUTER} if lane == "cell_auto_2cell" else {"cell_ids": [target] if target else []}
        result, trace = trace_generation(runtime, case["question"], kwargs, BUDGET)
        routed = selection(result, None if lane == "cell_auto_2cell" else kwargs["cell_ids"])
        started_score = time.monotonic()
        score = runtime.score_candidates(case["question"], case["candidates"], cell_ids=routed["selected_cell_ids"])
        if score.selected_cells != routed["selected_cell_ids"]:
            raise RuntimeError("Candidate scoring selected different Cells")
        logp = score.candidate_token_logp
    eos = trace["termination_reason"] == "eos"
    if result.diagnostics["query_token_count"] != len(ids):
        raise RuntimeError("Unexpected prompt length")
    tokenizer = runtime._backbone.tokenizer
    if tokenizer.decode(trace["token_ids"][:-1] if eos else trace["token_ids"], skip_special_tokens=True) != result.response:
        raise RuntimeError("Emitted token IDs do not decode to the recorded response")
    return dict(**trace, **routed, text=result.response, prompt_token_ids=ids,
                generated_token_count=len(trace["token_ids"]), target_cell_id=target,
                addressing_result=("CORRECT" if routed["selected_cell_ids"] == [target] else
                                   "WRONG_OR_UNSELECTED") if lane == "cell_auto_2cell" else None,
                routing_correct=bool(target and routed["selected_cell_ids"] == [target]),
                retrieval=result.diagnostics.get("native_retrieval"),
                generation=output_metrics(result.response, case, eos),
                candidate=candidate_metrics(logp, case, encoded),
                execution_seconds=time.monotonic() - started,
                candidate_scoring_seconds=time.monotonic() - started_score)


def assignments(rows):
    # Each kind/target stratum has equal representation on the two GPUs where possible.
    ordered = sorted(rows, key=lambda r: (not r["restore"], not r["dual"], r["kind"], r["target_cell"], r["id"]))
    return (ordered[::2], ordered[1::2])


def pilot_ids(rows):
    # Reuse these cases in the same run so the timing gate adds no additional inference.
    return {next(r["id"] for r in rows if r["kind"] == kind and r["target_cell"] == cell
                 and r["restore"] and r["dual"]) for kind in KINDS for cell in ("cell-a", "cell-b")}


def read(path):
    return json.loads(path.read_bytes())


def case_path(checkpoint, case_id, phase):
    return checkpoint / f"{case_id}-{phase}.json"


def open_bank(runtime, path, mode, docs, receipt):
    started = time.monotonic()
    if path.exists() != receipt.exists():
        raise RuntimeError("Cell archive and its receipt must both exist to resume")
    if path.exists():
        imported = runtime.import_bundle(path)
        ids = {cell.name: cell.id for cell in imported}
        meta = read(receipt)
        if ids != meta["ids"] or {k: v["state_hash"] for k, v in cell_signature(runtime).items()} != meta["hashes"]:
            raise RuntimeError("Imported persistent Cell state differs from the archived receipt")
        return ids, dict(import_seconds=time.monotonic() - started)
    if mode == "read":
        raise RuntimeError("Restore phase needs an exported Cell state")
    ids = {}
    timings = Counter()
    for name, text in docs.items():
        t = time.monotonic()
        created = runtime.create_cell(name)
        timings["initialization_seconds"] += time.monotonic() - t
        t = time.monotonic()
        cell = runtime.write(created.id, text, chunk_size=32, resume=False)
        timings["write_seconds"] += time.monotonic() - t
        if cell.revision != 1 or not cell.state_hash:
            raise RuntimeError("Expected one committed Cell document")
        ids[name] = cell.id
    t = time.monotonic()
    temporary = path.with_suffix(".tmp")
    runtime.export_bundle(temporary)
    temporary.replace(path)
    timings["export_seconds"] = time.monotonic() - t
    atomic(receipt, dict(ids=ids, hashes={k: v["state_hash"] for k, v in cell_signature(runtime).items()}))
    return ids, dict(timings)


def worker(args):
    identity = read(args.identity)
    source_check(args.repo, identity)
    rows, facts, manifest = load(args.mode)
    if manifest["dataset_sha256"] != identity["dataset_sha256"]:
        raise RuntimeError("Worker dataset differs from the launcher")
    target = assignments(rows)[args.worker]
    if args.phase == "b":
        target = [r for r in target if r["restore"]]
    if args.part == "pilot":
        wanted = pilot_ids(rows)
        target = [r for r in target if r["id"] in wanted]
    target = [r for r in target if not case_path(args.work, r["id"], args.phase).exists()]
    if not target:
        return
    docs = documents(facts)
    started = time.monotonic()
    torch.manual_seed(manifest["seed"])
    pid = os.getpid()
    process_id = f"{identity['session_id']}:{pid}"
    with TemporaryDirectory(prefix="mce001-runtime-") as tmp, MiniCells.load(
            storage=Path(tmp) / "single", max_cells=1) as single:
        env = check_environment(single)
        if any(p.requires_grad for p in single._backbone.model.parameters()):
            raise RuntimeError("Backbone must remain frozen")
        model_seconds = time.monotonic() - started
        for case in target:
            for lane in ("base", "text_oracle"):
                tokens, _ = encoding(single._backbone.tokenizer, case, lane)
                if lane == "base" and len(tokens) > 64:
                    raise RuntimeError("Query exceeds existing single-hop router budget")
        bank = args.work / f"single-{args.worker}"
        single_ids, single_time = open_bank(single, bank.with_suffix(".zip"),
                                            "read" if args.phase == "b" else "write",
                                            {"single": docs["single"]}, bank.with_suffix(".json"))
        initial_single = cell_signature(single)
        model = env["model"]
        meta = dict(source_commit=identity["source_commit"], dataset_sha256=manifest["dataset_sha256"],
                    model_fingerprint=model["weights_sha256"], tokenizer_fingerprint=model["tokenizer_hash"],
                    runtime=env["runtime"], worker=args.worker, gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"])
        def save(case, lanes, dual_state):
            atomic(case_path(args.work, case["id"], args.phase),
                   dict(case, lanes=lanes, single_state=initial_single, dual_state=dual_state, **meta,
                        pid=pid, process_id=process_id, phase=args.phase))
            print(f"MCE001_CASE mode={args.mode} worker={args.worker} phase={args.phase} {case['id']}", flush=True)

        if args.phase == "b":
            for case in target:
                save(case, {"cell_restored": execute_lane(single, case, "cell_restored", single_ids["single"])}, {})
            dual_time = {}
        else:
            dual_storage = Path(tmp) / "dual"
            with (MiniCells._from_backbone(single._backbone, dual_storage, developer_mvp=True, max_cells=2) as dual,
                  MiniCells._from_backbone(single._backbone, Path(tmp) / "empty",
                                            developer_mvp=True, max_cells=1) as controls):
                bank = args.work / f"dual-{args.worker}"
                dual_ids, dual_time = open_bank(dual, bank.with_suffix(".zip"), "write",
                                               {k: docs[k] for k in ("cell-a", "cell-b")}, bank.with_suffix(".json"))
                dual_state = cell_signature(dual)
                for case in target:
                    lanes = {lane: execute_lane(controls, case, lane) for lane in LANES[:2]}
                    lanes["cell_oracle"] = execute_lane(single, case, "cell_oracle", single_ids["single"])
                    if case["dual"]:
                        selected = dual_ids[case["target_cell"]]
                        for lane in LANES[4:]:
                            lanes[lane] = execute_lane(dual, case, lane, selected)
                    if dual_state != cell_signature(dual):
                        raise RuntimeError("Dual Cell state changed during read")
                    if initial_single != cell_signature(single):
                        raise RuntimeError("Single Cell state changed during read")
                    save(case, lanes, dual_state)
        if initial_single != cell_signature(single):
            raise RuntimeError("Persistent single state changed")
        atomic(args.work / f"timing-{args.worker}-{args.part}-{args.phase}-{identity['session_id']}.json",
               dict(**meta, phase=args.phase, model_load_seconds=model_seconds, single=single_time, dual=dual_time))


def expected_lanes(case, phase):
    if phase == "b":
        return {"cell_restored"}
    return set(LANES[:3]) | (set(LANES[4:]) if case["dual"] else set())


def gather(checkpoint, mode, identity):
    rows, _, manifest = load(mode)
    workers = {r["id"]: i for i, part in enumerate(assignments(rows)) for r in part}
    expected_files = {case_path(checkpoint, r["id"], p).name for r in rows for p in ("a", "b")
                      if p == "a" or r["restore"]}
    if {f.name for f in checkpoint.glob("mce001-*.json")} != expected_files:
        raise RuntimeError("Unexpected, missing or duplicate checkpoint observations")
    output = []
    for case in rows:
        primary = read(case_path(checkpoint, case["id"], "a"))
        copies = [primary]
        if case["restore"]:
            copies.append(read(case_path(checkpoint, case["id"], "b")))
        for phase, record in zip(("a", "b"), copies):
            if (any(record[k] != v for k, v in case.items()) or record["phase"] != phase
                    or record["worker"] != workers[case["id"]]
                    or set(record["lanes"]) != expected_lanes(case, phase)
                    or record["source_commit"] != identity["source_commit"]
                    or record["dataset_sha256"] != manifest["dataset_sha256"]):
                raise RuntimeError("Checkpoint row differs from its frozen work assignment")
        if len(copies) == 2:
            restored, original = copies[1], primary
            keys = ("model_fingerprint", "tokenizer_fingerprint", "runtime")
            if (any(restored[k] != original[k] for k in keys)
                    or restored["process_id"] == original["process_id"]):
                raise RuntimeError("Restored state did not use an independent matching runtime")
            a, b = original["lanes"]["cell_oracle"], restored["lanes"]["cell_restored"]
            primary["restoration"] = dict(
                original_process=original["process_id"], restore_process=restored["process_id"],
                state_equal={k: v["state_hash"] for k, v in restored["single_state"].items()} ==
                {k: v["state_hash"] for k, v in original["single_state"].items()},
                tokens_equal=a["token_ids"] == b["token_ids"], candidate_logp_max_abs=logp_delta(a, b),
                restored_gpu_uuid=restored["gpu_uuid"])
            primary["lanes"].update(restored["lanes"])
        output.append(primary)
    for field in ("model_fingerprint", "tokenizer_fingerprint", "runtime"):
        if any(row[field] != output[0][field] for row in output):
            raise RuntimeError(f"{field} differs across workers")
    count = sum(len(row["lanes"]) for row in output)
    if count != {"fast": 88, "full": 396}[mode]:
        raise RuntimeError("Wrong total number of completed lane observations")
    return output


def write_rows(path, values):
    path.write_text("".join(json.dumps(v, allow_nan=False) + "\n" for v in values), encoding="utf-8")


def aggregate(checkpoint, output, mode, identity, review_file=None):
    rows = gather(checkpoint, mode, identity)
    return render_artifacts(rows, output, mode, review_file)


def render_artifacts(rows, output, mode, review_file=None):
    automated = statistics(rows)
    categories = by_kind(rows)
    restored = [r["restoration"] for r in rows if "restoration" in r]
    state_equal = all(r["state_equal"] for r in restored)
    queue = audit_queue(rows)
    reviewed = [json.loads(line) for line in review_file.read_text().splitlines()] if review_file else []
    audited = apply_audit(rows, queue, reviewed)
    gates = gate(audited.get("statistics", automated), audited.get("by_kind", categories), state_equal, mode)
    if mode == "full" and audited["status"] != "COMPLETE":
        gates = dict.fromkeys(gates, "PENDING_HUMAN_REVIEW")
    write(output / "metrics.json", dict(automated=automated, automated_by_kind=categories,
          audited=audited, restart=dict(state_match=sum(r["state_equal"] for r in restored),
          token_match=sum(r["tokens_equal"] for r in restored), n=len(restored))))
    write_rows(output / "case_records.jsonl", rows)
    write_rows(output / "extraction_audit.jsonl", queue)
    write_rows(output / "manual_review.jsonl", reviewed)
    write(output / "backbone_limitations.json", LIMITATIONS)
    write(output / "environment.json", dict(runtime=rows[0]["runtime"],
          model_fingerprint=rows[0]["model_fingerprint"], tokenizer_fingerprint=rows[0]["tokenizer_fingerprint"],
          gpu_uuids=sorted({r["gpu_uuid"] for r in rows})))
    for lane in LANES:
        write_rows(output / f"{lane}.jsonl", ({**{k: v for k, v in row.items() if k != "lanes"},
                                              "observation": row["lanes"][lane]}
                                             for row in rows if lane in row["lanes"]))
    write(output / "state_manifest.json", {row["id"]: {k: row[k] for k in (
        "single_state", "dual_state", "restoration") if k in row} for row in rows})
    return dict(status="MEASURED", engineering_status="PASS", scientific_status=(
        "DEVELOPMENT_ONLY" if mode == "fast" else audited["status"]),
        diagnosis="Six matched channels completed.", gates=gates, audit_status=audited["status"])


def report(output, decision):
    lines = ["# MCE001 " + decision["mode"].upper(), "", "**" + decision["status"] + "**", "",
             decision.get("diagnosis", "")]
    path = output / "metrics.json"
    if not path.exists():
        return "\n".join(lines) + "\n"
    metrics = read(path)
    lines += ["", "| Lane | N | Extraction | Normalized EM | Candidate Top-1 | EOS |",
              "|---|---:|---:|---:|---:|---:|"]
    for lane, v in metrics["automated"]["lanes"].items():
        lines.append(f"| {lane} | {v['n']} | {v['extraction_correct']:.1%} | {v['normalized_em']:.1%} | "
                     f"{v['candidate_top1']:.1%} | {v['eos_termination']:.1%} |")
    lines += ["", "| Paired extraction comparison | Difference | Fact-bootstrap 95% CI |",
              "|---|---:|---:|"]
    for pair, metrics_ in metrics["automated"]["paired"].items():
        extraction = metrics_["extraction_correct"]
        low, high = extraction["ci95"]
        lines.append(f"| {pair} | {extraction['delta']:+.1%} | [{low:+.1%}, {high:+.1%}] |")
    for k, v in decision["gates"].items():
        lines.append(f"\n- {k} — {v}")
    routing = metrics["automated"]["lanes"]["cell_auto_2cell"]
    lines += ["", f"Routing accuracy — {routing['routing_accuracy']:.1%}.",
              f"Conditional answering accuracy — {routing['conditional_answer_accuracy']}.",
              f"End-to-end extraction accuracy — {routing['end_to_end_answer_accuracy']:.1%}.",
              f"Restored matching state — {metrics['restart']['state_match']}/{metrics['restart']['n']}.",
              f"Human extraction review — {decision['audit_status']}.",
              "Compare Native Cell against BASE for evidence of new knowledge, and against TEXT-ORACLE for reference. "
              "Compare the restored outcome with the same pre-export question before interpreting portability. "
              "Compare automatic routing with its matched two-Cell Oracle before assigning a retrieval failure. "
              "See metrics.json for paired intervals and results by question type. "
              "See backbone_limitations.json for the inherited runtime limitations."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--audit-results", type=Path, help="Repeat statistics from a published, hash-verified output directory")
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--mode", choices=("fast", "full"), required=True)
    parser.add_argument("--worker", type=int, choices=(0, 1))
    parser.add_argument("--phase", choices=("a", "b"))
    parser.add_argument("--part", choices=("pilot", "all"), default="all")
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.audit_results is not None:
        from hashlib import sha256
        original = args.audit_results
        manifest = read(original / "manifest.json")
        rows_path = original / "case_records.jsonl"
        if sha256(rows_path.read_bytes()).hexdigest() != manifest["artifacts_sha256"]["case_records.jsonl"]:
            parser.error("Published case records do not match the manifest")
        prior = read(original / "decision.json")
        if prior["engineering_status"] != "PASS" or prior["mode"] != args.mode or args.review is None:
            parser.error("Audit requires completed evidence and a human review file for the same mode")
        if args.output.exists():
            parser.error("Audit output must be a new directory")
        args.output.mkdir(parents=True)
        rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
        decision = {**prior, **render_artifacts(rows, args.output, args.mode, args.review),
                    "audits_original_run_id": prior["run_id"]}
        write(args.output / "decision.json", decision)
        (args.output / "report.md").write_text(report(args.output, decision), encoding="utf-8")
    elif args.worker is not None:
        worker(args)
    else:
        identity = read(args.identity)
        decision = dict(identity, format=FORMAT, experiment=NAME, **aggregate(
            args.work, args.output, args.mode, identity, args.review))
        write(args.output / "decision.json", decision)
        (args.output / "report.md").write_text(report(args.output, decision), encoding="utf-8")


if __name__ == "__main__":
    main()
