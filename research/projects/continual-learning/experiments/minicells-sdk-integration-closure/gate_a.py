"""SDK Integration Closure Gate A. Run on the frozen single T4 environment."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from minicells import MiniCells
from minicells_native import query

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "apps/mom-native-cells"))
from sdk_generation_parity import Trace, state_digest, trace_sdk, write_json

BUDGET = 48
CUE = "\nAnswer:"
FORMAT = "minicells.sdk.integration-closure.gate-a.v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def historical_record(spec):
    url = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{spec['commit']}/{spec['path']}"
    with urlopen(url, timeout=30) as response:
        payload = response.read()
    if len(payload) != spec["bytes"] or sha256(payload).hexdigest() != spec["sha256"]:
        raise ValueError(f"Historical evidence checksum differs: {spec['path']}")
    return json.loads(payload)


def fixture_inputs(dataset, encoder):
    for fixture in dataset["gate_a"]:
        previous = historical_record(dataset["artifacts"][fixture["source"]])
        groups = previous["prefill_groups"]
        current = [encoder(text, add_special_tokens=False) for text in (fixture["prompt"], CUE)]
        if [len(group) for group in groups] != [9, 5] or current != groups:
            raise ValueError(f"Frozen input token groups differ: {fixture['key']}")
        yield fixture, groups


def observe_factory(mc, starts):
    original = query.working_step

    def observed(*args, **kwargs):
        step, caches = original(*args, **kwargs)
        record = dict(cache=caches[0], initial=state_digest(caches[0]), inputs=[])
        starts.append(record)

        def checked(ids):
            record["inputs"].append(list(ids))
            return step(ids)

        return checked, caches

    return observed


def summarize_starts(starts, groups, expected_count):
    if len(starts) != expected_count or len({id(row["cache"]) for row in starts}) != expected_count:
        raise RuntimeError("Missing execution or mutable cache reused across lanes")
    if any(row["inputs"][:2] != groups for row in starts):
        raise RuntimeError("Runtime forwarded different prefill groups")
    if any(row["initial"] != starts[0]["initial"] for row in starts):
        raise RuntimeError("Runtime cache initial states differ between lanes")
    return [dict(initial=row["initial"], final=state_digest(row["cache"]), inputs=row["inputs"])
            for row in starts]


def prediction_summary(logits):
    values, ids = logits.topk(min(5, logits.shape[-1]), dim=-1)
    return dict(top5_ids=ids.tolist(), top5_logits=values.tolist())


@torch.inference_mode()
def runtime_generate(mc, groups, cells):
    backend = mc._backbone
    eos = backend.tokenizer.eos_token_id
    trace = Trace()
    with mc._operation():
        step, _ = query.working_step(mc, query.FusionReader(backend), cells)
        step(groups[0])
        inputs = groups[1]
        for _ in range(BUDGET):
            logits = backend.model.lm_head(step(inputs)[:, -1]).float()
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("Nonfinite runtime logits")
            token = int(logits.argmax())
            trace.observe(logits, token)
            if token == eos:
                break
            inputs = [token]
    ids = trace.tokens[:-1] if trace.tokens[-1] == eos else trace.tokens
    return trace.summary(backend.tokenizer.decode(ids, skip_special_tokens=True), eos), torch.stack(trace.logits)


def expected_feeds(groups, ids):
    return groups + [[token] for token in ids[:-1]]


def compare_generation(mc, fixture, groups, cells):
    starts = []
    with patch.object(query, "working_step", observe_factory(mc, starts)):
        reference, ref_logits = runtime_generate(mc, groups, cells)
        public, sdk_logits = trace_sdk(mc, fixture["prompt"], cells)
    lanes = summarize_starts(starts, groups, 2)
    for item, trace in zip(lanes, (reference, public), strict=True):
        if item["inputs"] != expected_feeds(groups, trace["output_token_ids"]):
            raise RuntimeError("A forward was skipped, repeated or received different decode IDs")
    same_tokens = reference["output_token_ids"] == public["output_token_ids"]
    return dict(prompt=fixture["prompt"], input_groups=groups, selected_cells=cells,
                reference={**reference, **prediction_summary(ref_logits)},
                public={**public, **prediction_summary(sdk_logits)}, cache_paths=lanes,
                first_step_max_abs=float((ref_logits[0] - sdk_logits[0]).abs().max()),
                same_tokens=same_tokens, same_text=reference["text"] == public["text"],
                same_finish=reference["finish_reason"] == public["finish_reason"]), ref_logits, sdk_logits


def candidate_ids(tokenizer, cue_ids, answers):
    for label in answers:
        combined = tokenizer.encode(CUE + " " + label, add_special_tokens=False)
        if combined[:len(cue_ids)] != cue_ids or len(combined) <= len(cue_ids):
            raise ValueError(f"Invalid frozen candidate token boundary: {label}")
        yield label, combined[len(cue_ids):]


@torch.inference_mode()
def compare_candidates(mc, prompt, groups, cells, answers):
    backbone = mc._backbone
    targets = dict(candidate_ids(backbone.tokenizer, groups[-1], answers))
    starts = []
    reference = {}
    with patch.object(query, "working_step", observe_factory(mc, starts)):
        with mc._operation():
            reader = query.FusionReader(backbone)
            for label, ids in targets.items():
                step, _ = query.working_step(mc, reader, cells)
                step(groups[0])
                hidden = step(groups[1])
                scores = []
                for i, target in enumerate(ids):
                    if i:
                        hidden = step([ids[i - 1]])
                    logits = backbone.model.lm_head(hidden[:, -1]).float()
                    scores.append(float(logits.log_softmax(-1)[0, target]))
                reference[label] = scores
        result = mc.score_candidates(prompt, list(targets), cell_ids=cells)
    paths = summarize_starts(starts, groups, 2 * len(targets))
    for path, ids in zip(paths, list(targets.values()) * 2, strict=True):
        if path["inputs"] != expected_feeds(groups, ids):
            raise RuntimeError("Candidate scoring changed the query or teacher-forced schedule")
    public = result.candidate_token_logp
    totals_ref, totals_sdk = ({k: sum(v) for k, v in scores.items()} for scores in (reference, public))
    ranking_ref = sorted(totals_ref, key=lambda k: (-totals_ref[k], k))
    ranking_sdk = sorted(totals_sdk, key=lambda k: (-totals_sdk[k], k))

    def margin(scores):
        return scores[answers[0]] - scores[answers[1]]

    return dict(target_ids=targets, cache_paths=paths, reference_token_logp=reference,
                public_token_logp=public, reference_ranking=ranking_ref, public_ranking=ranking_sdk,
                reference_margin=margin(totals_ref), public_margin=margin(totals_sdk),
                same_ranking=ranking_ref == ranking_sdk,
                same_margin_sign=(margin(totals_ref) > 0) == (margin(totals_sdk) > 0)
                and (margin(totals_ref) < 0) == (margin(totals_sdk) < 0))


def validate_environment(mc, frozen):
    actual = {key: mc.model_info.get(key) for key in
              ("model_id", "model_revision", "mom_revision", "tokenizer_id", "tokenizer_revision",
               "tokenizer_hash", "tokenizer_files", "weights_sha256", "config_hash", "dtype",
               "num_hidden_layers", "execution_profile")}
    actual.update(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                  cuda=torch.version.cuda, dependencies={name: version(name)
                                                         for name in frozen["dependencies"]})
    mismatches = {key: {"expected": frozen[key], "actual": value}
                  for key, value in actual.items() if frozen[key] != value}
    if mismatches:
        raise RuntimeError(f"Baseline environment drift: {mismatches}")
    return actual


def execute(out, scratch):
    from fla.modules import l2norm

    sys.path.insert(0, str(HERE.parent / "minicells-next-stage"))
    from m1_l2norm_fixed_e2e import fixed_forward

    env = read_json(HERE / "environment-manifest.json")
    data = read_json(HERE / "dataset-manifest.json")
    launches = Counter()
    segment = "setup"
    records, scores = {}, {}
    with MiniCells.open(model=env["model_id"], storage=scratch, dtype="fp16") as mc:
        actual = validate_environment(mc, env)
        write_json(out / "runtime-identity.json", actual)
        snippets = list(fixture_inputs(data, mc._backbone.tokenizer.encode))
        with fixed_forward(l2norm, launches, lambda: segment) as policy:
            if any(policy[key] != value for key, value in env["fixed_l2norm"].items()):
                raise RuntimeError(f"Unexpected fixed L2 norm launch: {policy}")
            segment = "write"
            cell = mc.cells.create("Atlas")
            mc.cells.write(cell.id, data["qa_candidates"]["cell_text"])
            current = mc.cells.get(cell.id)
            identity = sha256(mc.cells._store.path(cell.id).read_bytes()).hexdigest()
            for fixture, groups in snippets:
                for name, cells in (("base", []), ("explicit_cell", [cell.id])):
                    segment = fixture["key"] + "-" + name
                    row, reference, public = compare_generation(mc, fixture, groups, cells)
                    records[segment] = row
                    write_json(out / f"{segment}.json", row)
                    save_file(dict(reference=reference, public=public), str(out / f"{segment}.safetensors"))
            fixture, groups = snippets[0]
            candidates = data["qa_candidates"]
            for name, cells in (("base", []), ("explicit_cell", [cell.id])):
                segment = "scoring-" + name
                scores[name] = compare_candidates(mc, fixture["prompt"], groups, cells,
                                                  [candidates["gold"], candidates["distractor"]])
                write_json(out / f"{segment}.json", scores[name])
            expected_segments = set(records) | {"write", "scoring-base", "scoring-explicit_cell"}
            if not expected_segments <= {key[0] for key in launches}:
                raise RuntimeError("Missing verified L2 Norm launches")
        unchanged = (mc.cells.get(cell.id) == current
                     and sha256(mc.cells._store.path(cell.id).read_bytes()).hexdigest() == identity)
    write_json(out / "l2norm-receipt.json", dict(policy=policy, launch_counts=[
        dict(config=list(key), calls=count) for key, count in sorted(launches.items())]))
    write_json(out / "summary.json", dict(
        cases={k: {field: v[field] for field in ("same_tokens", "same_finish", "same_text",
                                                "first_step_max_abs")}
               for k, v in records.items()},
        scores={k: {field: v[field] for field in ("same_ranking", "same_margin_sign",
                                                  "reference_margin", "public_margin")}
                for k, v in scores.items()}, persistent_cell_unchanged=unchanged))
    return (unchanged and all(row["same_tokens"] and row["same_finish"] and row["same_text"]
                              for row in records.values())
            and all(row["same_ranking"] and row["same_margin_sign"] for row in scores.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("dataset-manifest.json", "environment-manifest.json"):
        (args.output / name).write_bytes((HERE / name).read_bytes())
    decision = dict(format=FORMAT, status="BLOCKED_INTEGRATION",
                    scientific_status="DEVELOPMENT_ONLY", source_commit=os.getenv("SDK_CLOSURE_SOURCE_COMMIT"),
                    gates=dict(A="INCOMPLETE", B="WAIT_GATE_A", C="WAIT_GATE_B", D="WAIT_GATE_C"))
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Gate A requires exactly one visible Tesla T4")
        passed = execute(args.output, args.scratch)
        decision.update(status="INTEGRATION_PASS" if passed else "BLOCKED_INTEGRATION",
                        diagnosis="Completed paired functional integration comparison.")
        decision["gates"].update(A="PASS" if passed else "FAIL",
                                 B="READY_FOR_SEPARATE_MEMORY_REGRESSION" if passed else "WAIT_GATE_A")
    except Exception as exc:
        decision.update(diagnosis=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(args.output / "decision.json", decision)


if __name__ == "__main__":
    main()
