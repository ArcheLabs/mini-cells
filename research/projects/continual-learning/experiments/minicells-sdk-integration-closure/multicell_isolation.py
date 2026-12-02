"""Historical replay and frozen-state Multi-Cell factorial diagnostic."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module, util
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from uuid import UUID
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gate_a import CUE, historical_record, query, read_json, state_digest, validate_environment, write_json
from gate_b import frozen_data, retrieval

FORMAT = "minicells.sdk.multicell-isolation.v1"
HISTORY = "f782c676b71fed5544f7102b4589c57826c2e851"
PATHS = ("residual", "shared"), ("historical", "public"), ("historical", "public")
HISTORICAL = ("residual", "historical", "historical")
GATE_B = {
  "decision": {
    "commit": "00015d7fb2542732619e3d6ae725a1d911d4c8a5",
    "path": "artifacts/experiments/minicells-sdk-memory-regression-c4c9cc1354ec/decision.json",
    "bytes": 1010,
    "sha256": "22c61852d574e28cf96292d691dd8deb4deb5821698953117936edc3dbfd3786"
  },
  "summary": {
    "commit": "00015d7fb2542732619e3d6ae725a1d911d4c8a5",
    "path": "artifacts/experiments/minicells-sdk-memory-regression-c4c9cc1354ec/summary.json",
    "bytes": 1387,
    "sha256": "8654519a2980bafb1e5d96e12f6b99ea7217911724dd0bd9604362b200853b90"
  }
}
CURRENT = ("shared", "public", "public")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_historical(source):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if commit != HISTORY:
        raise ValueError("Historical source checkout has the wrong revision")
    package = source / "apps/mom-native-cells/minicells_native"
    spec = util.spec_from_file_location("repair_sdk", package / "__init__.py",
                                        submodule_search_locations=[str(package)])
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return package, import_module("repair_sdk.sdk"), import_module("repair_sdk.query")


def encode(tokenizer, prompt, answers, style):
    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False)

    text = f"Question: {prompt}{CUE}" if style == "historical" else prompt + CUE
    if style == "historical":
        prefix = ids(text)
        # Use exactly the same IDs in both schedules. The split only chooses a cut.
        cue = ids(CUE)
        if prefix[-len(cue):] == cue:
            cut = len(prefix) - len(cue)
        else:
            cut = len(ids(f"Question: {prompt}"))
        groups = [prefix[:cut], prefix[cut:]]
        extended = {label: ids(text + " " + label) for label in answers}
        boundary = prefix
    else:
        groups = [ids(prompt), ids(CUE)]
        prefix = sum(groups, [])
        extended = {label: ids(CUE + " " + label) for label in answers}
        boundary = groups[-1]
    targets = {}
    for label, whole in extended.items():
        if whole[:len(boundary)] != boundary or len(whole) == len(boundary):
            raise ValueError(f"Candidate boundary changed for {style}: {label}")
        targets[label] = whole[len(boundary):]
    if any(not group for group in groups) or len(prefix) > 64:
        raise ValueError("Frozen short prompt has invalid prefill boundaries")
    return dict(text=text, input_ids=prefix, groups=groups, targets=targets)


def prepare_cases(fixture, prior):
    rows = {(row["seed"], row["prompt"]): row for row in prior}
    batches = []
    for group in fixture["holdout"]:
        cases, mapping = [], {}
        for case in group["queries"]:
            key = group["seed"], case["prompt"]
            source = rows.pop(key)
            if any(source[field] != case[field] for field in ("kind", "answer", "relevant")):
                raise ValueError(f"Frozen Repair labels changed for {key}")
            for label, cell_id in zip(case["relevant"], source["gold"], strict=True):
                if mapping.setdefault(label, cell_id) != cell_id:
                    raise ValueError(f"Historical Cell UUID mapping changed for {key}")
            candidates = []
            if case["answer"] is not None:
                candidates = sorted(source["candidate_control"]["oracle"]["logp"])
                if len(candidates) != 2 or case["answer"] not in candidates:
                    raise ValueError(f"Frozen candidate pair invalid for {key}")
            cases.append(dict(corpus=case, seed=group["seed"], previous=source, choices=candidates))
        if set(mapping) != set(group["facts"]) or len(set(mapping.values())) != len(mapping):
            raise ValueError("Expected the complete original logical Cell mapping")
        batches.append((group["seed"], group["facts"], mapping, cases))
    n = sum(bool(c["choices"]) for _, _, _, cases in batches for c in cases)
    if rows or n != 18 or sum(len(group[3]) for group in batches) - n != 6:
        raise ValueError("Expected 18 answerable cases and 6 no-answer controls")
    return batches


def freeze_cells(runtime, batches):
    cells = {}
    for seed, documents, mapping, _ in batches:
        torch.manual_seed(seed)
        frozen = {}
        for label, text in documents.items():
            with patch("uuid.uuid4", return_value=UUID(mapping[label])):
                cell = runtime.create_cell(label)
            cell = runtime.write(cell.id, text)
            path = runtime.cells._store.path(cell.id)
            frozen[label] = dict(id=cell.id, revision=cell.revision, state_hash=cell.state_hash,
                                 bundle_sha256=digest(path), text=text,
                                 token_ids=runtime._backbone.tokenizer.encode(text, add_special_tokens=False))
        cells[seed] = frozen
    return cells


def check_frozen(runtime, cells):
    for group in cells.values():
        for before in group.values():
            cell = runtime.get_cell(before["id"])
            if ((cell.revision, cell.state_hash) != (before["revision"], before["state_hash"])
                    or digest(runtime.cells._store.path(cell.id)) != before["bundle_sha256"]):
                raise RuntimeError(f"Paired experiment changed frozen Cell {cell.id}")


def rank(scores):
    return sorted(scores, key=lambda k: (-scores[k], k))


def summarize_case(row, scores, oracle_margin):
    order = rank(scores)
    gold = row["previous"]["gold"]
    return dict(scores=scores, ranking=order, top1=order[0], top2=order[:2], gold_cells=gold,
                gold_ranks={cell: order.index(cell) + 1 for cell in gold}, oracle_margin=oracle_margin)


def metrics(rows):
    answerable = [row for row in rows if row["gold_cells"]]
    result = retrieval([dict(gold_cells=row["gold_cells"], auto={"ranking": row["ranking"]})
                        for row in answerable])
    result["positive"] = {kind: sum(row["oracle_margin"] > 0 for row in answerable if row["kind"] == kind)
                          for kind in ("single", "cross", "distractor")}
    return result


def history_passes(rows, baseline):
    got = metrics(rows)
    expected = {kind: v["oracle_correct"] for kind, v in baseline["candidate_probability"].items()}
    return (all(abs(got[name] - baseline["retrieval"][name]) < 1e-12
                for name in ("recall_at_1", "recall_at_2", "full_coverage_at_2"))
            and got["positive"] == expected
            and all(row["previous_positive"] == (row["oracle_margin"] > 0)
                    for row in rows if row["gold_cells"]))


def historical_pass(runtime, legacy, batches):
    tokenizer = runtime._backbone.tokenizer
    reader = legacy.FusionReader(runtime._backbone)
    rows = []
    for seed, _, mapping, cases in batches:
        for row in cases:
            case = row["corpus"]
            prompt = case["prompt"]
            encoding = encode(tokenizer, prompt, row["choices"], "historical")
            with runtime._operation():
                scores = legacy.score_cells(runtime, reader, encoding["input_ids"], list(mapping.values()))
            prior = row["previous"]["candidate_control"]
            scored = None
            margin = None
            if row["choices"]:
                scored = runtime.score_candidates(prompt, row["choices"], cell_ids=row["previous"]["gold"])
                distractor = next(label for label in row["choices"] if label != case["answer"])
                margin = scored.candidate_logp[case["answer"]] - scored.candidate_logp[distractor]
            rows.append(dict(seed=seed, kind=case["kind"], prompt=prompt, encoding=encoding,
                             candidate_token_logp=scored.candidate_token_logp if scored else None,
                             previous_margin=prior["oracle"]["margin"] if prior else None,
                             previous_positive=prior["oracle"]["correct"] if prior else None,
                             **summarize_case(row, scores, margin)))
    return rows


def scorer_pairs(runtime, legacy, batches):
    tokenizer = runtime._backbone.tokenizer
    reader = legacy.FusionReader(runtime._backbone)
    rows = []
    for seed, _, mapping, cases in batches:
        for row in cases:
            case = row["corpus"]
            prefixes = {}
            for style in PATHS[1]:
                prefix = encode(tokenizer, case["prompt"], row["choices"], style)
                shared = {}
                with runtime._operation():
                    residual = legacy.score_cells(runtime, reader, prefix["input_ids"],
                                                  list(mapping.values()), shared_scores=shared)
                if set(shared) != set(residual) or set(shared) != set(mapping.values()):
                    raise RuntimeError("Joint scoring did not return both measures for every Cell")
                result = {name: summarize_case(row, scores, None)
                          for name, scores in (("residual", residual), ("shared", shared))}
                a, b = result["residual"], result["shared"]
                prefixes[style] = dict(encoding=prefix, lanes=result,
                                       same_ranking=a["ranking"] == b["ranking"],
                                       same_top1=a["top1"] == b["top1"],
                                       same_top2=a["top2"] == b["top2"],
                                       same_top2_set=set(a["top2"]) == set(b["top2"]))
            rows.append(dict(seed=seed, kind=case["kind"], prompt=case["prompt"], gold=case["answer"],
                             historical_margin=(row["previous"]["candidate_control"]["oracle"]["margin"]
                                                if row["choices"] else None),
                             prefixes=prefixes))
    return rows


def case_score(runtime, legacy, encoding, schedule, selected, gold, *, state_trace=False):
    backend = runtime._backbone
    reader = legacy.FusionReader(backend)
    targets = encoding["targets"]
    trace = {}
    active = iter(targets)

    def make_step():
        label = next(active)
        step, caches = legacy.working_step(runtime, reader, selected)
        calls = trace[label] = []
        initial = [state_digest(cache) for cache in caches] if state_trace else None

        def observed(ids):
            before = [cache.get_seq_length() for cache in caches]
            result = step(ids)
            item = dict(input_ids=list(ids), cursor_before=before,
                        cursor_after=[cache.get_seq_length() for cache in caches])
            if state_trace:
                item["cache_after"] = [state_digest(cache) for cache in caches]
                if not calls:
                    item["initial_cache"] = initial
            calls.append(item)
            return result

        return observed, caches

    with torch.inference_mode(), runtime._operation():
        if schedule == "historical":
            scores = legacy.candidate_scores(backend, encoding["input_ids"], targets, make_step)
        else:
            first, second = encoding["groups"]
            scores = query.public_candidate_scores(backend, first, second, targets, make_step, 64)
    totals, averages = {}, {}
    for label, values in scores.items():
        expected = encoding["input_ids"] + targets[label][:-1]
        whole = [token for call in trace[label] for token in call["input_ids"]]
        if whole != expected or len(values) != len(targets[label]):
            raise RuntimeError(f"{schedule} changed the teacher-forced token stream")
        totals[label], averages[label] = sum(values), sum(values) / len(values)
    other = next(label for label in targets if label != gold)
    return dict(selected_cells=selected, token_logp=scores, total_logp=totals, mean_logp=averages,
                margin=totals[gold] - totals[other], mean_margin=averages[gold] - averages[other],
                target_positions={label: list(range(len(encoding["input_ids"]) - 1,
                                                    len(encoding["input_ids"]) - 1 + len(ids)))
                                  for label, ids in targets.items()},
                trace=trace)


def case_observations(runtime, legacy, rows, out):
    scores = {}
    eligible = sorted((row for row in rows if row["gold"] is not None),
                      key=lambda r: r["kind"] != "single")
    for row in eligible:
        key = (row["seed"], row["prompt"])
        scores[key] = {}
        for style in PATHS[1]:
            item = row["prefixes"][style]
            selected = item["lanes"]["residual"]["gold_cells"]
            scores[key][(style, "historical")] = case_score(
                runtime, legacy, item["encoding"], "historical", selected, row["gold"], state_trace=True)
    prompt_evidence = [dict(seed=seed, prompt=prompt, kind=row["kind"],
                            historical_margin=row["historical_margin"],
                            gold=row["gold"], lanes={
                                style: dict(encoding=row["prefixes"][style]["encoding"],
                                            scores={k: v for k, v in scores[(seed, prompt)][(style, "historical")].items()
                                                    if k != "trace"},
                                            delta_from_archive=scores[(seed, prompt)][(style, "historical")]["margin"]
                                            - row["historical_margin"])
                                for style in PATHS[1]})
                       for row in eligible for seed, prompt in [(row["seed"], row["prompt"])]]
    write_json(out / "prompt-encoding-comparison.json", prompt_evidence)

    for row in eligible:
        key = (row["seed"], row["prompt"])
        for style in PATHS[1]:
            item = row["prefixes"][style]
            selected = item["lanes"]["residual"]["gold_cells"]
            scores[key][(style, "public")] = case_score(
                runtime, legacy, item["encoding"], "public", selected, row["gold"], state_trace=True)
    def schedule_diff(row, style):
        key = row["seed"], row["prompt"]
        left = scores[key][(style, "historical")]
        right = scores[key][(style, "public")]
        candidate_diffs = {}
        for label in left["trace"]:
            a, b = (lane["trace"][label] for lane in (left, right))
            if a[0]["initial_cache"] != b[0]["initial_cache"]:
                raise RuntimeError("Candidate schedule changed the initial cache")
            x, y = (lane["token_logp"][label] for lane in (left, right))
            candidate_diffs[label] = dict(
                first_logp_difference=next((i + 1 for i, (v, w) in enumerate(zip(x, y, strict=True))
                                            if v != w), None),
                final_cursor_match=a[-1]["cursor_after"] == b[-1]["cursor_after"],
                final_cache_match=a[-1]["cache_after"] == b[-1]["cache_after"])
        return dict(margin_difference=right["margin"] - left["margin"], candidates=candidate_diffs)

    write_json(out / "candidate-schedule-comparison.json", [
        dict(seed=row["seed"], prompt=row["prompt"], gold=row["gold"], historical_margin=row["historical_margin"],
             encodings={style: row["prefixes"][style]["encoding"] for style in PATHS[1]},
             differences={style: schedule_diff(row, style) for style in PATHS[1]},
             variants={"-".join(key): value for key, value in scores[(row["seed"], row["prompt"])].items()})
        for row in eligible])
    return scores


def combine(runtime, legacy, rows, explicit_scores):
    variants = {"-".join(config): [] for config in product(*PATHS)}
    for row in rows:
        if row["gold"] is None:
            continue
        key = row["seed"], row["prompt"]
        automatic = {}
        for scorer, style, schedule in product(*PATHS):
            item = row["prefixes"][style]
            ranking = item["lanes"][scorer]
            selected = sorted(ranking["top2"])
            oracle = explicit_scores[key][(style, schedule)]
            auto_key = (style, schedule, tuple(selected))
            if auto_key not in automatic:
                if sorted(oracle["selected_cells"]) == selected:
                    automatic[auto_key] = oracle
                else:
                    automatic[auto_key] = case_score(
                        runtime, legacy, item["encoding"], schedule, selected, row["gold"])
            variants["-".join((scorer, style, schedule))].append(dict(
                seed=key[0], prompt=key[1], kind=row["kind"], gold=row["gold"], **ranking,
                encoding=item["encoding"], historical_margin=row["historical_margin"],
                explicit={k: v for k, v in oracle.items() if k != "trace"},
                automatic={k: v for k, v in automatic[auto_key].items() if k != "trace"}))
            variants["-".join((scorer, style, schedule))][-1]["oracle_margin"] = oracle["margin"]
    return variants


RANK_METRICS = ("recall_at_1", "recall_at_2", "full_coverage_at_2")


def rank_summaries(rows):
    answerable = [r for r in rows if r["gold"] is not None]
    result = {}
    for style in PATHS[1]:
        pairs = [r["prefixes"][style] for r in answerable]
        result[style] = {
            name: retrieval([dict(gold_cells=pair["lanes"][name]["gold_cells"],
                                  auto={"ranking": pair["lanes"][name]["ranking"]})
                             for pair in pairs]) for name in PATHS[0]}
        result[style]["agreement"] = {key: sum(p[key] for p in pairs)
                                      for key in ("same_ranking", "same_top1", "same_top2", "same_top2_set")}
        result[style]["by_kind"] = {
            kind: {name: retrieval([dict(gold_cells=r["prefixes"][style]["lanes"][name]["gold_cells"],
                                         auto={"ranking": r["prefixes"][style]["lanes"][name]["ranking"]})
                                     for r in answerable if r["kind"] == kind])
                   for name in PATHS[0]}
            for kind in ("single", "cross", "distractor")
        }
    return result


def verdict(variants, prior, base_metrics):
    totals = {name: {**metrics(rows),
                    "auto_positive": sum(row["automatic"]["margin"] > 0 for row in rows)}
              for name, rows in variants.items()}
    historic, public = "-".join(HISTORICAL), "-".join(CURRENT)
    known = prior["results"]["multicell"]
    reproduced_current = (
        all(abs(totals[public][name] - known["retrieval"][name]) < 1e-12 for name in RANK_METRICS)
        and all(totals[public]["positive"][kind] == row["explicit_positive"]
                for kind, row in known["candidate_results"].items()))
    levels = {name: {} for name in ("recall_at_1", "recall_at_2", "full_coverage_at_2", "auto_positive")}
    for key, effects in levels.items():
        for mask in product((0, 1), repeat=3):
            if not any(mask):
                continue
            value = 0.0
            for bits in product((0, 1), repeat=3):
                coeff = (-1) ** sum(m != b for m, b in zip(mask, bits) if m)
                value += coeff * totals["-".join(PATHS[i][b] for i, b in enumerate(bits))][key] / 8
            effects["*".join(name for name, include in zip(("scorer", "prompt", "schedule"), mask)
                             if include)] = value

    relevant = next(row for row in variants[historic] if row["prompt"] ==
                    "Name the programming language associated with Hugo.")
    focus = {}
    for name, rows in variants.items():
        row = next(row for row in rows if (row["seed"], row["prompt"]) == (relevant["seed"], relevant["prompt"]))
        focus[name] = row["explicit"]["margin"]
    checks = {}
    for name, row in totals.items():
        checks[name] = all(row[key] + 1e-12 >= base_metrics["retrieval"][key] for key in RANK_METRICS) and all(
            row["positive"][k] >= v["oracle_correct"] for k, v in base_metrics["candidate_probability"].items())
    return dict(variants=totals, meets_frozen_floors=checks, current_on_frozen_cells_matches_prior_counts=
                reproduced_current, factorial_contrasts=levels, hugo_explicit_margins=focus,
                diagnosis=("CONTROLLED_EFFECTS_AVAILABLE_FOR_REVIEW" if reproduced_current
                           else "BLOCKED_MULTICELL_UNRESOLVED"))


def run(out, scratch, historical_checkout, decision):
    from fla.modules import l2norm

    sys.path.insert(0, str(HERE.parent / "minicells-next-stage"))
    from m1_l2norm_fixed_e2e import fixed_forward

    gate_b = historical_record(GATE_B["decision"])
    prior = historical_record(GATE_B["summary"])
    if (gate_b["gates"]["B"] != "FAIL" or prior["results"]["multicell"]["passed"]
            or not all(prior["results"][key]["passed"] for key in ("bridge", "restore"))):
        raise ValueError("Expected the pinned Gate B decision with only Multi-Cell failing")
    fixture, archive, baseline = frozen_data("multi_fixture", "multi_queries", "multi_metrics")
    batches = prepare_cases(fixture, archive)
    package, sdk, legacy = load_historical(historical_checkout)
    env = read_json(HERE / "environment-manifest.json")
    for name in ("environment-manifest.json", "dataset-manifest.json"):
        (out / name).write_bytes((HERE / name).read_bytes())
    phase = "historical"
    calls = Counter()
    with sdk.MiniCells.load(model=env["model_id"], storage=scratch / "frozen-cells",
                            max_cells=9, selection_top_k=2) as runtime:
        installed = Path(query.__file__).resolve().parent
        runtime_receipt = validate_environment(runtime, env)
        write_json(out / "runtime-identity.json", dict(identity=runtime_receipt, historical_commit=HISTORY,
                   execution=dict(top_k=2, write_chunk=64, candidate_chunk=64, calibration="off"),
                   code={name: {"historical": digest(package / name), "current": digest(installed / name)}
                         for name in ("query.py", "multicell_fusion.py", "recurrent.py", "backend.py")}))
        with fixed_forward(l2norm, calls, lambda: phase) as config:
            if any(config[key] != value for key, value in env["fixed_l2norm"].items()):
                raise RuntimeError("Historical fixed L2 Norm launch does not match the frozen environment")
            frozen = freeze_cells(runtime, batches)
            write_json(out / "frozen-cells.json", frozen)
            print("SDK_MULTICELL_ISOLATION Phase A", flush=True)
            historical = historical_pass(runtime, legacy, batches)
            check_frozen(runtime, frozen)
            passed = history_passes(historical, baseline)
            write_json(out / "historical-baseline.json", dict(cases=historical, metrics=metrics(historical),
                       passed=passed, scorer="Routed Relative Residual", benchmarks=baseline["retrieval"]))
            if not passed:
                decision.update(status="HISTORICAL_REPRODUCTION_FAILED",
                                diagnosis="Stopped before attribution. The original rank or margin gate did not reproduce.")
            else:
                phase = "scorer"
                print("SDK_MULTICELL_ISOLATION Phase B", flush=True)
                rows = scorer_pairs(runtime, legacy, batches)
                positive = [row for row in rows if row["gold"] is not None]
                negative = [row for row in rows if row["gold"] is None]
                write_json(out / "scorer-comparison.json", dict(summary=rank_summaries(rows),
                                                               answerable=positive, no_answer_controls=negative))
                phase = "prompt-and-schedule"
                print("SDK_MULTICELL_ISOLATION Phases C/D", flush=True)
                explicit = case_observations(runtime, legacy, rows, out)
                phase = "factorial"
                print("SDK_MULTICELL_ISOLATION Phase E", flush=True)
                variants = combine(runtime, legacy, rows, explicit)
                summary = verdict(variants, prior, baseline)
                write_json(out / "combined-comparison.json", summary)
                write_json(out / "current-baseline.json", dict(archived=prior["results"]["multicell"],
                           frozen_cell_metrics=summary["variants"]["-".join(CURRENT)],
                           cases=variants["-".join(CURRENT)]))
                write_json(out / "per-case-results.json", variants)
                check_frozen(runtime, frozen)
                decision.update(status=summary["diagnosis"],
                                diagnosis="Factorial diagnostic completed. Gate B awaits root cause review and recovery.",
                                phase_f="REVIEW_REQUIRED", phase_g="WAIT_PHASE_F")
    write_json(out / "l2norm-receipt.json", dict(config=config,
               launches=[{"parameters": list(key), "calls": count} for key, count in sorted(calls.items())]))
    required = {"historical"} if decision["status"] == "HISTORICAL_REPRODUCTION_FAILED" else {
        "historical", "scorer", "prompt-and-schedule", "factorial"}
    if not required <= {key[0] for key in calls}:
        raise RuntimeError("Missing frozen L2 Norm execution evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("historical_source", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    decision = dict(format=FORMAT, status="BLOCKED_MULTICELL_UNRESOLVED",
                    source_commit=os.getenv("SDK_CLOSURE_SOURCE_COMMIT"),
                    scientific_status="DEVELOPMENT_ONLY", gates=dict(A="PASS", B="FAIL", C="WAIT_GATE_B"),
                    phase_f="WAIT_PHASES_A_E", phase_g="WAIT_PHASE_F")
    try:
        run(args.output, args.scratch, args.historical_source, decision)
        decision["diagnostic_completed"] = True
    except Exception as exc:
        decision.update(status="BLOCKED_MULTICELL_UNRESOLVED", diagnostic_completed=False,
                        diagnosis=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(args.output / "decision.json", decision)
        write_json(args.output / "manifest.json", dict(
            source_commit=decision["source_commit"], historical_source=HISTORY, gate_b_evidence=GATE_B,
            files={file.name: {"sha256": digest(file), "bytes": file.stat().st_size}
                   for file in sorted(args.output.iterdir()) if file.is_file()}))


if __name__ == "__main__":
    main()
