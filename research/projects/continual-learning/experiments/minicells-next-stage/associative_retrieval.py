"""MINICELLS-ASSOCIATIVE-RETRIEVAL-001 on the frozen development fixture."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time

from common import canonical_hash, publishable, write
from m1_full_state_bridge import check_environment
from multicell_developer_mvp import cell_signature
from multicell_generalization import FIXTURE_HASHES, LABELS, SCORE, choose, encode_query, fixture, shared_scores
from minicells_native import MiniCells
from minicells_native.multicell_fusion import FusionReader
from minicells_native.selection import ranking

EXPERIMENT = "MINICELLS-ASSOCIATIVE-RETRIEVAL-001"
FORMAT = "minicells.associative-retrieval-001.v1"
BASELINE_RUN = "74980638f45caf8c1b8e42b59412085dd4146257"
BASELINE_GAP = 0.00011653267697808038
LANES = ("baseline", "proposed", "oracle")

ENTITY = r"[\w]+(?:-[\w]+)+"
STRIPE = re.compile(rf"What color is the inspection stripe at field station (?P<subject>{ENTITY})\? Give the color only\.")
SIGNAL = re.compile(
    rf"Find the relay used by field station (?P<subject>{ENTITY})\. What signal color does it emit in the morning report\?"
)
USES = re.compile(rf"\bField station (?P<subject>{ENTITY}) uses relay (?P<key>{ENTITY})\.")
EMITS = re.compile(rf"\bRelay (?P<key>{ENTITY}) emits a [a-z]+ signal in the morning report\.")
RELATION_PATH = ("uses_relay", "morning_signal_color")


@dataclass(frozen=True)
class Route:
    cells: tuple[str, ...]
    key: str | None
    status: str


class RelationIndex:
    """Index fact text by source entity, typed relation and exact association key."""

    def __init__(self, facts):
        self.links = defaultdict(set)
        self.targets = defaultdict(set)
        outgoing, incoming = RELATION_PATH
        for cell, text in facts.items():
            for match in USES.finditer(text):
                self.links[cell, match["subject"], outgoing].add(match["key"])
            for match in EMITS.finditer(text):
                self.targets[match["key"], incoming].add(cell)

    def route(self, prompt, first):
        if STRIPE.fullmatch(prompt):
            return Route((first,), None, "single")
        match = SIGNAL.fullmatch(prompt)
        if match is None:
            return Route((first,), None, "unsupported_relation")
        outgoing, incoming = RELATION_PATH
        keys = self.links.get((first, match["subject"], outgoing), set())
        if len(keys) != 1:
            return Route((first,), None, "missing_or_ambiguous_key")
        key, = keys
        targets = self.targets.get((key, incoming), set()) - {first}
        if len(targets) != 1:
            return Route((first,), key, "missing_or_ambiguous_target")
        second, = targets
        return Route((first, second), key, "joined")


def selection_row(query, scores, index):
    order = ranking(scores)
    proposed = index.route(query["prompt"], order[0])
    return dict(ranked=order, scores=scores, association_key=proposed.key, association_status=proposed.status,
                cell_sets={"baseline": choose(scores, BASELINE_GAP), "proposed": list(proposed.cells),
                           "oracle": query["relevant"]})


def evaluate_candidate(runtime, query, cells):
    score = runtime.score_candidates(query["prompt"], query["candidates"], cell_ids=cells)
    logp = score.candidate_logp
    if set(logp) != set(query["candidates"]) or not all(math.isfinite(p) for p in logp.values()):
        raise RuntimeError("Incomplete or non-finite candidate scores")
    gold = query["gold"]
    margin = logp[gold] - max(p for candidate, p in logp.items() if candidate != gold)
    return dict(logp=logp, token_logp=score.candidate_token_logp, margin=margin, candidate_correct=margin > 0)


def run_group(runtime, group):
    reader = FusionReader(runtime._backbone)
    ids = sorted(runtime.create_cell("Association development fixture").id for _ in LABELS)
    slots = dict(zip(LABELS, ids, strict=True))
    try:
        for label in LABELS:
            runtime.write(slots[label], group["facts"][label], chunk_size=32, resume=False)
        state = cell_signature(runtime)
        index = RelationIndex(group["facts"])
        # Gold annotations are used here for measurement, outside both selection paths.
        expected_first, = next(q["relevant"] for q in group["queries"] if q["kind"] == "single")
        expected_second, = set(next(q["relevant"] for q in group["queries"] if q["kind"] == "dual")) - {expected_first}
        role, expected_key, _ = group["facts"][expected_second].split(" ", 2)
        if role != "Relay":
            raise ValueError("Unexpected exact-key annotation in the frozen development fixture")
        rows = []
        for query in group["queries"]:
            tokens, candidate_length = encode_query(runtime._backbone.tokenizer, query)
            if candidate_length != 1:
                raise ValueError("Development candidates must remain single-token")
            scores = shared_scores(runtime, reader, tokens, slots)
            row = selection_row(query, scores, index)
            row.update(id=query["id"], seed=group["seed"], kind=query["kind"], group=group["group"],
                       gold=query["gold"], expected_first=expected_first,
                       expected_key=expected_key if query["kind"] == "dual" else None,
                       state_hashes={label: state[cell]["state_hash"] for label, cell in slots.items()})
            evaluations = {}
            row["candidate"] = {}
            for lane, labels in row["cell_sets"].items():
                selected = tuple(sorted(labels))
                if selected not in evaluations:
                    evaluations[selected] = evaluate_candidate(runtime, query, [slots[label] for label in selected])
                row["candidate"][lane] = evaluations[selected]
            rows.append(row)
        if cell_signature(runtime) != state:
            raise RuntimeError("Ranking or candidate scoring modified a committed Cell")
        return rows
    finally:
        for cell in ids:
            runtime.delete_cell(cell)


def summarize_rows(rows):
    dual = [row for row in rows if row["kind"] == "dual"]
    single = [row for row in rows if row["kind"] == "single"]
    entry_correct = [row for row in dual if row["ranked"][0] == row["expected_first"]]

    def second_found(row, lane):
        targets = set(row["cell_sets"]["oracle"]) - {row["expected_first"]}
        return targets.issubset(row["cell_sets"][lane])

    metrics = dict(total=len(rows), single=len(single), dual=len(dual),
                   association_key_correct=sum(row["association_key"] == row["expected_key"] for row in dual),
                   dual_entry_correct=len(entry_correct),
                   key_correct_given_entry=sum(row["association_key"] == row["expected_key"] for row in entry_correct),
                   second_hop_found_given_entry=sum(second_found(row, "proposed") for row in entry_correct),
                   route_status=dict(Counter(row["association_status"] for row in rows)))
    metrics["lanes"] = {
        lane: dict(
            first_hop_recall=sum((row["expected_first"] in row["cell_sets"][lane] if lane == "oracle"
                                  else row["ranked"][0] == row["expected_first"]) for row in rows),
            first_hop_recall_dual=sum((row["expected_first"] in row["cell_sets"][lane] if lane == "oracle"
                                       else row["ranked"][0] == row["expected_first"]) for row in dual),
            second_hop_recall=sum(second_found(row, lane) for row in dual),
            exact_cell_set=sum(set(row["cell_sets"][lane]) == set(row["cell_sets"]["oracle"]) for row in rows),
            dual_exact_cell_set=sum(set(row["cell_sets"][lane]) == set(row["cell_sets"]["oracle"]) for row in dual),
            single_exact_cell_set=sum(set(row["cell_sets"][lane]) == set(row["cell_sets"]["oracle"]) for row in single),
            single_overexpansion=sum(len(row["cell_sets"][lane]) > 1 for row in single),
            candidate_top1=sum(row["candidate"][lane]["candidate_correct"] for row in rows),
            candidate_top1_single=sum(row["candidate"][lane]["candidate_correct"] for row in single),
            candidate_top1_dual=sum(row["candidate"][lane]["candidate_correct"] for row in dual),
        ) for lane in LANES
    }
    return metrics


def mechanism_checks(metrics):
    baseline, proposed = (metrics["lanes"][lane] for lane in ("baseline", "proposed"))
    return dict(first_hop_preserved=proposed["first_hop_recall"] == baseline["first_hop_recall"],
                correct_entry_available=metrics["dual_entry_correct"] > 0,
                exact_key_given_correct_entry=metrics["key_correct_given_entry"] == metrics["dual_entry_correct"],
                second_hop_found_given_correct_entry=metrics["second_hop_found_given_entry"] == metrics["dual_entry_correct"],
                dual_exact_improved=proposed["dual_exact_cell_set"] > baseline["dual_exact_cell_set"],
                single_exact_preserved=proposed["single_exact_cell_set"] >= baseline["single_exact_cell_set"],
                no_single_overexpansion=proposed["single_overexpansion"] == 0)


def report_metrics(metrics, checks):
    lines = ["", "## Development results", "",
             "| Lane | First hop | Second hop (dual) | Exact set (single) | Exact set (dual) | Single over-expansion | Candidate Top-1 (single) | Candidate Top-1 (dual) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for lane, values in metrics["lanes"].items():
        single, dual = metrics["single"], metrics["dual"]
        lines.append(f"| {lane} | {values['first_hop_recall']}/{metrics['total']} | "
                     f"{values['second_hop_recall']}/{dual} | {values['single_exact_cell_set']}/{single} | "
                     f"{values['dual_exact_cell_set']}/{dual} | {values['single_overexpansion']}/{single} | "
                     f"{values['candidate_top1_single']}/{single} | {values['candidate_top1_dual']}/{dual} |")
    lines.extend(["", f"Exact association keys: {metrics['association_key_correct']}/{metrics['dual']} overall and "
                  f"{metrics['key_correct_given_entry']}/{metrics['dual_entry_correct']} with the correct first hop.",
                  "", "## Mechanism checks", "", *[f"- {name} {'PASS' if passed else 'FAIL'}" for name, passed in checks.items()], ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = dict(experiment=EXPERIMENT, status="FAIL", engineering_status="FAIL",
                  functional_status="NOT_EVALUATED", scientific_status="DEVELOPMENT_ONLY")
    try:
        groups = fixture("development")
        digest = canonical_hash(groups)
        if digest != FIXTURE_HASHES["development"]:
            raise ValueError("The development fixture differs from the published reference")
        write(out / "development_fixture.json", groups)
        write(out / "protocol_identity.json", dict(development_fixture_sha256=digest, scorer=SCORE,
                                                   baseline_commit=BASELINE_RUN, baseline_gap=BASELINE_GAP,
                                                   relation_path=RELATION_PATH, scope="DEVELOPMENT_ONLY"))
        rows = []
        with MiniCells.load(storage=out / "work" / "registry", max_cells=5) as runtime:
            write(out / "environment.json", check_environment(runtime))
            if any(parameter.requires_grad for parameter in runtime._backbone.model.parameters()):
                raise RuntimeError("The backbone is not frozen")
            for i, group in enumerate(groups, 1):
                rows.extend(run_group(runtime, group))
                write(out / "development_rows.json", rows)
                print(f"ASSOCIATIVE_RETRIEVAL_GROUP {i}/{len(groups)} {group['group']}", flush=True)
        if len(rows) != 2 * len(groups) or len({row["id"] for row in rows}) != len(rows):
            raise RuntimeError("Incomplete development evaluation")
        metrics = summarize_rows(rows)
        checks = mechanism_checks(metrics)
        write(out / "metrics.json", dict(overall=metrics, by_seed={
            seed: summarize_rows([row for row in rows if row["seed"] == seed])
            for seed in sorted({row["seed"] for row in rows})}, mechanism_checks=checks))
        passed = all(checks.values())
        result.update(status="PASS", engineering_status="PASS",
                      functional_status="DEVELOPMENT_MECHANISM_PASS" if passed else "DEVELOPMENT_MECHANISM_FAIL",
                      diagnosis="Completed the exact-key association development comparison.",
                      next_action=("Use a new independent holdout for confirmation." if passed
                                   else "Inspect first-hop, key and typed-target failures on development rows."))
    except Exception as exc:
        result.update(diagnosis=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        publishable(out, FORMAT, result, started)
        decision = out / "decision.json"
        record = json.loads(decision.read_text(encoding="utf-8"))
        write(decision, dict(record, functional_status=result["functional_status"],
                             scientific_status=result["scientific_status"]))
        if result["engineering_status"] == "PASS":
            with (out / "report.md").open("a", encoding="utf-8") as stream:
                stream.write(report_metrics(metrics, checks))


if __name__ == "__main__":
    main()
