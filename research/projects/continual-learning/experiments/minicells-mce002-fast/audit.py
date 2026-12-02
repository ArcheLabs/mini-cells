"""Prepare the review queue and adjudicate MCE-002 FAST without GPU inference."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from mce002_fast import (
    BANKS, EXPECTED, LANES, RESTORED, digest, expected_records, fixture,
    read_json, read_rows, write_json, write_rows,
)

FIELDS = ("correct", "complete", "relevant", "severe_repetition", "contradiction")
CELL_LANES = ("cell_oracle", RESTORED, "cell_oracle_2cell", "cell_auto_2cell")
LANE_LABELS = {
    "base": "BASE", "text_oracle": "TEXT-ORACLE", "cell_oracle": "CELL-ORACLE",
    RESTORED: "CELL-RESTORED", "cell_oracle_2cell": "CELL-ORACLE-2CELL",
    "cell_auto_2cell": "CELL-AUTO-2CELL",
}


def prepare_review(out, records):
    keyed = []
    for row in records:
        key = sha256(json.dumps(row, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
        row["review_id"] = key
        item = {field: row[field] for field in ("question", "gold", "aliases", "source_fact", "text")}
        keyed.append(dict(review_id=key, **item))
    keyed.sort(key=lambda item: item["review_id"])
    write_rows(out / "review-queue.jsonl", keyed)
    write_rows(out / "review-template.jsonl", [
        dict(review_id=r["review_id"], **dict.fromkeys(FIELDS), note="") for r in keyed
    ])


def validate_review(records, annotations):
    review_ids = {row["review_id"] for row in records}
    by_review_id = {row["review_id"]: row for row in annotations}
    if (len(annotations) != len(by_review_id) or set(by_review_id) != review_ids
            or len(review_ids) != EXPECTED):
        raise ValueError("Review must cover the 88 recorded generations exactly once")
    for row in by_review_id.values():
        if (any(type(row.get(name)) is not bool for name in FIELDS)
                or not isinstance(row.get("note"), str) or not row["note"].strip()):
            raise ValueError("Every review requires five Boolean labels and a written reason")
    return by_review_id


def evaluate(records, annotations):
    by_review_id = validate_review(records, annotations)
    usable = defaultdict(dict)
    classified = defaultdict(Counter)
    target_usable = Counter()
    for row in records:
        lane, case = row["lane"], row["case_id"]
        notes = by_review_id[row["review_id"]]
        severe = notes["severe_repetition"] or notes["contradiction"]
        accepted = not severe and all(notes[name] for name in ("correct", "complete", "relevant"))
        usable[lane][case] = accepted
        classified[lane].update({
            "n": 1, "usable": int(accepted), "severe": int(severe),
            "eos": int(row["finish_reason"] == "eos"),
            **{name: int(notes[name]) for name in FIELDS},
        })
        if lane == "cell_oracle_2cell" and accepted:
            target_usable[row["target_cell"]] += 1

    def paired(candidate, reference):
        outcomes = [int(value) - int(usable[reference][case]) for case, value in usable[candidate].items()]
        return dict(n=len(outcomes), wins=outcomes.count(1), losses=outcomes.count(-1),
                    ties=outcomes.count(0), net=sum(outcomes))

    memory = paired("cell_oracle", "base")
    auto = paired("cell_auto_2cell", "cell_oracle_2cell")
    restored = paired(RESTORED, "cell_oracle")
    gates = {
        "single_cell_answer_gain": memory["wins"] > memory["losses"],
        "explicit_joint_read_usable_for_both_target_groups": all(target_usable[bank] for bank in BANKS),
        "automatic_mode_answer_gap_at_most_two": auto["net"] >= -2,
        "restore_no_clear_functional_regression": restored["losses"] <= 1,
        "no_systemic_severe_output_issue": all(
            classified[lane]["severe"] <= (1 if lane == RESTORED else 2) for lane in CELL_LANES
        ),
    }
    metrics = {lane: dict(classified[lane]) for lane in (*LANES, RESTORED)}
    return dict(status="PASS_FAST_INTEGRATION" if all(gates.values()) else "FAIL_FAST_INTEGRATION",
                gates=gates, lanes=metrics,
                paired=dict(cell_vs_base=memory, auto_vs_explicit=auto, restored_vs_live=restored),
                usable_joint_read_by_target_bank=dict(target_usable),
                cross_cell_reasoning="NOT_EVALUATED", routing_accuracy="NOT_EVALUATED")


def adjudicate(out, review, reviewer, dest):
    decision = read_json(out / "decision.json")
    cases, _ = fixture(out)
    records = read_rows(out / "case-records.jsonl")
    if (decision["status"] != "MEASURED_PENDING_HUMAN_REVIEW" or len(records) != EXPECTED
            or {(r["case_id"], r["lane"]) for r in records} != expected_records(cases)
            or digest(out / "case-records.jsonl") != decision["case_records_sha256"]):
        raise ValueError("Human adjudication requires complete, verified execution evidence")
    verdict = evaluate(records, read_rows(review))
    verdict.update(reviewer=reviewer, review_sha256=digest(review), source_commit=decision["source_commit"],
                   sdk_commit=decision["sdk_commit"], case_records_sha256=decision["case_records_sha256"])
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "audit-decision.json", verdict)
    write_rows(dest / "manual-review.jsonl", read_rows(review))
    lines = ["# MCE-002 FAST acceptance report", "", verdict["status"], f"Reviewed by {reviewer}", "",
             "| Lane | Usable | Severe issue | EOS |", "| --- | ---: | ---: | ---: |"]
    for lane, metrics in verdict["lanes"].items():
        n = metrics["n"]
        lines.append(f"| {LANE_LABELS[lane]} | {metrics['usable']}/{n} | {metrics['severe']}/{n} | {metrics['eos']}/{n} |")
    lines.extend(["", "## Gates", ""])
    lines.extend(f"- {name} — {'PASS' if passed else 'FAIL'}" for name, passed in verdict["gates"].items())
    lines.extend(["", "## Paired comparisons", "", "| Comparison | Wins | Losses | Ties |",
                  "| --- | ---: | ---: | ---: |"])
    for name, row in verdict["paired"].items():
        lines.append(f"| {name} | {row['wins']} | {row['losses']} | {row['ties']} |")
    lines.extend(["", "The integration scope covers native state, limited natural-language queries, fresh-process",
                  "restore, joint execution and automatic orchestration. Cross-Cell reasoning and competitive",
                  "routing accuracy remain for MCE-003. EOS is diagnostic."])
    (dest / "ACCEPTANCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    if not args.reviewer.strip():
        parser.error("A reviewer name is required")
    print(adjudicate(args.run, args.review, args.reviewer, args.destination)["status"])
