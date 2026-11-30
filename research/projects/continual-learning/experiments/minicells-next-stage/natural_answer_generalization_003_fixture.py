"""Generate and validate the frozen NAG003 panels before any inference."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from native_natural_memory_fixture import fixture as nnm_fixture
from natural_answer_generalization_fixture import (
    FROZEN_HOLDOUT_SHA256, KINDS, canonical_hash, independent_holdout,
)

SEEDS = (1341011, 1341029, 1341053)
RESTART_SEED = 1341089
SPLITS = ("historical_replay", "independent_holdout")
FIXTURES = Path(__file__).with_name("nag003-fixtures")
RECORDS = {
    "person": (
        ("Ada West", "Liam Gray", "Ella Lake", "Ivy Cole"),
        "{subject} prepared an evacuation manual. The person formally designated to train the crew is {gold}. {foil} printed the manual.",
        ("Who will train the crew under the manual prepared by {subject}?",
         "Who handles the crew's instruction under {subject}'s plan?",
         "{subject} prepared an evacuation manual. Who does it designate to teach the crew?",
         "If the crew needs a rehearsal under the manual {subject} prepared, who should lead it?")),
    "organization": (
        ("Blue Labs", "Red Labs", "Silver Labs", "Gold Labs"),
        "{subject} set up a field station. {gold} owns the station and pays its insurance. {foil} rents a desk there.",
        ("Which organization owns the field station set up by {subject}?",
         "Which organization holds title to {subject}'s field station?",
         "{subject} set up a station. Who owns it?",
         "If the owner of {subject}'s station must file an insurance claim, which organization should file it?")),
    "date_or_time": (
        ("11 May 2031", "14 May 2031", "16 May 2031", "19 May 2031"),
        "{subject} issued a permit. It becomes valid on {gold}. A separate reminder is scheduled for {foil}.",
        ("On what date does the permit issued by {subject} become valid?",
         "When does {subject}'s permit take effect?",
         "{subject} issued a permit. On what date does it take effect?",
         "What is the first date on which a holder can use {subject}'s permit?")),
    "quantity": (
        ("11", "14", "16", "19"),
        "{subject} approved the ferry manifest. There are {gold} reserved seats on the morning ferry. The afternoon ferry has {foil}.",
        ("How many seats are reserved on the morning ferry in {subject}'s manifest?",
         "What is the morning ferry's booked seat count under {subject}'s manifest?",
         "{subject} approved a ferry manifest. How many seats does it show reserved for the morning trip?",
         "How many morning seats should be held back from walk-up sales under {subject}'s manifest?")),
    "location": (
        ("Oak Gate", "River Gate", "City Gate", "Main Gate"),
        "{subject} arranged a parcel pickup. The courier will accept parcels at {gold}. The courier takes a break at {foil}.",
        ("Where will the courier accept parcels for the pickup arranged by {subject}?",
         "Where must packages be dropped off for {subject}'s courier?",
         "{subject} arranged a pickup. Where should someone go to hand over a parcel for it?",
         "If a sender wants the courier to take a parcel under {subject}'s arrangement, where should the sender go?")),
    "technology": (
        ("Python", "Ruby", "Java", "Go"),
        "{subject} converted a dispatch tool. Its current source code is in {gold}. An unrelated tutorial uses {foil}.",
        ("What language is the current dispatch tool converted by {subject} written in?",
         "Which programming language is used by {subject}'s new dispatch tool?",
         "{subject} converted a dispatch tool. What language is its current source code in?",
         "Which language should an engineer learn to edit the current source of {subject}'s dispatch tool?")),
    "event": (
        ("a team dinner", "a staff lunch", "a board vote", "a test run"),
        "{subject} planned a staff induction. The first activity is {gold}. The final activity is {foil}.",
        ("What is the first activity at the induction planned by {subject}?",
         "What kicks off {subject}'s induction program?",
         "{subject} planned an induction. What happens first at it?",
         "What would someone arriving just as {subject}'s induction starts take part in?")),
}
FIRST = ("Ines", "Petra", "Sabine", "Astrid", "Greta", "Helena", "Zora")
LAST = ("Kerr", "Nash", "Boyd", "Gibbs", "Dunn", "Page", "Reid", "Holt", "Lloyd", "Tate", "Briggs", "Webb")


def holdout():
    rows = []
    for seed_index, seed in enumerate(SEEDS):
        rng = random.Random(seed)
        identities = list(LAST[4 * seed_index:4 * (seed_index + 1)])
        rng.shuffle(identities)
        for index, kind in enumerate(KINDS):
            for first, (answer_type, (options, text, questions)) in zip(FIRST, RECORDS.items(), strict=True):
                subject = first + " " + identities[index]
                gold, foil = rng.sample(options, 2)
                candidates = list(options)
                rng.shuffle(candidates)
                key = f"nag003-{seed}-{kind}-{answer_type}"
                rows.append(dict(id=key, group=key, seed=seed, kind=kind, answer_type=answer_type,
                                 subject=subject, text=text.format(subject=subject, gold=gold, foil=foil),
                                 question=questions[index].format(subject=subject), gold=gold,
                                 aliases=[], candidates=candidates))
    return rows


def restart_ids(rows):
    rng = random.Random(RESTART_SEED)
    return sorted(
        key for kind in KINDS for key in rng.sample([row["id"] for row in rows if row["kind"] == kind], 6))


def jsonl_bytes(rows):
    return b"".join((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode() for row in rows)


def frozen_panels():
    old = independent_holdout()
    if canonical_hash(old) != FROZEN_HOLDOUT_SHA256:
        raise ValueError("NAG002 archived holdout identity differs")
    new = holdout()
    for field in ("id", "group", "subject", "text", "question"):
        values = {r[field].casefold() for r in new}
        if len(values) != 84 or values & {r[field].casefold() for r in old}:
            raise ValueError(f"Independent panel overlaps on {field}")
    nnm = [g for split in ("training", "development", "holdout") for g in nnm_fixture(split)]
    prior_entities = {v.casefold() for g in nnm for v in g["entities"]}
    prior_facts = {v.casefold() for g in nnm for v in g["facts"].values()}
    prior_questions = {q["prompt"].casefold() for g in nnm for q in g["queries"]}
    if any(r["subject"].casefold() in prior_entities or r["text"].casefold() in prior_facts
           or r["question"].casefold() in prior_questions for r in new):
        raise ValueError("Independent panel overlaps with NNM001")
    if Counter(r["kind"] for r in new) != dict.fromkeys(KINDS, 21):
        raise ValueError("Independent panel is unbalanced")
    old_choices = {a.casefold() for r in old for a in r["candidates"]}
    for row in new:
        pattern = rf"(?<!\w){re.escape(row['gold'])}(?!\w)"
        if (len(set(row["candidates"])) != 4 or row["gold"] not in row["candidates"]
                or any(a.casefold() in old_choices for a in row["candidates"])
                or re.search(pattern, row["question"], re.I) or len(re.findall(pattern, row["text"], re.I)) != 1):
            raise ValueError(f"Invalid or overlapping frozen evidence for {row['id']}")
    return dict(zip(SPLITS, (old, new), strict=True))


def manifest(panels):
    return dict(generator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), seeds=SEEDS,
                restart_seed=RESTART_SEED, restart_ids=restart_ids(panels[SPLITS[1]]),
                nag002_unseen_canonical_sha256=FROZEN_HOLDOUT_SHA256,
                fixtures={name: dict(rows=len(rows), sha256=sha256(jsonl_bytes(rows)).hexdigest())
                          for name, rows in panels.items()})


def load_frozen():
    panels = frozen_panels()
    expected = manifest(panels)
    if json.loads(json.dumps(expected)) != json.loads((FIXTURES / "dataset_manifest.json").read_bytes()):
        raise ValueError("Frozen manifest or generator has changed")
    for name, rows in panels.items():
        if jsonl_bytes(rows) != (FIXTURES / f"{name}.jsonl").read_bytes():
            raise ValueError(f"Frozen panel bytes differ for {name}")
    return panels, expected


if __name__ == "__main__":
    panels = frozen_panels()
    FIXTURES.mkdir(exist_ok=False)
    for name, rows in panels.items():
        (FIXTURES / f"{name}.jsonl").write_bytes(jsonl_bytes(rows))
    (FIXTURES / "dataset_manifest.json").write_text(json.dumps(manifest(panels), sort_keys=True, indent=2) + "\n")
