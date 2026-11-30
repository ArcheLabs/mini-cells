"""Frozen single-Cell answering panels and exact recovery of the NNM001 fixture."""
from hashlib import sha256
import json
import random
from string import ascii_lowercase

from native_natural_memory_fixture import FIXTURE_HASHES as OLD_HASHES, fixture as old_fixture

SEEDS = (1340891, 1340909, 1340921)
KINDS = ("direct_recall", "paraphrase", "coreference", "implicit_understanding")
HISTORICAL_SDK = "d884f0dcfffcc8cf631a3b0d26ddd94bc9301dcb"
FROZEN_HOLDOUT_SHA256 = "1f466783bd8cd6058a008ebee84877f95bd20f1997da8e13c3dc357d46ca85da"
PROJECTS = ("Harbor Tour", "Quiet Workshop", "Autumn Library", "Mosaic Exhibit",
            "River Festival", "Night Survey", "Orchard Clinic")
SUBJECTS = ("Tavia Mendel", "Jessa Arden", "Caleb Orris", "Oren Vale",
            "Freya Holton", "Elian Marlow", "Sonia Birch", "Kara Danton",
            "Alden Flint", "Nico Hart", "Liora Downs", "Amira Fen",
            "Rowan North", "Dalia West", "Amina Foster", "Milo Linden",
            "Ezra Hayes", "Daria Lake", "Anya Sloan", "Evan Moss",
            "Felix Cross", "Mira Hale", "Tomas Dale", "Reva Hall",
            "Ivan Stone", "Lena Carver", "Ada Rhodes", "Ben Porter")
TRIALS = ("the first season", "the second season", "the third season")

# One answer type per row. The four questions are direct, paraphrased, coreferential and implicit.
RECORDS = {
    "person": (
        ("Maya Chen", "Lena Park", "Nora Bell", "Iris Shaw"),
        "{name} wrote the handbook for {project}. The lead editor listed in its opening pages is {gold}.",
        "{foil} offered to proofread the index but did not lead the edit.",
        ("Who is listed as lead editor in the handbook written by {name}?",
         "Whom does {name}'s manual credit with overseeing the edit?",
         "{name} prepared a handbook. Who does it name as its lead editor?",
         "Who had the final editorial responsibility for the manual that {name} wrote?"),
    ),
    "organization": (
        ("Stone House", "West Press", "Green House", "City Press"),
        "{name} planned {project}. The organization sponsoring the event is {gold}.",
        "{foil} loaned tables and handed out leaflets.",
        ("What organization sponsors the event that {name} planned?",
         "Who provides financial backing for {name}'s event?",
         "{name} organized an event. Which organization stands behind it as sponsor?",
         "Which organization should be credited for backing the event that {name} organized?"),
    ),
    "date": (
        ("12 March 2028", "17 April 2028", "21 June 2028", "25 July 2028"),
        "{name} prepared the schedule for {project}. The opening date recorded there is {gold}.",
        "An earlier draft suggested {foil}.",
        ("What opening date is on the schedule {name} prepared?",
         "When is the public launch in {name}'s schedule?",
         "{name} drafted a schedule for an event. On what date does it open?",
         "What date should visitors plan for if they want to attend the first day of {name}'s event?"),
    ),
    "quantity": (
        ("four", "five", "six", "seven"),
        "{name} signed the inventory for {project}. The final count of portable displays is {gold}.",
        "The count in a preliminary worksheet was {foil}.",
        ("How many portable displays are in the final inventory signed by {name}?",
         "What is the total number of moveable displays on {name}'s signed list?",
         "{name} approved the inventory. What is its final portable display count?",
         "How many portable display spots should be allocated according to {name}'s final list?"),
    ),
    "location": (
        ("North Hall", "East Hall", "West Court", "South Wing"),
        "{name} looked after the volunteers for {project}. The assembly point is {gold}.",
        "The storage area is {foil}.",
        ("What is the assembly point for the volunteers managed by {name}?",
         "Where are {name}'s helpers meant to gather?",
         "{name} manages the volunteers. Where is their assembly point?",
         "If a helper wants to meet the rest of {name}'s group, where should they go?"),
    ),
    "technology": (
        ("Rust", "Fortran", "Swift", "Lua"),
        "{name} maintains the primary runtime for {project}. Its implementation language is {gold}.",
        "The retired prototype was written in {foil}.",
        ("What language is the primary runtime maintained by {name} written in?",
         "Which programming language powers {name}'s current runtime?",
         "{name} looks after a runtime. What language is it implemented in?",
         "Which language would a developer need in order to modify {name}'s primary codebase?"),
    ),
    "event": (
        ("a staff meeting", "a code review", "a public tour", "a design meeting"),
        "{name} posted the agenda for {project}. The confirmed activity at the end is {gold}.",
        "The opening activity is {foil}.",
        ("What activity ends the agenda posted by {name}?",
         "What is the closing item on {name}'s program?",
         "{name} released a program. What activity does it finish with?",
         "If an attendee stays for only the last item on {name}'s agenda, what will they attend?"),
    ),
}


TIME_RECORD = (
    ("eight in the morning", "nine in the morning", "ten in the morning", "eleven in the morning"),
    "{name} prepared the schedule for {project}. The doors are set to open at {gold}.",
    "The staff originally suggested {foil}.",
    ("What time do the doors open according to {name}'s schedule?",
     "When does {name}'s schedule allow the public to enter?",
     "{name} prepared a schedule for an event. At what time does it open?",
     "When should a visitor arrive according to {name}'s schedule if they want to enter as soon as the doors open?"),
)


def canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def regenerate_original_holdout():
    rows = old_fixture("holdout")
    if canonical_hash(rows) != OLD_HASHES["holdout"]:
        raise ValueError("Original NNM001 generator does not reproduce its published holdout SHA-256")
    return rows


def historical_single(rows, panel):
    output = []
    for group in rows:
        single, = (q for q in group["queries"] if q["kind"] == "single")
        output.append(dict(id=group["group"] + "-single", group=group["group"], panel=panel,
                           seed=group["seed"], kind=group["family"], answer_type="color",
                           text=group["facts"][single["first"]], question=single["prompt"],
                           candidates=single["answers"], gold=single["gold"], max_new_tokens=12))
    return output


def independent_holdout():
    rows = []
    for seed, trial in zip(SEEDS, TRIALS, strict=True):
        rng = random.Random(seed)
        identities = list(SUBJECTS)
        rng.shuffle(identities)
        for i, kind in enumerate(KINDS):
            for j, (answer_type, (options, record, contrast, questions)) in enumerate(RECORDS.items()):
                if answer_type == "date" and (i + SEEDS.index(seed)) % 2:
                    options, record, contrast, questions = TIME_RECORD
                name = identities[i * len(RECORDS) + j] + " " + ("Firth", "Quinn", "Reed")[SEEDS.index(seed)]
                project = PROJECTS[j]
                gold, foil = rng.sample(options, 2)
                values = dict(name=name, project=project, gold=gold, foil=foil)
                if kind == "coreference":
                    record = record.replace("The organization sponsoring the event", "Its sponsoring organization")
                text = " ".join((f"This note records {project} during {trial}.",
                                 record.format(**values), contrast.format(**values),
                                 "The entry was checked before it was filed."))
                group = f"nag002-{seed}-{ascii_lowercase[i]}-{answer_type}"
                rows.append(dict(id=group, group=group, panel="unseen_holdout", seed=seed, kind=kind,
                                 answer_type="date_or_time" if answer_type == "date" else answer_type, subject=name, text=text,
                                 question=questions[i].format(**values),
                                 candidates=sorted(options), gold=gold, max_new_tokens=12))
    return rows


def validate_unseen(rows, historical):
    if canonical_hash(rows) != FROZEN_HOLDOUT_SHA256 or len(rows) != 84:
        raise ValueError("Independent frozen holdout identity mismatch")
    old = [group for groups in historical for group in groups]
    subjects = {entity for group in old for entity in group["entities"]}
    past_text = {text for group in old for text in group["facts"].values()}
    past_questions = {q["prompt"] for group in old for q in group["queries"]}
    unique = (("id", set()), ("subject", subjects), ("text", past_text), ("question", past_questions))
    for key, seen in unique:
        for row in rows:
            value = row[key]
            if value in seen:
                raise ValueError(f"Duplicate or historical {key}")
            seen.add(value)
    if any(row["gold"] not in row["candidates"] or len(set(row["candidates"])) != 4 for row in rows):
        raise ValueError("Invalid candidate answers")
