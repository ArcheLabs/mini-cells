"""Independent natural-language fact groups for the native memory experiment."""
import random

CELLS = tuple("ABCDE")
COLORS = ("brown", "gold", "gray", "navy", "purple", "silver")
SEEDS = {"training": (997013, 997019, 997021), "development": (997031, 997033, 997037),
         "holdout": (997039, 997043, 997051)}
PER_SEED = {"training": 4, "development": 6, "holdout": 10}
FIXTURE_HASHES = {
    "training": "1702ec687d321aef271b58f881bdd1268acd26813a36d0b19b4b3aab2b4b6b92",
    "development": "0f86f7234497c60cb084a94ee994b821c5e09b6e4f8722ecaa78c21913ce39cf",
    "holdout": "4dee646860940953932fe06f31ab1186b4047df45da32f44909e7f91d2de0a24"
}

# Each tuple supplies two related documents and two natural-language questions.
# Format families are split as a unit. The router sees only the resulting text and question.
FAMILIES = {
    "training": (
        ("organizer", "{person} started {project}. Her office files bear a {single} stamp.",
         "{project} distributed a {answer} handbook at its opening.",
         "What color is used on {person}'s office stamp?",
         "What color was the handbook for the venture that {person} started?"),
        ("coordinator", "{person} handles bookings for {project}. His badge is {single}.",
         "At {project}, the staff keeps the guest register in a {answer} folder.",
         "What color is {person}'s badge?",
         "What color is the guest register folder at the venue whose bookings {person} handles?"),
    ),
    "development": (
        ("passive", "Review of the {project} exhibition was entrusted to {person}. Her name tag is {single}.",
         "Among the exhibits at {project} was a {answer} lantern.",
         "Describe the color of the name tag worn by {person}.",
         "Which color lantern was shown at the exhibition that {person} reviewed?"),
        ("coreference", "{person} became the caretaker of {project} last spring. He signs receipts in {single} ink.",
         "Volunteers gathered at {project} every Friday. They drank from {answer} mugs.",
         "In which color does {person} sign the receipts?",
         "Think of the place {person} looks after. What color are the volunteers' mugs there?"),
        ("implicit", "{person} was chosen to record the meetings of {project}. The stationery she uses is {single}.",
         "Members of {project} vote by putting slips into a {answer} box.",
         "Give the color of {person}'s stationery.",
         "What color ballot box is used by the group whose meetings {person} records?"),
    ),
    "holdout": (
        ("inverted", "Oversight of {project} fell to {person}, who carried a {single} clipboard.",
         "{project} has a {answer} awning over the public entrance.",
         "Name the color of the clipboard carried by {person}.",
         "What shade is the awning at the place under {person}'s oversight?"),
        ("document_reference", "{person} rescued a collection named {project}. She marked her own tools {single}.",
         "The collection called {project} is now housed in a room with {answer} curtains.",
         "What color marks the tools belonging to {person}?",
         "In the room housing the collection saved by {person}, which color are the curtains?"),
        ("archived_conflict", "{person} gave the name {project} to a community archive. His notebook is {single}.",
         "The current catalog at {project} is {answer}. This is the edition used by new visitors.",
         "Which color is {person}'s notebook?",
         "What color catalog will a visitor use at the archive named by {person}?"),
    ),
}

PEOPLE = (("Mira", "Jonas"), ("Nadia", "Felix"), ("Rina", "Kian"), ("Leona", "Dorian"))
SURNAMES = ("Avell", "Brindle", "Celwen", "Darrow", "Esmere", "Fenwick", "Glyn", "Harlowe",
            "Irving", "Jorin", "Kell", "Lorne", "Marden", "Nerrel", "Orlan", "Penn",
            "Quill", "Rell", "Sorrell", "Tarin", "Ulwen", "Vespar", "Wren", "Yarrow", "Zenn")
ROOTS = ("Alder", "Birch", "Cedar", "Dale", "Elm", "Flint", "Grove", "Hazel", "Ivy", "Jade",
         "Knoll", "Lake", "Maple", "North", "Oak")


def fixture(split):
    result = []
    for i, seed in enumerate(SEEDS[split]):
        rng = random.Random(seed)
        stem = {"training": "Press", "development": "House", "holdout": "Gallery"}[split]
        for j in range(PER_SEED[split]):
            family, a, b, single, dual = FAMILIES[split][j % len(FAMILIES[split])]
            name = PEOPLE[(0 if split == "training" else 1 if split == "development" else 2)]
            index = i * PER_SEED[split] + j
            # Two-word names use split-scoped prefixes and a deterministic unique surname pair.
            person = f"{name[0]} {SURNAMES[index % len(SURNAMES)]} {ROOTS[index // len(SURNAMES)]}"
            peer = f"{name[1]} {SURNAMES[index % len(SURNAMES)]} {ROOTS[index // len(SURNAMES)]}"
            project = f"{ROOTS[index % len(ROOTS)]} {SURNAMES[index // len(ROOTS)]} {stem}"
            foil_project = f"{ROOTS[index % len(ROOTS)]} {SURNAMES[index // len(ROOTS)]} Annex {stem}"
            first_color, answer, foil_first, foil_answer = rng.sample(COLORS, 4)
            target = dict(person=person, project=project, single=first_color, answer=answer)
            foil = dict(person=peer, project=foil_project, single=foil_first, answer=foil_answer)
            distractor = (f"The old catalog at {project} was {foil_answer}. It is archived and no longer in circulation."
                          if family == "archived_conflict"
                          else f"{person} kept a {foil_first} umbrella near the entrance during bad weather.")
            labels = rng.sample(CELLS, len(CELLS))
            choices = sorted((first_color, answer, foil_first, foil_answer))
            result.append(dict(group=f"{split}-{seed}-{j:02}", family=family, seed=seed, entities=[person, peer, project, foil_project],
                               facts=dict(zip(labels, (a.format(**target), b.format(**target), a.format(**foil),
                                                       b.format(**foil), distractor), strict=True)),
                               write_order=rng.sample(CELLS, len(CELLS)),
                               queries=[dict(kind="single", prompt=single.format(**target), answers=choices,
                                             gold=first_color, first=labels[0], second=None),
                                        dict(kind="dual", prompt=dual.format(**target), answers=choices,
                                             gold=answer, first=labels[0], second=labels[1])]))
    return result


def audit(fixtures):
    for field in (
        lambda group: [group["group"]],
        lambda group: group["entities"],
        lambda group: group["facts"].values(),
        lambda group: [q["prompt"] for q in group["queries"]],
    ):
        used = set()
        for groups in fixtures.values():
            values = [value for g in groups for value in field(g)]
            if used.intersection(values) or len(set(values)) != len(values):
                raise ValueError("Natural-language fixture contains duplicate groups, entities, texts or prompts")
            used.update(values)
    families = [family[0] for split in FAMILIES.values() for family in split]
    if len(families) != len(set(families)):
        raise ValueError("Expression family crossed a split boundary")
