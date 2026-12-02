"""Deterministic MCE001 fact banks and balanced paired question panels."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

from natural_answer_generalization_003_fixture import KINDS, RECORDS, jsonl_bytes

VERSION = "mce001-fixture-v1"
SEEDS = {"fast": 1341311, "full": 1341331}
FIXTURES = Path(__file__).with_name("fixtures")


def generate(mode):
    rng = random.Random(SEEDS[mode])
    rows, facts = [], []
    n = 8 if mode == "fast" else 12
    for side, cell in enumerate(("cell-a", "cell-b")):
        for j in range(n):
            typ = tuple(RECORDS)[(j + side) % len(RECORDS)]
            choices, text, qs = RECORDS[typ]
            choices = list(choices)
            rng.shuffle(choices)
            gold, foil = choices[:2]
            stem = ("Mirena", "Elowen", "Saskia", "Odette")[j % 4]
            surname = (("Muir", "Voss", "Pike"), ("Drake", "Chase", "Snow"))[side][j // 4]
            subject = stem + " " + surname + (" Vale" if mode == "fast" else " Ford")
            fact = f"{mode}-{side}-{j:02}"
            original = text.format(subject=subject, gold=gold, foil=foil)
            facts.append(dict(fact_id=fact, target_cell=cell, text=original))
            for k, kind in enumerate(KINDS):
                if mode == "fast" and (j + side) % 4 != k:
                    continue
                # Rotate one omitted phrasing over 12 distinct facts outside the dual subset.
                omitted = (((0, 6), (0, 7), (1, 6)), ((0, 8), (1, 7), (1, 8)),
                           ((0, 9), (0, 10), (1, 9)), ((0, 11), (1, 10), (1, 11)))
                if mode == "full" and (side, j) in omitted[k]:
                    continue
                key = f"mce001-{fact}-{kind}"
                subset = mode == "fast" or (0 if k < 2 else 3) <= j < (6 if k < 2 else 9)
                rows.append(dict(id=key, group=fact, fact_id=fact, seed=SEEDS[mode], kind=kind,
                                 target_cell=cell, original_text=original, text=original,
                                 question=qs[k].format(subject=subject), gold=gold, aliases=[],
                                 candidates=choices, answer_type=typ,
                                 dual=subset, restore=(j < 4 if mode == "fast" else subset)))
    rows.sort(key=lambda r: r["id"])
    # The FULL plan holds out exactly 3 phrasings per category across the two banks.
    assert Counter(r["kind"] for r in rows) == dict.fromkeys(KINDS, 4 if mode == "fast" else 21)
    assert Counter(r["kind"] for r in rows if r["dual"]) == dict.fromkeys(KINDS, 4 if mode == "fast" else 12)
    assert Counter(r["target_cell"] for r in rows if r["dual"]) == dict.fromkeys(("cell-a", "cell-b"), 8 if mode == "fast" else 24)
    assert Counter(r["kind"] for r in rows if r["restore"]) == dict.fromkeys(KINDS, 2 if mode == "fast" else 12)
    assert len({r["question"] for r in rows}) == len(rows)
    return rows, facts


def documents(facts):
    return {
        "single": "\n\n".join(f["text"] for f in facts),
        **{cell: "\n\n".join(f["text"] for f in facts if f["target_cell"] == cell)
           for cell in ("cell-a", "cell-b")},
    }


def freeze(mode):
    rows, facts = generate(mode)
    data = jsonl_bytes(rows)
    manifest = dict(version=VERSION, seed=SEEDS[mode], mode=mode, questions=len(rows), facts=len(facts),
                    dataset_sha256=sha256(data).hexdigest(),
                    document_sha256={k: sha256(v.encode()).hexdigest() for k, v in documents(facts).items()})
    return rows, facts, manifest, data


def load(mode):
    rows, facts, manifest, data = freeze(mode)
    if data != (FIXTURES / f"{mode}.jsonl").read_bytes() or manifest != json.loads(
            (FIXTURES / f"{mode}-manifest.json").read_bytes()):
        raise RuntimeError("Frozen MCE001 fixture or its manifest changed")
    return rows, facts, manifest


if __name__ == "__main__":
    FIXTURES.mkdir()
    for mode in SEEDS:
        _, _, manifest, data = freeze(mode)
        (FIXTURES / f"{mode}.jsonl").write_bytes(data)
        (FIXTURES / f"{mode}-manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
