"""Freeze the disjoint NAG003 FAST and already-frozen FULL panels."""
from pathlib import Path
import random
import re

from natural_answer_generalization_003_fixture import (
    KINDS, RESTART_SEED, jsonl_bytes, load_frozen, restart_ids,
)

FAST_SEED = 1341217
FAST_PATH = Path(__file__).with_name("nag003-fixtures") / "fast-v1.jsonl"


def generate_fast(full):
    rng = random.Random(FAST_SEED)
    rows = []
    for kind in KINDS:
        pool = [case for case in full if case["kind"] == kind]
        for rank, case in enumerate(rng.sample(pool, 8)):
            subject = f"Linnea {('Wren', 'Crow', 'Finch', 'Lark')[KINDS.index(kind)]}{chr(65 + rank)}"
            choices = list(case["candidates"])
            labels = rng.sample(choices, len(choices))
            replace = dict(zip(choices, labels, strict=True))
            pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(choices, key=len, reverse=True))) + r")(?!\w)")
            key = f"nag003-fast-v1-{kind}-{rank:02}"
            rows.append(dict(case, id=key, group=key, seed=FAST_SEED, subject=subject,
                             text=pattern.sub(lambda m: replace[m[0]], case["text"]).replace(case["subject"], subject),
                             question=case["question"].replace(case["subject"], subject),
                             gold=replace[case["gold"]], candidates=labels))
    return rows


def panels(mode):
    source, _ = load_frozen()
    full = source["independent_holdout"]
    fast = generate_fast(full)
    if any({r[key] for r in fast} & {r[key] for r in full} for key in ("id", "subject", "question", "text")):
        raise ValueError("FAST overlaps the FULL fixture")
    if FAST_PATH.read_bytes() != jsonl_bytes(fast):
        raise ValueError("FAST fixture differs from its committed bytes")
    if mode == "full":
        return full, set(restart_ids(full))
    rng = random.Random(RESTART_SEED)
    return fast, {case["id"] for kind in KINDS for case in rng.sample(
        [row for row in fast if row["kind"] == kind], 2)}


if __name__ == "__main__":
    source, _ = load_frozen()
    with FAST_PATH.open("xb") as stream:
        stream.write(jsonl_bytes(generate_fast(source["independent_holdout"])))
