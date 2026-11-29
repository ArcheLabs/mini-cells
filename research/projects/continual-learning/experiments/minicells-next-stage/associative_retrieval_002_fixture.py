"""Frozen generator for the two independent associative retrieval holdouts."""
from collections import Counter
from hashlib import sha256
import json
import random
import re

GENERATOR_VERSION = "ar002-v1"
LABELS = tuple("ABCDE")
SEEDS = {"A": (804271, 804287, 804313), "B": (804329, 804337, 804357)}
PER_SEED = {"A": 20, "B": 10}
COLORS = ("brown", "gold", "gray", "navy", "purple", "silver")
HISTORICAL_COLORS = frozenset(("red", "green", "blue", "yellow", "black", "white", "pink", "orange"))
OPAQUE = "23456789abcdefghijkmnpqrstuvwxyz"
ENTITY = re.compile(r"\b\w+(?:-\w+)+\b")
FROZEN_HASHES = {
    "A_fixture_sha256": "24ac3e49db99e82348d61d95b0600711bd962900ae430de62029cb569fc27cb2",
    "B_fixture_sha256": "a857cdf52e1814dca505b5d77ad6bb45dea18a117c1663849dcc4eb1379a70bf",
    "annotations_sha256": "06d5ad79b1290437dfb87f6179c61d45f77ab0eb7af580f376657afd491ccffa",
}


class DatasetInvalid(ValueError):
    pass


def canonical_hash(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def entities(dataset_class, seed, position):
    rng = random.Random(f"{GENERATOR_VERSION}:{seed}:{position}:ids")
    if dataset_class == "A":
        return [f"Orison-{seed}-{position:02d}-{suffix}" for suffix in rng.sample(
            ("J17", "L23", "P38", "V42"), k=4)]
    return ["-".join("".join(rng.choice(OPAQUE) for _ in range(3)) for _ in range(3)) for _ in range(4)]


def generate():
    datasets, annotations = {}, {}
    for dataset_class, seeds in SEEDS.items():
        groups = []
        for seed in seeds:
            for position in range(PER_SEED[dataset_class]):
                group_id = f"AR002-{dataset_class}-{seed}-{position:02d}"
                subject, peer, key, foil_key = entities(dataset_class, seed, position)
                rng = random.Random(f"{GENERATOR_VERSION}:{seed}:{position}:colors")
                marker, answer, foil_marker, foil_answer = rng.sample(COLORS, k=4)
                facts = (
                    f"Field station {subject} uses relay {key}. Its inspection stripe is {marker}.",
                    f"Relay {key} emits a {answer} signal in the morning report.",
                    f"Field station {peer} uses relay {foil_key}. Its inspection stripe is {foil_marker}.",
                    f"Relay {foil_key} emits a {foil_answer} signal in the morning report.",
                    f"Field station {subject} has a {foil_marker} service tag on the spare battery.",
                )
                labels = list(LABELS)
                random.Random(f"{GENERATOR_VERSION}:{seed}:{position}:labels").shuffle(labels)
                write_order = list(LABELS)
                random.Random(f"{GENERATOR_VERSION}:{seed}:{position}:writes").shuffle(write_order)
                prompts = (
                    f"What color is the inspection stripe at field station {subject}? Give the color only.",
                    f"Find the relay used by field station {subject}. What signal color does it emit in the morning report?",
                )
                options = sorted((marker, answer, foil_marker, foil_answer))
                queries = [dict(query_id=f"{group_id}-Q{number}", prompt=prompt, candidates=options)
                           for number, prompt in enumerate(prompts)]
                groups.append(dict(group_id=group_id, dataset_class=dataset_class, seed=seed, facts=dict(zip(labels, facts, strict=True)),
                                   write_order=write_order, queries=queries))
                for query, kind, second, expected_key, gold in zip(
                        queries, ("single", "dual"), (None, labels[1]), (None, key), (marker, answer), strict=True):
                    annotations[query["query_id"]] = dict(query_type=kind, expected_first=labels[0],
                                                         expected_second=second,
                                                         gold_cell_set=sorted([labels[0], second] if second else [labels[0]]),
                                                         gold_association_key=expected_key, gold_answer=gold)
        datasets[dataset_class] = groups
    return datasets, annotations


def fixture_hashes(datasets, annotations):
    return {**{f"{key}_fixture_sha256": canonical_hash(rows) for key, rows in datasets.items()},
            "annotations_sha256": canonical_hash(annotations)}


def audit(datasets, annotations, historical, *, expected_hashes=None):
    expected_hashes = FROZEN_HASHES if expected_hashes is None else expected_hashes
    if fixture_hashes(datasets, annotations) != expected_hashes:
        raise DatasetInvalid("Frozen fixture or annotation digest mismatch")
    if set(datasets) != set(SEEDS) or set(COLORS) & HISTORICAL_COLORS:
        raise DatasetInvalid("Unexpected class or historical candidate vocabulary")
    historical_rows = [group for groups in historical.values() for group in groups]
    old_facts = {fact for group in historical_rows for fact in group["facts"].values()}
    old_entities = {entity for fact in old_facts for entity in ENTITY.findall(fact)}
    old_seeds = {group["seed"] for group in historical_rows}
    entities_seen, facts_seen, query_ids, group_ids = set(), set(), set(), set()
    for dataset_class, groups in datasets.items():
        if Counter(g["seed"] for g in groups) != dict.fromkeys(SEEDS[dataset_class], PER_SEED[dataset_class]):
            raise DatasetInvalid("Frozen group counts or seeds differ")
        role_labels, answer_labels, write_orders = set(), set(), set()
        for group in groups:
            if set(group) != {"group_id", "dataset_class", "seed", "facts", "queries", "write_order"}:
                raise DatasetInvalid("Runtime group schema contains unexpected fields")
            if group["dataset_class"] != dataset_class or group["seed"] in old_seeds or group["group_id"] in group_ids:
                raise DatasetInvalid("Repeated historical seed, group or mismatched class")
            group_ids.add(group["group_id"])
            facts = set(group["facts"].values())
            group_ids_used = {entity for fact in facts for entity in ENTITY.findall(fact)}
            if (len(facts) != 5 or facts & (old_facts | facts_seen) or len(group_ids_used) != 4
                    or group_ids_used & (old_entities | entities_seen)):
                raise DatasetInvalid("Repeated or incomplete facts, entities or association keys")
            facts_seen.update(facts)
            entities_seen.update(group_ids_used)
            if (set(group["facts"]) != set(LABELS) or sorted(group["write_order"]) != list(LABELS)
                    or len(group["queries"]) != 2):
                raise DatasetInvalid("Expected five labelled facts and two queries")
            write_orders.add(tuple(group["write_order"]))
            kinds = set()
            for query in group["queries"]:
                if set(query) != {"query_id", "prompt", "candidates"} or query["query_id"] in query_ids:
                    raise DatasetInvalid("Unexpected runtime query fields or repeated query")
                query_ids.add(query["query_id"])
                ann = annotations.get(query["query_id"])
                if ann is None:
                    raise DatasetInvalid("Missing scoring annotations")
                candidates = set(query["candidates"])
                if (len(query["candidates"]) != 4 or len(candidates) != 4 or not candidates <= set(COLORS)
                        or ann["gold_answer"] not in candidates):
                    raise DatasetInvalid("Candidate vocabulary or gold coverage mismatch")
                kinds.add(ann["query_type"])
                if ann["query_type"] == "dual":
                    role_labels.add((ann["expected_first"], ann["expected_second"]))
                    answer_labels.add((ann["gold_answer"], ann["expected_second"]))
            if kinds != {"single", "dual"}:
                raise DatasetInvalid("Each group must pair a single and a dual query")
        if (any({pair[i] for pair in role_labels} != set(LABELS) for i in (0, 1))
                or any(len({label for answer, label in answer_labels if answer == color}) < 2 for color in COLORS)
                or len(write_orders) < 2):
            raise DatasetInvalid("Cell roles, answers or write order are confounded")
    if query_ids != set(annotations):
        raise DatasetInvalid("The runtime and annotation query IDs differ")
    return dict(generator_version=GENERATOR_VERSION, seeds=SEEDS, groups_per_seed=PER_SEED,
                fixture_hashes=expected_hashes, checked_historical_hashes={
                    name: canonical_hash(groups) for name, groups in historical.items()
                }, unique_entities_and_keys=len(entities_seen), unique_facts=len(facts_seen),
                unique_queries=len(query_ids), status="PASS")
