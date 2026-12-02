"""Pinned model and tokenizer pairs supported by the native runtime."""
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path

from .model_assets import ASSETS_13B, MODEL_13B, REVISION_13B

MODEL = "linear-moe-hub/MoM-Gated-Deltanet-340M"
REVISION = "f4081422ea2cf01b1b5d646cac05cad62a5d5438"
TOKENIZER = "fla-hub/gla-1.3B-100B"
TOKENIZER_REV = "46b15820a4df269e99aed9d709e017677c15d24b"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    revision: str
    tokenizer: str
    tokenizer_revision: str
    hidden_size: int
    checkpoint_files: tuple[str, ...]
    tokenizer_in_snapshot: bool = False


MODELS = {
    MODEL: ModelSpec(MODEL, REVISION, TOKENIZER, TOKENIZER_REV, 1024,
                     ("config.json", "model.safetensors")),
    MODEL_13B: ModelSpec(MODEL_13B, REVISION_13B, MODEL_13B, REVISION_13B, 2048,
                         tuple(ASSETS_13B), tokenizer_in_snapshot=True),
}
MODEL_BY_REVISION = {spec.revision: spec for spec in MODELS.values()}


def snapshot_model(snapshot):
    path = Path(snapshot)
    spec = MODEL_BY_REVISION.get(path.name)
    if spec is None or not path.is_dir():
        raise ValueError("Use a registered MoM model ID or its pinned snapshot directory.")
    return spec


def load_tokenizer(spec, snapshot):
    if spec.tokenizer_in_snapshot:
        # The published fast tokenizer contains its normalization and BOS template.
        # AutoTokenizer's Llama wrapper requests a missing SentencePiece model.
        import json
        from transformers import PreTrainedTokenizerFast

        special = json.loads((snapshot / "special_tokens_map.json").read_text(encoding="utf-8"))
        return PreTrainedTokenizerFast(
            tokenizer_file=str(snapshot / "tokenizer.json"),
            **{name: value["content"] if isinstance(value, dict) else value
               for name, value in special.items()},
            clean_up_tokenization_spaces=False,
        )
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(snapshot, local_files_only=True)


# Git blob IDs and LFS SHA-256 values from the immutable Hub trees.
_MODEL_340M_CONFIG = "023f1d62a23ce4786bd5e1942f0debc9e9ab863c"
_MODEL_340M_GENERATION = "064a29cd454621d6839bc137e4626b1f93934ad8"
_MODEL_340M_WEIGHTS = "9ef6a2fff60772d3cbdf000904f0ab08b794217f5d7ac9a80e9fb7e00bb729c5"
_TOKENIZER_340M = {
    "config.json": "0ae69db2b97cc86ed3910c7882e3ca889eb3e306",
    "generation_config.json": "0fec0bb3fa80fe75fdaa46887ccbda0dc62d992e",
    "special_tokens_map.json": "451134b2ddc2e78555d1e857518c54b4bdc2e87d",
    "tokenizer.json": "d19685ec6b8c2874c6665490c8441980e21de90d",
    "tokenizer_config.json": "81730cd96b4768bd1a77a4bd8269c72ea708870b",
    "tokenizer.model": "dadfd56d766715c61d2ef780a525ab43b8e6da4de6865bda3d95fdef5e134055",
}


def validate_340m_snapshot(snapshot, tokenizer):
    from .backend import sha

    def validate(path, expected):
        if len(expected) == 40:
            data = path.read_bytes()
            actual = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        else:
            actual = sha(path)
        if actual != expected:
            raise ValueError(f"Pinned snapshot file checksum differs: {path.name}")

    if snapshot.name != REVISION or tokenizer.name != TOKENIZER_REV:
        raise ValueError("Use the pinned 340M model and tokenizer snapshot directories")
    files = {file.name for file in snapshot.iterdir()}
    if files - {"config.json", "model.safetensors", "generation_config.json"}:
        raise ValueError("340M model snapshot contains files outside its pinned asset manifest")
    if "generation_config.json" in files:
        validate(snapshot / "generation_config.json", _MODEL_340M_GENERATION)
    if {file.name for file in tokenizer.iterdir()} != _TOKENIZER_340M.keys():
        raise ValueError("340M tokenizer snapshot must contain only its pinned files")
    validate(snapshot / "config.json", _MODEL_340M_CONFIG)
    validate(snapshot / "model.safetensors", _MODEL_340M_WEIGHTS)
    for name, digest in _TOKENIZER_340M.items():
        validate(tokenizer / name, digest)
