"""Opt-in native retrieval over isolated working copies of Full-State Cells."""
from contextlib import nullcontext
from dataclasses import dataclass
import math
import time
from types import SimpleNamespace

import torch

from .query import SELECTIVE, SharedNorm, new_query_cache
from .selection import ranking

METHODS = ("shared_norm", "recurrent_continuation", "conditioned_shared", "joint_rerank")
PROBE = " Related memory:"


@dataclass(frozen=True)
class NativeRetrieval:
    """Bounded experimental reader. Callers provide only a natural-language prompt."""

    method: str = "shared_norm"
    max_hops: int = 1
    max_cells: int = 5
    max_query_compute: int = 4096
    min_second_hop_margin: float | None = None

    def __post_init__(self):
        if self.method not in METHODS or type(self.max_hops) is not int or not 1 <= self.max_hops <= 2:
            raise ValueError("Choose a supported native retrieval method and one or two hops")
        if self.method == "shared_norm" and self.max_hops != 1:
            raise ValueError("Shared Norm selects the first hop only")
        if any(type(v) is not int or v < 1 for v in (self.max_cells, self.max_query_compute)):
            raise ValueError("Cell and token-read limits must be positive integers")
        margin = self.min_second_hop_margin
        if margin is not None and (type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0):
            raise ValueError("Second-hop margin must be finite and nonnegative")


class TokenReads:
    def __init__(self, limit):
        self.limit = limit
        self.used = 0
        self.cache_peak_bytes = 0

    def consume(self, tokens, caches):
        cost = len(tokens) * len(caches)
        if self.used + cost > self.limit:
            raise ValueError("Native retrieval exceeds its token-read budget")
        self.used += cost


def _tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(_tensor_bytes(tensor) for tensor in value.values())
    if isinstance(value, (tuple, list)):
        return sum(map(_tensor_bytes, value))
    return 0


def _step(reader, tokens, caches, budget, *, layer_context=None, score=True):
    budget.consume(tokens, caches)
    norms = [SharedNorm() for _ in caches] if score else None
    observer = None
    if score:
        observer = lambda slot, value: norms[slot].shared_norm(value)
    diagnostics = SimpleNamespace(shared_norm_by_cell=observer, timing=True, removed_unit=None,
                                  layer_context=layer_context, measure=lambda *_: nullcontext())
    hidden = reader.step(tokens, caches, SELECTIVE, diagnostics=diagnostics, preview=True)
    budget.cache_peak_bytes = max(budget.cache_peak_bytes, sum(
        _tensor_bytes(cache.to_legacy_cache()) for cache in caches))
    if not bool(torch.isfinite(hidden).all()):
        raise FloatingPointError("Nonfinite hidden state during native retrieval")
    return [norm.score() for norm in norms] if score else []


def _read(runtime, reader, tokens, ids, budget, *, layer_context=None):
    caches = [new_query_cache(runtime, reader, cell) for cell in ids]
    return dict(zip(ids, _step(reader, tokens, caches, budget, layer_context=layer_context), strict=True))


@torch.inference_mode()
def retrieve(runtime, reader, tokens, candidates, config):
    if not isinstance(config, NativeRetrieval) or not runtime._mvp:
        raise ValueError("Native retrieval needs a NativeRetrieval policy and MiniCells.load")
    if len(candidates) > config.max_cells or not 1 <= len(tokens) <= 64:
        raise ValueError("Native retrieval requires a prompt of up to 64 tokens and a bounded Cell set")
    active = sorted(cell for cell in candidates if runtime.cells._get(cell)["tokens_written"])
    budget = TokenReads(config.max_query_compute)
    started = time.perf_counter()
    first_scores = _read(runtime, reader, tokens, active, budget) if active else {}
    ranked = ranking(first_scores)
    first_seconds = time.perf_counter() - started
    selected, second_scores = ranked[:1], {}
    started = time.perf_counter()
    if config.max_hops == 2 and len(ranked) > 1:
        entry, *remaining = ranked
        remaining.sort()
        if config.method == "recurrent_continuation":
            working = new_query_cache(runtime, reader, entry)
            _step(reader, tokens, [working], budget, score=False)
            probe = runtime._backbone.tokenizer.encode(PROBE, add_special_tokens=False)
            if not 1 <= len(probe) <= 64:
                raise ValueError("Invalid continuation probe length")
            # The entry alone carries the query's updated recurrence into the next shared trajectory.
            order = sorted(ranked)
            caches = [working if cell == entry else new_query_cache(runtime, reader, cell) for cell in order]
            all_scores = dict(zip(order, _step(reader, probe, caches, budget), strict=True))
            second_scores = {cell: all_scores[cell] for cell in remaining}
        elif config.method == "conditioned_shared":
            conditioned = {}

            def capture(layer, hidden):
                conditioned[layer] = hidden.detach().clone()
                return hidden

            def mix(layer, hidden):
                return torch.lerp(hidden.float(), conditioned[layer].float(), .5).to(hidden)

            _step(reader, tokens, [new_query_cache(runtime, reader, entry)], budget,
                  layer_context=capture, score=False)
            second_scores = _read(runtime, reader, tokens, remaining, budget, layer_context=mix)
        elif config.method == "joint_rerank":
            for cell in remaining:
                pair = _read(runtime, reader, tokens, sorted((entry, cell)), budget)
                second_scores[cell] = pair[cell] - first_scores[cell]
    second_ranking = ranking(second_scores)
    margin = (second_scores[second_ranking[0]] - second_scores[second_ranking[1]]
              if len(second_ranking) >= 2 else None)
    threshold = config.min_second_hop_margin
    if threshold is None or (margin is not None and margin >= threshold):
        selected.extend(second_ranking[:1])
    return dict(method=config.method, selected_cells=selected, first_hop_scores=first_scores,
                first_hop_ranking=ranked, second_hop_scores=second_scores, second_hop_ranking=second_ranking, second_hop_margin=margin,
                hop_count=len(selected), token_reads=budget.used, working_cache_peak_bytes=budget.cache_peak_bytes,
                first_hop_seconds=first_seconds,
                second_hop_seconds=time.perf_counter() - started if second_scores else 0.0)
