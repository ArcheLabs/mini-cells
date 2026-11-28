"""Independent Cell scoring followed by a fresh selective generation pass."""
from contextlib import contextmanager, nullcontext
from uuid import uuid4
import math
import time

import torch

from .generation import generate
from .multicell_fusion import FusionConfig, FusionReader
from .sdk import QueryResult
from .residual_diagnostic import RoutedResidualNorm
from .selection import ranking as rank_cells

SELECTIVE = FusionConfig("hierarchical_equal")


class SharedNorm:
    timing = True
    removed_unit = None

    def __init__(self):
        self.values = []

    def measure(self, *_):
        return nullcontext()

    def shared_norm(self, output):
        # Average L2 norms over head/token/layer as in the residual experiment.
        self.values.append(output.float().norm(dim=-1).mean())

    def score(self):
        value = float(torch.stack(self.values).mean())
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite Shared Read Output Norm")
        return value


def new_query_cache(runtime, reader, cell):
    state = runtime.cells._state(cell)
    if runtime._mvp:
        return state.restore(runtime._backbone, conv=False, cursor=False)
    return reader.start([state])[0]


@torch.inference_mode()
def score_cells(runtime, reader, tokens, candidates, probe=None, *, residual_scores=None):
    phase = probe.phase if probe else lambda *_: nullcontext()
    scores = {}
    for cell in candidates:
        if not runtime._mvp and not runtime.cells._get(cell)["tokens_written"]:
            continue
        trace = SharedNorm()
        with phase("cell_load", cell):
            caches = [new_query_cache(runtime, reader, cell)]
        total, residual_total = 0.0, 0.0
        for start in range(0, len(tokens), 64):
            chunk = tokens[start:start + 64]
            trace.values.clear()
            with phase("independent_read", cell):
                if runtime._preview:
                    if residual_scores is None:
                        runtime._backbone.step(chunk, caches, [1.0], shared_observer=trace.shared_norm)
                    else:
                        sidecar = RoutedResidualNorm()
                        runtime._backbone.step(chunk, caches, [1.0], shared_observer=trace.shared_norm,
                                               routed_observer=sidecar.observe)
                        residual_total += len(chunk) * sidecar.score()
                else:
                    reader.step(chunk, caches, SELECTIVE, diagnostics=trace)
            with phase("norm_reduce", cell):
                total += len(chunk) * trace.score()
        scores[cell] = total / len(tokens)
        if residual_scores is not None:
            residual_scores[cell] = residual_total / len(tokens)
        if probe:
            probe.cache(caches)
        del caches
    return scores


def select_cells(runtime, scores):
    ranking = rank_cells(scores)
    selected = [cell for cell in ranking if runtime._threshold is None
                or scores[cell] >= runtime._threshold][:runtime._top_k]
    return ranking, selected


def resolve_selection(runtime, reader, tokens, mode, candidates, weights=None, probe=None, *,
                      residual_scores=None):
    phase = probe.phase if probe else lambda *_: nullcontext()
    scores, fallback, ranking = {}, None, []
    scoring_started = time.perf_counter()
    if mode == "auto":
        with phase("scoring"):
            if residual_scores is None:
                scores = score_cells(runtime, reader, tokens, candidates, probe)
            else:
                scores = score_cells(runtime, reader, tokens, candidates, probe, residual_scores=residual_scores)
    scoring = time.perf_counter() - scoring_started

    selection_started = time.perf_counter()
    if mode == "auto":
        with phase("selector"):
            if runtime._mvp:
                eligible = {key: value for key, value in scores.items()
                            if runtime.cells._get(key)["tokens_written"]}
                ranking, selected = select_cells(runtime, eligible)
                if runtime._selector_status != "calibrated" and candidates:
                    selected = []
                    fallback = runtime._selector_status
                ranking = rank_cells(scores)
            else:
                ranking, selected = select_cells(runtime, scores)
        if not selected and fallback is None:
            fallback = "no_match" if candidates else "no_registered_cells"
    else:
        selected = list(candidates)
        if weights is not None and candidates:
            if any(type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0
                   for weight in weights):
                raise ValueError("Invalid manual fusion weights")
            try:
                total = math.fsum(weights) if runtime._mvp else sum(weights)
            except OverflowError as exc:
                raise ValueError("Invalid manual fusion weights") from exc
            if (len(weights) != len(candidates) or not math.isfinite(total) or total <= 0
                    or any(not math.isfinite(weight) or weight < 0 for weight in weights)):
                raise ValueError("Invalid manual fusion weights")
            selected = [cell for cell, weight in zip(candidates, weights, strict=True) if weight > 0]
            weights = [weight / total for weight in weights if weight > 0]
        if not selected:
            fallback = "explicit_no_cells"
    selection = time.perf_counter() - selection_started

    return selected, scores, ranking, fallback, weights, scoring, selection


class FusionTiming:
    """Time native attention reads and output mixing without per-layer synchronization."""

    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"
        self.events = []
        self.cpu_seconds = 0.0

    @contextmanager
    def measure(self):
        if self.cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                yield
            finally:
                end.record()
                self.events.append((start, end))
        else:
            start = time.perf_counter()
            try:
                yield
            finally:
                self.cpu_seconds += time.perf_counter() - start

    def seconds(self):
        return self.cpu_seconds + sum(start.elapsed_time(end) for start, end in self.events) / 1000.0


def working_step(runtime, reader, selected, weights=None, probe=None, *, timing=None):
    backbone = runtime._backbone
    phase = probe.phase if probe else lambda *_: nullcontext()
    with phase("selected_cell_load"):
        if runtime._mvp and selected:
            fused_order = sorted(selected)
            caches = [new_query_cache(runtime, reader, cell) for cell in fused_order]
            provided = (dict(zip(selected, weights, strict=True)) if weights is not None
                        else dict.fromkeys(selected, 1 / len(selected)))
            normalized = [provided[cell] for cell in fused_order]
        else:
            caches = (reader.start(runtime.cells._state(cell) for cell in selected)
                      if selected else [backbone.stream({})])
    if probe:
        probe.executed = list(selected)
    if runtime._mvp and selected:
        def step(ids):
            if timing is not None and len(caches) > 1:
                return backbone.step(ids, caches, normalized, fusion_measure=timing.measure)
            return backbone.step(ids, caches, normalized)
    elif selected and weights is None and not runtime._preview:
        def step(ids):
            with phase("fusion_forward"):
                return reader.step(ids, caches, SELECTIVE)
    else:
        def step(ids):
            return backbone.step(ids, caches, weights if selected and weights is not None else [1.0])
    return step, caches


@torch.inference_mode()
def run_query(runtime, prompt, cells, max_new_tokens, temperature, weights=None, *, token_ids=None,
              probe=None, diagnostic_residual=False):
    started = time.perf_counter()
    phase = probe.phase if probe else lambda *_: nullcontext()
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Query prompt must be nonempty text")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
        raise ValueError("max_new_tokens must be between 1 and 512")
    if not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    mode, candidates = runtime._candidate_ids(cells)
    backbone = runtime._backbone
    tokens = (backbone.tokenizer.encode(f"Question: {prompt}\nAnswer:", add_special_tokens=False)
              if token_ids is None else token_ids)
    if not tokens or len(tokens) + max_new_tokens > 2048:
        raise ValueError("Query and generation must fit within 2048 tokens")
    reader = FusionReader(backbone)
    cuda = torch.device(backbone.device).type == "cuda"
    if cuda:
        baseline_gpu = torch.cuda.memory_allocated(backbone.device)
        torch.cuda.reset_peak_memory_stats(backbone.device)
    else:
        baseline_gpu = None

    mvp = runtime._mvp
    if diagnostic_residual and (not mvp or mode != "auto"):
        raise ValueError("Routed residual diagnostics require the MVP Read All pass")
    residual_scores = {} if diagnostic_residual else None
    # An exclusive registry operation pins these revisions across both passes.
    snapshots = {cell: runtime.cells._get(cell)["revision"] for cell in candidates} if mvp else {}
    if mvp:
        paths = [runtime.cells._store.path(cell) for cell in candidates]

        def identity(path):
            stat = path.stat()
            return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

        before = {path: identity(path) for path in paths}
    selected, scores, ranking, fallback, weights, scoring, selection = resolve_selection(
        runtime, reader, tokens, mode, candidates, weights, probe, residual_scores=residual_scores)
    timing = FusionTiming(backbone.device) if mvp else None

    generation_started = time.perf_counter()
    if probe:
        probe.selected = list(selected)
    step, caches = working_step(runtime, reader, selected, weights, probe, timing=timing)
    # Keep the same working caches across chunks and generation. The prefill path
    # handles queries longer than T4's recurrent limit without using Chunk kernels.
    final_start = ((len(tokens) - 1) // 64) * 64
    with phase("prefill"):
        for i in range(0, final_start, 64):
            step(tokens[i:i + 64])
        hidden = step(tokens[final_start:]) if probe else None
    tail = tokens[final_start:]
    with phase("generation"):
        if probe:
            def decode(ids):
                nonlocal hidden
                if hidden is not None:
                    result, hidden = hidden, None
                    return result
                return step(ids)
            text, answer = generate(backbone, tail, decode, max_new_tokens, temperature,
                                    stop_on_eos=probe.stop_on_eos, observe=probe.logits)
            probe.tokens = answer
            probe.cache(caches)
        else:
            text, answer = generate(backbone, tail, step, max_new_tokens, temperature, finite_check=mvp)
    generation = time.perf_counter() - generation_started
    peak = torch.cuda.max_memory_allocated(backbone.device) if cuda else None
    diagnostics = dict(scoring_seconds=scoring, selection_seconds=selection,
                       fusion_and_generation_seconds=generation, peak_gpu_bytes=peak,
                       selection_top_k=runtime._top_k, selection_threshold=runtime._threshold,
                       ranked_cell_ids=ranking, selection_experimental=mode == "auto",
                       fusion_mode=("native" if runtime._preview or not selected
                                    else SELECTIVE.mode if weights is None else "legacy_weighted"),
                       unscored_cell_ids=[cell for cell in candidates if cell not in scores]
                       if mode == "auto" else [])
    if mvp:
        if any(identity(path) != stamp for path, stamp in before.items()):
            raise RuntimeError("Persistent Cell revision changed during a read-only query")
        normalized = (dict(zip(selected, weights, strict=True)) if weights is not None and selected
                      else dict.fromkeys(selected, 1 / len(selected)) if selected else {})
        diagnostics.update(
            query_id=str(uuid4()), query_token_count=len(tokens), active_cell_count=len(runtime.cells._registry),
            read_cell_count=len(set(scores) | set(selected)), selected_cell_count=len(selected),
            cell_revisions=snapshots, selection_status=runtime._selector_status if mode == "auto" else "explicit",
            selection_reason=fallback or ("threshold_passed" if mode == "auto" else "explicit_selection"),
            scoring_method="shared_read_output_norm", fusion_weights=normalized,
            no_match=fallback in ("no_match", "no_registered_cells"), fallback_reason=fallback,
            fusion_mode=("normalized_weighted" if weights is not None else "normalized_equal")
            if len(selected) > 1 else "native" if selected else "backbone_only",
            fusion_execution_order=sorted(selected),
            working_peak_gpu_bytes=peak - baseline_gpu if cuda else None,
            fusion_seconds=timing.seconds(), generation_seconds=generation,
            total_seconds=time.perf_counter() - started, state_mutation_detected=False, numerical_warnings=[],
        )
        if diagnostic_residual:
            diagnostics["routed_relative_residual_norm"] = residual_scores
    return QueryResult(text, mode, candidates, selected, scores, fallback,
                       time.perf_counter() - started, len(answer), diagnostics)
