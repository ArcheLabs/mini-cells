"""Joint routed residual ranking followed by a fresh selective fusion pass."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from uuid import uuid4
import math
import time

import torch

from .errors import CellStateIncompleteError, GenerationError, InvalidCellSelectionError
from .full_state import FullState
from .generation import generate
from .multicell_fusion import FusionConfig, FusionReader
from .sdk import CandidateResult, QueryResult
from .residual_diagnostic import JointResidual
from .selection import SCORE, SHARED_SELECTOR, ranking as rank_cells, select_ranked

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
    if runtime._mvp or (runtime._public_sdk and isinstance(state, FullState)):
        return state.restore(runtime._backbone, conv=False, cursor=False)
    return reader.start([state])[0]


@torch.inference_mode()
def score_cells(runtime, reader, tokens, candidates, probe=None, *, shared_scores=None, audit=None, joint_residual=False):
    if runtime._mvp or joint_residual:
        if not candidates:
            return {}
        order = sorted(candidates)
        caches = [new_query_cache(runtime, reader, cell) for cell in order]
        residual_totals = dict.fromkeys(order, 0.0)
        for start in range(0, len(tokens), 64):
            chunk = tokens[start:start + 64]
            chunk_audit = [] if audit is not None else None
            trace = JointResidual(len(caches), audit=chunk_audit)
            diagnostics = SimpleNamespace(residual=trace, timing=True, removed_unit=None,
                                          measure=lambda *_: nullcontext())
            if shared_scores is not None:
                norms = [SharedNorm() for _ in caches]
                diagnostics.shared_norm_by_cell = lambda slot, output: norms[slot].shared_norm(output)
            output = reader.step(chunk, caches, SELECTIVE, diagnostics=diagnostics, preview=True)
            if not bool(torch.isfinite(output).all()):
                raise FloatingPointError("Nonfinite joint scoring hidden state")
            chunk_scores = trace.scores()
            if audit is not None:
                audit.append(dict(token_start=start, token_count=len(chunk), cell_order=order,
                                  layer_count=len(trace.layers), entries=chunk_audit))
            for slot, (cell, residual) in enumerate(zip(order, chunk_scores, strict=True)):
                residual_totals[cell] += len(chunk) * residual
                if shared_scores is not None:
                    shared_scores[cell] = shared_scores.get(cell, 0.0) + len(chunk) * norms[slot].score() / len(tokens)
        if probe:
            probe.cache(caches)
        return {cell: total / len(tokens) for cell, total in residual_totals.items()}

    phase = probe.phase if probe else lambda *_: nullcontext()
    scores = {}
    for cell in candidates:
        if not runtime.cells._get(cell)["tokens_written"]:
            continue
        trace = SharedNorm()
        with phase("cell_load", cell):
            caches = [new_query_cache(runtime, reader, cell)]
        total = 0.0
        for start in range(0, len(tokens), 64):
            chunk = tokens[start:start + 64]
            trace.values.clear()
            with phase("independent_read", cell):
                if runtime._preview:
                    runtime._backbone.step(chunk, caches, [1.0], shared_observer=trace.shared_norm)
                else:
                    reader.step(chunk, caches, SELECTIVE, diagnostics=trace)
            with phase("norm_reduce", cell):
                total += len(chunk) * trace.score()
        scores[cell] = total / len(tokens)
        if probe:
            probe.cache(caches)
    return scores



def score_joint_shared(runtime, reader, tokens, candidates):
    order = [cell for cell in candidates if runtime.cells._get(cell)["tokens_written"]]
    if not order:
        return {}
    caches = [new_query_cache(runtime, reader, cell) for cell in order]
    totals = dict.fromkeys(order, 0.0)
    for start in range(0, len(tokens), 64):
        chunk = tokens[start:start + 64]
        norms = [SharedNorm() for _ in caches]
        diagnostics = SimpleNamespace(timing=True, removed_unit=None,
                                      measure=lambda *_: nullcontext(),
                                      shared_norm_by_cell=lambda slot, output: norms[slot].shared_norm(output))
        hidden = reader.step(chunk, caches, SELECTIVE, diagnostics=diagnostics, preview=runtime._preview)
        if not bool(torch.isfinite(hidden).all()):
            raise FloatingPointError("Nonfinite joint scoring hidden state")
        for slot, cell in enumerate(order):
            totals[cell] += len(chunk) * norms[slot].score()
    return {cell: value / len(tokens) for cell, value in totals.items()}


def select_cells(runtime, scores):
    ranking = rank_cells(scores)
    selected = [cell for cell in ranking if runtime._threshold is None
                or scores[cell] >= runtime._threshold][:runtime._top_k]
    return ranking, selected


def resolve_selection(runtime, reader, tokens, mode, candidates, weights=None, probe=None, *,
                      shared_scores=None, repair_tokens=None):
    phase = probe.phase if probe else lambda *_: nullcontext()
    scores, fallback, ranking = {}, None, []
    shared_eligibility = {}
    scoring_started = time.perf_counter()
    if mode == "auto":
        with phase("scoring"):
            if repair_tokens is not None:
                eligible = [cell for cell in candidates if runtime.cells._get(cell)["tokens_written"]]
                scores = score_cells(runtime, reader, repair_tokens, eligible, probe, joint_residual=True)
                if runtime._selector_calibration is not None or runtime._threshold is not None:
                    shared_eligibility = score_joint_shared(runtime, reader, tokens, eligible)
            elif runtime._public_sdk:
                scores = score_joint_shared(runtime, reader, tokens, candidates)
            elif shared_scores is None:
                scores = score_cells(runtime, reader, tokens, candidates, probe)
            else:
                scores = score_cells(runtime, reader, tokens, candidates, probe, shared_scores=shared_scores)
    scoring = time.perf_counter() - scoring_started

    selection_started = time.perf_counter()
    if mode == "auto":
        with phase("selector"):
            if runtime._public_sdk:
                ranking = rank_cells(scores)
                selected = ranking[:runtime._top_k]
                if not scores and candidates:
                    fallback = "no_written_cells"
                elif scores:
                    threshold = runtime._selector_calibration
                    eligibility = shared_eligibility if repair_tokens is not None else scores
                    if threshold is not None and max(eligibility.values()) < threshold:
                        selected = []
                    elif threshold is None and runtime._threshold is not None:
                        selected = [cell for cell in ranking
                                    if eligibility[cell] >= runtime._threshold][:runtime._top_k]
                    if not selected:
                        fallback = "selector_rejected"
            elif runtime._mvp:
                eligible = {key: value for key, value in scores.items()
                            if runtime.cells._get(key)["tokens_written"]}
                ranking = rank_cells(scores)
                selected = []
                if runtime._selector_status == "calibrated":
                    selected = select_ranked(eligible, rank_cells(eligible), runtime._threshold, runtime._top_k)
                elif candidates:
                    fallback = runtime._selector_status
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
            if runtime._public_sdk and any(weight == 0 for weight in weights):
                raise InvalidCellSelectionError("Explicit fusion weights must be positive")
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


def public_step(runtime, reader, tokens, caches, config=SELECTIVE, diagnostics=None):
    return reader.step(tokens, caches, config, diagnostics=diagnostics, preview=runtime._preview)


def working_step(runtime, reader, selected, weights=None, probe=None, *, timing=None):
    backbone = runtime._backbone
    phase = probe.phase if probe else lambda *_: nullcontext()
    with phase("selected_cell_load"):
        if (runtime._mvp or runtime._public_sdk) and selected:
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
    if (runtime._mvp or runtime._public_sdk) and selected:
        config = SELECTIVE if weights is None else FusionConfig("hierarchical_equal", cell_weights=tuple(normalized))
        diagnostics = None if timing is None or len(caches) < 2 else SimpleNamespace(
            timing=True, removed_unit=None, measure=lambda *_: timing.measure())

        def step(ids):
            return public_step(runtime, reader, ids, caches, config, diagnostics)
    elif selected and weights is None and not runtime._preview:
        def step(ids):
            with phase("fusion_forward"):
                return reader.step(ids, caches, SELECTIVE)
    else:
        def step(ids):
            return backbone.step(ids, caches, weights if selected and weights is not None else [1.0])
    return step, caches


def candidate_scores(backbone, tokens, candidates, make_step):
    token_logp = {}
    for label, ids in candidates.items():
        # Each candidate starts at the same committed revisions, or an empty baseline cache.
        step, _ = make_step()
        inputs = tokens + ids[:-1]
        pieces = []
        for i in range(0, len(inputs), 64):
            hidden = step(inputs[i:i + 64])
            offset = max(0, len(tokens) - 1 - i)
            if offset < hidden.shape[1]:
                logits = backbone.model.lm_head(hidden[0, offset:]).float()
                if not bool(torch.isfinite(logits).all()):
                    raise FloatingPointError("Nonfinite candidate logits")
                target = torch.tensor(ids[len(pieces):len(pieces) + logits.shape[0]], device=logits.device)
                pieces.extend(logits.log_softmax(-1).gather(-1, target[:, None]).flatten().tolist())
        if len(pieces) != len(ids):
            raise RuntimeError("Candidate token scoring length mismatch")
        token_logp[label] = pieces
    return token_logp



def public_candidate_scores(backbone, user_tokens, cue_tokens, candidates, make_step, chunk):
    token_logp = {}
    for label, ids in candidates.items():
        step, _ = make_step()
        for group in (user_tokens, cue_tokens):
            for start in range(0, len(group), chunk):
                hidden = step(group[start:start + chunk])
        pieces = []
        for index, target in enumerate(ids):
            if index:
                hidden = step([ids[index - 1]])
            logits = backbone.model.lm_head(hidden[:, -1]).float()
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("Nonfinite candidate logits")
            pieces.append(float(logits.log_softmax(-1)[0, target]))
        token_logp[label] = pieces
    return token_logp


def prompt_tokens(backbone, prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Query prompt must be nonempty text")
    return backbone.tokenizer.encode(f"Question: {prompt}\nAnswer:", add_special_tokens=False)



def repair_profile(runtime):
    return runtime._public_sdk and runtime._preview


def candidate_prefill(backbone, prompt, user_tokens, cue_tokens, *, repair):
    if not repair:
        return user_tokens, cue_tokens, "\nAnswer:", cue_tokens
    text = f"Question: {prompt}\nAnswer:"
    prefix = prompt_tokens(backbone, prompt)
    cut = (len(prefix) - len(cue_tokens) if prefix[-len(cue_tokens):] == cue_tokens
           else len(backbone.tokenizer.encode(f"Question: {prompt}", add_special_tokens=False)))
    if not 0 < cut < len(prefix):
        raise ValueError("Candidate scoring requires a valid historical prompt boundary")
    return prefix[:cut], prefix[cut:], text, prefix


def generate_public(runtime, reader, selected, weights, user_tokens, tail_tokens, budget, temperature, update):
    step, caches = working_step(runtime, reader, selected, weights)
    snapshots = {}
    eos = False

    def observe(_logits, token):
        nonlocal eos
        eos = token == runtime._backbone.tokenizer.eos_token_id

    try:
        chunk = runtime._write_chunk
        for start in range(0, len(user_tokens), chunk):
            step(user_tokens[start:start + chunk])
        if update and selected:
            snapshots = {cell: FullState.capture(runtime._backbone, cache)
                         for cell, cache in zip(sorted(selected), caches, strict=True)}
        last = ((len(tail_tokens) - 1) // chunk) * chunk
        for start in range(0, last, chunk):
            step(tail_tokens[start:start + chunk])
        text, answer = generate(runtime._backbone, tail_tokens[last:], step, budget, temperature,
                                observe=observe, finite_check=True)
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        raise GenerationError(f"Query execution failed before Cell commit: {exc}") from exc
    return text, answer, eos, snapshots


@torch.inference_mode()
def run_query(runtime, prompt, cells, max_new_tokens, temperature, weights=None, *, token_ids=None,
              probe=None, diagnostic_residual=False, candidate_answers=None, retrieval=None, update=False):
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
    public = runtime._public_sdk
    repair = repair_profile(runtime)
    if public and token_ids is None:
        user_tokens = backbone.tokenizer.encode(prompt, add_special_tokens=False)
        tail_tokens = backbone.tokenizer.encode("\nAnswer:", add_special_tokens=False)
        if not user_tokens or not tail_tokens:
            raise ValueError("Query input and answer cue must tokenize to nonempty sequences")
        tokens = user_tokens + tail_tokens
    else:
        if update:
            raise ValueError("Updates require the public natural-language query path")
        tokens = prompt_tokens(backbone, prompt) if token_ids is None else token_ids
    if not tokens or len(tokens) + max_new_tokens > 2048:
        raise ValueError("Query and generation must fit within 2048 tokens")
    encoded = None
    if candidate_answers is not None:
        if public and token_ids is not None:
            raise ValueError("Public candidate scoring requires the natural-language input")
        if (not (runtime._mvp or public) or not isinstance(candidate_answers, (list, tuple))
                or not candidate_answers or any(not isinstance(a, str) or not a.strip() for a in candidate_answers)
                or len(set(candidate_answers)) != len(candidate_answers)):
            raise ValueError("Candidate scoring requires distinct, nonempty answer strings on a supported SDK runtime")
        encoded = {}
        if public:
            candidate_first, candidate_tail, prompt_text, prefix = candidate_prefill(
                backbone, prompt, user_tokens, tail_tokens, repair=repair)
            context_size = len(candidate_first) + len(candidate_tail)
        else:
            prompt_text = f"Question: {prompt}\nAnswer:"
            prefix = tokens
            context_size = len(tokens)
        for answer in candidate_answers:
            full = backbone.tokenizer.encode(prompt_text + " " + answer.strip(), add_special_tokens=False)
            suffix = full[len(prefix):]
            if full[:len(prefix)] != prefix or not suffix or context_size + len(suffix) > 2048:
                raise ValueError("Candidate tokens must preserve the prompt boundary and fit the context")
            encoded[answer] = suffix
    reader = FusionReader(backbone)
    cuda = torch.device(backbone.device).type == "cuda"
    if cuda:
        baseline_gpu = torch.cuda.memory_allocated(backbone.device)
        torch.cuda.reset_peak_memory_stats(backbone.device)
    else:
        baseline_gpu = None

    mvp = runtime._mvp
    if diagnostic_residual and (not mvp or mode != "auto"):
        raise ValueError("Joint scoring diagnostics require the MVP Read All pass")
    shared_scores = {} if diagnostic_residual else None
    # An exclusive registry operation pins these revisions across both passes.
    snapshots = {cell: runtime.cells._get(cell)["revision"] for cell in candidates} if mvp or public else {}
    if mvp or public:
        paths = [runtime.cells._store.path(cell) for cell in candidates]

        def identity(path):
            stat = path.stat()
            return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

        before = {path: identity(path) for path in paths}
    native_retrieval = None
    if retrieval is None:
        ranking_tokens = (prompt_tokens(backbone, prompt)
                          if repair and mode == "auto" and token_ids is None else None)
        if ranking_tokens is not None and len(ranking_tokens) + max_new_tokens > 2048:
            raise ValueError("Selector query and generation must fit within 2048 tokens")
        selected, scores, ranking, fallback, weights, scoring, selection = resolve_selection(
            runtime, reader, tokens, mode, candidates, weights, probe, shared_scores=shared_scores,
            repair_tokens=ranking_tokens)
    else:
        from .native_memory import retrieve

        if mode != "auto" or diagnostic_residual or weights is not None:
            raise ValueError("Native retrieval cannot be combined with explicit selection, weights or residual diagnostics")
        native_retrieval = retrieve(runtime, reader, tokens, candidates, retrieval)
        selected = native_retrieval["selected_cells"]
        scores = native_retrieval["first_hop_scores"]
        ranking = native_retrieval["first_hop_ranking"]
        scoring = native_retrieval["first_hop_seconds"] + native_retrieval["second_hop_seconds"]
        selection = 0.0
        fallback = ("no_written_cells" if candidates else "no_registered_cells") if not selected else None
    if update and any(runtime.cells._get(cell)["state_schema_version"] != 2 for cell in selected):
        raise CellStateIncompleteError("Updating a legacy Cell requires a Full-State v2 bundle")
    timing = FusionTiming(backbone.device) if mvp else None

    generation_started = time.perf_counter()
    if probe:
        probe.selected = list(selected)
    token_logp = None
    pending_states = {}
    eos_terminated = False
    if encoded is not None:
        def make_step():
            return working_step(runtime, reader, selected, weights, timing=timing)

        if public:
            token_logp = public_candidate_scores(backbone, candidate_first, candidate_tail, encoded, make_step,
                                                  runtime._write_chunk)
        else:
            token_logp = candidate_scores(backbone, tokens, encoded, make_step)
        text, answer = "", []
    elif public and token_ids is None:
        text, answer, eos_terminated, pending_states = generate_public(
            runtime, reader, selected, weights, user_tokens, tail_tokens, max_new_tokens, temperature, update)
    else:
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
                def observe_eos(_logits, token):
                    nonlocal eos_terminated
                    eos_terminated = token == backbone.tokenizer.eos_token_id

                text, answer = generate(backbone, tail, step, max_new_tokens, temperature, finite_check=mvp,
                                        observe=observe_eos)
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
    if mvp or public:
        if any(identity(path) != stamp for path, stamp in before.items()):
            raise RuntimeError("Persistent Cell revision changed during query execution")
    if mvp:
        normalized = (dict(zip(selected, weights, strict=True)) if weights is not None and selected
                      else dict.fromkeys(selected, 1 / len(selected)) if selected else {})
        diagnostics.update(
            query_id=str(uuid4()), query_token_count=len(tokens), active_cell_count=len(runtime.cells._registry),
            read_cell_count=len(set(scores) | set(selected)), selected_cell_count=len(selected),
            cell_revisions=snapshots, selection_status=runtime._selector_status if mode == "auto" else "explicit",
            selection_reason=fallback or ("ranked_after_abstention" if mode == "auto" else "explicit_selection"),
            scoring_method=SCORE, fusion_weights=normalized,
            selection_threshold=(runtime._threshold or {}).get("abstain_threshold"),
            cardinality_gap=(runtime._threshold or {}).get("cardinality_gap"),
            no_match=fallback in ("no_match", "no_registered_cells"), fallback_reason=fallback,
            fusion_mode=("hierarchical_weighted" if weights is not None else "hierarchical_equal")
            if selected else "backbone_only",
            fusion_execution_order=sorted(selected),
            working_peak_gpu_bytes=peak - baseline_gpu if cuda else None,
            fusion_seconds=timing.seconds(), generation_seconds=generation if token_logp is None else 0.0,
            total_seconds=time.perf_counter() - started, state_mutation_detected=False, numerical_warnings=[],
        )
        if diagnostic_residual:
            diagnostics.update(routed_relative_residual_norm=scores, shared_read_output_norm=shared_scores)
    result_updates = {}
    if public:
        update_started = time.perf_counter()
        if pending_states:
            runtime.cells._commit_query(pending_states, snapshots, len(user_tokens))
        after = {cell: runtime.cells._get(cell)["revision"] for cell in candidates}
        from .cells import state_hash

        result_updates.update(updated_cell_ids=[cell for cell in selected if cell in pending_states],
                              cell_revisions_before=snapshots, cell_revisions_after=after,
                              state_hashes_after={cell: state_hash(runtime.cells._get(cell))
                                                  for cell in candidates},
                              update_committed=bool(pending_states))
        diagnostics.update(selector_status=runtime._selector_status if mode == "auto" else "explicit",
                           selector_version="routed-relative-residual-historical-prompt-v1" if repair else SHARED_SELECTOR,
                           scoring_method=SCORE if repair else "shared_read_output_norm",
                           selector_eligibility_scorer=("shared_read_output_norm"
                                                        if repair and (runtime._selector_calibration is not None
                                                                       or runtime._threshold is not None) else None),
                           input_tokens=len(user_tokens) if token_ids is None else len(tokens),
                           generation_tokens=len(answer), generation_seconds=generation,
                           output_token_ids=answer + ([backbone.tokenizer.eos_token_id] if eos_terminated else []),
                           update_seconds=time.perf_counter() - update_started if pending_states else 0.0,
                           fusion_mode=("hierarchical_weighted" if weights is not None else SELECTIVE.mode)
                           if selected else "backbone_only",
                           calibrated_abstain_threshold=runtime._selector_calibration,
                           eos_terminated=eos_terminated, generation_budget_exhausted=encoded is None and not eos_terminated)
    if native_retrieval is not None:
        diagnostics.update(native_retrieval=native_retrieval, scoring_method="shared_read_output_norm",
                           selection_status="native_experimental",
                           selection_reason=fallback or "native_retrieval", selection_threshold=None,
                           cardinality_gap=None)
    if token_logp is None and mvp and probe is None:
        diagnostics.update(eos_terminated=eos_terminated, generation_budget_exhausted=len(answer) == max_new_tokens)
    if token_logp is not None:
        diagnostics["candidate_scoring_seconds"] = generation
        if public:
            diagnostics.update(candidate_prefill_groups=[candidate_first, candidate_tail],
                               candidate_target_ids=encoded)
        return CandidateResult(text, mode, candidates, selected, scores, fallback, time.perf_counter() - started,
                               0, diagnostics, {label: sum(values) for label, values in token_logp.items()}, token_logp)
    return QueryResult(text, mode, candidates, selected, scores, fallback,
                       time.perf_counter() - started, len(answer), diagnostics,
                       finish_reason="eos" if eos_terminated else "length", **result_updates)
