"""Python-first runtime with a single shared native MoM backbone."""
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from hashlib import sha256
from time import perf_counter
import math
from pathlib import Path
from threading import RLock

from .errors import (
    CellLimitError, CellTransactionError, InvalidCellSelectionError, RuntimeClosedError,
    ModelLoadError, StorageBusyError, UnsupportedChunkSizeError,
)
from .storage import Cell, CellManager, RevisionStore
from .model_assets import MODEL_13B
from .recurrent import EXECUTION_LOCK, MAX_RECURRENT_TOKENS, PREVIEW_PROFILE

_UNSET = object()

DEFAULT_MODEL = "linear-moe-hub/MoM-Gated-Deltanet-340M"


@dataclass(frozen=True)
class QueryResult:
    text: str
    mode: str
    candidate_cell_ids: list[str]
    selected_cell_ids: list[str]
    cell_scores: dict[str, float]
    fallback_reason: str | None
    latency: float
    generation_tokens: int
    diagnostics: dict
    updated_cell_ids: list[str] = field(default_factory=list, kw_only=True)
    cell_revisions_before: dict[str, int] = field(default_factory=dict, kw_only=True)
    cell_revisions_after: dict[str, int] = field(default_factory=dict, kw_only=True)
    state_hashes_after: dict[str, str] = field(default_factory=dict, kw_only=True)
    update_committed: bool = field(default=False, kw_only=True)
    finish_reason: str = field(default="length", kw_only=True)


    @property
    def response(self):
        return self.text

    @property
    def selected_cells(self):
        return self.selected_cell_ids

    @property
    def selection_mode(self):
        return "automatic" if self.mode == "auto" else ("no_memory" if self.fallback_reason == "explicit_no_cells" else "explicit")

    @property
    def no_match(self):
        return self.fallback_reason in ("no_match", "no_registered_cells", "no_written_cells", "selector_rejected")

    @property
    def fusion_mode(self):
        return self.diagnostics.get("fusion_mode")

    @property
    def cell_revisions(self):
        return self.cell_revisions_after or self.diagnostics.get("cell_revisions", {})


@dataclass(frozen=True)
class CandidateResult(QueryResult):
    candidate_logp: dict[str, float]
    candidate_token_logp: dict[str, list[float]]


class MiniCells:
    """Open one exclusive local registry and one frozen native MoM runtime."""

    @classmethod
    def open(cls, model=DEFAULT_MODEL, storage="./minicells_data", device="cuda", dtype="auto",
             max_cells=8, write_chunk_size="auto", selection_threshold=None, *, selection_top_k=2,
             cache_dir=None, source=None, tokenizer=None):
        import torch

        from .loader import load_backbone

        config = dict(max_cells=max_cells, write_chunk_size=write_chunk_size,
                      selection_threshold=selection_threshold, selection_top_k=selection_top_k)
        with cls._storage_lock(storage) as (root, lock), EXECUTION_LOCK:
            backbone = load_backbone(model, device, dtype, cache_dir, source, tokenizer, public_sdk=True)
            if (backbone.identity["model_id"] == MODEL_13B and backbone.identity["dtype"] == "float16"
                    and torch.cuda.get_device_capability(0) == (7, 5)):
                backbone.enable_preview()
            return cls(backbone, root, lock, public_sdk=True, **config)

    @classmethod
    def load(cls, model=MODEL_13B, device="cuda", *, storage="./minicells_data",
             cache_dir=None, max_cells=8, selection_top_k=2, calibration=None):
        """Open the pinned Multi-Cell Developer MVP on one visible Tesla T4."""
        if model != MODEL_13B or device not in ("cuda", "cuda:0"):
            raise ModelLoadError("The MVP requires the pinned MoM 1.3B model on one visible T4")
        return cls._open_t4(storage, cache_dir, max_cells, developer_mvp=True,
                            selection_top_k=selection_top_k, calibration=calibration)

    @classmethod
    def open_preview(cls, storage="./minicells_data", *, cache_dir=None, max_cells=8):
        """Open the pinned FP16 MoM 1.3B Developer Preview on one visible T4."""
        return cls._open_t4(storage, cache_dir, max_cells, selection_top_k=1)

    @classmethod
    def _open_t4(cls, storage, cache_dir, max_cells, **options):
        import torch

        from .loader import load_backbone
        from .model_assets import MODEL_13B, REVISION_13B

        if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "Tesla T4"
                or torch.cuda.get_device_capability(0) != (7, 5)):
            raise ModelLoadError("Developer Preview requires one visible Tesla T4")
        with cls._storage_lock(storage) as (root, lock), EXECUTION_LOCK:
            backbone = load_backbone(MODEL_13B, "cuda:0", "fp16", cache_dir)
            if backbone.identity["model_revision"] != REVISION_13B:
                raise ModelLoadError("Unexpected Developer Preview checkpoint")
            backbone.enable_preview()
            return cls(backbone, root, lock, max_cells=max_cells, write_chunk_size=MAX_RECURRENT_TOKENS,
                       **options)

    @staticmethod
    @contextmanager
    def _storage_lock(storage):
        from filelock import FileLock, Timeout

        root = Path(storage).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(root / ".minicells.lock"), thread_local=False)
        try:
            lock.acquire(timeout=0)
        except Timeout as exc:
            raise StorageBusyError(f"Cell storage already open: {root}") from exc
        try:
            yield root, lock
        except BaseException:
            lock.release()
            raise
        # On success the runtime owns the lock until close().

    @classmethod
    def _from_backbone(cls, backbone, storage, **options):
        with cls._storage_lock(storage) as (root, lock):
            return cls(backbone, root, lock, **options)

    def __init__(self, backbone, storage, lock, *, max_cells=8, write_chunk_size="auto",
                 selection_threshold=None, selection_top_k=2, developer_mvp=False, calibration=None,
                 public_sdk=False):
        if type(max_cells) is not int or max_cells < 1:
            raise ValueError("max_cells must be a positive integer")
        if type(selection_top_k) is not int or selection_top_k < 1:
            raise ValueError("selection_top_k must be a positive integer")
        if (selection_threshold is not None and
                (not math.isfinite(selection_threshold) or selection_threshold < 0)):
            raise ValueError("selection_threshold must be finite and nonnegative")
        self._mutex, self._lock, self._active = RLock(), lock, False
        self._transaction_failed = False
        self._backbone = backbone
        self._max_cells, self._top_k = max_cells, selection_top_k
        self._threshold = selection_threshold
        self._mvp = developer_mvp
        self._public_sdk = public_sdk
        self._selector_status = None
        self._preview = backbone.identity.get("execution_profile") == PREVIEW_PROFILE
        self._native_limit = (2048 if getattr(backbone, "native_bf16", False) and not self._preview
                              else MAX_RECURRENT_TOKENS)
        if self._public_sdk:
            self._native_limit = MAX_RECURRENT_TOKENS
        self._write_chunk = 64
        self._write_chunk = self._chunk_size(write_chunk_size)
        if self._mvp:
            if not self._preview or selection_threshold is not None:
                raise ValueError("MVP selection requires the native T4 profile and an identity-scoped calibration")
            from .selection import calibrated_threshold

            self._threshold, self._selector_status = calibrated_threshold(
                calibration, backbone.identity, selection_top_k)
        if self._public_sdk:
            self._selector_status = "uncalibrated"
            self._selector_calibration = None
        self.cells = CellManager(self, RevisionStore(storage, backbone, full_state_only=self._mvp,
                                                      public_sdk=self._public_sdk))
        self.model_info = {**backbone.identity, "parameters": getattr(backbone, "parameters", None)}
        if self._public_sdk:
            from .cells import model_fingerprint

            self.model_info["model_fingerprint"] = model_fingerprint(backbone.identity)

    @contextmanager
    def _operation(self):
        with EXECUTION_LOCK, self._mutex:
            if self._backbone is None:
                raise RuntimeClosedError("MiniCells runtime is closed")
            if self._transaction_failed:
                raise CellTransactionError("Close and reopen storage to finish query rollback")
            if self._active:
                raise RuntimeError("A runtime callback cannot start another Cell operation")
            self._active = True
            try:
                yield
            finally:
                self._active = False

    def _chunk_size(self, value):
        if value == "auto":
            return self._write_chunk
        if type(value) is not int or not 1 <= value <= self._native_limit:
            raise UnsupportedChunkSizeError(f"Write chunk must be auto or 1–{self._native_limit}")
        return value

    def close(self):
        with self._mutex:
            if self._active:
                raise RuntimeError("Cannot close MiniCells during a runtime callback")
            if self._backbone is not None:
                self._backbone = None
                self.cells._store.backbone = None
                self._lock.release()

    def __enter__(self):
        with self._operation():
            return self

    def __exit__(self, *exc):
        self.close()

    def query(self, prompt, cells=_UNSET, *, update=_UNSET, cell_ids=_UNSET, weights=None, max_new_tokens=128,
              temperature=0, diagnostic_residual=False, retrieval=None):
        """Generate a reply and optionally commit the selected Cell input states."""
        from .query import run_query

        if cells is not _UNSET and cell_ids is not _UNSET:
            raise InvalidCellSelectionError("Specify either cells or cell_ids")
        if update is _UNSET:
            update = self._public_sdk
        if type(update) is not bool:
            raise ValueError("update must be a bool")
        if update and not self._public_sdk:
            raise ValueError("Stateful queries require MiniCells.open()")
        selection = cell_ids if cell_ids is not _UNSET else cells
        if cells is None and not self._preview and not self._mvp:
            raise InvalidCellSelectionError("Use 'auto' or a list of distinct Cell IDs")
        if selection is _UNSET or selection is None:
            selection = () if self._preview and not self._mvp and not self._public_sdk else "auto"
        if weights is not None and (not isinstance(selection, (list, tuple))
                                    or not isinstance(weights, (list, tuple))
                                    or len(weights) != len(selection)):
            raise InvalidCellSelectionError("Provide one explicit weight per explicit Cell ID")
        with self._operation():
            return run_query(self, prompt, selection, max_new_tokens, temperature, weights,
                             diagnostic_residual=diagnostic_residual, retrieval=retrieval, update=update)

    def score_candidates(self, prompt, answers, *, cell_ids=None, weights=None, retrieval=None):
        """Return teacher-forced total and per-token log probabilities for each answer."""
        from .query import run_query

        if answers is None:
            raise ValueError("Provide nonempty answer candidates")
        selection = "auto" if cell_ids is None else cell_ids
        if weights is not None and (not isinstance(selection, (list, tuple))
                                    or not isinstance(weights, (list, tuple))
                                    or len(weights) != len(selection)):
            raise InvalidCellSelectionError("Provide one explicit weight per explicit Cell ID")
        with self._operation():
            return run_query(self, prompt, selection, 1, 0, weights, candidate_answers=answers, retrieval=retrieval)

    def retrieve_memory(self, prompt, *, retrieval, cell_ids=None):
        """Rank committed Cells using the opt-in native memory reader without answering."""
        from .multicell_fusion import FusionReader
        from .native_memory import retrieve
        from .query import prompt_tokens

        with self._operation():
            _, candidates = self._candidate_ids("auto" if cell_ids is None else cell_ids)
            tokens = prompt_tokens(self._backbone, prompt)
            return retrieve(self, FusionReader(self._backbone), tokens, candidates, retrieval)

    def configure_selector(self, calibration):
        """Install a development-fitted threshold for subsequent queries."""
        from .selection import calibrated_threshold

        with self._operation():
            if self._public_sdk:
                from .selection import shared_calibration

                self._selector_calibration, self._selector_status = shared_calibration(
                    calibration, self._backbone.identity, self._top_k)
                return self._selector_status
            if not self._mvp:
                raise RuntimeError("Open the Multi-Cell MVP with MiniCells.load")
            self._threshold, self._selector_status = calibrated_threshold(
                calibration, self._backbone.identity, self._top_k)
            return self._selector_status

    def create_cell(self, name):
        return self.cells.create(name, full_state=True)

    def list_cells(self):
        return self.cells.list()

    def get_cell(self, cell_id):
        return self.cells.get(cell_id)

    def delete_cell(self, cell_id):
        return self.cells.delete(cell_id)

    def fork_cell(self, source, name=None):
        return self.cells.fork(source, name)

    clone_cell = fork_cell

    def write(self, cell_id, document, *, expected_revision=None, **options):
        """Append a document and return the committed revision with write diagnostics."""
        if not (self._mvp or self._public_sdk):
            raise RuntimeError("Open MiniCells with MiniCells.open() or MiniCells.load()")
        started = perf_counter()
        prior, committed = self.cells._write_with_prior(cell_id, document,
                                                          expected_revision=expected_revision, **options)
        if committed is None:
            return None
        return replace(committed, write_diagnostics=dict(
            cell_id=cell_id, old_revision=prior.revision, new_revision=committed.revision,
            document_hash=sha256(document.encode()).hexdigest(),
            token_count=committed.tokens_written - prior.tokens_written,
            write_latency=perf_counter() - started, state_hash=committed.state_hash, commit_status="committed"))

    def export_cell(self, cell_id, path):
        return self.cells.export(cell_id, path)

    def import_cell(self, path):
        return self.cells.import_cell(path)

    def export_bundle(self, path, *, cell_ids=None):
        return self.cells.export_collection(path, cell_ids=cell_ids)

    def import_bundle(self, path):
        return self.cells.import_collection(path)

    def _weighted_query(self, prompt, ids, weights, max_new_tokens, temperature):
        from .query import run_query

        with self._operation():
            return run_query(self, prompt, ids, max_new_tokens, temperature, weights)

    def _candidate_ids(self, cells):
        if isinstance(cells, str) and cells == "auto":
            ids = sorted(self.cells._registry)
            if len(ids) > self._max_cells:
                raise CellLimitError(f"{len(ids)} registered Cells exceed max_cells={self._max_cells}")
            return "auto", ids
        if (not isinstance(cells, (list, tuple)) or any(not isinstance(c, str) for c in cells)
                or len(set(cells)) != len(cells)):
            raise InvalidCellSelectionError("Use 'auto' or a list of distinct Cell IDs")
        if (self._mvp or self._public_sdk) and len(cells) > self._max_cells:
            raise CellLimitError(f"Explicit Cell count exceeds max_cells={self._max_cells}")
        if self._preview and not (self._mvp or self._public_sdk) and len(cells) > 1:
            raise InvalidCellSelectionError("Developer Preview supports one explicit Cell per query")
        for cell_id in cells:
            self.cells._get(cell_id)
        return "manual", list(cells)


__all__ = ["CandidateResult", "Cell", "MiniCells", "QueryResult"]
