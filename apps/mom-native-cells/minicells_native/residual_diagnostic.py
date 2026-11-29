"""Read-only routed residual sidecar for native joint FusionReader inputs."""
import math

import torch


# Frozen parity limits from MOM-MULTICELL-RESIDUAL-001.
OUTPUT_TOLERANCE = dict(atol=5e-4, rtol=2e-3)
STATE_TOLERANCE = dict(atol=5e-5, rtol=5e-4)


def parity(actual, expected, tolerance):
    if actual is None or expected is None or actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(passed=False, reason="missing result or shape/dtype mismatch", **tolerance)
    a, b = actual.float(), expected.float()
    delta = (a - b).abs()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return dict(passed=False, reason="nonfinite", **tolerance)
    limit = tolerance["atol"] + tolerance["rtol"] * b.abs()
    return dict(passed=bool((delta <= limit).all()), max_abs=float(delta.max()),
                max_relative=float((delta / b.abs().clamp_min(tolerance["atol"])).max()),
                **tolerance)


def relative_residual(k, v, g, beta, initial_state):
    """Historical FP32 Gated Delta Rule prediction diagnostic."""
    k, v = k.float(), v.float()
    state = (initial_state.float().clone() if initial_state is not None else
             k.new_zeros((k.shape[0], k.shape[2], k.shape[3], v.shape[3])))
    beta, decay = beta.float(), g.float().exp()
    samples = []
    for i in range(k.shape[1]):
        key, value = k[:, i], v[:, i]
        state = state * decay[:, i, ..., None, None]
        error = value - (state * key[..., None]).sum(-2)
        strength = beta[:, i]
        if beta.ndim == 3:
            strength = strength.unsqueeze(-1)
        state = state + key[..., None] * (error * strength).unsqueeze(-2)
        samples.append(error.norm(dim=-1) / (value.norm(dim=-1) + 1e-6))
    return torch.stack(samples, dim=1)[0]


class RoutedBank:
    def __init__(self, parent, slot, shared=False):
        self.parent, self.slot, self.shared = parent, slot, shared

    def before(self, bank, q, k, v, g, beta, state):
        if not q.is_cuda:
            if self.parent.audit is not None:
                raise RuntimeError("Native sidecar parity audit requires CUDA")
            return relative_residual(k, v, g, beta, state)
        from .gdr_residual_triton import diagnostic

        output, final, _, residual = diagnostic(q, k, v, g, beta, state)
        values = residual[0].norm(dim=-1) / (v[0].float().norm(dim=-1) + 1e-6)
        if self.parent.audit is not None:
            return values, output, final
        return values

    def after(self, bank, residual, *native):
        trace = self.parent
        positions = (torch.arange(trace.selected.shape[1], device=trace.selected.device)
                     if self.shared else trace.packed[bank])
        valid = positions >= 0
        selected = positions[valid]
        if trace.audit is not None:
            residual, output, final = residual
            parity_output = parity(output, native[0], OUTPUT_TOLERANCE)
            parity_state = parity(final, native[1], STATE_TOLERANCE)
            trace.audit.append(dict(
                layer=trace.layer, slot=self.slot, bank=trace.packed.shape[0] if self.shared else bank,
                shared=self.shared, tokens=selected.tolist(), relative_residual=residual[valid].tolist(),
                native_output=parity_output, native_final_state=parity_state))
        if self.shared:
            return
        if trace.audit is not None and (selected.unique().numel() != selected.numel()
                                        or bool(trace.present[self.slot, bank, selected].any())):
            raise RuntimeError("Duplicate routed token at the same Bank")

        if trace.values is None:
            trace.values = residual.new_zeros((*trace.present.shape, residual.shape[-1]))
        trace.values[self.slot, bank, selected] = residual[valid]
        trace.present[self.slot, bank, selected] = True


class JointResidual:
    """Bank mean, then head, token and layer means, with smaller errors ranked higher."""

    def __init__(self, cells, *, audit=None):
        self.cells = cells
        self.audit = audit
        self.layers = []
        self.values = None
        self.present = None

    def begin_layer(self, layer, probabilities, selected, weights, packed_tokens):
        self.finish_layer()
        self.layer = layer
        self.packed = packed_tokens
        self.selected = selected
        # Allocate the head axis from the first native routed kernel receipt.
        self.present = torch.zeros((self.cells, probabilities.shape[-1], probabilities.shape[1]),
                                   device=probabilities.device, dtype=torch.bool)

    def for_cell(self, slot, shared=False):
        return None if shared and self.audit is None else RoutedBank(self, slot, shared)

    def finish_layer(self):
        if self.present is None:
            return
        if self.values is None:
            raise RuntimeError("Joint scoring observed no routed values in this layer")
        expected = torch.zeros_like(self.present[0]).scatter_(0, self.selected[0].T, True)
        if not torch.equal(self.present, expected.expand_as(self.present)):
            raise RuntimeError("Residual scoring did not cover the native Top-2 banks for each token")
        count = self.present.sum(1)
        if not bool((count == 2).all()):
            raise RuntimeError("Expected two distinct routed Banks per Cell and token")
        if self.audit is not None:
            self.audit.append(dict(layer=self.layer, top2=self.selected[0].tolist()))
        self.layers.append((self.values.sum(1) / count[..., None]).mean(-1).mean(-1))
        self.values = None
        self.present = None

    def scores(self):
        self.finish_layer()
        if not self.layers:
            raise RuntimeError("No native routed residuals were observed")
        scores = (-torch.stack(self.layers).mean(0)).tolist()
        if not all(math.isfinite(score) for score in scores):
            raise FloatingPointError("Nonfinite routed relative residual")
        return scores
