"""Read-only sidecar for the historical routed relative residual diagnostic."""
from collections import defaultdict
import math

import torch


class RoutedResidualNorm:
    """Aggregate MOM-MULTICELL-RESIDUAL-001's relative prediction residual on native inputs."""

    def __init__(self):
        self.layers = defaultdict(list)

    def observe(self, layer, valid, args):
        # Optional FP32 measurement only. The native kernel determines all outputs and state.
        k, v = args["k"].float(), args["v"].float()
        state = args["initial_state"]
        state = (state.float().clone() if state is not None else
                 k.new_zeros((k.shape[0], k.shape[2], k.shape[3], v.shape[3])))
        beta, decay = args["beta"].float(), args["g"].float().exp()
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
        self.layers[layer].append(torch.stack(samples, dim=1)[:, valid])

    def score(self):
        # Native Top-2 supplies two routed values per token, including when experts differ.
        if not self.layers:
            raise RuntimeError("No native routed residuals were observed")
        score = -float(torch.stack([torch.cat(values, dim=1).mean()
                                    for values in self.layers.values()]).mean())
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite routed relative residual")
        return score
