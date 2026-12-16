"""Band-pass (BP): output near 1 when the summed input is in a range, near 0 otherwise.

    s = sum_i x_i
    y = 2^(-|(s - c) / a|^p) = exp(-ln2 * |(s - c) / a|^p)

This is the generalized normal (generalized Gaussian) bell, scaled so that it crosses 0.5 exactly
at the range edges. For the range [low, high], the centre is c = (low + high) / 2 and the
half-width is a = (high - low) / 2, so y = 1 at the centre, y = 0.5 at low and high, and y falls
quickly towards 0 outside. p sets how sharp the edges are (default 3).

This shape was picked because it is the cheapest of the bell shapes considered (benchmark in
PR 2): ln2 and 1/a are folded into one precomputed scale, so a call is a subtract, a multiply, an
abs, a power and an exp, with no divide.

Nothing is learned: the range and p are fixed when the unit is made.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def generalized_bell(s: Tensor, center: float | Tensor, half_width: float | Tensor, p: float):
    """2^(-|(s - center) / half_width|^p), elementwise: 1 at the centre, 0.5 at centre +- half_width."""
    scale = math.log(2) ** (1 / p) / half_width  # |z * scale|^p = ln2 * |z / half_width|^p
    y = (s - center) * scale  # new tensor, so the in-place ops below never touch the caller's s
    return y.abs_().pow_(p).neg_().exp_()


class BandPass(nn.Module):
    def __init__(self, low: float, high: float, p: float = 3):
        super().__init__()
        if not high > low:
            raise ValueError(f"need low < high, got low={low}, high={high}")
        if not p > 0:
            raise ValueError(f"p must be positive, got p={p}")
        self.p = p
        # Buffers, not parameters: they move with .to(device) but are never trained.
        self.register_buffer("center", torch.tensor((low + high) / 2, dtype=torch.float32))
        self.register_buffer("half_width", torch.tensor((high - low) / 2, dtype=torch.float32))
        self.register_buffer(
            "scale", torch.tensor(math.log(2) ** (1 / p) / ((high - low) / 2), dtype=torch.float32)
        )

    def forward(self, x: Tensor) -> Tensor:
        """x: (..., n) inputs, summed over the last dimension -> (...,) in [0, 1]."""
        y = (x.sum(-1) - self.center) * self.scale
        return y.abs_().pow_(self.p).neg_().exp_()
