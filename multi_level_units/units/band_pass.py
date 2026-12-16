"""Band-pass (BP): output near 1 when the summed input is in a range, near 0 otherwise.

    s = sum_i x_i
    y = 1 / (1 + |(s - c) / a|^(2p))

This is the generalized bell. For the range [low, high], the centre is c = (low + high) / 2 and
the half-width is a = (high - low) / 2, so y = 1 at the centre, y = 0.5 exactly at low and high,
and y falls towards 0 outside. p sets how sharp the edges are (default 3, so the exponent is 6).

Nothing is learned: the range and p are fixed when the unit is made.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def generalized_bell(s: Tensor, center: float | Tensor, half_width: float | Tensor, p: float):
    """1 / (1 + |(s - center) / half_width|^(2p)), elementwise."""
    z = (s - center) / half_width
    return 1.0 / (1.0 + z.abs() ** (2 * p))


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

    def forward(self, x: Tensor) -> Tensor:
        """x: (..., n) inputs, summed over the last dimension -> (...,) in (0, 1]."""
        return generalized_bell(x.sum(-1), self.center, self.half_width, self.p)
