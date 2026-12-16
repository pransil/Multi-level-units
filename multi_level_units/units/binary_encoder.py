"""Binary encoder (BE): a linear unit that reads binary inputs as a base-2 number.

    y = sum_i w_i * x_i + b,   x_i in {0, 1}

Inputs are ordered left to right, most significant bit first, as the number is written:
x[..., 0] is the leftmost bit. With place-value weights w = [2^(n-1), ..., 2, 1] and b = 0 the
unit maps 0000 -> 0, 0001 -> 1, 0010 -> 2, ... 1111 -> 15.

The weights are fixed at the place values; nothing is learned.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def place_values(n_bits: int) -> Tensor:
    """[2^(n-1), ..., 4, 2, 1]: the weight of each input, leftmost (most significant) first."""
    return 2.0 ** torch.arange(n_bits - 1, -1, -1, dtype=torch.float32)


def truth_table(n_bits: int) -> tuple[Tensor, Tensor]:
    """Every n-bit input, in counting order, and the number it encodes.

    Returns x of shape (2^n, n), leftmost bit first, and y of shape (2^n,).
    """
    y = torch.arange(2**n_bits)
    shifts = torch.arange(n_bits - 1, -1, -1)
    x = (y.unsqueeze(-1) >> shifts) & 1
    return x.float(), y.float()


class BinaryEncoder(nn.Module):
    def __init__(self, n_bits: int = 4):
        super().__init__()
        if n_bits < 1:
            raise ValueError(f"n_bits must be at least 1, got {n_bits}")
        self.n_bits = n_bits
        # Buffers, not parameters: they move with .to(device) but are never trained.
        self.register_buffer("weight", place_values(n_bits))
        self.register_buffer("bias", torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        """x: (..., n_bits) of 0s and 1s -> (...,)."""
        if x.shape[-1] != self.n_bits:
            raise ValueError(f"expected last dimension {self.n_bits}, got shape {tuple(x.shape)}")
        if not ((x == 0) | (x == 1)).all():
            raise ValueError("inputs must be binary (0 or 1)")
        return x @ self.weight + self.bias
