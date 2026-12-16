"""Binary encoder (BE): a linear unit that reads binary inputs as a base-2 number.

    y = sum_i w_i * x_i + b,   x_i in {0, 1}

Inputs are ordered left to right, most significant bit first, as the number is written:
x[..., 0] is the leftmost bit. With place-value weights w = [2^(n-1), ..., 2, 1] and b = 0 the
unit maps 0000 -> 0, 0001 -> 1, 0010 -> 2, ... 1111 -> 15.

The weights can be fixed at the place values (`learnable=False`, the default) or be parameters
that are trained to the table (`learnable=True`) from either the place values or a random start.
"""

from __future__ import annotations

from typing import Literal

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
    def __init__(
        self,
        n_bits: int = 4,
        learnable: bool = False,
        init: Literal["binary", "random"] = "binary",
        seed: int | None = None,
    ):
        """`init="binary"` starts at the place values; `"random"` draws w ~ N(0, 1), b = 0."""
        super().__init__()
        if n_bits < 1:
            raise ValueError(f"n_bits must be at least 1, got {n_bits}")
        self.n_bits = n_bits
        if init == "binary":
            w = place_values(n_bits)
        elif init == "random":
            g = torch.Generator().manual_seed(seed if seed is not None else 0)
            w = torch.randn(n_bits, generator=g)
        else:
            raise ValueError(f"init must be 'binary' or 'random', got {init!r}")
        b = torch.zeros(())
        self.learnable = learnable
        if learnable:
            self.weight = nn.Parameter(w)
            self.bias = nn.Parameter(b)
        else:
            self.register_buffer("weight", w)
            self.register_buffer("bias", b)

    def forward(self, x: Tensor, check: bool = True) -> Tensor:
        """x: (..., n_bits) of 0s and 1s -> (...,). `check=False` skips the binary check."""
        if x.shape[-1] != self.n_bits:
            raise ValueError(f"expected last dimension {self.n_bits}, got shape {tuple(x.shape)}")
        if check and not ((x == 0) | (x == 1)).all():
            raise ValueError("inputs must be binary (0 or 1)")
        return x @ self.weight + self.bias


def train_to_table(be: BinaryEncoder, steps: int = 2000, lr: float = 0.05) -> list[float]:
    """Fit a learnable BE to its truth table by full-batch gradient descent on mean squared error.

    Returns the loss before each step, then the final loss (length steps + 1).
    """
    if not be.learnable:
        raise ValueError("BE has fixed weights; build it with learnable=True to train it")
    x, y = truth_table(be.n_bits)
    opt = torch.optim.Adam(be.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        loss = torch.mean((be(x) - y) ** 2)
        losses.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        losses.append(torch.mean((be(x) - y) ** 2).item())
    return losses
