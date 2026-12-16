"""Sequence memory: BE -> 16 BPs -> memory columns MC0..MC19 -> sequence detectors (SDs).

Each input (4 bits) goes through the one-hot decoder (BE + 16 BP units). Its 16 BP outputs are
written into memory column MC[n], where n is the input's position in the current sequence
(MC0 = first value, MC1 = second, ...). Columns are never shifted. Each MC has 16 memory units
(MUs), one per BP.

- BP0 = 1 (input 0) starts a new sequence: every MU in every MC is cleared and n = 0.
- Inputs before the first BP0, and inputs after the last MC is full, are ignored until the next
  BP0. (Assumption: the user has not said what happens past 20 values.)

A sequence detector (SD) has one connection per step of its sequence: value v at step n is a
connection from MU row v in MC n. Its output is a band-pass unit on the sum of its connected MUs,
with range k - 0.5 .. k + 0.5 for k connections, so it fires (~1) when all k MUs are 1.

Learning, after each input, where `seq` is the current sequence so far:
1. If some SD's sequence starts with `seq`, the sequence is identified: nothing changes.
2. Else, if some SD's sequence equals `seq` minus its last value, add one connection (MC n, MU v)
   to it. If several could be, extend the one with the longest sequence (user's rule).
3. Else, create a new SD with connections for every value of `seq`.

An extended SD no longer fires for its old, shorter sequence (user's choice).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from multi_level_units.networks.one_hot_decoder import OneHotDecoder
from multi_level_units.units.band_pass import BandPass


def bits(value: int, n_bits: int = 4) -> Tensor:
    """The bits of value as written, x3 x2 x1 x0 (x_i has weight 2^i): 11 -> [1, 0, 1, 1]."""
    return torch.tensor([(value >> i) & 1 for i in range(n_bits - 1, -1, -1)], dtype=torch.float32)


@dataclass
class SequenceDetector:
    connections: list[tuple[int, int]] = field(default_factory=list)  # (MC index, MU row)

    @property
    def sequence(self) -> list[int]:
        return [row for _, row in self.connections]

    def __call__(self, mc: Tensor) -> Tensor:
        cols, rows = zip(*self.connections, strict=True)
        k = len(self.connections)
        s = mc[list(cols), list(rows)].sum().unsqueeze(-1)
        return BandPass(k - 0.5, k + 0.5)(s)


class SequenceMemory:
    def __init__(self, n_cols: int = 20, n_bits: int = 4, learn: bool = True):
        self.decoder = OneHotDecoder(n_bits)
        self.n_cols = n_cols
        self.mc = torch.zeros(n_cols, 2**n_bits)  # mc[n, v] = MU row v of MC n
        self.n = 0  # next MC to write
        self.started = False
        self.sequence: list[int] = []
        self.sds: list[SequenceDetector] = []
        self.learn = learn

    @torch.no_grad()
    def step(self, x: Tensor) -> Tensor:
        """Take one input (n_bits of 0/1); return every SD's output, shape (number of SDs,)."""
        y = self.decoder(x)
        if y[0] > 0.5:  # BP0 fired: new sequence
            self.mc.zero_()
            self.n = 0
            self.sequence = []
            self.started = True
        if self.started and self.n < self.n_cols:
            self.mc[self.n] = y
            self.sequence.append(int(y.argmax()))
            self.n += 1
            if self.learn:
                self._learn()
        return self.outputs()

    def outputs(self) -> Tensor:
        if not self.sds:
            return torch.zeros(0)
        return torch.stack([sd(self.mc) for sd in self.sds])

    def _learn(self) -> None:
        seq = self.sequence
        if any(sd.sequence[: len(seq)] == seq for sd in self.sds):
            return  # identified
        prefix = seq[:-1]
        candidates = [sd for sd in self.sds if sd.sequence == prefix and prefix]
        if candidates:
            longest = max(candidates, key=lambda sd: len(sd.connections))
            longest.connections.append((len(seq) - 1, seq[-1]))
        else:
            self.sds.append(SequenceDetector([(n, v) for n, v in enumerate(seq)]))
