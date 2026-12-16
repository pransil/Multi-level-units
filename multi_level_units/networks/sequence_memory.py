"""Sequence memory: BE -> 16 BPs -> memory columns MC0..MC19 -> sequence detectors (SDs).

Each input (4 bits) goes through the one-hot decoder (BE + 16 BP units). Its 16 BP outputs are
written into memory column MC[n], where n is the input's position in the current sequence
(MC0 = first value, MC1 = second, ...). Columns are never shifted. Each MC has 16 memory units
(MUs), one per BP.

- BP0 = 1 (input 0) starts a new sequence: every MU in every MC is cleared and n = 0.
- Inputs before the first BP0, and inputs after the last MC is full, are ignored until the next
  BP0. (Assumption: the user has not said what happens past 20 values.)

A sequence detector (SD) has one connection per step of its sequence: value v at step n is a
connection from MU row v in MC n. It also has one inhibiting connection from the column after its
last value (MC k for k values, if there is one), so it turns off when a longer sequence goes on
past it. Its output is a band-pass unit on (sum of its connected MUs) - (sum of MC k), with range
k - 0.5 .. k + 0.5, so it fires (~1) when all k MUs are 1 and MC k is empty.

An SD is open while its sequence is arriving, and closed once that sequence ends. A sequence ends
when the next one starts (BP0 = 1) or when the last MC fills.

Learning, after each input, where `seq` is the current sequence so far:
1. If some SD's sequence starts with `seq`, the sequence is identified so far: nothing changes.
2. Else, if an SD's sequence equals `seq` minus its last value: if that SD is open, add one
   connection (MC n, MU v) to it; if it is closed, make a new SD with its connections plus that
   one. If several could be used, use the one with the longest sequence (user's rule).
3. Else, create a new SD with connections for every value of `seq`.

When a sequence ends: the SD whose sequence equals it is closed; if there is none (the sequence
was a prefix of a longer known one), a new closed SD is made for it. So every sequence seen gets
exactly one SD, including one that is a prefix of another.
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
    n_cols: int = 20
    closed: bool = False

    @property
    def sequence(self) -> list[int]:
        return [row for _, row in self.connections]

    @property
    def inhibit_col(self) -> int | None:
        """The MC right after the last value, which inhibits this SD; None if there is none."""
        k = len(self.connections)
        return k if k < self.n_cols else None

    def __call__(self, mc: Tensor) -> Tensor:
        cols, rows = zip(*self.connections, strict=True)
        k = len(self.connections)
        s = mc[list(cols), list(rows)].sum()
        if self.inhibit_col is not None:
            s = s - mc[self.inhibit_col].sum()
        return BandPass(k - 0.5, k + 0.5)(s.unsqueeze(-1))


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
        if y[0] > 0.5:  # BP0 fired: the old sequence ends, a new one starts
            if self.started and self.n < self.n_cols:
                self._end_sequence()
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
            if self.n == self.n_cols:
                self._end_sequence()
        return self.outputs()

    def outputs(self) -> Tensor:
        if not self.sds:
            return torch.zeros(0)
        return torch.stack([sd(self.mc) for sd in self.sds])

    def _new_sd(self, connections: list[tuple[int, int]], closed: bool = False) -> None:
        self.sds.append(SequenceDetector(connections, n_cols=self.n_cols, closed=closed))

    def _learn(self) -> None:
        seq = self.sequence
        if any(sd.sequence[: len(seq)] == seq for sd in self.sds):
            return  # identified so far
        prefix, step = seq[:-1], (len(seq) - 1, seq[-1])
        candidates = [sd for sd in self.sds if sd.sequence == prefix and prefix]
        if not candidates:
            self._new_sd([(n, v) for n, v in enumerate(seq)])
            return
        longest = max(candidates, key=lambda sd: len(sd.connections))
        if longest.closed:
            self._new_sd([*longest.connections, step])
        else:
            longest.connections.append(step)

    def _end_sequence(self) -> None:
        if not self.learn or not self.sequence:
            return
        exact = [sd for sd in self.sds if sd.sequence == self.sequence]
        if exact:
            exact[0].closed = True
        else:
            self._new_sd([(n, v) for n, v in enumerate(self.sequence)], closed=True)
