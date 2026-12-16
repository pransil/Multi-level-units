"""One-hot decoder: a binary encoder (BE) feeding one band-pass (BP) unit per code.

    bits x (n) --> BE --> s = 0 .. 2^n - 1 --+--> BP_0  (range -0.5 .. 0.5)  --> y_0
                                             +--> BP_1  (range  0.5 .. 1.5)  --> y_1
                                             ...
                                             +--> BP_15 (range 14.5 .. 15.5) --> y_15

BP k is centred on k with edges half way to its neighbours, so code k gives y_k = 1, its
neighbours get 2^-8 (about 0.004), and every other output is smaller still. Thresholding at 0.5
or taking the argmax gives an exact one-hot. Nothing is learned.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from multi_level_units.units.band_pass import BandPass
from multi_level_units.units.binary_encoder import BinaryEncoder


class OneHotDecoder(nn.Module):
    def __init__(self, n_bits: int = 4, p: float = 3):
        super().__init__()
        self.be = BinaryEncoder(n_bits)
        self.bps = nn.ModuleList(BandPass(k - 0.5, k + 0.5, p=p) for k in range(2**n_bits))

    def forward(self, x: Tensor) -> Tensor:
        """x: (..., n_bits) of 0s and 1s -> (..., 2^n_bits)."""
        s = self.be(x).unsqueeze(-1)  # each BP sums its inputs; here it has one, the BE output
        return torch.stack([bp(s) for bp in self.bps], dim=-1)
