"""One-hot decoder: a 4-bit BE feeds 16 BP units; BP k fires for code k only.

bits (4) -> BE -> s in {0..15} -> BP_0 ... BP_15 -> 16 outputs, one of them ~1
"""

from __future__ import annotations

import torch

from multi_level_units.networks.one_hot_decoder import OneHotDecoder
from multi_level_units.units.band_pass import BandPass
from multi_level_units.units.binary_encoder import BinaryEncoder, truth_table


def test_wiring_is_one_be_and_16_bps():
    net = OneHotDecoder(4)
    assert isinstance(net.be, BinaryEncoder) and net.be.n_bits == 4
    assert len(net.bps) == 16 and all(isinstance(bp, BandPass) for bp in net.bps)


def test_bp_k_is_centred_on_k_with_edges_half_way_to_neighbours():
    net = OneHotDecoder(4)
    for k, bp in enumerate(net.bps):
        assert bp.center.item() == k
        assert bp.half_width.item() == 0.5


def test_output_shape():
    net = OneHotDecoder(4)
    assert net(torch.zeros(4)).shape == (16,)
    assert net(torch.zeros(7, 4)).shape == (7, 16)


def test_every_input_fires_its_own_output_only():
    net = OneHotDecoder(4)
    x, codes = truth_table(4)
    y = net(x)  # (16, 16): row = input code, column = BP
    assert torch.equal(y.argmax(-1), codes.long())
    assert torch.equal((y > 0.5).float(), torch.eye(16))


def test_hot_output_is_one_and_others_are_near_zero():
    net = OneHotDecoder(4)
    x, _ = truth_table(4)
    y = net(x)
    off = y[~torch.eye(16, dtype=torch.bool)]
    assert torch.allclose(y.diagonal(), torch.ones(16))
    # The nearest neighbour is the largest off value: |z| = 2 -> 2^-8.
    assert torch.isclose(off.max(), torch.tensor(2.0**-8))


def test_matches_be_then_each_bp_by_hand():
    net = OneHotDecoder(4)
    x = torch.tensor([1.0, 0.0, 1.0, 1.0])  # 11
    s = net.be(x).unsqueeze(-1)
    expected = torch.stack([bp(s) for bp in net.bps], -1)
    assert torch.equal(net(x), expected)
    assert net(x).argmax().item() == 11


def test_other_width():
    net = OneHotDecoder(3)
    x, codes = truth_table(3)
    assert torch.equal((net(x) > 0.5).float(), torch.eye(8))


def test_no_trainable_parameters():
    assert list(OneHotDecoder(4).parameters()) == []
