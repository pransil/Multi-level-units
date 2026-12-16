"""Binary encoder (BE): output = weighted sum of binary inputs, 0000 -> 0 ... 1111 -> 15.

Inputs are written left to right, most significant bit first, so x[..., 0] is the leftmost bit.
"""

from __future__ import annotations

import pytest
import torch

from multi_level_units.units.binary_encoder import BinaryEncoder, truth_table


def test_truth_table_is_the_users_table():
    x, y = truth_table(4)
    assert x.shape == (16, 4) and y.shape == (16,)
    rows = {"".join(str(int(b)) for b in xi): int(yi) for xi, yi in zip(x, y, strict=True)}
    assert rows["0000"] == 0
    assert rows["0001"] == 1
    assert rows["0010"] == 2
    assert rows["0011"] == 3
    assert rows["0100"] == 4
    assert rows["1000"] == 8
    assert rows["1111"] == 15
    assert sorted(rows.values()) == list(range(16))


def test_fixed_be_reproduces_table_exactly():
    be = BinaryEncoder(4)
    x, y = truth_table(4)
    assert torch.equal(be(x), y)


def test_fixed_weights_are_place_values_msb_first():
    be = BinaryEncoder(4)
    assert be.weight.tolist() == [8.0, 4.0, 2.0, 1.0]
    assert be.bias.item() == 0.0


def test_position_matters():
    """Same number of ones, different positions, different outputs."""
    be = BinaryEncoder(4)
    out = be(torch.tensor([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]]))
    assert out.tolist() == [1.0, 8.0]


@pytest.mark.parametrize("n_bits", [1, 2, 3, 5, 8])
def test_other_widths(n_bits):
    be = BinaryEncoder(n_bits)
    x, y = truth_table(n_bits)
    assert x.shape == (2**n_bits, n_bits)
    assert torch.equal(be(x), y)


def test_output_is_linear_in_inputs():
    """For inputs with no 1 in common, f(a + b) = f(a) + f(b) - f(0): the unit is linear."""
    be = BinaryEncoder(4)
    x, _ = truth_table(4)
    zero = torch.zeros(4)
    for a in x:
        for b in x:
            if (a * b).sum() == 0:
                assert be(a + b) == be(a) + be(b) - be(zero)


def test_batch_shapes():
    be = BinaryEncoder(4)
    assert be(torch.zeros(4)).shape == ()
    assert be(torch.zeros(7, 4)).shape == (7,)
    assert be(torch.zeros(2, 3, 4)).shape == (2, 3)


def test_rejects_non_binary_input():
    be = BinaryEncoder(4)
    with pytest.raises(ValueError, match="binary"):
        be(torch.tensor([0.0, 0.5, 1.0, 0.0]))


def test_rejects_wrong_width():
    be = BinaryEncoder(4)
    with pytest.raises(ValueError, match="4"):
        be(torch.zeros(3))


def test_be_has_no_trainable_parameters():
    assert list(BinaryEncoder(4).parameters()) == []
