"""Binary encoder (BE): output = weighted sum of binary inputs, 0000 -> 0 ... 1111 -> 15.

Inputs are written left to right, most significant bit first, so x[..., 0] is the leftmost bit.
"""

from __future__ import annotations

import pytest
import torch

from multi_level_units.units.binary_encoder import BinaryEncoder, train_to_table, truth_table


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
    """f(a + b) = f(a) + f(b) - f(0) for any inputs: the unit is linear (affine)."""
    be = BinaryEncoder(4, learnable=True, init="random", seed=3)
    a = torch.tensor([1.0, 0.0, 1.0, 0.0])
    b = torch.tensor([0.0, 1.0, 0.0, 0.0])
    zero = torch.zeros(4)
    assert torch.allclose(be(a + b, check=False), be(a) + be(b) - be(zero))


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


def test_fixed_be_has_no_trainable_parameters():
    assert list(BinaryEncoder(4).parameters()) == []


def test_learnable_be_has_trainable_weight_and_bias():
    be = BinaryEncoder(4, learnable=True)
    assert sum(p.numel() for p in be.parameters() if p.requires_grad) == 5


def test_random_init_is_deterministic_by_seed():
    a = BinaryEncoder(4, learnable=True, init="random", seed=0)
    b = BinaryEncoder(4, learnable=True, init="random", seed=0)
    c = BinaryEncoder(4, learnable=True, init="random", seed=1)
    assert torch.equal(a.weight, b.weight)
    assert not torch.equal(a.weight, c.weight)


def test_random_init_does_not_start_at_the_answer():
    be = BinaryEncoder(4, learnable=True, init="random", seed=0)
    x, y = truth_table(4)
    assert (be(x) - y).abs().max().item() > 1.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_learnable_be_learns_the_table_from_random_init(seed):
    """Trained on the 16 rows, the weights go to 8,4,2,1 and the bias to 0."""
    be = BinaryEncoder(4, learnable=True, init="random", seed=seed)
    losses = train_to_table(be, steps=2000, lr=0.05)
    assert losses[-1] < losses[0]
    assert losses[-1] < 1e-6
    assert torch.allclose(be.weight.detach(), torch.tensor([8.0, 4.0, 2.0, 1.0]), atol=1e-3)
    assert abs(be.bias.item()) < 1e-3
    x, y = truth_table(4)
    assert torch.equal(be(x).detach().round(), y)


def test_training_a_fixed_be_is_refused():
    with pytest.raises(ValueError, match="learnable"):
        train_to_table(BinaryEncoder(4), steps=10, lr=0.1)
