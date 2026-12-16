"""Band-pass (BP): output near 1 when the summed input is in [low, high], near 0 otherwise.

Shape: generalized normal bell scaled to cross 0.5 at the edges, y = 2^(-|(s - c) / a|^p), with
c = (low + high) / 2, a = (high - low) / 2 and p = 3 by default, where s is the sum of the inputs.
"""

from __future__ import annotations

import pytest
import torch

from multi_level_units.units.band_pass import BandPass, generalized_bell


def test_formula_matches_hand_computed_values():
    s = torch.tensor([5.0, 7.0, 3.0, 9.0, 1.0])
    y = generalized_bell(s, center=5.0, half_width=2.0, p=3)
    # s=5: centre -> 1. s=7, 3: edges, |z|=1 -> 2^-1 = 0.5. s=9, 1: |z|=2 -> 2^-8 = 1/256.
    expected = torch.tensor([1.0, 0.5, 0.5, 1 / 256, 1 / 256])
    assert torch.allclose(y, expected, atol=1e-6)


def test_centre_and_half_width_come_from_range():
    bp = BandPass(low=3.0, high=7.0)
    assert bp.center.item() == 5.0
    assert bp.half_width.item() == 2.0
    assert bp.p == 3


def test_output_is_half_at_range_edges():
    bp = BandPass(low=3.0, high=7.0)
    y = bp(torch.tensor([[3.0], [7.0]]))
    assert torch.allclose(y, torch.tensor([0.5, 0.5]))


def test_near_one_well_inside_near_zero_well_outside():
    bp = BandPass(low=3.0, high=7.0)
    inside = bp(torch.tensor([[4.0], [5.0], [6.0]]))  # |z| <= 0.5 -> y >= 2^-0.125 > 0.9
    outside = bp(torch.tensor([[0.0], [10.0], [-5.0], [20.0]]))  # |z| >= 2.5 -> y < 0.005
    assert (inside > 0.9).all()
    assert (outside < 0.005).all()


def test_sums_its_inputs():
    """The unit acts on the sum of its inputs: [1, 2, 2] and [5] give the same output."""
    bp = BandPass(low=3.0, high=7.0)
    assert torch.allclose(bp(torch.tensor([1.0, 2.0, 2.0])), bp(torch.tensor([5.0])))
    assert torch.allclose(bp(torch.tensor([4.0, 4.0, 1.0])), bp(torch.tensor([9.0])))


def test_symmetric_about_centre():
    bp = BandPass(low=3.0, high=7.0)
    d = torch.linspace(0, 10, 41).unsqueeze(-1)
    assert torch.allclose(bp(5.0 + d), bp(5.0 - d))


def test_bounded_between_zero_and_one():
    bp = BandPass(low=-1.0, high=1.0)
    y = bp(torch.linspace(-100, 100, 2001).unsqueeze(-1))
    assert (y >= 0).all() and (y <= 1).all()


def test_monotone_rising_below_centre_falling_above():
    bp = BandPass(low=3.0, high=7.0)
    below = bp(torch.linspace(-5, 5, 101).unsqueeze(-1))
    above = bp(torch.linspace(5, 15, 101).unsqueeze(-1))
    assert (below.diff() >= 0).all()
    assert (above.diff() <= 0).all()


def test_larger_p_gives_sharper_edges():
    """Inside the range, higher p is closer to 1; outside, closer to 0."""
    soft, sharp = BandPass(3.0, 7.0, p=1), BandPass(3.0, 7.0, p=3)
    x_in, x_out = torch.tensor([6.0]), torch.tensor([8.0])
    assert sharp(x_in) > soft(x_in)
    assert sharp(x_out) < soft(x_out)


def test_batch_shapes():
    bp = BandPass(0.0, 1.0)
    assert bp(torch.zeros(3)).shape == ()
    assert bp(torch.zeros(7, 3)).shape == (7,)
    assert bp(torch.zeros(2, 5, 3)).shape == (2, 5)


@pytest.mark.parametrize(("low", "high"), [(1.0, 1.0), (2.0, 1.0)])
def test_rejects_empty_range(low, high):
    with pytest.raises(ValueError, match="low"):
        BandPass(low, high)


def test_rejects_non_positive_p():
    with pytest.raises(ValueError, match="p"):
        BandPass(0.0, 1.0, p=0)


def test_module_matches_function():
    bp = BandPass(low=-2.0, high=6.0, p=3)
    s = torch.linspace(-10, 14, 97)
    assert torch.allclose(bp(s.unsqueeze(-1)), generalized_bell(s, 2.0, 4.0, 3), atol=1e-6)


def test_does_not_change_its_input():
    bp = BandPass(low=3.0, high=7.0)
    x = torch.tensor([[1.0, 2.0], [9.0, 0.5]])
    before = x.clone()
    bp(x)
    s = x.sum(-1)
    generalized_bell(s, 5.0, 2.0, 3)
    assert torch.equal(x, before) and torch.equal(s, before.sum(-1))


def test_gradient_flows_to_input():
    """Fixed unit, but an upstream learner can still train through it."""
    bp = BandPass(low=3.0, high=7.0)
    x = torch.tensor([[2.0, 4.0]], requires_grad=True)  # s = 6: above centre, y falling
    bp(x).sum().backward()
    assert x.grad is not None and (x.grad < 0).all()


def test_bp_has_no_trainable_parameters():
    assert list(BandPass(0.0, 1.0).parameters()) == []


def test_works_on_binary_encoder_output():
    """BE -> BP: fires for 4-bit codes 5..9 (edges at 4.5 and 9.5 give 0.5), not for the rest."""
    from multi_level_units.units.binary_encoder import BinaryEncoder, truth_table

    be, bp = BinaryEncoder(4), BandPass(low=4.5, high=9.5)
    x, codes = truth_table(4)
    y = bp(be(x).unsqueeze(-1))
    in_band = (codes >= 5) & (codes <= 9)
    assert (y[in_band] > 0.5).all()
    assert (y[~in_band] < 0.5).all()
