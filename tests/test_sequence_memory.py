"""Sequence memory: BE -> 16 BPs -> memory columns MC0..MC19 -> sequence detectors (SDs).

Each input's 16 BP outputs are written into MC[n], n = step within the current sequence.
BP0 = 1 starts a new sequence: every MU is cleared and n = 0. An SD has one connection per step
(MC n, MU row v) and fires when all its connected MUs are 1.
"""

from __future__ import annotations

import pytest
import torch

from multi_level_units.networks.sequence_memory import SequenceMemory, bits


def feed(sm, values):
    out = None
    for v in values:
        out = sm.step(bits(v))
    return out


def test_bits_x0_is_weight_one():
    assert bits(1).tolist() == [0.0, 0.0, 0.0, 1.0]  # written x3 x2 x1 x0
    assert bits(11).tolist() == [1.0, 0.0, 1.0, 1.0]


def test_shapes():
    sm = SequenceMemory()
    assert sm.mc.shape == (20, 16)
    assert (sm.mc == 0).all() and sm.n == 0 and sm.sds == []


def test_values_go_to_mc_by_position_not_shifted():
    sm = SequenceMemory()
    feed(sm, [0, 5, 9])
    assert sm.mc.argmax(-1)[:3].tolist() == [0, 5, 9]
    assert torch.allclose(sm.mc[[0, 1, 2], [0, 5, 9]], torch.ones(3))
    assert (sm.mc[3:] == 0).all()
    assert sm.n == 3


def test_bp0_starts_new_sequence_and_clears_old_values():
    sm = SequenceMemory()
    feed(sm, [0, 5, 9, 3])
    feed(sm, [0, 7])
    assert sm.mc.argmax(-1)[:2].tolist() == [0, 7]
    assert (sm.mc[2:] == 0).all()
    assert sm.sequence == [0, 7]


def test_input_before_any_bp0_is_ignored():
    sm = SequenceMemory()
    feed(sm, [4, 5])
    assert (sm.mc == 0).all() and sm.sds == []


def test_inputs_past_last_column_are_ignored():
    sm = SequenceMemory(n_cols=3)
    feed(sm, [0, 1, 2, 3, 4])
    assert sm.sequence == [0, 1, 2]
    assert [sd.sequence for sd in sm.sds] == [[0, 1, 2]]
    assert sm.sds[0].inhibit_col is None  # nothing after the last column


def test_first_sequence_grows_one_sd():
    sm = SequenceMemory()
    feed(sm, [0, 1, 2])
    assert [sd.sequence for sd in sm.sds] == [[0, 1, 2]]
    assert sm.sds[0].connections == [(0, 0), (1, 1), (2, 2)]


def test_open_sd_grows_while_its_sequence_arrives():
    """While 0,1,2,3 arrives the first time, its SD goes 0 -> 0,1 -> 0,1,2 -> 0,1,2,3."""
    sm = SequenceMemory()
    seen = []
    for v in [0, 1, 2, 3]:
        sm.step(bits(v))
        seen.append([sd.sequence for sd in sm.sds])
    assert seen == [[[0]], [[0, 1]], [[0, 1, 2]], [[0, 1, 2, 3]]]
    assert not sm.sds[0].closed


def test_sd_closes_when_next_sequence_starts():
    sm = SequenceMemory()
    feed(sm, [0, 1, 2])
    assert not sm.sds[0].closed
    sm.step(bits(0))
    assert sm.sds[0].closed


def test_closed_sd_is_not_extended_a_new_sd_is_made():
    """0,1,2 ended, so 0,1,2,3 gets its own SD; the SD for 0,1,2 is kept."""
    sm = SequenceMemory()
    feed(sm, [0, 1, 2])
    feed(sm, [0, 1, 2, 3])
    assert [sd.sequence for sd in sm.sds] == [[0, 1, 2], [0, 1, 2, 3]]


def test_shorter_sequence_after_longer_gets_its_own_sd():
    """0,1,2 is a prefix of the known 0,1,2,3; when it ends, it gets an SD of its own."""
    sm = SequenceMemory()
    feed(sm, [0, 1, 2, 3])
    feed(sm, [0, 1, 2])
    assert [sd.sequence for sd in sm.sds] == [[0, 1, 2, 3]]  # not ended yet
    sm.step(bits(0))
    assert [sd.sequence for sd in sm.sds] == [[0, 1, 2, 3], [0, 1, 2]]


def test_sequence_ends_when_last_column_fills():
    sm = SequenceMemory(n_cols=3)
    feed(sm, [0, 1, 2])
    assert sm.sds[0].closed


def test_new_sd_when_no_sd_can_be_extended():
    sm = SequenceMemory()
    feed(sm, [0, 1, 2, 3])
    feed(sm, [0, 8, 3, 6, 2, 11])
    assert [sd.sequence for sd in sm.sds] == [[0, 1, 2, 3], [0, 8, 3, 6, 2, 11]]
    assert sm.sds[1].connections == [(0, 0), (1, 8), (2, 3), (3, 6), (4, 2), (5, 11)]


def test_diverging_sequence_gets_its_own_sd():
    """0,1,5 shares 0,1 with SD 0,1,2,3, but that SD already has step 2 = 2: a new SD."""
    sm = SequenceMemory()
    feed(sm, [0, 1, 2, 3])
    feed(sm, [0, 1, 5])
    assert [sd.sequence for sd in sm.sds] == [[0, 1, 2, 3], [0, 1, 5]]


def test_replaying_a_known_sequence_adds_nothing():
    sm = SequenceMemory()
    feed(sm, [0, 1, 2, 3])
    feed(sm, [0, 8, 3, 6, 2, 11])
    before = [list(sd.connections) for sd in sm.sds]
    feed(sm, [0, 1, 2, 3])
    feed(sm, [0, 8, 3])
    assert [sd.connections for sd in sm.sds] == before


def test_extends_the_sd_that_ends_where_the_sequence_does():
    """Only an SD whose whole sequence matches the current one so far is extended."""
    sm = SequenceMemory()
    feed(sm, [0, 1])
    feed(sm, [0, 2, 4])  # SDs: [0,1], [0,2,4]
    feed(sm, [0, 2, 4, 6])
    assert [sd.sequence for sd in sm.sds] == [[0, 1], [0, 2, 4], [0, 2, 4, 6]]


def test_sd_fires_for_its_sequence_only():
    sm = SequenceMemory()
    feed(sm, [0, 1, 2, 3])
    feed(sm, [0, 8, 3, 6, 2, 11])
    out = feed(sm, [0, 1, 2, 3])
    assert out[0] > 0.9 and out[1] < 0.1
    out = feed(sm, [0, 8, 3, 6, 2, 11])
    assert out[0] < 0.1 and out[1] > 0.9


def test_prefix_sd_turns_off_when_longer_sequence_continues():
    """Inhibiting connection: the SD for 0,1,2 is off once a value lands in MC3."""
    sm = SequenceMemory()
    feed(sm, [0, 1, 2])
    feed(sm, [0, 1, 2, 3])
    sm.learn = False
    assert sm.sds[0].inhibit_col == 3
    out = feed(sm, [0, 1, 2])
    assert out[0] > 0.9 and out[1] < 0.1  # SD 0,1,2 on (it can't know more may come)
    out = sm.step(bits(3))
    assert out[0] < 0.1 and out[1] > 0.9  # now only SD 0,1,2,3


def test_learning_off_changes_nothing():
    sm = SequenceMemory(learn=False)
    feed(sm, [0, 1, 2])
    assert sm.sds == []


@pytest.mark.parametrize("seq", [[0, 3, 3, 3], [0, 15, 15], [0]])
def test_repeated_values(seq):
    """A value can repeat; 0 can't appear mid-sequence, because BP0 = 1 starts a new one."""
    sm = SequenceMemory()
    feed(sm, seq)
    sm.learn = False
    out = feed(sm, seq)
    assert out[0] > 0.9


# Six sequences: four unique, plus a pair where one is a prefix of the other. Some repeat.
U1, U2, U3, U4 = [0, 5, 1, 9], [0, 8, 3, 6, 2, 11], [0, 14, 13], [0, 2, 4, 6, 8, 10, 12]
SHORT, LONG = [0, 3, 7], [0, 3, 7, 12, 15]
STREAM = [U1, SHORT, U2, U1, LONG, U3, SHORT, U2, U4, LONG, U3, U1]


def test_six_sequence_stream_assigns_each_sd_once():
    sm = SequenceMemory()
    feed(sm, [v for seq in STREAM for v in seq])
    # Six different sequences, six SDs, in order of first appearance; repeats add nothing.
    assert [sd.sequence for sd in sm.sds] == [U1, SHORT, U2, LONG, U3, U4]


def test_six_sequence_stream_each_sd_fires_for_its_own_sequence():
    sm = SequenceMemory()
    feed(sm, [v for seq in STREAM for v in seq])
    sm.learn = False
    for i, seq in enumerate([U1, SHORT, U2, LONG, U3, U4]):
        out = feed(sm, seq)
        assert out[i] > 0.9
        assert (out[torch.arange(len(out)) != i] < 0.1).all()


def test_six_sequence_stream_long_before_short():
    """Same sequences, LONG first: SHORT still gets its own SD when it ends."""
    sm = SequenceMemory()
    feed(sm, [v for seq in [LONG, U1, SHORT, U2, LONG, SHORT, U3, U4] for v in seq])
    sm.step(bits(0))  # end the last sequence
    assert sorted(map(tuple, (sd.sequence for sd in sm.sds))) == sorted(
        map(tuple, [LONG, U1, SHORT, U2, U3, U4])
    )
