# Multi-level units → sequence detector

This repo started as **multi-level units**: small units whose output is a simple function of their
summed input (linear, stair-step, in-range, out-of-range). Two of those units are built:
the **binary encoder (BE)** and the **band-pass (BP)** unit. They have since been wired into a
larger system, a **sequence detector**. It reads a stream of 4-bit inputs, stores the current
sequence in memory columns, and learns one **sequence detector (SD)** unit per distinct sequence it
sees, each firing only for its own sequence.

## The system after learning

![System after learning a 12-sequence test stream: 6 sequence detectors](docs/six_sequence_result.svg)

This is the state after the test stream in `tests/test_sequence_memory.py`: 12 sequences built
from 6 different ones, with repeats. Four are unique (U1 = 0,5,1,9, U2 = 0,8,3,6,2,11,
U3 = 0,14,13, U4 = 0,2,4,6,8,10,12), and SHORT = 0,3,7 is a prefix of LONG = 0,3,7,12,15. It learned
exactly 6 SDs, one per sequence; the repeats added nothing. Replayed with learning off, each SD
gives 1.000 on its own sequence and at most 0.003 on the others.

## How it works

Input flows left to right:

    4 bits -> BE -> 16 BPs (one-hot) -> memory columns MC0..MC19 -> sequence detectors SD0, SD1, ...

1. **Binary encoder (BE).** Turns 4 bits into a number s = 0..15. Bit x_i has weight 2^i
   (x0 = ×1 ... x3 = ×8).
2. **Band-pass (BP) column.** 16 BP units; BP k covers the range k−0.5..k+0.5, so for input k,
   BP k outputs 1 and the others about 0 (one-hot).
3. **Memory columns (MCs).** 20 columns MC0..MC19 (times t0..t19 within a sequence), each with 16
   memory units (MUs), one per BP. The n-th value of the current sequence is copied into MC n;
   nothing shifts. Input 0 (BP0 = 1) starts a new sequence: every MU is cleared and writing starts
   again at MC0. Inputs past MC19 are ignored until the next 0.
4. **Sequence detectors (SDs).** An SD has one connection per step of its sequence (value v at
   step n connects from MU row v of MC n), plus one inhibiting connection from the column after its
   last value. Its output is a BP unit on (sum of its connected MUs) − (sum of that next column),
   centred on its number of connections, so it fires when every step matches and the sequence has
   not gone on past it.

### Learning rules

After each input, with the current sequence so far:

1. If an existing SD's sequence starts with it, it is identified so far: nothing changes.
2. Otherwise, find the SD whose sequence is the current one minus its last value (the longest, if
   several). If that SD is still **open**, add one connection to it. If it is **closed**, make a
   new SD with its connections plus the new one.
3. Otherwise, create a new SD for the whole current sequence.

An SD is open while its sequence is arriving and is **closed** when that sequence ends, when the
next 0 arrives or MC19 fills. A sequence that ends without an SD of its own (because it is a
prefix of a longer known one) gets a new closed SD at that point. So a prefix such as SHORT and
the longer LONG each get their own SD, in either order. While LONG plays, SHORT's SD fires at the
7, then turns off when 12 lands in MC3.

```python
from multi_level_units.networks.sequence_memory import SequenceMemory, bits

sm = SequenceMemory()  # 20 MCs, 4-bit inputs, learning on
for seq in ([0, 3, 7], [0, 3, 7, 12, 15], [0, 8, 3, 6, 2, 11]):
    for v in seq:
        out = sm.step(bits(v))  # out[i] = output of SD i
[sd.sequence for sd in sm.sds]  # [[0, 3, 7], [0, 3, 7, 12, 15], [0, 8, 3, 6, 2, 11]]
```

`bits(v)` gives the 4 bits as the number is written (x3 x2 x1 x0), so `bits(11)` is `[1, 0, 1, 1]`.
Set `sm.learn = False` to replay without learning.

## The units

### Binary encoder (BE)

`multi_level_units/units/binary_encoder.py`

    y = sum_i w_i * x_i,   x_i in {0, 1},   w = [8, 4, 2, 1]

The input tensor is in written order (most significant bit first), so `0001 -> 1` and
`1000 -> 8`; `0000 -> 0 ... 1111 -> 15`. The weights are fixed, not learned. Inputs must be 0 or 1
and the last dimension must be `n_bits` (`ValueError` otherwise).

### Band-pass (BP)

`multi_level_units/units/band_pass.py`

    s = sum_i x_i
    y = 2^(-|(s - c) / a|^p),   c = (low + high) / 2,   a = (high - low) / 2,   p = 3

A generalized normal (generalized Gaussian) bell: 1 at the centre of the range, exactly 0.5 at
`low` and `high`, falling quickly to 0 outside. Of the bell shapes tried, it was the fastest to
compute. With `low=3`, `high=7`:

| s | 0 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| y | 2e-5 | 0.0964 | 0.5 | 0.9170 | 1.0 | 0.9170 | 0.5 | 0.0964 | 2e-5 |

The range and `p` are fixed, not learned; `low < high` and `p > 0` are required.

### One-hot decoder (BE → 16 BPs)

`multi_level_units/networks/one_hot_decoder.py`

![One-hot decoder](docs/one_hot_decoder.svg)

For every input k (0..15), output k is 1.0, its two neighbours are 2^-8 (about 0.004), and the
rest are below 1e-19, so the argmax or a 0.5 threshold gives an exact one-hot.

## Code map

| Path | What |
|---|---|
| `multi_level_units/units/binary_encoder.py` | BE unit |
| `multi_level_units/units/band_pass.py` | BP unit |
| `multi_level_units/networks/one_hot_decoder.py` | BE → 16 BPs |
| `multi_level_units/networks/sequence_memory.py` | MCs, SDs, learning rules |
| `tests/` | one test file per module, including the 12-sequence stream |
| `docs/` | diagrams (`six_sequence_result.svg` is the learned system above) |

Not built yet, from the original plan: stair-step units, and out-of-range units (0 inside a range,
1 outside).

## Commands

```bash
uv sync      # create/refresh .venv
./test       # lint + fast tests (what CI runs); read the RESULT line
./test fix   # ruff format + autofix
```
