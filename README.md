# Multi-level units

Simple ML units, built and tested one at a time:

1. **Binary encoder (BE)**: output is a linear (weighted) sum of binary inputs. *(done)*
2. Stair-step units. *(planned)*
3. **Band-pass (BP)**: near 1 when the summed input is in a range, near 0 otherwise (generalized normal bell, p=3). *(done)*
4. Out-of-range units: 0 when the summed input is in a range, else 1. *(planned)*

## Binary encoder

`multi_level_units/units/binary_encoder.py`

    y = sum_i w_i * x_i + b,   x_i in {0, 1}

Inputs are ordered as the number is written, leftmost (most significant) bit first, so position
matters: `0001 -> 1` but `1000 -> 8`. With weights `[8, 4, 2, 1]` and bias `0` the unit gives

| input | output |
|-------|--------|
| 0000  | 0      |
| 0001  | 1      |
| 0010  | 2      |
| 0011  | 3      |
| 0100  | 4      |
| ...   | ...    |
| 1111  | 15     |

```python
import torch
from multi_level_units.units.binary_encoder import BinaryEncoder

be = BinaryEncoder(4)  # weights [8, 4, 2, 1], bias 0
be(torch.tensor([0.0, 0.0, 1.0, 1.0]))  # tensor(3.)
```

- `n_bits` sets the width (default 4); the weights are always the place values for that width.
- The weights are fixed, not learned.
- Inputs must be 0 or 1, and the last dimension must be `n_bits` (a `ValueError` otherwise).

## Band-pass

`multi_level_units/units/band_pass.py`

    s = sum_i x_i
    y = 2^(-|(s - c) / a|^p),   c = (low + high) / 2,   a = (high - low) / 2,   p = 3

This is the generalized normal (generalized Gaussian) bell, scaled so that it is 1 at the centre
of the range, exactly 0.5 at `low` and `high`, and falls quickly towards 0 outside; larger `p`
gives sharper edges. It was chosen as the cheapest bell shape to compute (see PR 2). With `low=3`,
`high=7`:

| s   | 0      | 2      | 3   | 4      | 5   | 6      | 7   | 8      | 10     |
|-----|--------|--------|-----|--------|-----|--------|-----|--------|--------|
| y   | 0.0000 | 0.0964 | 0.5 | 0.9170 | 1.0 | 0.9170 | 0.5 | 0.0964 | 0.0000 |

(0.0000 is rounded; at s=0 and s=10, y = 2^-15.6, about 2e-5.)

```python
import torch
from multi_level_units.units.band_pass import BandPass

bp = BandPass(low=3.0, high=7.0)  # p=3
bp(torch.tensor([1.0, 2.0, 2.0]))  # inputs sum to 5: tensor(1.)
```

- The unit sums its inputs over the last dimension; to feed it one number, give it shape `(..., 1)`.
- The range and `p` are fixed, not learned. `low < high` and `p > 0` are required (`ValueError` otherwise).

## One-hot decoder (BE -> 16 BPs)

`multi_level_units/networks/one_hot_decoder.py`

![One-hot decoder diagram](docs/one_hot_decoder.svg)

A 4-bit BE turns the bits into s = 0..15, and that number goes to 16 BP units. BP k covers the
range k-0.5..k+0.5, so input code k gives y_k = 1. Its two neighbours get 2^-8 (about 0.004), and
every other output is below 1e-19. Thresholding at 0.5, or taking the argmax, gives an exact
one-hot for all 16 inputs (`tests/test_one_hot_decoder.py`).

```python
import torch
from multi_level_units.networks.one_hot_decoder import OneHotDecoder

net = OneHotDecoder(4)
net(torch.tensor([1.0, 0.0, 1.0, 1.0])).argmax()  # tensor(11)
```

## Sequence memory and sequence detectors (SDs)

`multi_level_units/networks/sequence_memory.py`

![Sequence detectors diagram](docs/sequence_detectors.svg)

Each input goes through the one-hot decoder, and its 16 BP outputs are written into memory column
MC[n] (16 memory units, MUs, per column), where n is the input's position in the current sequence.
Input 0 (BP0 = 1) starts a new sequence and clears every MC. A sequence detector (SD) has one
connection per step, from MU row v of MC n, and fires when all its connected MUs are 1.

Each SD also has one inhibiting connection from the column after its last value, so it turns off
when a longer sequence carries on past it. An SD is open while its sequence arrives and closed
once that sequence ends (next 0, or MC19 filled).

Learning after each input: if an SD's sequence starts with the current one, nothing changes; else
the SD (longest, if several) whose sequence is the current one minus its last value is extended
if open, or copied with one more connection if closed; else a new SD is created. When a sequence
ends without an SD of its own (a prefix of a longer one), it gets a new closed SD. So a prefix
(0,3,7) and the longer sequence (0,3,7,12,15) each get their own SD. Inputs past MC19 are ignored
until the next 0. Result on a 12-sequence test stream: `docs/six_sequence_result.svg`.

```python
from multi_level_units.networks.sequence_memory import SequenceMemory, bits

sm = SequenceMemory()
for seq in ([0, 1, 2], [0, 1, 2, 3], [0, 8, 3, 6, 2, 11]):
    for v in seq:
        out = sm.step(bits(v))
[sd.sequence for sd in sm.sds]  # [[0, 1, 2], [0, 1, 2, 3], [0, 8, 3, 6, 2, 11]]
```

## Commands

```bash
uv sync      # create/refresh .venv
./test       # lint + fast tests (what CI runs); read the RESULT line
./test fix   # ruff format + autofix
```
