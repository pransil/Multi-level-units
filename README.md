# Multi-level units

Simple ML units, built and tested one at a time:

1. **Binary encoder (BE)**: output is a linear (weighted) sum of binary inputs. *(done)*
2. Stair-step units. *(planned)*
3. In-range units: 1 when the summed input is in a range, else 0. *(planned)*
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

## Commands

```bash
uv sync      # create/refresh .venv
./test       # lint + fast tests (what CI runs); read the RESULT line
./test fix   # ruff format + autofix
```
