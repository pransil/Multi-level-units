"""Guards for every test: small CPU thread count."""

from __future__ import annotations

import os

import torch


def pytest_configure(config):
    torch.set_num_threads(min(4, os.cpu_count() or 1))  # tiny tensors gain nothing from more
