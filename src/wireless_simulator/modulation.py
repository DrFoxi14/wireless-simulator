"""BPSK and Gray-coded QPSK symbol mapping."""

from __future__ import annotations

import numpy as np


def bits_per_symbol(modulation: str) -> int:
    modulation = modulation.upper()
    if modulation == "BPSK":
        return 1
    if modulation == "QPSK":
        return 2
    raise ValueError(f"Unsupported modulation: {modulation}")


def generate_symbols(
    users: int,
    symbol_count: int,
    modulation: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate random information bits and unit-energy complex symbols."""
    bps = bits_per_symbol(modulation)
    bits = rng.integers(0, 2, size=(users, symbol_count * bps), dtype=np.uint8)
    if modulation.upper() == "BPSK":
        symbols = (1.0 - 2.0 * bits.astype(float)).astype(np.complex128)
    else:
        b0 = bits[:, 0::2].astype(float)
        b1 = bits[:, 1::2].astype(float)
        symbols = ((1.0 - 2.0 * b0) + 1j * (1.0 - 2.0 * b1)) / np.sqrt(2.0)
    return bits, symbols


def demap_symbols(symbol_estimates: np.ndarray, modulation: str) -> np.ndarray:
    """Hard-decision demapper using the same Gray mapping as ``generate_symbols``."""
    estimates = np.asarray(symbol_estimates)
    if modulation.upper() == "BPSK":
        return (np.real(estimates) < 0).astype(np.uint8)
    if modulation.upper() == "QPSK":
        bits = np.empty((estimates.shape[0], estimates.shape[1] * 2), dtype=np.uint8)
        bits[:, 0::2] = (np.real(estimates) < 0).astype(np.uint8)
        bits[:, 1::2] = (np.imag(estimates) < 0).astype(np.uint8)
        return bits
    raise ValueError(f"Unsupported modulation: {modulation}")
