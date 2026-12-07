"""Spreading-signature generation.

The random family is a deterministic random bipolar signature set. It is useful for
Monte Carlo experiments but is NOT claimed to be a standardized Gold/Kasami family.
The Walsh family is exactly orthogonal only under ideal chip synchrony and a flat channel.
"""

from __future__ import annotations

import numpy as np


def hadamard_matrix(order: int) -> np.ndarray:
    """Return a Sylvester Hadamard matrix for power-of-two ``order``."""
    if order < 1 or order & (order - 1):
        raise ValueError("Hadamard order must be a positive power of two")
    h = np.array([[1.0]])
    while h.shape[0] < order:
        h = np.block([[h, h], [h, -h]])
    return h


def generate_spreading_codes(
    users: int,
    spreading_factor: int,
    family: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate ``users x spreading_factor`` unit-energy bipolar signatures."""
    if users < 1 or spreading_factor < 2:
        raise ValueError("users must be >=1 and spreading_factor >=2")

    if family == "walsh":
        if spreading_factor & (spreading_factor - 1):
            raise ValueError("Walsh spreading factor must be a power of two")
        if users > spreading_factor:
            raise ValueError("more Walsh users than available orthogonal codes")
        codes = hadamard_matrix(spreading_factor)[:users]
    elif family == "random":
        codes = rng.choice(np.array([-1.0, 1.0]), size=(users, spreading_factor))
    else:
        raise ValueError(f"Unsupported code family: {family}")

    return np.asarray(codes / np.sqrt(spreading_factor), dtype=np.complex128)
