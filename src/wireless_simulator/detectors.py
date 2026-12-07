"""Linear multiuser detectors for a stacked distributed-receiver observation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetectionResult:
    symbol_estimates: np.ndarray  # (users, symbols)
    filter_matrix: np.ndarray  # (users, observations)
    effective_channel: np.ndarray  # filter_matrix @ true_channel
    detector_name: str


def build_linear_filter(
    channel_estimate: np.ndarray,
    noise_variance: float,
    detector: str,
) -> np.ndarray:
    """Return a linear detector W such that estimates = W @ received_samples."""
    h = np.asarray(channel_estimate, dtype=np.complex128)
    gram_rhs = h.conj().T
    gram = gram_rhs @ h

    if detector == "matched_filter":
        norms = np.real(np.diag(gram))
        norms = np.maximum(norms, np.finfo(float).tiny)
        return gram_rhs / norms[:, None]
    if detector == "decorrelator":
        return np.linalg.pinv(h, rcond=1e-10)
    if detector == "mmse":
        regularized = gram + max(float(noise_variance), 0.0) * np.eye(gram.shape[0])
        try:
            return np.linalg.solve(regularized, gram_rhs)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(regularized) @ gram_rhs
    raise ValueError(f"Unknown detector: {detector}")


def detect(
    received: np.ndarray,
    channel_estimate: np.ndarray,
    true_channel: np.ndarray,
    noise_variance: float,
    detector: str,
) -> DetectionResult:
    filter_matrix = build_linear_filter(channel_estimate, noise_variance, detector)
    estimates = filter_matrix @ received
    effective = filter_matrix @ true_channel
    return DetectionResult(
        symbol_estimates=estimates,
        filter_matrix=filter_matrix,
        effective_channel=effective,
        detector_name=detector,
    )
