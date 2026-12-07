"""Continuous-time-equivalent complex-baseband waveform primitives.

These functions are a higher-fidelity signal-generation layer than the v0.1
chip-block channel model. They are building blocks for subsequent integration;
they do not yet replace the v0.1 Monte Carlo detector path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PulseShapedSignal:
    samples: np.ndarray
    taps: np.ndarray
    samples_per_symbol: int
    group_delay_samples: int


def root_raised_cosine(
    rolloff: float = 0.25,
    span_symbols: int = 8,
    samples_per_symbol: int = 4,
) -> np.ndarray:
    """Return unit-energy root-raised-cosine FIR taps.

    Time is expressed in symbol periods. The tap count is
    span_symbols * samples_per_symbol + 1 and the response is symmetric.
    """
    if not 0.0 <= rolloff <= 1.0:
        raise ValueError("rolloff must be in [0, 1]")
    if span_symbols < 2 or span_symbols % 2:
        raise ValueError("span_symbols must be an even integer >= 2")
    if samples_per_symbol < 2:
        raise ValueError("samples_per_symbol must be >= 2")

    half = span_symbols * samples_per_symbol // 2
    t = np.arange(-half, half + 1, dtype=np.float64) / samples_per_symbol
    taps = np.empty_like(t)

    for index, value in enumerate(t):
        if abs(value) < 1e-12:
            taps[index] = 1.0 + rolloff * (4.0 / np.pi - 1.0)
        elif rolloff > 0.0 and abs(abs(4.0 * rolloff * value) - 1.0) < 1e-10:
            angle = np.pi / (4.0 * rolloff)
            taps[index] = (
                rolloff
                / np.sqrt(2.0)
                * (
                    (1.0 + 2.0 / np.pi) * np.sin(angle)
                    + (1.0 - 2.0 / np.pi) * np.cos(angle)
                )
            )
        elif rolloff == 0.0:
            taps[index] = np.sinc(value)
        else:
            numerator = (
                np.sin(np.pi * value * (1.0 - rolloff))
                + 4.0 * rolloff * value
                * np.cos(np.pi * value * (1.0 + rolloff))
            )
            denominator = np.pi * value * (1.0 - (4.0 * rolloff * value) ** 2)
            taps[index] = numerator / denominator

    energy = float(np.sum(taps * taps))
    if not np.isfinite(energy) or energy <= 0.0:
        raise ArithmeticError("RRC filter normalization failed")
    return taps / np.sqrt(energy)


def pulse_shape(
    symbols: np.ndarray,
    samples_per_symbol: int = 4,
    rolloff: float = 0.25,
    span_symbols: int = 8,
) -> PulseShapedSignal:
    """Upsample complex symbols and apply an RRC transmit filter."""
    values = np.asarray(symbols, dtype=np.complex128)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("symbols must be a non-empty one-dimensional array")
    taps = root_raised_cosine(rolloff, span_symbols, samples_per_symbol)
    upsampled = np.zeros(values.size * samples_per_symbol, dtype=np.complex128)
    upsampled[::samples_per_symbol] = values
    samples = np.convolve(upsampled, taps, mode="full")
    return PulseShapedSignal(
        samples=samples,
        taps=taps,
        samples_per_symbol=samples_per_symbol,
        group_delay_samples=(taps.size - 1) // 2,
    )


def apply_fractional_delay(
    signal: np.ndarray,
    delay_samples: float,
    half_length: int = 12,
) -> np.ndarray:
    """Apply a band-limited fractional delay using a windowed-sinc interpolator.

    The output has the same number of samples as the input. Samples outside the
    finite record are treated as zero. Positive delay moves the waveform later.
    """
    values = np.asarray(signal, dtype=np.complex128)
    if values.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    if not np.isfinite(delay_samples):
        raise ValueError("delay_samples must be finite")
    if half_length < 4:
        raise ValueError("half_length must be >= 4")

    output = np.zeros_like(values)
    offsets = np.arange(-half_length + 1, half_length + 1)
    window = np.kaiser(offsets.size, beta=8.6)
    for output_index in range(values.size):
        source_position = output_index - delay_samples
        center = int(np.floor(source_position))
        indices = center + offsets
        weights = np.sinc(source_position - indices) * window
        weight_sum = float(np.sum(weights))
        if abs(weight_sum) > 1e-12:
            weights /= weight_sum
        valid = (indices >= 0) & (indices < values.size)
        if np.any(valid):
            output[output_index] = np.sum(values[indices[valid]] * weights[valid])
    return output


def apply_frequency_offset(
    signal: np.ndarray,
    sample_rate_hz: float,
    offset_hz: float,
    initial_phase_rad: float = 0.0,
) -> np.ndarray:
    """Apply carrier-frequency offset and initial phase to complex baseband."""
    values = np.asarray(signal, dtype=np.complex128)
    if values.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be positive")
    if not np.isfinite(offset_hz) or not np.isfinite(initial_phase_rad):
        raise ValueError("frequency offset and phase must be finite")
    phase = (
        2.0 * np.pi * offset_hz * np.arange(values.size) / sample_rate_hz
        + initial_phase_rad
    )
    return values * np.exp(1j * phase)


def apply_multipath(
    signal: np.ndarray,
    taps: np.ndarray,
    delays_samples: np.ndarray,
) -> np.ndarray:
    """Apply a sparse, time-invariant complex baseband multipath channel."""
    values = np.asarray(signal, dtype=np.complex128)
    coefficients = np.asarray(taps, dtype=np.complex128)
    delays = np.asarray(delays_samples, dtype=np.int64)
    if values.ndim != 1 or coefficients.ndim != 1 or delays.ndim != 1:
        raise ValueError("signal, taps and delays_samples must be one-dimensional")
    if coefficients.size == 0 or coefficients.size != delays.size:
        raise ValueError("taps and delays_samples must have equal non-zero length")
    if np.any(delays < 0):
        raise ValueError("multipath delays cannot be negative")

    output = np.zeros(values.size + int(np.max(delays)), dtype=np.complex128)
    for coefficient, delay in zip(coefficients, delays, strict=True):
        output[delay : delay + values.size] += coefficient * values
    return output


def add_awgn(
    signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Add complex AWGN at a measured average-signal-power SNR.

    Returns the noisy signal and the total complex noise variance E[|n|^2].
    """
    values = np.asarray(signal)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("signal must be a non-empty one-dimensional array")
    if not np.isfinite(snr_db):
        raise ValueError("snr_db must be finite")
    if not np.iscomplexobj(values):
        values = values.astype(np.float64)
    else:
        values = values.astype(np.complex128)
    signal_power = float(np.mean(np.abs(values) ** 2))
    if signal_power <= 0.0:
        raise ValueError("signal must have non-zero average power")

    noise_variance = signal_power / (10.0 ** (snr_db / 10.0))
    if np.iscomplexobj(values):
        noise = (
            rng.normal(size=values.size) + 1j * rng.normal(size=values.size)
        ) * np.sqrt(noise_variance / 2.0)
    else:
        noise = rng.normal(size=values.size) * np.sqrt(noise_variance)
    return values + noise, noise_variance
