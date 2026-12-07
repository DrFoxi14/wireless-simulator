"""Communication-quality, power and capacity metrics."""

from __future__ import annotations

import numpy as np

from .config import SimulationConfig
from .modulation import bits_per_symbol


def bit_error_rate(bits: np.ndarray, detected_bits: np.ndarray) -> np.ndarray:
    if bits.shape != detected_bits.shape:
        raise ValueError("bits and detected_bits must have the same shape")
    return np.mean(bits != detected_bits, axis=1)


def post_detection_sinr_db(
    effective_channel: np.ndarray,
    filter_matrix: np.ndarray,
    noise_variance: float,
) -> np.ndarray:
    """Compute each stream's linear-filter SINR from the effective coupling matrix."""
    coupling = np.asarray(effective_channel)
    users = coupling.shape[0]
    result = np.empty(users, dtype=float)
    for user in range(users):
        desired = float(np.abs(coupling[user, user]) ** 2)
        interference = float(np.sum(np.abs(coupling[user, :]) ** 2) - desired)
        output_noise = float(noise_variance * np.sum(np.abs(filter_matrix[user, :]) ** 2))
        ratio = desired / max(interference + output_noise, np.finfo(float).tiny)
        result[user] = 10.0 * np.log10(max(ratio, np.finfo(float).tiny))
    return result


def capacity_summary(config: SimulationConfig) -> dict[str, float | bool]:
    """Estimate nominal uncoded/usable bit rates from the spreading abstraction.

    This is a link-budget sanity check, not a Shannon-capacity proof. It assumes one
    spread symbol per spreading_factor chips and does not include retransmissions.
    """
    bps = bits_per_symbol(config.modulation)
    symbol_rate = config.bandwidth_hz / config.spreading_factor
    gross_per_user = symbol_rate * bps
    net_per_user = gross_per_user * config.protocol_efficiency * config.fec_code_rate
    aggregate_net = net_per_user * config.users
    aggregate_audio = config.target_audio_bitrate_bps * config.users
    raw_pcm_16bit = pcm_audio_bitrate(48_000, 16, 1)
    raw_pcm_24bit = pcm_audio_bitrate(48_000, 24, 1)
    return {
        "chip_rate_hz": config.bandwidth_hz,
        "symbol_rate_per_user_sps": symbol_rate,
        "gross_bitrate_per_user_bps": gross_per_user,
        "estimated_net_bitrate_per_user_bps": net_per_user,
        "estimated_aggregate_net_bitrate_bps": aggregate_net,
        "aggregate_audio_payload_bps": aggregate_audio,
        "raw_pcm_48khz_16bit_mono_bps": raw_pcm_16bit,
        "raw_pcm_48khz_24bit_mono_bps": raw_pcm_24bit,
        "supports_raw_pcm_16bit_mono_per_user": net_per_user >= raw_pcm_16bit,
        "supports_raw_pcm_24bit_mono_per_user": net_per_user >= raw_pcm_24bit,
        "per_user_audio_payload_fits_nominal_rate": net_per_user >= config.target_audio_bitrate_bps,
        "aggregate_audio_payload_fits_nominal_rate": aggregate_net >= aggregate_audio,
    }


def pcm_audio_bitrate(sample_rate_hz: int, bits_per_sample: int, channels: int = 1) -> int:
    return int(sample_rate_hz * bits_per_sample * channels)
