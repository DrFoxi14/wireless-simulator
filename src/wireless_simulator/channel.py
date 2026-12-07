"""Indoor propagation and distributed-receiver channel construction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig
from .geometry import Layout

BOLTZMANN_NOISE_DBM_PER_HZ = -174.0
SPEED_OF_LIGHT_M_S = 299_792_458.0


@dataclass(frozen=True)
class ChannelRealization:
    true_matrix: np.ndarray  # (receivers * spreading_factor, users)
    estimated_matrix: np.ndarray
    received_power_dbm: np.ndarray  # (receivers, users), before small-scale fading
    distances_m: np.ndarray  # (receivers, users)
    noise_power_mw: float
    noise_power_dbm: float
    tx_power_dbm_per_user: np.ndarray


def dbm_to_mw(value_dbm: np.ndarray | float) -> np.ndarray:
    return np.power(10.0, np.asarray(value_dbm, dtype=float) / 10.0)


def mw_to_dbm(value_mw: np.ndarray | float) -> np.ndarray:
    values = np.maximum(np.asarray(value_mw, dtype=float), np.finfo(float).tiny)
    return 10.0 * np.log10(values)


def log_distance_path_loss_db(
    distance_m: np.ndarray,
    frequency_hz: float,
    path_loss_exponent: float,
    reference_distance_m: float = 1.0,
) -> np.ndarray:
    """Log-distance path loss, referenced to free-space Friis loss at d0.

    This is a configurable statistical model, not an in-building site survey model.
    """
    d = np.maximum(np.asarray(distance_m, dtype=float), reference_distance_m)
    wavelength = SPEED_OF_LIGHT_M_S / frequency_hz
    friis_at_d0 = 20.0 * np.log10(4.0 * np.pi * reference_distance_m / wavelength)
    return friss_at_d0 + 10.0 * path_loss_exponent * np.log10(d / reference_distance_m)


def thermal_noise_dbm(bandwidth_hz: float, noise_figure_db: float) -> float:
    return BOLTZMANN_NOISE_DBM_PER_HZ + 10.0 * np.log10(bandwidth_hz) + noise_figure_db


def _fading_taps(
    count: int,
    rician_k_db: float,
    channel_model: str,
    relative_powers: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate normalized complex path coefficients with Rayleigh or Rician fading."""
    powers = np.asarray(relative_powers, dtype=float)
    powers = powers / powers.sum()
    diffuse = (
        rng.normal(size=count) + 1j * rng.normal(size=count)
    ) / np.sqrt(2.0)
    taps = diffuse * np.sqrt(powers)

    if channel_model == "rician":
        k_linear = 10.0 ** (rician_k_db / 10.0)
        # Normalize total expected path energy to one: diffuse power is 1/(K+1),
        # and a deterministic LOS component of K/(K+1) is added to the first path.
        taps = taps / np.sqrt(k_linear + 1.0)
        taps[0] += np.sqrt(k_linear / (k_linear + 1.0))
    return taps


def build_channel(
    config: SimulationConfig,
    layout: Layout,
    codes: np.ndarray,
    rng: np.random.Generator,
) -> ChannelRealization:
    """Build the true and imperfectly-known joint distributed-receiver channel.

    Each receiver contributes one spreading-factor-sized observation vector. The
    central detector stacks all receiver observations, which models ideal sample
    transport to a common clock plus residual calibration error. Multipath is
    represented as delayed circularly shifted spreading signatures; this is a
    block model with a guard interval, not a continuous-time waveform simulator.
    """
    users = config.users
    receivers = config.receivers
    sf = config.spreading_factor

    delta = layout.receiver_positions_m[:, None, :] - layout.user_positions_m[None, :, :]
    distances = np.linalg.norm(delta, axis=2)
    path_loss = log_distance_path_loss_db(
        distances,
        config.carrier_frequency_hz,
        config.path_loss_exponent,
    )
    shadowing = rng.normal(0.0, config.shadowing_std_db, size=(receivers, users))

    tx_offsets = rng.uniform(-config.near_far_span_db, 0.0, size=users)
    tx_power_per_user = config.tx_power_dbm + tx_offsets
    if config.tx_power_control == "ideal":
        # Idealized uplink power control targets the median path loss across the APs.
        # No maximum-power or control-loop delay is modeled in this first version.
        target_loss = np.median(path_loss + shadowing, axis=0)
        tx_power_per_user = config.tx_power_dbm + target_loss - np.median(target_loss)

    received_power_dbm = (
        tx_power_per_user[None, :] - path_loss - shadowing
    )
    received_power_mw = dbm_to_mw(received_power_dbm)

    relative_path_powers = np.exp(-np.arange(config.multipath_taps) * 1.15)
    relative_path_powers /= relative_path_powers.sum()
    true_matrix = np.zeros((receivers * sf, users), dtype=np.complex128)

    user_chip_offsets = (
        rng.integers(0, sf, size=users)
        if config.asynchronous_users
        else np.zeros(users, dtype=int)
    )
    ap_phase_errors = np.deg2rad(
        rng.normal(0.0, config.phase_calibration_error_deg, size=receivers)
    )

    for ap in range(receivers)z
        ap_slice = slice(ap * sf, (ap + 1) * sf)
        for user in range(users):
            tap_coefficients = _fading_taps(
                config.multipath_taps,
                config.rician_k_db,
                config.channel_model,
                relative_path_powers,
                rng,
            )
            effective_signature = np.zeros(sf, dtype=np.complex128)
            for tap_index, coefficient in enumerate(tap_coefficients):
                if config.max_delay_chips == 0:
                    delay = 0
                else:
                    delay = int(rng.integers(0, config.max_delay_chips + 1))
                shift = (int(user_chip_offsets[user]) + delay) % sf
                effective_signature += coefficient * np.roll(codes[user], shift)

            # Independent AP phase is part of the propagation channel. A residual
            # calibration term is applied to the receiver's channel estimate below.
            effective_signature *= np.exp(1j * ap_phase_errors[ap])
            amplitude = np.sqrt(received_power_mw[ap, user])
            true_matrix[ap_slice, user] = amplitude * effective_signature

    estimated_matrix = true_matrix.copy()
    if config.phase_calibration_error_deg > 0 or config.channel_estimation_error > 0:
        residual_phase = np.deg2rad(
            rng.normal(0.0, config.phase_calibration_error_deg, size=receivers)
        )
        for ap in range(receivers):
            ap_slice = slice(ap * sf, (ap + 1) * sf)
            estimated_matrix[ap_slice, :] *= np.exp(1j * residual_phase[ap])
        if config.channel_estimation_error > 0:
            scale = np.maximum(np.abs(estimated_matrix), np.sqrt(np.mean(np.abs(estimated_matrix) ** 2)))
            error = (
                rng.normal(size=estimated_matrix.shape)
                + 1j * rng.normal(size=estimated_matrix.shape)
            ) / np.sqrt(2.0)
            estimated_matrix += config.channel_estimation_error * scale * error

    noise_dbm = thermal_noise_dbm(config.bandwidth_hz, config.receiver_noise_figure_db)
    noise_mw = float(dbm_to_mw(noise_dbm))
    return ChannelRealization(
        true_matrix=true_matrix,
        estimated_matrix=estimated_matrix,
        received_power_dbm=received_power_dbm,
        distances_m=distances,
        noise_power_mw=noise_mw,
        noise_power_dbm=noise_dbm,
        tx_power_dbm_per_user=tx_power_per_user,
    )
