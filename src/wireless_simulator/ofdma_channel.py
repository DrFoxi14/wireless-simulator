"""Frequency-selective indoor channel and per-resource-block CQI model.

The model creates a statistically reproducible tapped-delay-line channel for
each portable, evaluates its complex frequency response over the OFDMA
subcarriers, and derives true and noisy per-resource-block SNR estimates.

It is a link-budget/channel abstraction, not a measured venue channel or a
complete RF/OFDM receiver implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import isfinite
from typing import Any

import numpy as np

from .channel import log_distance_path_loss_db, thermal_noise_dbm
from .ofdma_scheduler import OFDMAConfig


@dataclass(frozen=True)
class OFDMALinkConfig(OFDMAConfig):
    """OFDMA configuration with pilots and indoor propagation parameters."""

    pilot_spacing_subcarriers: int = 6
    carrier_frequency_hz: float = 600_000_000.0
    tx_power_dbm: float = 10.0
    receiver_noise_figure_db: float = 7.0
    path_loss_exponent: float = 2.2
    shadowing_std_db: float = 4.0
    channel_model: str = "rayleigh"
    rician_k_db: float = 6.0
    max_delay_us: float = 4.0
    multipath_taps: int = 6
    delay_profile_decay_us: float = 1.5
    cqi_estimation_error_db_rms: float = 1.5
    residual_cfo_std_hz: float = 0.0
    receiver_site_count: int = 1
    hall_width_m: float = 30.0
    hall_depth_m: float = 20.0
    seed: int = 20261207

    def validate(self) -> None:
        super().validate()
        for name, value in (
            ("carrier_frequency_hz", self.carrier_frequency_hz),
            ("path_loss_exponent", self.path_loss_exponent),
            ("delay_profile_decay_us", self.delay_profile_decay_us),
            ("hall_width_m", self.hall_width_m),
            ("hall_depth_m", self.hall_depth_m),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")
        if not isfinite(self.tx_power_dbm):
            raise ValueError("tx_power_dbm must be finite")
        for name, value in (
            ("receiver_noise_figure_db", self.receiver_noise_figure_db),
            ("shadowing_std_db", self.shadowing_std_db),
            ("rician_k_db", self.rician_k_db),
            ("max_delay_us", self.max_delay_us),
            ("cqi_estimation_error_db_rms", self.cqi_estimation_error_db_rms),
            ("residual_cfo_std_hz", self.residual_cfo_std_hz),
        ):
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        if (
            isinstance(self.receiver_site_count, bool)
            or not isinstance(self.receiver_site_count, (int, np.integer))
            or not 1 <= self.receiver_site_count <= 16
        ):
            raise ValueError("receiver_site_count must be an integer from 1 to 16")
        if self.receiver_noise_figure_db > 30.0:
            raise ValueError("receiver_noise_figure_db must be <= 30 dB")
        if self.shadowing_std_db > 30.0:
            raise ValueError("shadowing_std_db must be <= 30 dB")
        if self.channel_model not in {"rayleigh", "rician"}:
            raise ValueError("channel_model must be 'rayleigh' or 'rician'")
        if self.multipath_taps < 1:
            raise ValueError("multipath_taps must be >= 1")
        if self.max_delay_us == 0.0 and self.multipath_taps > 1:
            raise ValueError("max_delay_us must be > 0 when multipath_taps > 1")
        if not 2 <= self.pilot_spacing_subcarriers <= self.subcarriers_per_resource_block:
            raise ValueError("pilot_spacing_subcarriers must be between 2 and RB width")
        if len(self.data_subcarrier_indices) < 1:
            raise ValueError("pilot pattern leaves no data subcarriers")

    @property
    def pilot_subcarrier_indices(self) -> tuple[int, ...]:
        positions = list(range(0, self.subcarriers_per_resource_block, self.pilot_spacing_subcarriers))
        final_position = self.subcarriers_per_resource_block - 1
        if positions[-1] != final_position:
            positions.append(final_position)
        return tuple(positions)

    @property
    def data_subcarrier_indices(self) -> tuple[int, ...]:
        pilot_set = set(self.pilot_subcarrier_indices)
        return tuple(i for i in range(self.subcarriers_per_resource_block) if i not in pilot_set)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "OFDMALinkConfig":
        known = {item.name for item in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        config = cls(**values)
        config.validate()
        return config


@dataclass(frozen=True)
class OFDMAChannelRealization:
    config: OFDMALinkConfig
    user_positions_m: np.ndarray
    distances_m: np.ndarray
    receiver_site_positions_m: np.ndarray
    distances_by_receiver_site_m: np.ndarray
    received_power_dbm_by_site_user: np.ndarray
    channel_taps_by_site_user: np.ndarray
    channel_response_by_site_user: np.ndarray
    true_snr_by_site_user_rb_db: np.ndarray
    estimated_snr_by_site_user_rb_db: np.ndarray
    selected_receiver_site_by_user: np.ndarray
    received_power_dbm: np.ndarray
    noise_power_dbm: float
    subcarrier_frequency_offsets_hz: np.ndarray
    tap_delays_us: np.ndarray
    normalized_tap_powers: np.ndarray
    channel_taps: np.ndarray
    channel_response: np.ndarray
    true_snr_by_resource_block_db: np.ndarray
    estimated_snr_by_resource_block_db: np.ndarray

    @property
    def resource_blocks(self) -> int:
        return int(self.true_snr_by_resource_block_db.shape[1])

    @property
    def active_subcarriers(self) -> int:
        return int(self.channel_response.shape[1])

    @property
    def fft_size(self) -> int:
        return 1 << (self.active_subcarriers - 1).bit_length()

    @property
    def sample_rate_hz(self) -> float:
        return self.fft_size * self.config.subcarrier_spacing_hz

    @property
    def resource_block_bandwidth_hz(self) -> float:
        return (
            self.config.subcarriers_per_resource_block
            * self.config.subcarrier_spacing_hz
        )

    @property
    def coherence_bandwidth_approx_hz(self) -> float | None:
        maximum_realized_delay_us = float(self.tap_delays_us[-1])
        if maximum_realized_delay_us <= 0.0:
            return None
        return 1.0 / (maximum_realized_delay_us * 1e-6)

    def summary(self) -> dict[str, Any]:
        true = self.true_snr_by_resource_block_db
        estimated = self.estimated_snr_by_resource_block_db
        per_user_spread = np.quantile(true, 0.95, axis=1) - np.quantile(
            true, 0.05, axis=1
        )
        return {
            "model": "indoor_frequency_selective_tapped_delay_line_with_receiver_site_selection",
            "config": asdict(self.config),
            "receiver_sites": {
                "count": int(self.receiver_site_positions_m.shape[0]),
                "positions_m": self.receiver_site_positions_m.tolist(),
                "selected_site_by_microphone": (
                    self.selected_receiver_site_by_user + 1
                ).tolist(),
                "microphone_count_by_site": np.bincount(
                    self.selected_receiver_site_by_user,
                    minlength=self.receiver_site_positions_m.shape[0],
                ).tolist(),
                "median_received_power_dbm_by_site": np.median(
                    self.received_power_dbm_by_site_user, axis=1
                ).tolist(),
                "selection_policy": "best_site_by_median_estimated_resource_block_snr_per_microphone",
            },
            "receiver_noise_power_dbm_over_one_resource_block": self.noise_power_dbm,
            "fft_size": self.fft_size,
            "sample_rate_hz": self.sample_rate_hz,
            "pilot_subcarrier_indices_in_resource_block": list(self.config.pilot_subcarrier_indices),
            "data_subcarrier_indices_in_resource_block": list(self.config.data_subcarrier_indices),
            "resource_blocks": self.resource_blocks,
            "active_subcarriers": self.active_subcarriers,
            "resource_block_bandwidth_hz": self.resource_block_bandwidth_hz,
            "coherence_bandwidth_approx_hz": self.coherence_bandwidth_approx_hz,
            "resource_block_to_coherence_bandwidth_ratio": (
                self.resource_block_bandwidth_hz
                / self.coherence_bandwidth_approx_hz
                if self.coherence_bandwidth_approx_hz is not None
                else 0.0
            ),
            "cyclic_prefix_covers_configured_max_delay": (
                self.config.cyclic_prefix_us >= float(self.tap_delays_us[-1])
            ),
            "tap_delays_us": self.tap_delays_us.tolist(),
            "normalized_tap_powers": self.normalized_tap_powers.tolist(),
            "received_power_dbm_percentiles": np.quantile(
                self.received_power_dbm, [0.05, 0.50, 0.95]
            ).tolist(),
            "true_snr_db_percentiles": np.quantile(
                true, [0.05, 0.50, 0.95]
            ).tolist(),
            "estimated_snr_db_percentiles": np.quantile(
                estimated, [0.05, 0.50, 0.95]
            ).tolist(),
            "per_user_frequency_selectivity_db_percentiles": np.quantile(
                per_user_spread, [0.05, 0.50, 0.95]
            ).tolist(),
            "model_boundaries": [
                "Receiver sites are placed on a deterministic grid. Each microphone is associated with the site having the highest median estimated resource-block SNR, including configured CQI estimation error.",
                "This channel object exposes a primary site for CQI-aware scheduling. The sampled waveform receiver separately decodes packet copies at all sites and performs CRC-based packet selection; it does not coherently combine RF signals or LLRs.",
                "Path loss uses a log-distance model referenced to free-space Friis loss at one metre.",
                "The tapped-delay-line profile is an assumed exponential power-delay profile, not a measured room impulse response.",
                "Maximum path delay and coherence bandwidth are related by the approximate Bc = 1/tau_max rule.",
                "Each portable has one time-invariant channel realization for one simulated frame.",
                "CQI error is represented as independent Gaussian SNR-estimation error per user and resource block.",
                "Receiver combining, antenna patterns, polarization, interference from external systems and receiver blocking are not modeled.",
            ],
        }


def _tap_profile(
    config: OFDMALinkConfig, sample_rate_hz: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic tap delays and a normalized exponential PDP."""
    if config.multipath_taps == 1:
        delays_us = np.asarray([0.0], dtype=float)
    else:
        delays_us = np.linspace(
            0.0, config.max_delay_us, config.multipath_taps, dtype=float
        )
    delay_samples = np.rint(delays_us * 1e-6 * sample_rate_hz).astype(int)
    delays_us = delay_samples.astype(float) / sample_rate_hz * 1e6
    powers = np.exp(-delays_us / config.delay_profile_decay_us)
    powers /= np.sum(powers)
    return delays_us, powers


def _receiver_site_grid(
    site_count: int,
    hall_width_m: float,
    hall_depth_m: float,
) -> np.ndarray:
    """Place receive sites on an even, deterministic grid inside the hall."""
    if site_count == 1:
        return np.asarray(
            [[hall_width_m / 2.0, hall_depth_m / 2.0]], dtype=float
        )
    columns = int(np.ceil(np.sqrt(site_count)))
    rows = int(np.ceil(site_count / columns))
    positions: list[tuple[float, float]] = []
    for row in range(rows):
        sites_in_row = min(columns, site_count - row * columns)
        y = (row + 0.5) * hall_depth_m / rows
        for column in range(sites_in_row):
            x = (column + 0.5) * hall_width_m / sites_in_row
            positions.append((x, y))
    return np.asarray(positions, dtype=float)


def build_ofdma_channel(config: OFDMALinkConfig) -> OFDMAChannelRealization:
    """Generate per-portable frequency responses and true/noisy RB SNR values."""
    config.validate()
    rng = np.random.default_rng(config.seed)

    active_subcarriers = (
        int(
            np.floor(
                config.channel_bandwidth_hz
                * (1.0 - config.edge_guard_fraction)
                / config.subcarrier_spacing_hz
            )
        )
        // config.subcarriers_per_resource_block
    ) * config.subcarriers_per_resource_block
    resource_blocks = active_subcarriers // config.subcarriers_per_resource_block
    if active_subcarriers < config.subcarriers_per_resource_block:
        raise ValueError("Channel bandwidth leaves no complete resource block")

    # Use the exact integer OFDM bins used by the sampled IFFT/FFT receiver.
    # This keeps the frequency response and sample-quantized tap delays aligned.
    fft_size = 1 << (active_subcarriers - 1).bit_length()
    sample_rate_hz = fft_size * config.subcarrier_spacing_hz
    subcarrier_indices = np.arange(
        -(active_subcarriers // 2),
        active_subcarriers // 2,
        dtype=int,
    )
    carrier_offsets = subcarrier_indices.astype(float) * config.subcarrier_spacing_hz

    x = rng.uniform(0.0, config.hall_width_m, size=config.microphones)
    y = rng.uniform(0.0, config.hall_depth_m, size=config.microphones)
    positions = np.column_stack((x, y))
    receiver_site_positions = _receiver_site_grid(
        config.receiver_site_count,
        config.hall_width_m,
        config.hall_depth_m,
    )
    distances_by_site = np.maximum(
        np.linalg.norm(
            receiver_site_positions[:, None, :] - positions[None, :, :],
            axis=2,
        ),
        1.0,
    )
    path_loss_by_site = log_distance_path_loss_db(
        distances_by_site,
        config.carrier_frequency_hz,
        config.path_loss_exponent,
    )
    shadowing_db_by_site = rng.normal(
        0.0,
        config.shadowing_std_db,
        size=(config.receiver_site_count, config.microphones),
    )
    received_power_by_site = (
        config.tx_power_dbm - path_loss_by_site - shadowing_db_by_site
    )

    tap_delays_us, tap_powers = _tap_profile(config, sample_rate_hz)
    tap_delays_s = tap_delays_us * 1e-6
    delay_phasors = np.exp(
        -2j * np.pi * tap_delays_s[:, None] * carrier_offsets[None, :]
    )

    taps_by_site = np.empty(
        (
            config.receiver_site_count,
            config.microphones,
            config.multipath_taps,
        ),
        dtype=np.complex128,
    )
    response_by_site = np.empty(
        (
            config.receiver_site_count,
            config.microphones,
            active_subcarriers,
        ),
        dtype=np.complex128,
    )
    for site_index in range(config.receiver_site_count):
        for user in range(config.microphones):
            diffuse = (
                rng.normal(size=config.multipath_taps)
                + 1j * rng.normal(size=config.multipath_taps)
            ) / np.sqrt(2.0)
            taps = diffuse * np.sqrt(tap_powers)
            if config.channel_model == "rician":
                k_linear = 10.0 ** (config.rician_k_db / 10.0)
                taps = taps / np.sqrt(k_linear + 1.0)
                taps[0] += np.sqrt(k_linear / (k_linear + 1.0))
            taps_by_site[site_index, user, :] = taps
            response_by_site[site_index, user, :] = np.sum(
                taps[:, None] * delay_phasors,
                axis=0,
            )

    gains_by_site = np.abs(response_by_site).reshape(
        config.receiver_site_count,
        config.microphones,
        resource_blocks,
        config.subcarriers_per_resource_block,
    ) ** 2
    mean_gain_by_site_rb = np.mean(gains_by_site, axis=3)
    resource_block_bandwidth_hz = (
        config.subcarriers_per_resource_block * config.subcarrier_spacing_hz
    )
    noise_power_dbm = thermal_noise_dbm(
        resource_block_bandwidth_hz,
        config.receiver_noise_figure_db,
    )
    average_link_snr_by_site = received_power_by_site - noise_power_dbm
    true_snr_by_site = average_link_snr_by_site[:, :, None] + 10.0 * np.log10(
        np.maximum(mean_gain_by_site_rb, np.finfo(float).tiny)
    )
    cqi_error_by_site = rng.normal(
        0.0,
        config.cqi_estimation_error_db_rms,
        size=(
            config.receiver_site_count,
            config.microphones,
            resource_blocks,
        ),
    )
    estimated_snr_by_site = true_snr_by_site + cqi_error_by_site
    selected_sites = np.argmax(np.median(estimated_snr_by_site, axis=2), axis=0)
    user_indices = np.arange(config.microphones)

    distances = distances_by_site[selected_sites, user_indices]
    received_power_dbm = received_power_by_site[selected_sites, user_indices]
    taps_by_user = taps_by_site[selected_sites, user_indices, :]
    response = response_by_site[selected_sites, user_indices, :]
    true_snr = true_snr_by_site[selected_sites, user_indices, :]
    estimated_snr = estimated_snr_by_site[selected_sites, user_indices, :]

    return OFDMAChannelRealization(
        config=config,
        user_positions_m=positions,
        distances_m=distances,
        receiver_site_positions_m=receiver_site_positions,
        distances_by_receiver_site_m=distances_by_site,
        received_power_dbm_by_site_user=received_power_by_site,
        channel_taps_by_site_user=taps_by_site,
        channel_response_by_site_user=response_by_site,
        true_snr_by_site_user_rb_db=true_snr_by_site,
        estimated_snr_by_site_user_rb_db=estimated_snr_by_site,
        selected_receiver_site_by_user=selected_sites,
        received_power_dbm=received_power_dbm,
        noise_power_dbm=float(noise_power_dbm),
        subcarrier_frequency_offsets_hz=carrier_offsets,
        tap_delays_us=tap_delays_us,
        normalized_tap_powers=tap_powers,
        channel_taps=taps_by_user,
        channel_response=response,
        true_snr_by_resource_block_db=true_snr,
        estimated_snr_by_resource_block_db=estimated_snr,
    )


def evolve_ofdma_channel(
    previous: OFDMAChannelRealization,
    frame_index: int,
    temporal_correlation: float = 0.95,
) -> OFDMAChannelRealization:
    """Evolve all receiver-site channels with correlated complex tap coefficients.

    Geometry, site positions, path loss, shadowing and the delay profile remain
    fixed. Diffuse multipath taps follow a complex AR(1) process independently
    for each receiver-site/microphone link. The primary-site association is
    held fixed so pilot CQI feedback remains tied to the same receiver.
    """
    if frame_index < 1:
        raise ValueError("frame_index must be >= 1")
    if not isfinite(temporal_correlation) or not 0.0 <= temporal_correlation < 1.0:
        raise ValueError("temporal_correlation must be in [0, 1)")

    config = previous.config
    rng = np.random.default_rng(config.seed + frame_index * 104729)
    tap_powers = previous.normalized_tap_powers
    site_count = previous.receiver_site_positions_m.shape[0]
    innovation = (
        rng.normal(size=previous.channel_taps_by_site_user.shape)
        + 1j * rng.normal(size=previous.channel_taps_by_site_user.shape)
    ) / np.sqrt(2.0)
    innovation *= np.sqrt(tap_powers)[None, None, :]
    correlation_scale = np.sqrt(1.0 - temporal_correlation**2)

    if config.channel_model == "rician":
        k_linear = 10.0 ** (config.rician_k_db / 10.0)
        los = np.zeros(config.multipath_taps, dtype=np.complex128)
        los[0] = np.sqrt(k_linear / (k_linear + 1.0))
        previous_diffuse = previous.channel_taps_by_site_user - los[None, None, :]
        innovation /= np.sqrt(k_linear + 1.0)
        taps_by_site = (
            los[None, None, :]
            + temporal_correlation * previous_diffuse
            + correlation_scale * innovation
        )
    else:
        taps_by_site = (
            temporal_correlation * previous.channel_taps_by_site_user
            + correlation_scale * innovation
        )

    delay_phasors = np.exp(
        -2j
        * np.pi
        * previous.tap_delays_us[None, :, None]
        * 1e-6
        * previous.subcarrier_frequency_offsets_hz[None, None, :]
    )
    response_by_site = np.sum(
        taps_by_site[:, :, :, None] * delay_phasors[None, None, :, :],
        axis=2,
    )
    gains_by_site = np.abs(response_by_site).reshape(
        site_count,
        config.microphones,
        previous.resource_blocks,
        config.subcarriers_per_resource_block,
    ) ** 2
    mean_gain_by_site_rb = np.mean(gains_by_site, axis=3)
    average_link_snr_by_site = (
        previous.received_power_dbm_by_site_user - previous.noise_power_dbm
    )
    true_snr_by_site = average_link_snr_by_site[:, :, None] + 10.0 * np.log10(
        np.maximum(mean_gain_by_site_rb, np.finfo(float).tiny)
    )
    cqi_error_by_site = rng.normal(
        0.0,
        config.cqi_estimation_error_db_rms,
        size=true_snr_by_site.shape,
    )
    estimated_snr_by_site = true_snr_by_site + cqi_error_by_site
    selected_sites = previous.selected_receiver_site_by_user.copy()
    user_indices = np.arange(config.microphones)

    distances = previous.distances_by_receiver_site_m[selected_sites, user_indices]
    received_power_dbm = previous.received_power_dbm_by_site_user[
        selected_sites, user_indices
    ]
    taps = taps_by_site[selected_sites, user_indices, :]
    response = response_by_site[selected_sites, user_indices, :]
    true_snr = true_snr_by_site[selected_sites, user_indices, :]
    estimated_snr = estimated_snr_by_site[selected_sites, user_indices, :]

    return OFDMAChannelRealization(
        config=config,
        user_positions_m=previous.user_positions_m,
        distances_m=distances,
        receiver_site_positions_m=previous.receiver_site_positions_m,
        distances_by_receiver_site_m=previous.distances_by_receiver_site_m,
        received_power_dbm_by_site_user=previous.received_power_dbm_by_site_user,
        channel_taps_by_site_user=taps_by_site,
        channel_response_by_site_user=response_by_site,
        true_snr_by_site_user_rb_db=true_snr_by_site,
        estimated_snr_by_site_user_rb_db=estimated_snr_by_site,
        selected_receiver_site_by_user=selected_sites,
        received_power_dbm=received_power_dbm,
        noise_power_dbm=previous.noise_power_dbm,
        subcarrier_frequency_offsets_hz=previous.subcarrier_frequency_offsets_hz,
        tap_delays_us=previous.tap_delays_us,
        normalized_tap_powers=previous.normalized_tap_powers,
        channel_taps=taps,
        channel_response=response,
        true_snr_by_resource_block_db=true_snr,
        estimated_snr_by_resource_block_db=estimated_snr,
    )
