"""Complex-baseband waveform-level multiuser DSSS Monte Carlo model.

This burst model pulse-shapes real BPSK chip sequences into complex-baseband
waveforms, applies per-link propagation, fractional timing, multipath, CFO and
imperfect channel estimates, then jointly detects users with linear MMSE.

Every symbol burst is separated by the pulse/channel tail guard accounted for
in the nominal payload-rate estimate. This avoids cross-burst ISI in this
version; it does not model continuous packet streams or acquisition algorithms.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .channel import dbm_to_mw, log_distance_path_loss_db, thermal_noise_dbm
from .geometry import make_hall_layout
from .waveform import apply_fractional_delay, apply_frequency_offset, apply_multipath, pulse_shape


@dataclass(frozen=True)
class WaveformConfig:
    users: int = 12
    receivers: int = 2
    spreading_factor: int = 31
    symbols: int = 32
    bandwidth_hz: float = 5_000_000.0
    carrier_frequency_hz: float = 2_400_000_000.0
    tx_power_dbm: float = -5.0
    near_far_span_db: float = 18.0
    receiver_noise_figure_db: float = 7.0
    path_loss_exponent: float = 2.2
    shadowing_std_db: float = 3.0
    channel_model: str = "rayleigh"
    rician_k_db: float = 6.0
    multipath_taps: int = 3
    max_delay_chips: float = 3.0
    samples_per_chip: int = 4
    rolloff: float = 0.25
    pulse_span_chips: int = 8
    max_timing_offset_samples: float = 0.8
    timing_estimation_error_rms_samples: float = 0.12
    max_cfo_hz: float = 1_000.0
    cfo_estimation_error_rms_hz: float = 20.0
    channel_estimation_error_rms: float = 0.02
    protocol_efficiency: float = 0.82
    fec_code_rate: float = 0.80
    seed: int = 20261207
    hall_width_m: float = 30.0
    hall_depth_m: float = 20.0

    def validate(self) -> None:
        if not 1 <= self.users <= 64:
            raise ValueError("waveform users must be between 1 and 64")
        if not 1 <= self.receivers <= 4:
            raise ValueError("waveform receivers must be between 1 and 4")
        if self.spreading_factor < 7:
            raise ValueError("spreading_factor must be >= 7")
        if self.symbols < 2:
            raise ValueError("symbols must be >= 2")
        if self.bandwidth_hz <= 0 or self.carrier_frequency_hz <= 0:
            raise ValueError("bandwidth_hz and carrier_frequency_hz must be positive")
        if self.channel_model not in {"rayleigh", "rician"}:
            raise ValueError("channel_model must be rayleigh or rician")
        if self.multipath_taps < 1:
            raise ValueError("multipath_taps must be >= 1")
        if self.max_delay_chips < 0:
            raise ValueError("max_delay_chips cannot be negative")
        if self.samples_per_chip < 2:
            raise ValueError("samples_per_chip must be >= 2")
        if self.pulse_span_chips < 2 or self.pulse_span_chips % 2:
            raise ValueError("pulse_span_chips must be an even integer >= 2")
        if not 0 <= self.rolloff <= 1:
            raise ValueError("rolloff must be in [0, 1]")
        nonnegative = (
            self.near_far_span_db,
            self.shadowing_std_db,
            self.max_timing_offset_samples,
            self.timing_estimation_error_rms_samples,
            self.max_cfo_hz,
            self.cfo_estimation_error_rms_hz,
            self.channel_estimation_error_rms,
        )
        if any(value < 0 for value in nonnegative):
            raise ValueError("power spread, shadowing and estimation-error values cannot be negative")
        if not 0 <= self.protocol_efficiency <= 1:
            raise ValueError("protocol_efficiency must be in [0, 1]")
        if not 0 < self.fec_code_rate <= 1:
            raise ValueError("fec_code_rate must be in (0, 1]")
        if self.hall_width_m <= 0 or self.hall_depth_m <= 0:
            raise ValueError("hall dimensions must be positive")


@dataclass(frozen=True)
class _Link:
    received_power_mw: float
    received_power_dbm: float
    distance_m: float
    timing_samples: float
    cfo_hz: float
    phase_rad: float
    path_taps: np.ndarray
    path_delays_samples: np.ndarray
    timing_error_samples: float
    cfo_error_hz: float
    tap_error: np.ndarray


@dataclass(frozen=True)
class WaveformResult:
    config: WaveformConfig
    aggregate_ber: float
    per_user_ber: np.ndarray
    per_user_sinr_db: np.ndarray
    median_sinr_db: float
    p05_sinr_db: float
    median_received_power_dbm: float
    weakest_received_power_dbm: float
    noise_power_dbm: float
    estimated_payload_rate_bps: float
    pulse_time_efficiency: float
    chip_rate_hz: float
    sample_rate_hz: float
    waveform_samples_per_burst: int
    rank_min: int
    condition_number_max: float
    user_positions_m: np.ndarray
    receiver_positions_m: np.ndarray

    def summary(self) -> dict[str, Any]:
        return {
            "model": "complex_baseband_waveform_burst_dsss",
            "config": asdict(self.config),
            "aggregate_uncoded_ber": self.aggregate_ber,
            "median_per_user_ber": float(np.median(self.per_user_ber)),
            "p95_per_user_ber": float(np.quantile(self.per_user_ber, 0.95)),
            "users_with_zero_observed_errors": int(np.count_nonzero(self.per_user_ber == 0)),
            "median_post_detection_sinr_db": self.median_sinr_db,
            "p05_post_detection_sinr_db": self.p05_sinr_db,
            "median_large_scale_received_power_dbm": self.median_received_power_dbm,
            "weakest_large_scale_received_power_dbm": self.weakest_received_power_dbm,
            "receiver_noise_power_dbm_per_sample": self.noise_power_dbm,
            "sample_rate_hz": self.sample_rate_hz,
            "chip_rate_hz": self.chip_rate_hz,
            "waveform_samples_per_burst": self.waveform_samples_per_burst,
            "pulse_and_guard_time_efficiency": self.pulse_time_efficiency,
            "estimated_net_payload_rate_per_user_bps": self.estimated_payload_rate_bps,
            "minimum_channel_rank": self.rank_min,
            "maximum_channel_condition_number": self.condition_number_max,
            "waveform_level": True,
            "complex_baseband": True,
            "cross_burst_isi_included": False,
            "fec_encoder_or_decoder_included": False,
            "audio_codec_included": False,
        }


def _complex_normal(rng: np.random.Generator, size: int | tuple[int, ...] | None = None) -> np.ndarray:
    return (
        rng.normal(size=size) + 1j * rng.normal(size=size)
    ) / np.sqrt(2.0)


def _path_coefficients(
    config: WaveformConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    powers = np.exp(-np.arange(config.multipath_taps, dtype=float) * 1.15)
    powers /= powers.sum()
    taps = _complex_normal(rng, config.multipath_taps) * np.sqrt(powers)
    if config.channel_model == "rician":
        k_linear = 10.0 ** (config.rician_k_db / 10.0)
        taps = taps / np.sqrt(k_linear + 1.0)
        taps[0] += np.sqrt(k_linear / (k_linear + 1.0))
    return taps


def _fractional_delay_template(
    waveform: np.ndarray,
    delay_samples: float,
    half_length: int = 12,
) -> np.ndarray:
    return apply_fractional_delay(waveform, delay_samples, half_length=half_length)


def _make_link(
    config: WaveformConfig,
    distance_m: float,
    tx_power_dbm: float,
    rng: np.random.Generator,
) -> _Link:
    path_loss = float(
        log_distance_path_loss_db(
            np.asarray(distance_m),
            config.carrier_frequency_hz,
            config.path_loss_exponent,
        )
    )
    shadowing_db = float(rng.normal(0.0, config.shadowing_std_db))
    received_power_dbm = tx_power_dbm - path_loss - shadowing_db
    path_taps = _path_coefficients(config, rng)
    delay_positions = np.linspace(0.0, config.max_delay_chips, config.multipath_taps)
    delay_jitter = rng.uniform(-0.15, 0.15, size=config.multipath_taps)
    delay_positions = np.clip(delay_positions + delay_jitter, 0.0, config.max_delay_chips)
    delays = np.rint(delay_positions * config.samples_per_chip).astype(np.int64)
    if delays.size:
        delays[0] = 0
    tap_error = _complex_normal(rng, config.multipath_taps)
    tap_error *= config.channel_estimation_error_rms / np.sqrt(config.multipath_taps)
    return _Link(
        received_power_mw=float(dbm_to_mw(received_power_dbm)),
        received_power_dbm=received_power_dbm,
        distance_m=distance_m,
        timing_samples=float(rng.uniform(0.0, config.max_timing_offset_samples)),
        cfo_hz=float(rng.uniform(-config.max_cfo_hz, config.max_cfo_hz)),
        phase_rad=float(rng.uniform(-np.pi, np.pi)),
        path_taps=path_taps,
        path_delays_samples=delays,
        timing_error_samples=float(rng.normal(0.0, config.timing_estimation_error_rms_samples)),
        cfo_error_hz=float(rng.normal(0.0, config.cfo_estimation_error_rms_hz)),
        tap_error=tap_error,
    )


def _link_waveform(
    base_waveform: np.ndarray,
    link: _Link,
    config: WaveformConfig,
    block_start_s: float,
    estimated: bool,
) -> np.ndarray:
    timing = link.timing_samples
    cfo = link.cfo_hz
    taps = link.path_taps
    phase = link.phase_rad
    if estimated:
        timing = max(0.0, timing + link.timing_error_samples)
        cfo += link.cfo_error_hz
        taps = taps * (1.0 + link.tap_error)

    delayed = _fractional_delay_template(base_waveform, timing)
    multipath = apply_multipath(delayed, taps, link.path_delays_samples)
    initial_phase = phase + 2.0 * np.pi * cfo * block_start_s
    shifted = apply_frequency_offset(
        multipath,
        config.bandwidth_hz,
        cfo,
        initial_phase_rad=initial_phase,
    )
    expected_size = base_waveform.size + int(
        np.ceil(config.max_delay_chips * config.samples_per_chip)
    )
    if shifted.size < expected_size:
        shifted = np.pad(shifted, (0, expected_size - shifted.size))
    return shifted * np.sqrt(link.received_power_mw)


def _mmse_detect(
    received: np.ndarray,
    channel_estimate: np.ndarray,
    true_channel: np.ndarray,
    noise_variance: float,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    gram = channel_estimate.conj().T @ channel_estimate
    gram.flat[:: gram.shape[0] + 1] += noise_variance
    rhs = channel_estimate.conj().T
    try:
        filters = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        filters = np.linalg.pinv(gram, rcond=1e-10) @ rhs
    estimates = filters @ received
    effective = filters @ true_channel

    desired = np.abs(np.diag(effective)) ** 2
    total = np.sum(np.abs(effective) ** 2, axis=1)
    interference = np.maximum(total - desired, 0.0)
    output_noise = noise_variance * np.sum(np.abs(filters) ** 2, axis=1)
    sinr = desired / np.maximum(interference + output_noise, np.finfo(float).tiny)
    sinr_db = 10.0 * np.log10(np.maximum(sinr, np.finfo(float).tiny))

    singular_values = np.linalg.svd(channel_estimate, compute_uv=False)
    rank = int(np.linalg.matrix_rank(channel_estimate))
    condition = (
        float("inf")
        if rank < channel_estimate.shape[1] or rank == 0
        else float(singular_values[0] / singular_values[rank - 1])
    )
    return estimates, sinr_db, condition, rank


def run_waveform_simulation(config: WaveformConfig) -> WaveformResult:
    """Simulate multiuser BPSK bursts through complex-baseband propagation."""
    config.validate()
    rng = np.random.default_rng(config.seed)
    layout = make_hall_layout(
        config.users,
        config.receivers,
        config.hall_width_m,
        config.hall_depth_m,
        rng,
    )

    sample_rate_hz = config.bandwidth_hz
    chip_rate_hz = sample_rate_hz / config.samples_per_chip
    chip_time = 1.0 / chip_rate_hz
    spreading_codes = rng.choice(
        np.asarray([-1.0, 1.0]),
        size=(config.users, config.spreading_factor),
    )

    shaped_waveforms: list[np.ndarray] = []
    for user in range(config.users):
        shaped = pulse_shape(
            spreading_codes[user].astype(np.complex128),
            samples_per_symbol=config.samples_per_chip,
            rolloff=config.rolloff,
            span_symbols=config.pulse_span_chips,
        )
        rms = float(np.sqrt(np.mean(np.abs(shaped.samples) ** 2)))
        if not np.isfinite(rms) or rms <= 0:
            raise ArithmeticError("Pulse-shaped transmitter waveform has invalid RMS power")
        shaped_waveforms.append(shaped.samples / rms)

    base_length = shaped_waveforms[0].size
    max_channel_delay = int(
        np.ceil(config.max_delay_chips * config.samples_per_chip)
    )
    burst_samples = base_length + max_channel_delay
    code_power_offsets = rng.uniform(-config.near_far_span_db, 0.0, size=config.users)
    tx_powers_dbm = config.tx_power_dbm + code_power_offsets

    links: list[list[_Link]] = []
    received_power = np.zeros((config.receivers, config.users), dtype=float)
    distances = np.zeros_like(received_power)
    for receiver in range(config.receivers):
        receiver_links: list[_Link] = []
        for user in range(config.users):
            delta = layout.receiver_positions_m[receiver] - layout.user_positions_m[user]
            distance = max(1.0, float(np.linalg.norm(delta)))
            link = _make_link(config, distance, float(tx_powers_dbm[user]), rng)
            receiver_links.append(link)
            received_power[receiver, user] = link.received_power_dbm
            distances[receiver, user] = distance
        links.append(receiver_links)

    noise_dbm = thermal_noise_dbm(config.bandwidth_hz, config.receiver_noise_figure_db)
    noise_variance = float(dbm_to_mw(noise_dbm))
    total_errors = np.zeros(config.users, dtype=np.int64)
    all_sinr: list[np.ndarray] = []
    conditions: list[float] = []
    ranks: list[int] = []

    for symbol_index in range(config.symbols):
        block_start_s = symbol_index * burst_samples / sample_rate_hz
        true_channel = np.zeros(
            (config.receivers * burst_samples, config.users),
            dtype=np.complex128,
        )
        estimated_channel = np.zeros_like(true_channel)

        for receiver in range(config.receivers):
            row_slice = slice(receiver * burst_samples, (receiver + 1) * burst_samples)
            for user in range(config.users):
                link = links[receiver][user]
                true_wave = _link_waveform(
                    shaped_waveforms[user], link, config, block_start_s, estimated=False
                )
                estimated_wave = _link_waveform(
                    shaped_waveforms[user], link, config, block_start_s, estimated=True
                )
                true_channel[row_slice, user] = true_wave
                estimated_channel[row_slice, user] = estimated_wave

        transmitted = rng.choice(np.asarray([-1.0, 1.0]), size=config.users)
        clean = true_channel @ transmitted
        noise = _complex_normal(rng, clean.size) * np.sqrt(noise_variance)
        received = clean + noise

        estimates, sinr_db, condition, rank = _mmse_detect(
            received,
            estimated_channel,
            true_channel,
            noise_variance,
        )
        detected = np.where(np.real(estimates) < 0.0, -1.0, 1.0)
        total_errors += (detected != transmitted)
        all_sinr.append(sinr_db)
        conditions.append(condition)
        ranks.append(rank)

    per_user_ber = total_errors / float(config.symbols)
    aggregate_ber = float(total_errors.sum() / (config.users * config.symbols))
    received_dbm_per_user = np.mean(received_power, axis=0)
    median_received = float(np.median(received_dbm_per_user))

    payload_efficiency = (
        config.spreading_factor * config.samples_per_chip / burst_samples
    )
    nominal_chip_symbol_rate = chip_rate_hz / config.spreading_factor
    payload_rate = (
        nominal_chip_symbol_rate
        * config.protocol_efficiency
        * config.fec_code_rate
        * payload_efficiency
    )
    sinr_stack = np.stack(all_sinr, axis=0)
    median_sinr = float(np.median(sinr_stack))
    p05_sinr = float(np.quantile(sinr_stack, 0.05))

    return WaveformResult(
        config=config,
        aggregate_ber=aggregate_ber,
        per_user_ber=per_user_ber,
        per_user_sinr_db=np.mean(sinr_stack, axis=0),
        median_sinr_db=median_sinr,
        p05_sinr_db=p05_sinr,
        median_received_power_dbm=median_received,
        weakest_received_power_dbm=float(np.min(received_dbm_per_user)),
        noise_power_dbm=noise_dbm,
        estimated_payload_rate_bps=payload_rate,
        pulse_time_efficiency=float(payload_efficiency),
        chip_rate_hz=chip_rate_hz,
        sample_rate_hz=sample_rate_hz,
        waveform_samples_per_burst=burst_samples,
        rank_min=min(ranks),
        condition_number_max=max(conditions),
        user_positions_m=layout.user_positions_m,
        receiver_positions_m=layout.receiver_positions_m,
    )
