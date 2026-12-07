"""Sampled complex-baseband OFDM transmitter, channel, pilots and packet receiver.

One synchronized uplink frame is generated with IFFT/CP, passed through the
quantized tapped-delay channels, then processed with CP removal, FFT, pilot
channel estimation, equalization, QAM LLR generation, soft Viterbi decoding and CRC.
Both pre-FEC BER and CRC-verified packet delivery are reported.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from typing import Any

import numpy as np

from .adaptive_ofdma import AdaptiveOFDMAScheduleResult, MCS_PROFILES, schedule_adaptive_ofdma_frame
from .channel import thermal_noise_dbm
from .fec import (
    CRC16_BITS,
    FEC_TAIL_BITS,
    append_crc16,
    convolutional_encode_rate_matched,
    verify_crc16,
    viterbi_decode_rate_matched_soft,
)
from .ofdma_channel import OFDMALinkConfig, OFDMAChannelRealization


@dataclass(frozen=True)
class SampledOFDMResult:
    config: OFDMALinkConfig
    schedule: AdaptiveOFDMAScheduleResult
    fft_size: int
    sample_rate_hz: float
    cyclic_prefix_samples: int
    symbol_samples: int
    max_channel_delay_samples: int
    cyclic_prefix_margin_samples: int
    residual_cfo_hz_by_user: np.ndarray
    received_noise_power_dbm_over_sample_rate: float
    data_bits_tested: int
    data_bit_errors: int
    fec_decoded_bits: int
    fec_bit_errors: int
    crc_packets_tested: int
    crc_packets_passed: int
    crc_packet_success_rate: float
    packet_delivery_rate: float
    raw_ber_pre_fec: float
    data_symbols_tested: int
    data_symbol_errors: int
    evm_rms: float
    pilot_resource_elements: int
    data_resource_elements: int
    pilot_overhead_fraction: float
    channel_estimation_nmse: float
    pilot_estimation_nmse: float
    per_user: list[dict[str, Any]]
    resource_block_estimates: list[dict[str, Any]]
    pilot_cqi_snr_db_by_user_rb: np.ndarray

    def summary(self) -> dict[str, Any]:
        return {
            "model": "sampled_complex_baseband_ofdma_with_distributed_receiver_selection",
            "config": asdict(self.config),
            "waveform": {
                "fft_size": self.fft_size,
                "sample_rate_hz": self.sample_rate_hz,
                "subcarrier_spacing_hz": self.config.subcarrier_spacing_hz,
                "active_subcarriers": self.schedule.channel.active_subcarriers,
                "resource_blocks": self.schedule.channel.resource_blocks,
                "cyclic_prefix_samples": self.cyclic_prefix_samples,
                "symbol_samples_including_prefix": self.symbol_samples,
                "max_channel_delay_samples": self.max_channel_delay_samples,
                "cyclic_prefix_margin_samples": self.cyclic_prefix_margin_samples,
                "cyclic_prefix_covers_channel": self.cyclic_prefix_margin_samples >= 0,
                "received_noise_power_dbm_over_sample_rate": (
                    self.received_noise_power_dbm_over_sample_rate
                ),
                "pilot_subcarrier_indices_per_resource_block": list(
                    self.config.pilot_subcarrier_indices
                ),
                "data_subcarrier_indices_per_resource_block": list(
                    self.config.data_subcarrier_indices
                ),
                "pilot_overhead_fraction": self.pilot_overhead_fraction,
                "residual_cfo_std_hz": self.config.residual_cfo_std_hz,
            },
            "scheduler": {
                "policy": "packet_completion_priority_by_median_cqi_one_rb_per_user_per_symbol",
                "microphones_requested": self.config.microphones,
                "microphones_scheduled": self.schedule.scheduled_microphones,
                "microphones_missing_deadline": self.schedule.missed_deadline_microphones,
                "resource_units_allocated": self.schedule.allocated_resource_units,
                "resource_units_successful_by_cqi": self.schedule.successful_resource_units,
                "resource_units_failed_by_cqi": self.schedule.failed_resource_units,
                "packet_bits_per_microphone": self.schedule.packet_bits_per_microphone,
                "packet_integrity_overhead_bits": {"crc16": CRC16_BITS, "convolutional_tail": FEC_TAIL_BITS},
                "ideal_resource_units_per_packet": (
                    self.schedule.resource_units_per_microphone_ideal
                ),
                "mcs_distribution": self.schedule.mcs_distribution,
                "mean_packet_completion_latency_ms": (
                    self.schedule.mean_packet_completion_latency_ms
                ),
                "last_packet_completion_latency_ms": (
                    self.schedule.last_packet_completion_latency_ms
                ),
            },
            "receiver": {
                "data_bits_tested": self.data_bits_tested,
                "data_bit_errors": self.data_bit_errors,
                "raw_ber_pre_fec": self.raw_ber_pre_fec,
                "fec_model": "K=7 rate-1/2 convolutional mother code, punctured to the scheduled coded-bit budget; max-log QAM LLRs and soft-decision Viterbi decoding",
                "fec_decoded_bits": self.fec_decoded_bits,
                "fec_bit_errors_after_viterbi": self.fec_bit_errors,
                "fec_ber_after_viterbi": self.fec_bit_errors / self.fec_decoded_bits if self.fec_decoded_bits else 0.0,
                "crc_packets_tested": self.crc_packets_tested,
                "crc_packets_passed": self.crc_packets_passed,
                "crc_packet_success_rate": self.crc_packet_success_rate,
                "crc_packet_error_rate": 1.0 - self.crc_packet_success_rate if self.crc_packets_tested else 0.0,
                "packet_delivery_rate_all_microphones": self.packet_delivery_rate,
                "residual_cfo_hz_by_microphone": [
                    float(value) for value in self.residual_cfo_hz_by_user
                ],
                "data_symbols_tested": self.data_symbols_tested,
                "data_symbol_errors": self.data_symbol_errors,
                "evm_rms": self.evm_rms,
                "channel_estimation_nmse": self.channel_estimation_nmse,
                "pilot_estimation_nmse": self.pilot_estimation_nmse,
                "pilot_resource_elements": self.pilot_resource_elements,
                "data_resource_elements": self.data_resource_elements,
                "pilot_cqi_snr_db_by_user_rb": [
                    [
                        float(value) if np.isfinite(value) else None
                        for value in row
                    ]
                    for row in self.pilot_cqi_snr_db_by_user_rb
                ],
            },
            "receiver_site_selection": {
                "configured_site_count": self.config.receiver_site_count,
                "site_positions_m": (
                    self.schedule.channel.receiver_site_positions_m.tolist()
                ),
                "primary_site_by_microphone": [
                    int(user["primary_receiver_site_index"])
                    for user in self.per_user
                ],
                "packet_selected_site_by_microphone": [
                    int(user["receiver_site_index"]) for user in self.per_user
                ],
                "primary_association_microphones_by_site": np.bincount(
                    [
                        int(user["primary_receiver_site_index"]) - 1
                        for user in self.per_user
                    ],
                    minlength=self.config.receiver_site_count,
                ).tolist(),
                "scheduler_complete_packet_diagnostic_site_count": np.bincount(
                    [
                        int(user["receiver_site_index"]) - 1
                        for user in self.per_user
                        if user["scheduler_packet_complete"]
                    ],
                    minlength=self.config.receiver_site_count,
                ).tolist(),
                "crc_verified_packet_count_by_site": np.bincount(
                    [
                        int(user["receiver_site_index"]) - 1
                        for user in self.per_user
                        if user["packet_delivered"]
                    ],
                    minlength=self.config.receiver_site_count,
                ).tolist(),
                "crc_passing_site_decodes": int(
                    sum(int(user["crc_sites_passed"]) for user in self.per_user)
                ),
                "selection_policy": (
                    "decode each complete packet independently at every site; "
                    "prefer CRC-passing sites, then lower decoded bit errors, "
                    "then higher median pilot CQI"
                ),
                "combining": "packet-level CRC selection diversity; no coherent MRC or LLR combining",
            },
            "channel": self.schedule.channel.summary(),
            "model_boundaries": [
                "The model generates and receives sampled complex-baseband OFDM symbols; it does not transmit RF.",
                "Each configured receive site has an independent channel, waveform receiver and noise realization. Complete packets are decoded independently at every site and selected using CRC; signals or LLRs are not coherently combined.",
                "The scheduler uses a stable primary site per microphone for CQI feedback; per-packet CRC selection may choose another site for the current packet. Fronthaul latency and inter-site clock synchronization are not modeled.",
                "Each portable receives an independent, reproducible residual carrier-frequency offset drawn from a zero-mean Gaussian distribution with configured standard deviation. The receiver does not estimate or correct this offset, so residual CFO creates common phase rotation and inter-carrier interference.",
                "All portables still share a perfect frame clock and symbol timing. Phase noise, timing error, Doppler and sample-clock drift are not yet included.",
                "Each portable is assigned at most one resource block per OFDM symbol and uses its configured total transmitter power on that block.",
                "The tapped-delay channel is static over the frame and uses sample-quantized delays.",
                "The cyclic prefix is removed before FFT. If it is shorter than the channel delay, inter-symbol/inter-carrier distortion appears in the measured channel-estimation error, EVM and BER.",
                "Known pilot symbols are inserted at the configured pilot subcarriers. The receiver obtains LS estimates Y/P and linearly interpolates between pilot locations.",
                "The scheduler can accept pilot-derived CQI from a previous frame. Only user/resource-block pairs that were actually measured receive new feedback; all others require stale-value handling by the multi-frame controller.",
                "Each scheduled packet includes a CRC-16/CCITT-FALSE checksum and is encoded by a K=7 rate-1/2 convolutional mother code; deterministic puncturing rate-matches it to the allocated data resource elements.",
                "The receiver computes max-log QAM bit LLRs, runs a soft-decision Viterbi decoder and checks the recovered packet CRC. A packet counts as delivered only when it was scheduler-complete and its CRC passes.",

                "The effective puncturing rate is derived from the exact per-user resource allocation; it is a research coding profile and is not claimed to match a standardized WMAS PHY.",
                "There is no retransmission, HARQ, audio codec, or perceptual audio-quality model.",
                "OFDMA resource blocks are orthogonal only with aligned timing and negligible residual CFO. Independent nonzero portable CFOs create inter-carrier and inter-user interference because no CFO estimator/corrector is applied. External co-channel interference, receiver blocking, antenna patterns, polarization and RF front-end nonlinearity are not modeled.",
                "The tapped-delay profile and MCS thresholds are configurable research assumptions, not measured venue data or a standardized WMAS PHY.",
            ],
        }


def _gray_to_binary(gray_values: np.ndarray) -> np.ndarray:
    binary = gray_values.astype(np.int64).copy()
    shifted = binary >> 1
    while np.any(shifted):
        binary ^= shifted
        shifted >>= 1
    return binary


def qam_modulate(bits: np.ndarray, modulation_bits_per_symbol: int) -> np.ndarray:
    """Square Gray-coded QAM with unit average symbol energy."""
    values = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if modulation_bits_per_symbol not in {2, 4, 6, 8}:
        raise ValueError("square QAM supports 2, 4, 6, or 8 bits per symbol")
    if values.size % modulation_bits_per_symbol:
        raise ValueError("bit count must be divisible by modulation bits per symbol")
    if np.any(values > 1):
        raise ValueError("bits must contain only zero and one")

    axis_bits = modulation_bits_per_symbol // 2
    weights = 1 << np.arange(axis_bits - 1, -1, -1, dtype=np.int64)
    grouped = values.reshape(-1, modulation_bits_per_symbol)
    i_binary = grouped[:, :axis_bits] @ weights
    q_binary = grouped[:, axis_bits:] @ weights
    i_gray = i_binary ^ (i_binary >> 1)
    q_gray = q_binary ^ (q_binary >> 1)
    levels = 1 << axis_bits
    normalization = sqrt(2.0 * ((levels * levels) - 1.0) / 3.0)
    i_value = (2.0 * i_gray - (levels - 1)) / normalization
    q_value = (2.0 * q_gray - (levels - 1)) / normalization
    return i_value + 1j * q_value


def qam_demodulate(
    symbols: np.ndarray, modulation_bits_per_symbol: int
) -> np.ndarray:
    """Hard-decision Gray-coded square-QAM demodulator."""
    values = np.asarray(symbols, dtype=np.complex128).reshape(-1)
    if modulation_bits_per_symbol not in {2, 4, 6, 8}:
        raise ValueError("square QAM supports 2, 4, 6, or 8 bits per symbol")

    axis_bits = modulation_bits_per_symbol // 2
    levels = 1 << axis_bits
    normalization = sqrt(2.0 * ((levels * levels) - 1.0) / 3.0)
    amplitude_levels = 2.0 * np.arange(levels) - (levels - 1)
    i_gray = np.argmin(
        np.abs(values.real[:, None] * normalization - amplitude_levels[None, :]),
        axis=1,
    )
    q_gray = np.argmin(
        np.abs(values.imag[:, None] * normalization - amplitude_levels[None, :]),
        axis=1,
    )
    i_binary = _gray_to_binary(i_gray)
    q_binary = _gray_to_binary(q_gray)

    shifts = np.arange(axis_bits - 1, -1, -1, dtype=np.int64)
    i_bits = ((i_binary[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    q_bits = ((q_binary[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    return np.concatenate((i_bits, q_bits), axis=1).reshape(-1)


def qam_demodulate_llr(
    symbols: np.ndarray,
    modulation_bits_per_symbol: int,
    noise_variance: float | np.ndarray,
) -> np.ndarray:
    """Return max-log LLRs with positive values favoring bit zero."""
    values = np.asarray(symbols, dtype=np.complex128).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("QAM symbols must contain finite values")
    if modulation_bits_per_symbol not in {2, 4, 6, 8}:
        raise ValueError("square QAM supports 2, 4, 6, or 8 bits per symbol")
    variance = np.asarray(noise_variance, dtype=np.float64)
    try:
        variance = np.broadcast_to(variance, values.shape)
    except ValueError as exc:
        raise ValueError("noise_variance must be scalar or one value per QAM symbol") from exc
    if not np.all(np.isfinite(variance)) or np.any(variance <= 0.0):
        raise ValueError("noise_variance must contain finite values greater than zero")

    shifts = np.arange(
        modulation_bits_per_symbol - 1, -1, -1, dtype=np.int64
    )
    labels = (
        (np.arange(1 << modulation_bits_per_symbol, dtype=np.int64)[:, None]
         >> shifts[None, :])
        & 1
    ).astype(np.uint8)
    constellation = qam_modulate(labels.reshape(-1), modulation_bits_per_symbol)
    distances = np.abs(values[:, None] - constellation[None, :]) ** 2

    llrs = np.empty((values.size, modulation_bits_per_symbol), dtype=np.float64)
    for bit_index in range(modulation_bits_per_symbol):
        zero_candidates = labels[:, bit_index] == 0
        one_candidates = ~zero_candidates
        minimum_zero = np.min(distances[:, zero_candidates], axis=1)
        minimum_one = np.min(distances[:, one_candidates], axis=1)
        llrs[:, bit_index] = (
            (minimum_one - minimum_zero) / variance
        )
    return np.clip(llrs, -100.0, 100.0).reshape(-1)


def _interpolate_pilot_channel(
    pilot_positions: np.ndarray,
    pilot_estimates: np.ndarray,
    subcarrier_count: int,
) -> np.ndarray:
    all_positions = np.arange(subcarrier_count, dtype=float)
    real = np.interp(all_positions, pilot_positions, pilot_estimates.real)
    imag = np.interp(all_positions, pilot_positions, pilot_estimates.imag)
    return real + 1j * imag


def simulate_sampled_ofdma_frame(
    config: OFDMALinkConfig,
    channel: OFDMAChannelRealization | None = None,
    cqi_feedback_snr_db: np.ndarray | None = None,
    service_age_frames: np.ndarray | None = None,
    frame_index: int = 0,
) -> SampledOFDMResult:
    """Generate, propagate and receive one synchronized multiuser OFDM uplink frame."""
    config.validate()
    if frame_index < 0:
        raise ValueError("frame_index must be >= 0")
    schedule = schedule_adaptive_ofdma_frame(
        config,
        channel=channel,
        cqi_feedback_snr_db=cqi_feedback_snr_db,
        service_age_frames=service_age_frames,
        tie_breaker_seed=config.seed + 1 + frame_index * 1009,
    )
    channel = schedule.channel
    if channel.config != config:
        raise ValueError(
            "channel realization must be built from the same OFDM link configuration"
        )
    if channel.receiver_site_positions_m.shape[0] != config.receiver_site_count:
        raise ValueError(
            "channel receiver-site count does not match the OFDM link configuration"
        )
    rng = np.random.default_rng(config.seed + 101 + frame_index * 104729)

    fft_size = channel.fft_size
    sample_rate = channel.sample_rate_hz
    cp_samples = int(round(config.cyclic_prefix_us * 1e-6 * sample_rate))
    if cp_samples < 1:
        raise ValueError("cyclic_prefix_us must span at least one sample")
    symbol_samples = fft_size + cp_samples
    tap_delays_samples = np.rint(
        channel.tap_delays_us * 1e-6 * sample_rate
    ).astype(int)
    max_delay_samples = int(np.max(tap_delays_samples))
    cp_margin = cp_samples - max_delay_samples

    uplink_symbols = len(schedule.resource_grid)
    frame_samples = uplink_symbols * symbol_samples
    active_indices = np.arange(
        -(channel.active_subcarriers // 2),
        channel.active_subcarriers // 2,
        dtype=int,
    )
    fft_bins = np.mod(active_indices, fft_size)
    rb_width = config.subcarriers_per_resource_block
    pilot_positions = np.asarray(config.pilot_subcarrier_indices, dtype=int)
    data_positions = np.asarray(config.data_subcarrier_indices, dtype=int)
    mcs_lookup = {profile.name: profile for profile in MCS_PROFILES}

    # Build one packet per microphone, append CRC, and encode to its exact
    # allocated data-bit budget. The six trellis tail bits are budgeted by
    # the scheduler and are not part of the CRC-protected packet payload.
    packet_rng = np.random.default_rng(config.seed + 211 + frame_index * 104729)
    packet_contexts: list[dict[str, Any]] = []
    for user_index in range(config.microphones):
        raw_capacity = 0
        for symbol_index in range(uplink_symbols):
            for rb_index, owner in enumerate(schedule.resource_grid[symbol_index]):
                if owner != user_index + 1:
                    continue
                mcs_name = schedule.mcs_grid[symbol_index][rb_index]
                if not mcs_name:
                    raise ArithmeticError("Allocated resource block has no MCS")
                modulation_bits = mcs_lookup[mcs_name].modulation_bits_per_symbol
                raw_capacity += data_positions.size * modulation_bits

        packet_payload_bit_count = (
            schedule.packet_bits_per_microphone - CRC16_BITS - FEC_TAIL_BITS
        )
        if packet_payload_bit_count < 1:
            raise ArithmeticError("Packet budget is too small for CRC and FEC termination")
        payload_bits = packet_rng.integers(
            0, 2, size=packet_payload_bit_count, dtype=np.uint8
        )
        packet_bits = append_crc16(payload_bits)
        coded_stream, puncture_mask, coded_bit_count = (
            convolutional_encode_rate_matched(packet_bits, raw_capacity)
        )
        packet_contexts.append(
            {
                "payload_bit_count": packet_payload_bit_count,
                "packet_bits": packet_bits,
                "coded_stream": coded_stream,
                "puncture_mask": puncture_mask,
                "coded_bit_count": coded_bit_count,
                "raw_capacity": raw_capacity,
            }
        )

    cfo_rng = np.random.default_rng(config.seed + 307 + frame_index * 104729)
    cfo_hz_by_user = cfo_rng.normal(
        0.0, config.residual_cfo_std_hz, size=config.microphones
    )
    sample_times_s = np.arange(frame_samples, dtype=float) / sample_rate

    tx_power_mw = 10.0 ** (config.tx_power_dbm / 10.0)
    # One RB is active per portable per symbol, so its configured power is
    # distributed over that RB's 12 tones, including pilot and data tones.
    tx_scale = fft_size * sqrt(tx_power_mw / rb_width)

    receiver_by_site = np.zeros(
        (
            config.receiver_site_count,
            frame_samples + max_delay_samples,
        ),
        dtype=np.complex128,
    )
    all_records: list[dict[str, Any]] = []

    for user_index in range(config.microphones):
        tx_wave = np.zeros(frame_samples, dtype=np.complex128)
        user_records: list[dict[str, Any]] = []
        coded_cursor = 0
        coded_stream = packet_contexts[user_index]["coded_stream"]

        for symbol_index in range(uplink_symbols):
            owned_rbs = [
                rb_index
                for rb_index, owner in enumerate(schedule.resource_grid[symbol_index])
                if owner == user_index + 1
            ]
            if not owned_rbs:
                continue
            if len(owned_rbs) > 1:
                raise ArithmeticError(
                    "Scheduler assigned more than one RB to a portable in one OFDM symbol"
                )

            frequency_grid = np.zeros(fft_size, dtype=np.complex128)
            rb_index = owned_rbs[0]
            mcs_name = schedule.mcs_grid[symbol_index][rb_index]
            if not mcs_name:
                raise ArithmeticError("Allocated resource block has no MCS")
            profile = mcs_lookup[mcs_name]
            modulation_bits = profile.modulation_bits_per_symbol

            global_subcarrier_indices = (
                rb_index * rb_width + np.arange(rb_width, dtype=int)
            )
            rb_bins = fft_bins[global_subcarrier_indices]
            pilot_values = rng.choice(
                np.asarray([-1.0, 1.0]), size=pilot_positions.size
            ).astype(np.complex128)
            bit_count = data_positions.size * modulation_bits
            bits = coded_stream[coded_cursor : coded_cursor + bit_count]
            if bits.size != bit_count:
                raise ArithmeticError("FEC coded stream is shorter than its allocated resource grid")
            coded_cursor += bit_count
            data_symbols = qam_modulate(bits, modulation_bits)

            pilot_bins = rb_bins[pilot_positions]
            data_bins = rb_bins[data_positions]
            frequency_grid[pilot_bins] = tx_scale * pilot_values
            frequency_grid[data_bins] = tx_scale * data_symbols

            time_symbol = np.fft.ifft(frequency_grid)
            with_prefix = np.concatenate((time_symbol[-cp_samples:], time_symbol))
            start = symbol_index * symbol_samples
            tx_wave[start : start + symbol_samples] = with_prefix

            user_records.append(
                {
                    "user_index": user_index,
                    "symbol_index": symbol_index,
                    "resource_block": rb_index,
                    "mcs": mcs_name,
                    "modulation_bits": modulation_bits,
                    "global_subcarrier_indices": global_subcarrier_indices,
                    "pilot_bins": pilot_bins,
                    "data_bins": data_bins,
                    "pilot_values": pilot_values,
                    "bits": bits,
                    "data_symbols": data_symbols,
                }
            )

        if not user_records:
            continue
        all_records.extend(user_records)

        cfo_hz = float(cfo_hz_by_user[user_index])
        if cfo_hz != 0.0:
            tx_wave *= np.exp(2j * np.pi * cfo_hz * sample_times_s)

        for site_index in range(config.receiver_site_count):
            path_gain_db = (
                channel.received_power_dbm_by_site_user[site_index, user_index]
                - config.tx_power_dbm
            )
            path_gain_amplitude = 10.0 ** (path_gain_db / 20.0)
            for tap, delay in zip(
                channel.channel_taps_by_site_user[site_index, user_index],
                tap_delays_samples,
                strict=True,
            ):
                receiver_by_site[
                    site_index, delay : delay + frame_samples
                ] += path_gain_amplitude * tap * tx_wave

    # Complex white receiver noise is integrated over the sampled baseband rate.
    noise_power_dbm = thermal_noise_dbm(sample_rate, config.receiver_noise_figure_db)
    noise_variance_mw = 10.0 ** (noise_power_dbm / 10.0)
    noise = (
        rng.normal(size=receiver_by_site.shape)
        + 1j * rng.normal(size=receiver_by_site.shape)
    ) * sqrt(noise_variance_mw / 2.0)
    receiver_by_site += noise

    site_count = config.receiver_site_count
    primary_sites = channel.selected_receiver_site_by_user.astype(np.int64)
    user_bit_counts = np.zeros((site_count, config.microphones), dtype=np.int64)
    user_bit_errors = np.zeros((site_count, config.microphones), dtype=np.int64)
    user_symbol_counts = np.zeros((site_count, config.microphones), dtype=np.int64)
    user_symbol_errors = np.zeros((site_count, config.microphones), dtype=np.int64)
    user_evm_errors = np.zeros((site_count, config.microphones), dtype=float)
    user_evm_references = np.zeros((site_count, config.microphones), dtype=float)
    channel_error_energy = np.zeros((site_count, config.microphones), dtype=float)
    channel_reference_energy = np.zeros((site_count, config.microphones), dtype=float)
    pilot_error_energy = np.zeros((site_count, config.microphones), dtype=float)
    pilot_reference_energy = np.zeros((site_count, config.microphones), dtype=float)
    block_rows: list[dict[str, Any]] = []
    received_coded_llrs_by_site_user: list[list[list[np.ndarray]]] = [
        [[] for _ in range(config.microphones)] for _ in range(site_count)
    ]
    pilot_cqi_sum_by_site = np.zeros(
        (site_count, config.microphones, channel.resource_blocks), dtype=float
    )
    pilot_cqi_count_by_site = np.zeros(
        (site_count, config.microphones, channel.resource_blocks), dtype=np.int64
    )
    pilot_resource_elements = 0
    data_resource_elements = 0
    tx_power_for_cqi_mw = 10.0 ** (config.tx_power_dbm / 10.0)
    noise_power_per_rb_mw = 10.0 ** (channel.noise_power_dbm / 10.0)

    for record in all_records:
        user = int(record["user_index"])
        symbol_index = int(record["symbol_index"])
        rb_index = int(record["resource_block"])
        start = symbol_index * symbol_samples + cp_samples
        for site_index in range(site_count):
            received_symbol = receiver_by_site[
                site_index, start : start + fft_size
            ]
            received_fft = np.fft.fft(received_symbol)
            normalized_fft = received_fft / tx_scale

            pilot_ls = (
                normalized_fft[record["pilot_bins"]] / record["pilot_values"]
            )
            h_estimated = _interpolate_pilot_channel(
                pilot_positions,
                pilot_ls,
                rb_width,
            )
            global_indices = record["global_subcarrier_indices"]
            path_gain_amplitude = 10.0 ** (
                (
                    channel.received_power_dbm_by_site_user[
                        site_index, user
                    ] - config.tx_power_dbm
                ) / 20.0
            )
            h_true = path_gain_amplitude * channel.channel_response_by_site_user[
                site_index, user, global_indices
            ]
            h_estimated_data = h_estimated[data_positions]
            h_true_data = h_true[data_positions]
            estimated_rb_signal_power = (
                tx_power_for_cqi_mw * float(np.mean(np.abs(h_estimated) ** 2))
            )
            pilot_cqi_db = 10.0 * np.log10(
                max(estimated_rb_signal_power, 1e-30)
                / max(noise_power_per_rb_mw, 1e-30)
            )
            pilot_cqi_sum_by_site[site_index, user, rb_index] += pilot_cqi_db
            pilot_cqi_count_by_site[site_index, user, rb_index] += 1

            channel_error_energy[site_index, user] += float(
                np.sum(np.abs(h_estimated_data - h_true_data) ** 2)
            )
            channel_reference_energy[site_index, user] += float(
                np.sum(np.abs(h_true_data) ** 2)
            )
            pilot_true = h_true[pilot_positions]
            pilot_error_energy[site_index, user] += float(
                np.sum(np.abs(pilot_ls - pilot_true) ** 2)
            )
            pilot_reference_energy[site_index, user] += float(
                np.sum(np.abs(pilot_true) ** 2)
            )

            safe_channel = np.where(
                np.abs(h_estimated_data) > 1e-12,
                h_estimated_data,
                1e-12 + 0.0j,
            )
            equalized = normalized_fft[record["data_bins"]] / safe_channel
            equalized_noise_variance = (
                fft_size * noise_variance_mw
                / (tx_scale**2 * np.maximum(np.abs(safe_channel) ** 2, 1e-24))
            )
            received_llrs = qam_demodulate_llr(
                equalized,
                int(record["modulation_bits"]),
                equalized_noise_variance,
            )
            decoded_bits = (received_llrs < 0.0).astype(np.uint8)
            transmitted_bits = record["bits"]
            received_coded_llrs_by_site_user[site_index][user].append(
                received_llrs
            )
            errors = int(np.count_nonzero(decoded_bits != transmitted_bits))
            bits_count = int(transmitted_bits.size)
            symbol_bit_errors = np.any(
                decoded_bits.reshape(-1, int(record["modulation_bits"]))
                != transmitted_bits.reshape(-1, int(record["modulation_bits"])),
                axis=1,
            )
            symbol_errors = int(np.count_nonzero(symbol_bit_errors))
            evm_delta = equalized - record["data_symbols"]
            evm_energy = float(np.sum(np.abs(evm_delta) ** 2))
            reference_energy = float(
                np.sum(np.abs(record["data_symbols"]) ** 2)
            )

            user_bit_counts[site_index, user] += bits_count
            user_bit_errors[site_index, user] += errors
            user_symbol_counts[site_index, user] += int(
                record["data_symbols"].size
            )
            user_symbol_errors[site_index, user] += symbol_errors
            user_evm_errors[site_index, user] += evm_energy
            user_evm_references[site_index, user] += reference_energy
            if site_index == 0:
                pilot_resource_elements += len(pilot_positions)
                data_resource_elements += len(data_positions)

            block_rows.append(
                {
                    "microphone_id": user + 1,
                    "receiver_site_index": site_index + 1,
                    "selected_for_packet": False,
                    "ofdm_symbol": symbol_index + 1,
                    "resource_block": rb_index + 1,
                    "mcs": record["mcs"],
                    "true_cqi_snr_db": float(
                        channel.true_snr_by_site_user_rb_db[
                            site_index, user, rb_index
                        ]
                    ),
                    "pilot_estimated_cqi_snr_db": float(pilot_cqi_db),
                    "pilot_channel_estimation_nmse": float(
                        np.sum(np.abs(pilot_ls - pilot_true) ** 2)
                        / max(np.sum(np.abs(pilot_true) ** 2), 1e-30)
                    ),
                    "data_channel_estimation_nmse": float(
                        np.sum(np.abs(h_estimated_data - h_true_data) ** 2)
                        / max(np.sum(np.abs(h_true_data) ** 2), 1e-30)
                    ),
                    "raw_data_bits": bits_count,
                    "raw_bit_errors_pre_fec": errors,
                    "data_symbol_errors": symbol_errors,
                    "evm_rms": sqrt(
                        evm_energy / max(reference_energy, 1e-30)
                    ),
                }
            )

    pilot_cqi_by_site = np.full(
        (site_count, config.microphones, channel.resource_blocks),
        np.nan,
        dtype=float,
    )
    measured_by_site = pilot_cqi_count_by_site > 0
    pilot_cqi_by_site[measured_by_site] = (
        pilot_cqi_sum_by_site[measured_by_site]
        / pilot_cqi_count_by_site[measured_by_site]
    )

    # Keep feedback tied to each microphone's stable primary site. This avoids
    # applying stale CQI measured by one receiver to a different receiver.
    user_indices = np.arange(config.microphones)
    pilot_cqi_matrix = pilot_cqi_by_site[primary_sites, user_indices, :]

    users: list[dict[str, Any]] = []
    fec_decoded_bits = 0
    fec_bit_errors = 0
    crc_packets_tested = 0
    crc_packets_passed = 0
    selected_sites_for_packet = primary_sites.copy()

    for user_index, schedule_row in enumerate(schedule.users):
        context = packet_contexts[user_index]
        scheduler_complete = bool(schedule_row["packet_complete"])
        primary_site = int(primary_sites[user_index])
        site_candidates: list[dict[str, Any]] = []

        if scheduler_complete:
            puncture_mask = context["puncture_mask"]
            if puncture_mask is None:
                raise ArithmeticError(
                    "A scheduler-complete packet has no decodable FEC codeword"
                )
            coded_count = int(np.count_nonzero(puncture_mask))
            for site_index in range(site_count):
                received_parts = received_coded_llrs_by_site_user[
                    site_index
                ][user_index]
                received_stream = (
                    np.concatenate(received_parts)
                    if received_parts
                    else np.empty(0, dtype=np.float64)
                )
                if received_stream.size < coded_count:
                    raise ArithmeticError(
                        "Receiver site has fewer coded LLRs than the packet puncture mask"
                    )
                decoded_packet = viterbi_decode_rate_matched_soft(
                    received_stream[:coded_count],
                    int(context["packet_bits"].size),
                    puncture_mask,
                )
                decoded_errors = int(
                    np.count_nonzero(
                        decoded_packet != context["packet_bits"]
                    )
                )
                crc_ok = verify_crc16(decoded_packet)
                measured_rb = pilot_cqi_by_site[site_index, user_index, :]
                finite_cqi = measured_rb[np.isfinite(measured_rb)]
                median_cqi = (
                    float(np.median(finite_cqi))
                    if finite_cqi.size else float("-inf")
                )
                site_candidates.append(
                    {
                        "site_index": site_index,
                        "decoded_bits": int(decoded_packet.size),
                        "decoded_errors": decoded_errors,
                        "crc_ok": bool(crc_ok),
                        "median_pilot_cqi_db": median_cqi,
                    }
                )

            passing_candidates = [
                candidate for candidate in site_candidates if candidate["crc_ok"]
            ]
            crc_sites_passed = len(passing_candidates)
            selected_candidate = (
                max(
                    passing_candidates,
                    key=lambda candidate: (
                        -int(candidate["decoded_errors"]),
                        float(candidate["median_pilot_cqi_db"]),
                    ),
                )
                if passing_candidates
                else next(
                    (
                        candidate
                        for candidate in site_candidates
                        if candidate["site_index"] == primary_site
                    ),
                    max(
                        site_candidates,
                        key=lambda candidate: candidate["median_pilot_cqi_db"],
                    ),
                )
            )
            selected_site = int(selected_candidate["site_index"])
            selected_sites_for_packet[user_index] = selected_site
            crc_packets_tested += 1
            crc_packets_passed += int(bool(passing_candidates))
            decoded_count = int(selected_candidate["decoded_bits"])
            decoded_errors = int(selected_candidate["decoded_errors"])
            crc_ok: bool | None = bool(passing_candidates)
            packet_delivered = bool(passing_candidates)
        else:
            selected_site = primary_site
            selected_sites_for_packet[user_index] = selected_site
            crc_sites_passed = 0
            decoded_count = 0
            decoded_errors = 0
            crc_ok = None
            packet_delivered = False

        count = int(user_bit_counts[selected_site, user_index])
        errors = int(user_bit_errors[selected_site, user_index])
        symbol_count = int(user_symbol_counts[selected_site, user_index])
        symbol_errors = int(user_symbol_errors[selected_site, user_index])
        evm = sqrt(
            user_evm_errors[selected_site, user_index]
            / max(user_evm_references[selected_site, user_index], 1e-30)
        )
        fec_decoded_bits += decoded_count
        fec_bit_errors += decoded_errors

        users.append(
            {
                "microphone_id": user_index + 1,
                "residual_cfo_hz": float(cfo_hz_by_user[user_index]),
                "receiver_site_index": selected_site + 1,
                "primary_receiver_site_index": primary_site + 1,
                "receiver_site_count": site_count,
                "crc_sites_passed": crc_sites_passed,
                "packet_complete": packet_delivered,
                "scheduler_packet_complete": scheduler_complete,
                "packet_crc_tested": scheduler_complete,
                "packet_crc_ok": crc_ok,
                "packet_delivered": packet_delivered,
                "packet_payload_bits": int(context["payload_bit_count"]),
                "packet_bits_with_crc": int(context["packet_bits"].size),
                "fec_termination_bits": FEC_TAIL_BITS,
                "fec_effective_code_rate": (
                    (
                        int(context["packet_bits"].size) + FEC_TAIL_BITS
                    ) / int(context["coded_bit_count"])
                    if scheduler_complete and int(context["coded_bit_count"])
                    else None
                ),
                "fec_decoded_bits": decoded_count,
                "fec_bit_errors": decoded_errors,
                "fec_ber": (
                    decoded_errors / decoded_count if decoded_count else 0.0
                ),
                "completion_latency_ms": schedule_row["completion_latency_ms"],
                "resource_units_allocated": schedule_row["resource_units_allocated"],
                "data_bits_tested": count,
                "data_bit_errors_pre_fec": errors,
                "raw_ber_pre_fec": errors / count if count else 0.0,
                "data_symbols_tested": symbol_count,
                "data_symbol_errors": symbol_errors,
                "evm_rms": evm if count else 0.0,
            }
        )

    for block_row in block_rows:
        user_index = int(block_row["microphone_id"]) - 1
        block_row["selected_for_packet"] = (
            int(block_row["receiver_site_index"])
            == int(selected_sites_for_packet[user_index]) + 1
        )

    crc_packet_success_rate = (
        crc_packets_passed / crc_packets_tested if crc_packets_tested else 0.0
    )
    packet_delivery_rate = crc_packets_passed / config.microphones
    selected_user_indices = np.arange(config.microphones)
    data_bits_tested = int(
        np.sum(user_bit_counts[selected_sites_for_packet, selected_user_indices])
    )
    data_bit_errors = int(
        np.sum(user_bit_errors[selected_sites_for_packet, selected_user_indices])
    )
    data_symbols_tested = int(
        np.sum(user_symbol_counts[selected_sites_for_packet, selected_user_indices])
    )
    data_symbol_errors = int(
        np.sum(user_symbol_errors[selected_sites_for_packet, selected_user_indices])
    )
    evm_error_energy = float(
        np.sum(user_evm_errors[selected_sites_for_packet, selected_user_indices])
    )
    evm_reference_energy = float(
        np.sum(user_evm_references[selected_sites_for_packet, selected_user_indices])
    )
    channel_error_energy_total = float(
        np.sum(
            channel_error_energy[
                selected_sites_for_packet, selected_user_indices
            ]
        )
    )
    channel_reference_energy_total = float(
        np.sum(
            channel_reference_energy[
                selected_sites_for_packet, selected_user_indices
            ]
        )
    )
    pilot_error_energy_total = float(
        np.sum(
            pilot_error_energy[
                selected_sites_for_packet, selected_user_indices
            ]
        )
    )
    pilot_reference_energy_total = float(
        np.sum(
            pilot_reference_energy[
                selected_sites_for_packet, selected_user_indices
            ]
        )
    )
    total_elements = pilot_resource_elements + data_resource_elements
    pilot_fraction = pilot_resource_elements / total_elements if total_elements else 0.0
    return SampledOFDMResult(
        config=config,
        schedule=schedule,
        fft_size=fft_size,
        sample_rate_hz=sample_rate,
        cyclic_prefix_samples=cp_samples,
        symbol_samples=symbol_samples,
        max_channel_delay_samples=max_delay_samples,
        cyclic_prefix_margin_samples=cp_margin,
        residual_cfo_hz_by_user=cfo_hz_by_user,
        received_noise_power_dbm_over_sample_rate=float(noise_power_dbm),
        data_bits_tested=data_bits_tested,
        data_bit_errors=data_bit_errors,
        fec_decoded_bits=fec_decoded_bits,
        fec_bit_errors=fec_bit_errors,
        crc_packets_tested=crc_packets_tested,
        crc_packets_passed=crc_packets_passed,
        crc_packet_success_rate=crc_packet_success_rate,
        packet_delivery_rate=packet_delivery_rate,
        raw_ber_pre_fec=data_bit_errors / data_bits_tested if data_bits_tested else 0.0,
        data_symbols_tested=data_symbols_tested,
        data_symbol_errors=data_symbol_errors,
        evm_rms=(
            sqrt(evm_error_energy / max(evm_reference_energy, 1e-30))
            if data_symbols_tested else 0.0
        ),
        pilot_resource_elements=pilot_resource_elements,
        data_resource_elements=data_resource_elements,
        pilot_overhead_fraction=pilot_fraction,
        channel_estimation_nmse=channel_error_energy_total / max(channel_reference_energy_total, 1e-30),
        pilot_estimation_nmse=pilot_error_energy_total / max(pilot_reference_energy_total, 1e-30),
        per_user=users,
        resource_block_estimates=block_rows,
        pilot_cqi_snr_db_by_user_rb=pilot_cqi_matrix,
    )
