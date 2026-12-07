"""CQI-aware OFDMA resource allocator over a frequency-selective indoor channel.

The allocator uses estimated per-user/per-resource-block SNR to select an MCS
and schedule data. It evaluates decoding with the true simulated SNR, making
CQI over-estimation visible as failed resource units. The MCS thresholds are
explicit engineering assumptions, not a standardized WMAS link-adaptation table.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, floor
from typing import Any

import numpy as np

from .fec import CRC16_BITS, FEC_TAIL_BITS
from .ofdma_channel import OFDMALinkConfig, OFDMAChannelRealization, build_ofdma_channel


@dataclass(frozen=True)
class MCSProfile:
    name: str
    minimum_snr_db: float
    modulation_bits_per_symbol: int
    code_rate: float

    def bits_per_resource_unit(self, config: OFDMALinkConfig) -> int:
        return int(
            ceil(
                len(config.data_subcarrier_indices)
                * self.modulation_bits_per_symbol
                * self.code_rate
            )
        )


MCS_PROFILES: tuple[MCSProfile, ...] = (
    MCSProfile("QPSK_1_2", 3.0, 2, 0.50),
    MCSProfile("QPSK_3_4", 5.5, 2, 0.75),
    MCSProfile("16QAM_1_2", 9.0, 4, 0.50),
    MCSProfile("16QAM_3_4", 13.0, 4, 0.75),
    MCSProfile("64QAM_2_3", 17.0, 6, 2.0 / 3.0),
    MCSProfile("64QAM_3_4", 20.5, 6, 0.75),
    MCSProfile("256QAM_3_4", 26.0, 8, 0.75),
)


@dataclass(frozen=True)
class AdaptiveOFDMAScheduleResult:
    config: OFDMALinkConfig
    channel: OFDMAChannelRealization
    packet_bits_per_microphone: int
    phy_resource_units: int
    usable_resource_units: int
    allocated_resource_units: int
    successful_resource_units: int
    failed_resource_units: int
    cqi_outage_user_resource_blocks: int
    resource_units_per_microphone_ideal: int
    scheduled_microphones: int
    missed_deadline_microphones: int
    raw_grid_occupancy: float
    mean_packet_completion_latency_ms: float
    last_packet_completion_latency_ms: float
    mcs_distribution: dict[str, int]
    users: list[dict[str, Any]]
    resource_grid: list[list[int]]
    mcs_grid: list[list[str]]
    decode_success_grid: list[list[bool]]

    def summary(self) -> dict[str, Any]:
        return {
            "model": "cqi_aware_adaptive_ofdma_indoor_channel",
            "scheduler_policy": "packet_completion_priority_by_median_cqi",
            "config": asdict(self.config),
            "packet_bits_per_microphone": self.packet_bits_per_microphone,
            "packet_integrity_overhead_bits": {"crc16": CRC16_BITS, "convolutional_tail": FEC_TAIL_BITS},
            "phy_resource_units": self.phy_resource_units,
            "usable_resource_units_after_phy_and_reserve": self.usable_resource_units,
            "allocated_resource_units": self.allocated_resource_units,
            "successful_resource_units": self.successful_resource_units,
            "failed_resource_units_due_to_cqi_overestimate": self.failed_resource_units,
            "user_resource_blocks_below_lowest_mcs": self.cqi_outage_user_resource_blocks,
            "ideal_resource_units_per_microphone_at_configured_fixed_mcs": (
                self.resource_units_per_microphone_ideal
            ),
            "scheduled_microphones": self.scheduled_microphones,
            "missed_deadline_microphones": self.missed_deadline_microphones,
            "raw_grid_occupancy": self.raw_grid_occupancy,
            "mean_packet_completion_latency_ms": self.mean_packet_completion_latency_ms,
            "last_packet_completion_latency_ms": self.last_packet_completion_latency_ms,
            "mcs_distribution": self.mcs_distribution,
            "mcs_profiles": [asdict(profile) for profile in _allowed_profiles(self.config)],
            "channel": self.channel.summary(),
            "users": self.users,
            "resource_grid": self.resource_grid,
            "mcs_grid": self.mcs_grid,
            "decode_success_grid": self.decode_success_grid,
            "model_boundaries": [
                "CQI is an SNR estimate averaged over one configured resource block.",
                "Each portable receives at most one resource block per OFDM symbol and uses its configured transmitter power on that block.",
                "One time-frequency resource unit is one resource block in one OFDM symbol.",
                "The MCS threshold table is a tunable research assumption, not a standardized WMAS or LTE/5G table.",
                "A resource unit succeeds when its true simulated SNR meets the selected MCS threshold; this hard threshold is not a BLER curve.",
                "A static tapped-delay channel is held constant over one 5 ms frame.",
                "The packet bit budget includes CRC-16 and six convolutional-code termination bits; sampled waveform delivery is verified separately by FEC decoding and CRC.",
                "The scheduler prioritizes service age first, then median estimated or pilot-feedback CQI; it is not a full proportional-fair optimizer.",
                "When CQI feedback is supplied, unmeasured user/resource-block pairs may retain stale CQI until a pilot observation updates them.",
            ],
        }


def _allowed_profiles(config: OFDMALinkConfig) -> tuple[MCSProfile, ...]:
    profiles = tuple(
        profile
        for profile in MCS_PROFILES
        if profile.modulation_bits_per_symbol <= config.modulation_bits_per_symbol
        and profile.code_rate <= config.fec_code_rate
    )
    if not profiles:
        raise ValueError(
            "No MCS profile fits modulation_bits_per_symbol and fec_code_rate"
        )
    return profiles


def _resource_cells(
    symbols: int, resource_blocks: int, usable_units: int
) -> list[tuple[int, int]]:
    cells = [
        (symbol_index, rb_index)
        for symbol_index in range(symbols)
        for rb_index in range(resource_blocks)
    ]
    if usable_units <= 0 or not cells:
        return []
    chosen = [
        int(floor((index + 0.5) * len(cells) / usable_units))
        for index in range(usable_units)
    ]
    return [cells[index] for index in chosen]


def schedule_adaptive_ofdma_frame(
    config: OFDMALinkConfig,
    channel: OFDMAChannelRealization | None = None,
    cqi_feedback_snr_db: np.ndarray | None = None,
    service_age_frames: np.ndarray | None = None,
    tie_breaker_seed: int | None = None,
) -> AdaptiveOFDMAScheduleResult:
    """Schedule packets using pilot feedback and multi-frame service-age fairness."""
    config.validate()
    profiles = _allowed_profiles(config)
    if channel is None:
        channel = build_ofdma_channel(config)
    elif channel.config != config:
        raise ValueError("channel configuration must match scheduler configuration")

    frame_s = config.packet_interval_ms / 1000.0
    symbol_useful_s = 1.0 / config.subcarrier_spacing_hz
    symbol_duration_s = symbol_useful_s + config.cyclic_prefix_us * 1e-6
    frame_symbols = int(floor((frame_s + 1e-15) / symbol_duration_s))
    uplink_window_s = frame_s * config.uplink_time_fraction
    usable_uplink_time_s = uplink_window_s - config.tdd_switch_guard_us * 1e-6
    uplink_symbols = int(floor((usable_uplink_time_s + 1e-15) / symbol_duration_s))

    resource_blocks = channel.resource_blocks
    raw_units = uplink_symbols * resource_blocks
    usable_units = int(
        floor(
            raw_units
            * (1.0 - config.phy_overhead_fraction)
            * (1.0 - config.capacity_reserve_fraction)
            + 1e-12
        )
    )

    packet_header_rate = (
        config.packet_overhead_bytes * 8.0 / frame_s
    )
    required_rate = (
        config.audio_bitrate_bps + packet_header_rate
    ) * (1.0 + config.transport_overhead_fraction)
    application_and_transport_bits = int(ceil(required_rate * frame_s - 1e-12))
    # The packet budget includes CRC and trellis termination, not just audio/header bits.
    packet_bits = application_and_transport_bits + CRC16_BITS + FEC_TAIL_BITS

    true_snr = channel.true_snr_by_resource_block_db
    if cqi_feedback_snr_db is None:
        estimated_snr = channel.estimated_snr_by_resource_block_db
    else:
        estimated_snr = np.asarray(cqi_feedback_snr_db, dtype=float)
        if estimated_snr.shape != true_snr.shape:
            raise ValueError("CQI feedback must have shape (microphones, resource_blocks)")
        if not np.all(np.isfinite(estimated_snr)):
            raise ValueError("CQI feedback must contain only finite SNR values")
    if service_age_frames is None:
        service_age = np.zeros(config.microphones, dtype=np.int64)
    else:
        service_age = np.asarray(service_age_frames, dtype=np.int64)
        if service_age.shape != (config.microphones,):
            raise ValueError("service_age_frames must have one value per microphone")
        if np.any(service_age < 0):
            raise ValueError("service_age_frames cannot contain negative values")
    mcs_index = np.full(estimated_snr.shape, -1, dtype=np.int16)
    selected_threshold = np.full(estimated_snr.shape, np.inf, dtype=float)
    bits_per_unit = np.zeros(estimated_snr.shape, dtype=np.int64)
    selected_names = np.full(estimated_snr.shape, "", dtype=object)

    for profile_index, profile in enumerate(profiles):
        eligible = estimated_snr >= profile.minimum_snr_db
        mcs_index[eligible] = profile_index
        selected_threshold[eligible] = profile.minimum_snr_db
        bits_per_unit[eligible] = profile.bits_per_resource_unit(config)
        selected_names[eligible] = profile.name

    outage_count = int(np.count_nonzero(mcs_index < 0))
    remaining_bits = np.full(config.microphones, packet_bits, dtype=np.int64)
    delivered_bits = np.zeros(config.microphones, dtype=np.int64)
    allocated_per_user = np.zeros(config.microphones, dtype=np.int64)
    successful_per_user = np.zeros(config.microphones, dtype=np.int64)
    failed_per_user = np.zeros(config.microphones, dtype=np.int64)
    completion_symbol = np.full(config.microphones, -1, dtype=np.int64)
    failed_user_rb = np.zeros((config.microphones, resource_blocks), dtype=bool)

    resource_grid = np.zeros((uplink_symbols, resource_blocks), dtype=np.int32)
    mcs_grid = np.full((uplink_symbols, resource_blocks), "", dtype=object)
    success_grid = np.zeros((uplink_symbols, resource_blocks), dtype=bool)

    cells = _resource_cells(uplink_symbols, resource_blocks, usable_units)
    available_cells = set(cells)
    mcs_distribution = {profile.name: 0 for profile in profiles}
    allocated_units = 0
    successful_units = 0
    failed_units = 0

    # Packet completion first, but starvation age outranks raw link quality.
    # This prevents the same high-SNR microphones winning every consecutive frame.
    tie_seed = config.seed + 1 if tie_breaker_seed is None else tie_breaker_seed
    tie_order = np.random.default_rng(tie_seed).permutation(config.microphones)
    tie_rank = np.empty(config.microphones, dtype=np.int64)
    tie_rank[tie_order] = np.arange(config.microphones, dtype=np.int64)
    median_cqi = np.median(estimated_snr, axis=1)
    user_priority = sorted(
        range(config.microphones),
        key=lambda user: (
            -int(service_age[user]),
            -float(median_cqi[user]),
            int(tie_rank[user]),
        ),
    )

    for user_index in user_priority:
        if remaining_bits[user_index] <= 0:
            continue
        user_rb_order = sorted(
            range(resource_blocks),
            key=lambda rb_index: (
                int(bits_per_unit[user_index, rb_index]),
                float(estimated_snr[user_index, rb_index]),
            ),
            reverse=True,
        )
        symbol_priority = sorted(
            range(uplink_symbols),
            key=lambda symbol_index: (
                -sum(
                    (symbol_index, rb_index) in available_cells
                    for rb_index in range(resource_blocks)
                ),
                symbol_index,
            ),
        )
        for symbol_index in symbol_priority:
            candidates = [
                rb_index
                for rb_index in user_rb_order
                if (symbol_index, rb_index) in available_cells
                and mcs_index[user_index, rb_index] >= 0
                and not failed_user_rb[user_index, rb_index]
            ]
            if not candidates:
                continue

            # One RB per portable per OFDM symbol bounds its scheduled power.
            rb_index = candidates[0]
            profile = profiles[int(mcs_index[user_index, rb_index])]
            resource_grid[symbol_index, rb_index] = user_index + 1
            mcs_grid[symbol_index, rb_index] = profile.name
            available_cells.remove((symbol_index, rb_index))
            allocated_units += 1
            allocated_per_user[user_index] += 1
            mcs_distribution[profile.name] += 1

            decode_success = (
                true_snr[user_index, rb_index]
                >= selected_threshold[user_index, rb_index]
            )
            success_grid[symbol_index, rb_index] = bool(decode_success)
            if decode_success:
                successful_units += 1
                successful_per_user[user_index] += 1
                payload_bits = min(
                    int(bits_per_unit[user_index, rb_index]),
                    int(remaining_bits[user_index]),
                )
                delivered_bits[user_index] += payload_bits
                remaining_bits[user_index] = max(
                    0, packet_bits - delivered_bits[user_index]
                )
                if remaining_bits[user_index] == 0:
                    completion_symbol[user_index] = symbol_index + 1
                    break
            else:
                failed_units += 1
                failed_per_user[user_index] += 1
                failed_user_rb[user_index, rb_index] = True

    completed = remaining_bits == 0
    completed_count = int(np.count_nonzero(completed))
    missed = config.microphones - completed_count
    completion_times_ms = (
        completion_symbol[completed].astype(float) * symbol_duration_s * 1000.0
    )
    mean_latency = (
        float(np.mean(completion_times_ms)) if completion_times_ms.size else 0.0
    )
    last_latency = (
        float(np.max(completion_times_ms)) if completion_times_ms.size else 0.0
    )

    users: list[dict[str, Any]] = []
    for user_index in range(config.microphones):
        used_names = [
            str(mcs_grid[symbol_index, rb_index])
            for symbol_index in range(uplink_symbols)
            for rb_index in range(resource_blocks)
            if resource_grid[symbol_index, rb_index] == user_index + 1
        ]
        used_counts: dict[str, int] = {}
        for name in used_names:
            used_counts[name] = used_counts.get(name, 0) + 1
        users.append(
            {
                "microphone_id": user_index + 1,
                "service_age_frames_at_scheduling": int(service_age[user_index]),
                "median_scheduler_cqi_db": float(median_cqi[user_index]),
                "distance_m": float(channel.distances_m[user_index]),
                "received_power_dbm": float(channel.received_power_dbm[user_index]),
                "median_true_snr_db": float(np.median(true_snr[user_index])),
                "p05_true_snr_db": float(np.quantile(true_snr[user_index], 0.05)),
                "p95_true_snr_db": float(np.quantile(true_snr[user_index], 0.95)),
                "median_estimated_snr_db": float(
                    np.median(estimated_snr[user_index])
                ),
                "frequency_selectivity_db": float(
                    np.quantile(true_snr[user_index], 0.95)
                    - np.quantile(true_snr[user_index], 0.05)
                ),
                "packet_bits_required": packet_bits,
                "packet_bits_delivered": int(delivered_bits[user_index]),
                "packet_complete": bool(completed[user_index]),
                "completion_symbol": (
                    int(completion_symbol[user_index])
                    if completion_symbol[user_index] >= 0
                    else None
                ),
                "completion_latency_ms": (
                    float(completion_symbol[user_index] * symbol_duration_s * 1000.0)
                    if completed[user_index]
                    else None
                ),
                "resource_units_allocated": int(allocated_per_user[user_index]),
                "successful_resource_units": int(successful_per_user[user_index]),
                "failed_resource_units": int(failed_per_user[user_index]),
                "mcs_distribution": used_counts,
            }
        )

    ideal_fixed_bits_per_unit = (
        len(config.data_subcarrier_indices)
        * config.modulation_bits_per_symbol
        * config.fec_code_rate
    )
    ideal_units = int(ceil(packet_bits / ideal_fixed_bits_per_unit))
    allocated_count = int(np.count_nonzero(resource_grid))
    return AdaptiveOFDMAScheduleResult(
        config=config,
        channel=channel,
        packet_bits_per_microphone=packet_bits,
        phy_resource_units=raw_units,
        usable_resource_units=usable_units,
        allocated_resource_units=allocated_count,
        successful_resource_units=successful_units,
        failed_resource_units=failed_units,
        cqi_outage_user_resource_blocks=outage_count,
        resource_units_per_microphone_ideal=ideal_units,
        scheduled_microphones=completed_count,
        missed_deadline_microphones=missed,
        raw_grid_occupancy=(allocated_count / raw_units if raw_units > 0 else 0.0),
        mean_packet_completion_latency_ms=mean_latency,
        last_packet_completion_latency_ms=last_latency,
        mcs_distribution=mcs_distribution,
        users=users,
        resource_grid=resource_grid.tolist(),
        mcs_grid=mcs_grid.tolist(),
        decode_success_grid=success_grid.tolist(),
    )
