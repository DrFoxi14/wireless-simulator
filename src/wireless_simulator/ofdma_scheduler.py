"""OFDMA time-frequency resource-grid scheduler for wireless audio.

This is a deterministic resource allocator. It exposes the OFDM numerology,
TDD split, edge guards, per-resource-block-symbol payload, and packet deadlines.
It is not a sampled OFDM waveform, channel estimator, or certified WMAS PHY.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import ceil, floor, isfinite
from typing import Any

from .capacity_planner import CapacityConfig


@dataclass(frozen=True)
class OFDMAConfig(CapacityConfig):
    """Configurable OFDM numerology layered over shared audio demand."""

    subcarrier_spacing_hz: float = 15_000.0
    cyclic_prefix_us: float = 4.7
    edge_guard_fraction: float = 0.10
    subcarriers_per_resource_block: int = 12
    tdd_switch_guard_us: float = 20.0

    def validate(self) -> None:
        super().validate()
        for name, value in (
            ("subcarrier_spacing_hz", self.subcarrier_spacing_hz),
            ("cyclic_prefix_us", self.cyclic_prefix_us),
            ("tdd_switch_guard_us", self.tdd_switch_guard_us),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.subcarrier_spacing_hz <= 0 or self.cyclic_prefix_us <= 0:
            raise ValueError("subcarrier spacing and cyclic prefix must be positive")
        if not 0 <= self.edge_guard_fraction < 1:
            raise ValueError("edge_guard_fraction must be in [0, 1)")
        if self.subcarriers_per_resource_block < 1:
            raise ValueError("subcarriers_per_resource_block must be >= 1")
        frame_us = self.packet_interval_ms * 1000.0
        uplink_us = frame_us * self.uplink_time_fraction
        if self.tdd_switch_guard_us >= uplink_us:
            raise ValueError("TDD switch guard must be shorter than the uplink window")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "OFDMAConfig":
        known = {item.name for item in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        config = cls(**values)
        config.validate()
        return config


@dataclass(frozen=True)
class OFDMAScheduleResult:
    config: OFDMAConfig
    frame_duration_ms: float
    useful_symbol_duration_us: float
    symbol_duration_us: float
    total_ofdm_symbols: int
    uplink_window_ms: float
    tdd_switch_guard_us: float
    uplink_ofdm_symbols: int
    active_subcarriers: int
    resource_blocks: int
    raw_resource_units: int
    usable_resource_units: int
    bits_per_resource_unit: float
    packet_bits_per_microphone: int
    resource_units_per_microphone: int
    max_microphones_per_carrier: int
    scheduled_microphones: int
    missed_deadline_microphones: int
    allocated_resource_units: int
    raw_grid_occupancy: float
    mean_packet_completion_latency_ms: float
    last_packet_completion_latency_ms: float
    schedule: list[dict[str, int | float]]
    resource_grid: list[list[int]]

    def summary(self) -> dict[str, Any]:
        return {
            "model": "deterministic_ofdma_time_frequency_grid",
            "config": asdict(self.config),
            "frame_duration_ms": self.frame_duration_ms,
            "useful_symbol_duration_us": self.useful_symbol_duration_us,
            "symbol_duration_us": self.symbol_duration_us,
            "total_ofdm_symbols": self.total_ofdm_symbols,
            "uplink_window_ms": self.uplink_window_ms,
            "tdd_switch_guard_us": self.tdd_switch_guard_us,
            "uplink_ofdm_symbols": self.uplink_ofdm_symbols,
            "active_subcarriers": self.active_subcarriers,
            "resource_blocks": self.resource_blocks,
            "raw_resource_units": self.raw_resource_units,
            "usable_resource_units": self.usable_resource_units,
            "bits_per_resource_unit": self.bits_per_resource_unit,
            "packet_bits_per_microphone": self.packet_bits_per_microphone,
            "resource_units_per_microphone": self.resource_units_per_microphone,
            "max_microphones_per_carrier": self.max_microphones_per_carrier,
            "scheduled_microphones": self.scheduled_microphones,
            "missed_deadline_microphones": self.missed_deadline_microphones,
            "allocated_resource_units": self.allocated_resource_units,
            "raw_grid_occupancy": self.raw_grid_occupancy,
            "mean_packet_completion_latency_ms": self.mean_packet_completion_latency_ms,
            "last_packet_completion_latency_ms": self.last_packet_completion_latency_ms,
            "schedule": self.schedule,
            "resource_grid": self.resource_grid,
            "model_boundaries": [
                "Each resource unit is one resource block in one OFDM symbol: configured subcarriers per block times one symbol.",
                "Pilot, control and engineering reserve are removed as configurable aggregate fractions; their exact RE pattern is not generated.",
                "The resource map is a deterministic round-robin interleaver over the available time-frequency grid.",
                "Channel-dependent subcarrier allocation, frequency hopping, CQI feedback and link adaptation are not included.",
                "No IFFT/FFT, cyclic-prefix waveform, measured channel, BER/PER, FEC decoder, or audio codec is simulated.",
                "The OFDM numerology is a configurable research assumption, not a standardized WMAS waveform.",
                "TDD switching guard is reserved at the end of the uplink window; exact synchronization and cross-link interference are not modeled.",
            ],
        }


def schedule_ofdma_frame(config: OFDMAConfig) -> OFDMAScheduleResult:
    """Allocate periodic microphone packets over an OFDMA time-frequency grid."""
    config.validate()

    frame_s = config.packet_interval_ms / 1000.0
    useful_symbol_s = 1.0 / config.subcarrier_spacing_hz
    symbol_s = useful_symbol_s + config.cyclic_prefix_us * 1e-6
    total_symbols = int(floor((frame_s + 1e-15) / symbol_s))

    uplink_window_s = frame_s * config.uplink_time_fraction
    usable_uplink_time_s = uplink_window_s - config.tdd_switch_guard_us * 1e-6
    uplink_symbols = int(floor((usable_uplink_time_s + 1e-15) / symbol_s))

    active_bandwidth_hz = config.channel_bandwidth_hz * (1.0 - config.edge_guard_fraction)
    active_subcarriers = int(floor(active_bandwidth_hz / config.subcarrier_spacing_hz))
    resource_blocks = active_subcarriers // config.subcarriers_per_resource_block

    raw_units = resource_blocks * uplink_symbols
    usable_units = int(
        floor(
            raw_units
            * (1.0 - config.phy_overhead_fraction)
            * (1.0 - config.capacity_reserve_fraction)
            + 1e-12
        )
    )
    bits_per_unit = (
        config.subcarriers_per_resource_block
        * config.modulation_bits_per_symbol
        * config.fec_code_rate
    )

    packet_header_rate = (
        config.packet_overhead_bytes * 8.0 / frame_s
    )
    required_rate = (
        config.audio_bitrate_bps + packet_header_rate
    ) * (1.0 + config.transport_overhead_fraction)
    packet_bits = int(ceil(required_rate * frame_s - 1e-12))
    units_per_user = int(ceil(packet_bits / bits_per_unit - 1e-12))

    capacity_users = (
        usable_units // units_per_user if units_per_user > 0 else 0
    )
    scheduled_users = min(config.microphones, capacity_users)
    allocated_units = scheduled_users * units_per_user

    grid = [[0 for _ in range(resource_blocks)] for _ in range(uplink_symbols)]
    user_units: list[list[int]] = [[] for _ in range(scheduled_users)]

    if allocated_units > 0 and raw_units > 0:
        # Spread each user's resource units across the whole uplink grid.
        # This is a deterministic interleaving pattern, not channel-aware scheduling.
        selected_indices = [
            int(floor((index + 0.5) * raw_units / allocated_units))
            for index in range(allocated_units)
        ]
        for unit_index, raw_index in enumerate(selected_indices):
            user_index = unit_index % scheduled_users
            symbol_index = raw_index // resource_blocks
            rb_index = raw_index % resource_blocks
            if grid[symbol_index][rb_index] != 0:
                raise ArithmeticError("OFDMA resource allocator assigned a duplicate grid cell")
            grid[symbol_index][rb_index] = user_index + 1
            user_units[user_index].append(raw_index)

    slot_rows: list[dict[str, int | float]] = []
    completion_times_s: list[float] = []
    for user_index, raw_indices in enumerate(user_units):
        if not raw_indices:
            continue
        first_symbol = min(index // resource_blocks for index in raw_indices)
        last_symbol = max(index // resource_blocks for index in raw_indices)
        completion_s = (last_symbol + 1) * symbol_s
        completion_times_s.append(completion_s)
        slot_rows.append(
            {
                "microphone_id": user_index + 1,
                "resource_units": len(raw_indices),
                "first_ofdm_symbol": first_symbol,
                "last_ofdm_symbol": last_symbol,
                "packet_completion_ms": completion_s * 1000.0,
                "allocated_payload_bits": int(ceil(len(raw_indices) * bits_per_unit)),
            }
        )

    missed = config.microphones - scheduled_users
    mean_completion = (
        sum(completion_times_s) / len(completion_times_s)
        if completion_times_s else 0.0
    )
    last_completion = max(completion_times_s, default=0.0)
    occupancy = allocated_units / raw_units if raw_units > 0 else 0.0

    return OFDMAScheduleResult(
        config=config,
        frame_duration_ms=frame_s * 1000.0,
        useful_symbol_duration_us=useful_symbol_s * 1e6,
        symbol_duration_us=symbol_s * 1e6,
        total_ofdm_symbols=total_symbols,
        uplink_window_ms=uplink_window_s * 1000.0,
        tdd_switch_guard_us=config.tdd_switch_guard_us,
        uplink_ofdm_symbols=uplink_symbols,
        active_subcarriers=active_subcarriers,
        resource_blocks=resource_blocks,
        raw_resource_units=raw_units,
        usable_resource_units=usable_units,
        bits_per_resource_unit=bits_per_unit,
        packet_bits_per_microphone=packet_bits,
        resource_units_per_microphone=units_per_user,
        max_microphones_per_carrier=capacity_users,
        scheduled_microphones=scheduled_users,
        missed_deadline_microphones=missed,
        allocated_resource_units=allocated_units,
        raw_grid_occupancy=occupancy,
        mean_packet_completion_latency_ms=mean_completion * 1000.0,
        last_packet_completion_latency_ms=last_completion * 1000.0,
        schedule=slot_rows,
        resource_grid=grid,
    )
