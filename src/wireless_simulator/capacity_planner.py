"""Analytical capacity planner for dense shared-carrier wireless audio.

This is a transparent resource-budget model, not a waveform or conformance simulator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, floor, isfinite
from typing import Any


@dataclass(frozen=True)
class CapacityConfig:
    """One-carrier planning assumptions.

    The audio bitrate is the encoded audio payload rate per microphone. Packet
    headers and configurable transport overhead are added before PHY capacity
    is compared. PHY fractions are explicit so assumptions remain inspectable.
    """

    microphones: int = 100
    channel_bandwidth_hz: float = 6_000_000.0
    audio_bitrate_bps: float = 96_000.0
    packet_interval_ms: float = 5.0
    packet_overhead_bytes: int = 16
    transport_overhead_fraction: float = 0.05
    modulation_bits_per_symbol: float = 4.0
    fec_code_rate: float = 0.75
    phy_overhead_fraction: float = 0.20
    uplink_time_fraction: float = 0.80
    capacity_reserve_fraction: float = 0.20
    tdma_guard_us_per_packet: float = 1.0
    fdma_channel_spacing_hz: float = 125_000.0
    target_ebn0_db: float = 7.0

    def validate(self) -> None:
        if self.microphones < 1:
            raise ValueError("microphones must be >= 1")
        positive = {
            "channel_bandwidth_hz": self.channel_bandwidth_hz,
            "audio_bitrate_bps": self.audio_bitrate_bps,
            "packet_interval_ms": self.packet_interval_ms,
            "modulation_bits_per_symbol": self.modulation_bits_per_symbol,
            "fdma_channel_spacing_hz": self.fdma_channel_spacing_hz,
        }
        for name, value in positive.items():
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and > 0")
        if self.packet_overhead_bytes < 0:
            raise ValueError("packet_overhead_bytes must be >= 0")
        if not isfinite(self.transport_overhead_fraction) or self.transport_overhead_fraction < 0:
            raise ValueError("transport_overhead_fraction must be finite and >= 0")
        if not 0 < self.fec_code_rate <= 1:
            raise ValueError("fec_code_rate must be in (0, 1]")
        for name, value in (
            ("phy_overhead_fraction", self.phy_overhead_fraction),
            ("capacity_reserve_fraction", self.capacity_reserve_fraction),
        ):
            if not isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if not isfinite(self.uplink_time_fraction) or not 0 < self.uplink_time_fraction <= 1:
            raise ValueError("uplink_time_fraction must be in (0, 1]")
        if not isfinite(self.tdma_guard_us_per_packet) or self.tdma_guard_us_per_packet < 0:
            raise ValueError("tdma_guard_us_per_packet must be finite and >= 0")
        if self.tdma_guard_us_per_packet * 1e-3 >= self.packet_interval_ms:
            raise ValueError("TDMA guard time must be shorter than the packet interval")
        if not isfinite(self.target_ebn0_db):
            raise ValueError("target_ebn0_db must be finite")
        if not 1 <= self.modulation_bits_per_symbol <= 12:
            raise ValueError("modulation_bits_per_symbol must be in [1, 12]")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "CapacityConfig":
        known = set(cls.__dataclass_fields__)
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        config = cls(**values)
        config.validate()
        return config


@dataclass(frozen=True)
class CapacityResult:
    config: CapacityConfig
    packet_header_rate_bps: float
    required_rate_per_microphone_bps: float
    aggregate_required_rate_bps: float
    net_payload_capacity_bps: float
    net_spectral_efficiency_bps_hz: float
    required_spectral_efficiency_bps_hz: float
    scheme_results: dict[str, dict[str, int | float | bool | str | None]]

    def summary(self) -> dict[str, Any]:
        return {
            "model": "analytical_shared_carrier_capacity_budget",
            "config": asdict(self.config),
            "packet_header_rate_per_microphone_bps": self.packet_header_rate_bps,
            "required_rate_per_microphone_bps": self.required_rate_per_microphone_bps,
            "aggregate_required_rate_bps": self.aggregate_required_rate_bps,
            "net_payload_capacity_per_carrier_bps": self.net_payload_capacity_bps,
            "net_spectral_efficiency_bps_hz": self.net_spectral_efficiency_bps_hz,
            "required_spectral_efficiency_for_requested_load_bps_hz": (
                self.required_spectral_efficiency_bps_hz
            ),
            "schemes": self.scheme_results,
            "model_boundaries": [
                "No BER or packet-error probability is predicted.",
                "No measured link budget, antenna pattern, fading outage or receiver blocking is included.",
                "The configured spectral efficiency and overhead fractions are assumptions, not measured PHY performance.",
                "The CDMA result is an equal-power interference-limited approximation.",
                "A receiver-site count does not multiply the available spectrum or the payload bit budget.",
                "Carrier counts assume independent carriers can be found; spectrum availability and coexistence are not checked.",
            ],
        }


def _carriers_needed(users: int, per_carrier_capacity: int) -> int | None:
    if per_carrier_capacity <= 0:
        return None
    return int(ceil(users / per_carrier_capacity))


def _nominal_total_bandwidth(
    users: int, per_carrier_capacity: int, carrier_bandwidth_hz: float
) -> float | None:
    count = _carriers_needed(users, per_carrier_capacity)
    if count is None:
        return None
    return count * carrier_bandwidth_hz


def evaluate_capacity(config: CapacityConfig) -> CapacityResult:
    """Compare four access families using the same audio demand and RF budget."""
    config.validate()

    packet_interval_s = config.packet_interval_ms / 1000.0
    packet_header_rate = config.packet_overhead_bytes * 8.0 / packet_interval_s
    per_user_rate = (
        config.audio_bitrate_bps + packet_header_rate
    ) * (1.0 + config.transport_overhead_fraction)
    aggregate_demand = config.microphones * per_user_rate

    spectral_efficiency = (
        config.modulation_bits_per_symbol
        * config.fec_code_rate
        * (1.0 - config.phy_overhead_fraction)
        * (1.0 - config.capacity_reserve_fraction)
    )
    radio_payload_capacity = config.channel_bandwidth_hz * spectral_efficiency
    shared_payload_capacity = radio_payload_capacity * config.uplink_time_fraction
    fdma_payload_capacity = radio_payload_capacity

    ofdma_users = int(floor(shared_payload_capacity / per_user_rate))
    guard_fraction_per_user = (
        config.tdma_guard_us_per_packet * 1e-6 / packet_interval_s
    )
    tdma_denominator = per_user_rate + radio_payload_capacity * guard_fraction_per_user
    tdma_users = (
        int(floor(shared_payload_capacity / tdma_denominator))
        if tdma_denominator > 0
        else 0
    )

    processing_gain = config.channel_bandwidth_hz / per_user_rate
    target_ebn0_linear = 10.0 ** (config.target_ebn0_db / 10.0)
    cdma_interference_bound = max(1, int(floor(1.0 + processing_gain / target_ebn0_linear)))
    cdma_rate_bound = int(floor(shared_payload_capacity / per_user_rate))
    cdma_users = min(cdma_interference_bound, cdma_rate_bound)

    fdma_channel_count = int(floor(
        config.channel_bandwidth_hz / config.fdma_channel_spacing_hz
    ))
    fdma_rate_bound = int(floor(fdma_payload_capacity / per_user_rate))
    fdma_users = min(fdma_channel_count, fdma_rate_bound)

    tdma_guard_load = config.microphones * guard_fraction_per_user
    required_ofdma_bandwidth = aggregate_demand / (
        spectral_efficiency * config.uplink_time_fraction
    )
    available_tdma_fraction = config.uplink_time_fraction - tdma_guard_load
    if available_tdma_fraction <= 0.0:
        required_tdma_bandwidth = None
    else:
        required_tdma_bandwidth = aggregate_demand / (
            spectral_efficiency * available_tdma_fraction
        )
    cdma_interference_bandwidth = (
        max(0, config.microphones - 1)
        * target_ebn0_linear
        * per_user_rate
    )
    required_cdma_bandwidth = max(
        required_ofdma_bandwidth,
        cdma_interference_bandwidth,
    )
    required_fdma_bandwidth = max(
        config.microphones * config.fdma_channel_spacing_hz,
        aggregate_demand / spectral_efficiency,
    )

    schemes: dict[str, dict[str, int | float | bool | str | None]] = {
        "wmas_tdma_tdd": {
            "max_microphones_per_carrier": tdma_users,
            "carriers_required": _carriers_needed(config.microphones, tdma_users),
            "nominal_total_bandwidth_hz": _nominal_total_bandwidth(
                config.microphones, tdma_users, config.channel_bandwidth_hz
            ),
            "single_carrier_feasible": config.microphones <= tdma_users,
            "guard_fraction_at_requested_load": tdma_guard_load,
            "required_bandwidth_as_one_continuous_carrier_hz": required_tdma_bandwidth,
        },
        "ofdma": {
            "max_microphones_per_carrier": ofdma_users,
            "carriers_required": _carriers_needed(config.microphones, ofdma_users),
            "nominal_total_bandwidth_hz": _nominal_total_bandwidth(
                config.microphones, ofdma_users, config.channel_bandwidth_hz
            ),
            "single_carrier_feasible": config.microphones <= ofdma_users,
            "required_bandwidth_as_one_continuous_carrier_hz": required_ofdma_bandwidth,
        },
        "dsss_cdma": {
            "max_microphones_per_carrier": cdma_users,
            "carriers_required": _carriers_needed(config.microphones, cdma_users),
            "nominal_total_bandwidth_hz": _nominal_total_bandwidth(
                config.microphones, cdma_users, config.channel_bandwidth_hz
            ),
            "single_carrier_feasible": config.microphones <= cdma_users,
            "processing_gain_at_requested_audio_rate": processing_gain,
            "interference_limited_user_bound": cdma_interference_bound,
            "target_ebn0_db": config.target_ebn0_db,
            "required_bandwidth_as_one_continuous_carrier_hz": required_cdma_bandwidth,
        },
        "narrowband_fdma": {
            "max_microphones_per_carrier": fdma_users,
            "carriers_required": _carriers_needed(config.microphones, fdma_users),
            "nominal_total_bandwidth_hz": _nominal_total_bandwidth(
                config.microphones, fdma_users, config.channel_bandwidth_hz
            ),
            "single_carrier_feasible": config.microphones <= fdma_users,
            "channel_spacing_hz": config.fdma_channel_spacing_hz,
            "narrowband_slots_in_carrier": fdma_channel_count,
            "required_bandwidth_as_one_continuous_carrier_hz": required_fdma_bandwidth,
        },
    }

    return CapacityResult(
        config=config,
        packet_header_rate_bps=packet_header_rate,
        required_rate_per_microphone_bps=per_user_rate,
        aggregate_required_rate_bps=aggregate_demand,
        net_payload_capacity_bps=shared_payload_capacity,
        net_spectral_efficiency_bps_hz=(
            spectral_efficiency * config.uplink_time_fraction
        ),
        required_spectral_efficiency_bps_hz=(
            aggregate_demand / config.channel_bandwidth_hz
        ),
        scheme_results=schemes,
    )
