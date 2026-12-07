"""Deterministic single-carrier TDMA/TDD frame scheduler.

This module schedules periodic audio packets into a bounded uplink window. It
models slot airtime and guard intervals explicitly; it is not an RF waveform,
synchronization-loop, FEC-decoder, or standards-conformance simulator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil, floor
from typing import Any

from .capacity_planner import CapacityConfig, evaluate_capacity


@dataclass(frozen=True)
class TDMAScheduleResult:
    config: CapacityConfig
    packet_bits_per_microphone: int
    phy_payload_rate_bps: float
    uplink_window_ms: float
    packet_airtime_us: float
    guard_time_us: float
    slot_duration_us: float
    max_microphones_per_carrier: int
    scheduled_microphones: int
    missed_deadline_microphones: int
    uplink_window_utilization: float
    mean_packet_completion_latency_ms: float
    last_packet_completion_latency_ms: float
    schedule: list[dict[str, int | float]]

    def summary(self) -> dict[str, Any]:
        return {
            "model": "deterministic_periodic_tdma_tdd_frame",
            "config": asdict(self.config),
            "packet_bits_per_microphone": self.packet_bits_per_microphone,
            "phy_payload_rate_bps_during_uplink": self.phy_payload_rate_bps,
            "uplink_window_ms": self.uplink_window_ms,
            "packet_airtime_us": self.packet_airtime_us,
            "guard_time_us": self.guard_time_us,
            "slot_duration_us": self.slot_duration_us,
            "max_microphones_per_carrier": self.max_microphones_per_carrier,
            "scheduled_microphones": self.scheduled_microphones,
            "missed_deadline_microphones": self.missed_deadline_microphones,
            "uplink_window_utilization": self.uplink_window_utilization,
            "mean_packet_completion_latency_ms": self.mean_packet_completion_latency_ms,
            "last_packet_completion_latency_ms": self.last_packet_completion_latency_ms,
            "schedule": self.schedule,
            "model_boundaries": [
                "All microphone packets are assumed ready at the beginning of each frame.",
                "One packet per microphone is due every configured packet interval.",
                "The scheduler uses fixed-size packets and a fixed PHY rate; no adaptive MCS is modeled.",
                "Packets that do not fit before the frame deadline are counted as missed, not silently carried into the next frame.",
                "Synchronization error, oscillator drift, RF fading, interference, retransmissions and packet errors are not modeled.",
                "The frame is a resource schedule, not a radio waveform or regulatory-compliance result.",
            ],
        }


def schedule_tdma_frame(config: CapacityConfig) -> TDMAScheduleResult:
    """Schedule one packet per microphone in a periodic uplink frame."""
    config.validate()
    capacity = evaluate_capacity(config)

    packet_interval_s = config.packet_interval_ms / 1000.0
    packet_bits = int(ceil(capacity.required_rate_per_microphone_bps * packet_interval_s))
    spectral_efficiency = (
        config.modulation_bits_per_symbol
        * config.fec_code_rate
        * (1.0 - config.phy_overhead_fraction)
        * (1.0 - config.capacity_reserve_fraction)
    )
    phy_payload_rate = config.channel_bandwidth_hz * spectral_efficiency
    packet_airtime_s = packet_bits / phy_payload_rate
    guard_s = config.tdma_guard_us_per_packet * 1e-6
    slot_s = packet_airtime_s + guard_s
    uplink_window_s = packet_interval_s * config.uplink_time_fraction
    max_slots = int(floor((uplink_window_s + 1e-15) / slot_s))
    scheduled = min(config.microphones, max_slots)
    missed = config.microphones - scheduled

    slot_rows: list[dict[str, int | float]] = []
    for index in range(scheduled):
        start_s = index * slot_s
        packet_end_s = start_s + packet_airtime_s
        slot_end_s = start_s + slot_s
        slot_rows.append(
            {
                "microphone_id": index + 1,
                "slot_start_ms": start_s * 1000.0,
                "packet_end_ms": packet_end_s * 1000.0,
                "slot_end_ms": slot_end_s * 1000.0,
            }
        )

    last_completion_s = scheduled * slot_s
    mean_completion_s = (
        slot_s * (scheduled + 1) / 2.0 if scheduled else 0.0
    )
    utilization = (
        last_completion_s / uplink_window_s if uplink_window_s > 0 else 0.0
    )

    return TDMAScheduleResult(
        config=config,
        packet_bits_per_microphone=packet_bits,
        phy_payload_rate_bps=phy_payload_rate,
        uplink_window_ms=uplink_window_s * 1000.0,
        packet_airtime_us=packet_airtime_s * 1e6,
        guard_time_us=guard_s * 1e6,
        slot_duration_us=slot_s * 1e6,
        max_microphones_per_carrier=max_slots,
        scheduled_microphones=scheduled,
        missed_deadline_microphones=missed,
        uplink_window_utilization=utilization,
        mean_packet_completion_latency_ms=mean_completion_s * 1000.0,
        last_packet_completion_latency_ms=last_completion_s * 1000.0,
        schedule=slot_rows,
    )
