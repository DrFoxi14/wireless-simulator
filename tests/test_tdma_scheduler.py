import pytest

from wireless_simulator.capacity_planner import CapacityConfig
from wireless_simulator.tdma_scheduler import schedule_tdma_frame


def reference_config(**overrides):
    values = {
        "microphones": 1000,
        "channel_bandwidth_hz": 6_000_000.0,
        "audio_bitrate_bps": 96_000.0,
        "packet_interval_ms": 5.0,
        "packet_overhead_bytes": 16,
        "transport_overhead_fraction": 0.05,
        "modulation_bits_per_symbol": 4.0,
        "fec_code_rate": 0.75,
        "phy_overhead_fraction": 0.20,
        "uplink_time_fraction": 0.80,
        "capacity_reserve_fraction": 0.20,
        "tdma_guard_us_per_packet": 1.0,
    }
    values.update(overrides)
    return CapacityConfig(**values)


def test_tdma_frame_fits_seventy_microphones_in_reference_6mhz_case():
    result = schedule_tdma_frame(reference_config())

    assert result.packet_bits_per_microphone == 639
    assert result.phy_payload_rate_bps == pytest.approx(11_520_000.0)
    assert result.uplink_window_ms == pytest.approx(4.0)
    assert result.max_microphones_per_carrier == 70
    assert result.scheduled_microphones == 70
    assert result.missed_deadline_microphones == 930
    assert result.last_packet_completion_latency_ms == pytest.approx(3.9528125)
    assert result.last_packet_completion_latency_ms <= result.uplink_window_ms


def test_tdma_frame_schedules_all_microphones_when_load_is_low():
    result = schedule_tdma_frame(reference_config(microphones=32))

    assert result.scheduled_microphones == 32
    assert result.missed_deadline_microphones == 0
    assert len(result.schedule) == 32
    assert result.uplink_window_utilization < 1.0


def test_more_guard_time_never_increases_tdma_capacity():
    baseline = schedule_tdma_frame(reference_config())
    longer_guard = schedule_tdma_frame(
        reference_config(tdma_guard_us_per_packet=10.0)
    )

    assert longer_guard.max_microphones_per_carrier < baseline.max_microphones_per_carrier


def test_tdma_schedule_is_deterministic_and_slots_do_not_overlap():
    first = schedule_tdma_frame(reference_config(microphones=60))
    second = schedule_tdma_frame(reference_config(microphones=60))

    assert first.schedule == second.schedule
    for previous, following in zip(first.schedule, first.schedule[1:]):
        assert previous["slot_end_ms"] <= following["slot_start_ms"] + 1e-12


def test_european_8mhz_carrier_schedules_ninety_three_microphones():
    result = schedule_tdma_frame(
        reference_config(channel_bandwidth_hz=8_000_000.0)
    )

    assert result.packet_bits_per_microphone == 639
    assert result.phy_payload_rate_bps == pytest.approx(15_360_000.0)
    assert result.max_microphones_per_carrier == 93
    assert result.scheduled_microphones == 93
    assert result.missed_deadline_microphones == 907
    assert result.last_packet_completion_latency_ms == pytest.approx(3.9619453125)
