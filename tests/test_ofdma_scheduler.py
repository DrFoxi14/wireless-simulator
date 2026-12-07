import pytest

from wireless_simulator.ofdma_scheduler import OFDMAConfig, schedule_ofdma_frame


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
        "subcarrier_spacing_hz": 15_000.0,
        "cyclic_prefix_us": 4.7,
        "edge_guard_fraction": 0.10,
        "subcarriers_per_resource_block": 12,
        "tdd_switch_guard_us": 20.0,
    }
    values.update(overrides)
    return OFDMAConfig(**values)


def test_ofdma_6mhz_grid_schedules_fifty_eight_microphones():
    result = schedule_ofdma_frame(reference_config())

    assert result.total_ofdm_symbols == 70
    assert result.uplink_ofdm_symbols == 55
    assert result.active_subcarriers == 360
    assert result.resource_blocks == 30
    assert result.raw_resource_units == 1650
    assert result.usable_resource_units == 1056
    assert result.bits_per_resource_unit == pytest.approx(36.0)
    assert result.packet_bits_per_microphone == 639
    assert result.resource_units_per_microphone == 18
    assert result.max_microphones_per_carrier == 58
    assert result.scheduled_microphones == 58
    assert result.missed_deadline_microphones == 942
    assert result.allocated_resource_units == 1044
    assert len(result.schedule) == 58
    assert sum(value != 0 for row in result.resource_grid for value in row) == 1044
    assert result.last_packet_completion_latency_ms <= 3.98


def test_ofdma_8mhz_grid_schedules_seventy_eight_microphones():
    result = schedule_ofdma_frame(
        reference_config(channel_bandwidth_hz=8_000_000.0)
    )

    assert result.active_subcarriers == 480
    assert result.resource_blocks == 40
    assert result.raw_resource_units == 2200
    assert result.usable_resource_units == 1408
    assert result.max_microphones_per_carrier == 78
    assert result.scheduled_microphones == 78
    assert result.missed_deadline_microphones == 922
    assert len(result.resource_grid) == 55
    assert len(result.resource_grid[0]) == 40


def test_ofdma_grid_is_deterministic_and_each_user_gets_exact_units():
    first = schedule_ofdma_frame(reference_config(microphones=32))
    second = schedule_ofdma_frame(reference_config(microphones=32))

    assert first.resource_grid == second.resource_grid
    assert first.schedule == second.schedule
    assert all(
        row["resource_units"] == first.resource_units_per_microphone
        for row in first.schedule
    )
    assigned = [
        cell
        for row in first.resource_grid
        for cell in row
        if cell != 0
    ]
    assert len(assigned) == 32 * first.resource_units_per_microphone
    assert set(assigned) == set(range(1, 33))


def test_longer_cyclic_prefix_and_larger_edge_guard_reduce_capacity():
    baseline = schedule_ofdma_frame(reference_config())
    longer_cp = schedule_ofdma_frame(reference_config(cyclic_prefix_us=12.0))
    larger_guard = schedule_ofdma_frame(reference_config(edge_guard_fraction=0.20))

    assert longer_cp.max_microphones_per_carrier < baseline.max_microphones_per_carrier
    assert larger_guard.max_microphones_per_carrier < baseline.max_microphones_per_carrier


def test_higher_audio_bitrate_reduces_ofdma_capacity():
    baseline = schedule_ofdma_frame(reference_config())
    higher_rate = schedule_ofdma_frame(
        reference_config(audio_bitrate_bps=192_000.0)
    )

    assert higher_rate.max_microphones_per_carrier < baseline.max_microphones_per_carrier


@pytest.mark.parametrize(
    "values",
    [
        {"microphones": 0},
        {"subcarrier_spacing_hz": 0},
        {"cyclic_prefix_us": 0},
        {"edge_guard_fraction": 1.0},
        {"subcarriers_per_resource_block": 0},
        {"tdd_switch_guard_us": 5000.0},
        {"unknown": 1},
    ],
)
def test_invalid_ofdma_configurations_are_rejected(values):
    with pytest.raises(ValueError):
        OFDMAConfig.from_dict(values)
