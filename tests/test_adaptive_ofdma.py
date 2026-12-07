import json

import numpy as np
import pytest

from wireless_simulator.ofdma_channel import OFDMALinkConfig
from wireless_simulator.adaptive_ofdma import (
    MCS_PROFILES,
    schedule_adaptive_ofdma_frame,
)


def small_config(**overrides):
    values = {
        "microphones": 12,
        "channel_bandwidth_hz": 8_000_000.0,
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
        "pilot_spacing_subcarriers": 6,
        "tdd_switch_guard_us": 20.0,
        "carrier_frequency_hz": 600_000_000.0,
        "tx_power_dbm": 10.0,
        "receiver_noise_figure_db": 7.0,
        "max_delay_us": 4.0,
        "multipath_taps": 6,
        "cqi_estimation_error_db_rms": 1.5,
        "seed": 20261207,
    }
    values.update(overrides)
    return OFDMALinkConfig(**values)


def test_adaptive_ofdma_grid_is_reproducible_and_machine_readable():
    config = small_config()
    first = schedule_adaptive_ofdma_frame(config)
    second = schedule_adaptive_ofdma_frame(config)

    assert first.resource_grid == second.resource_grid
    assert first.mcs_grid == second.mcs_grid
    assert first.users == second.users
    assert first.scheduled_microphones <= config.microphones
    assert first.missed_deadline_microphones == (
        config.microphones - first.scheduled_microphones
    )
    json.dumps(first.summary(), allow_nan=False)


def test_scheduler_allocates_at_most_one_rb_per_user_per_symbol():
    result = schedule_adaptive_ofdma_frame(small_config())
    for row in result.resource_grid:
        owners, counts = np.unique(
            np.asarray(row)[np.asarray(row) > 0], return_counts=True
        )
        assert np.all(counts <= 1)


def test_adaptive_scheduler_uses_distinct_user_and_mcs_allocations():
    result = schedule_adaptive_ofdma_frame(small_config())

    assert len(result.resource_grid) == 55
    assert len(result.resource_grid[0]) == 40
    assert result.allocated_resource_units <= result.usable_resource_units
    assert result.allocated_resource_units == sum(
        1 for row in result.resource_grid for value in row if value != 0
    )
    assert result.successful_resource_units + result.failed_resource_units == (
        result.allocated_resource_units
    )
    assert set(result.mcs_distribution).issubset(
        {profile.name for profile in MCS_PROFILES}
    )
    assert all(
        row["packet_bits_delivered"] <= row["packet_bits_required"]
        for row in result.users
    )


def test_frequency_adaptive_mcs_never_exceeds_configured_modulation_or_code_rate():
    config = small_config()
    result = schedule_adaptive_ofdma_frame(config)
    allowed = {
        profile.name
        for profile in MCS_PROFILES
        if profile.modulation_bits_per_symbol <= config.modulation_bits_per_symbol
        and profile.code_rate <= config.fec_code_rate
    }
    used = {
        mcs
        for row in result.mcs_grid
        for mcs in row
        if mcs
    }

    assert used.issubset(allowed)


def test_low_receive_power_causes_no_usable_cqi_or_delivered_packets():
    result = schedule_adaptive_ofdma_frame(
        small_config(tx_power_dbm=-80.0, cqi_estimation_error_db_rms=0.0)
    )

    assert result.cqi_outage_user_resource_blocks == (
        result.channel.true_snr_by_resource_block_db.size
    )
    assert result.scheduled_microphones == 0
    assert result.allocated_resource_units == 0
    assert result.missed_deadline_microphones == 12


@pytest.mark.parametrize(
    ("bandwidth_hz", "expected_completed", "expected_units"),
    [
        (6_000_000.0, 44, 1056),
        (8_000_000.0, 58, 1408),
    ],
)
def test_full_scale_reference_schedules_packet_deadlines(
    bandwidth_hz, expected_completed, expected_units
):
    result = schedule_adaptive_ofdma_frame(
        small_config(
            microphones=1000,
            channel_bandwidth_hz=bandwidth_hz,
            cqi_estimation_error_db_rms=0.0,
        )
    )

    assert result.scheduled_microphones == expected_completed
    assert result.missed_deadline_microphones == 1000 - expected_completed
    assert result.usable_resource_units == expected_units
    assert result.allocated_resource_units == expected_units
    assert result.successful_resource_units == expected_units
    assert result.failed_resource_units == 0
    assert result.resource_units_per_microphone_ideal == 24
