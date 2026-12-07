import json

import numpy as np
import pytest

from wireless_simulator.feedback_loop import run_ofdma_feedback_loop
from wireless_simulator.ofdma_channel import (
    OFDMALinkConfig,
    build_ofdma_channel,
    evolve_ofdma_channel,
)


def small_config(**overrides):
    values = {
        "microphones": 50,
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


def test_channel_evolves_smoothly_and_reproducibly():
    config = small_config()
    initial = build_ofdma_channel(config)
    correlated_a = evolve_ofdma_channel(
        initial, frame_index=1, temporal_correlation=0.95
    )
    correlated_b = evolve_ofdma_channel(
        initial, frame_index=1, temporal_correlation=0.95
    )
    independent = evolve_ofdma_channel(
        initial, frame_index=1, temporal_correlation=0.0
    )

    np.testing.assert_allclose(
        correlated_a.channel_taps, correlated_b.channel_taps
    )
    assert np.linalg.norm(correlated_a.channel_taps - initial.channel_taps) < (
        np.linalg.norm(independent.channel_taps - initial.channel_taps)
    )
    np.testing.assert_array_equal(
        correlated_a.user_positions_m,
        initial.user_positions_m,
    )
    assert not np.allclose(
        correlated_a.true_snr_by_resource_block_db,
        initial.true_snr_by_resource_block_db,
    )


def test_feedback_loop_updates_pilot_cqi_and_rotates_service_to_waiting_users():
    result = run_ofdma_feedback_loop(
        small_config(),
        frame_count=2,
        temporal_correlation=0.95,
    )

    for frame in result.frames:
        assert frame["microphones_scheduler_completed"] == 42
        assert frame["crc_packets_tested"] == 42
        assert frame["crc_packets_passed"] == frame["microphones_completed"]
        assert 0 < frame["microphones_completed"] <= 42
        assert frame["packet_delivery_misses"] == (
            50 - frame["microphones_completed"]
        )
    delivered_counts = [
        int(user["completed_packets"]) for user in result.per_user
    ]
    assert result.unique_users_served == sum(
        count > 0 for count in delivered_counts
    )
    assert 0 < result.unique_users_served <= 50
    assert result.total_completed_packets == sum(delivered_counts)
    assert result.total_completed_packets == sum(
        frame["microphones_completed"] for frame in result.frames
    )
    assert result.total_completed_packets <= 84
    assert result.total_scheduler_completed_packets == 84
    assert result.pilot_feedback_updates > 0
    assert result.final_feedback_age_max_frames >= 1
    assert result.maximum_final_service_age_frames >= 1
    assert result.jain_fairness_index > 0.90
    json.dumps(result.summary(), allow_nan=False)


def test_feedback_loop_is_reproducible():
    config = small_config(seed=9898)
    first = run_ofdma_feedback_loop(config, frame_count=3)
    second = run_ofdma_feedback_loop(config, frame_count=3)

    assert first.frames == second.frames
    assert first.per_user == second.per_user
    assert first.jain_fairness_index == pytest.approx(
        second.jain_fairness_index
    )


@pytest.mark.parametrize(
    ("frames", "rho"),
    [
        (0, 0.9),
        (101, 0.9),
        (2, -0.1),
        (2, 1.0),
    ],
)
def test_feedback_loop_rejects_invalid_run_parameters(frames, rho):
    with pytest.raises(ValueError):
        run_ofdma_feedback_loop(
            small_config(),
            frame_count=frames,
            temporal_correlation=rho,
        )



def test_multi_site_channel_evolution_preserves_primary_cqi_association():
    config = small_config(receiver_site_count=3)
    initial = build_ofdma_channel(config)
    evolved = evolve_ofdma_channel(
        initial,
        frame_index=1,
        temporal_correlation=0.95,
    )
    repeated = evolve_ofdma_channel(
        initial,
        frame_index=1,
        temporal_correlation=0.95,
    )

    np.testing.assert_array_equal(
        evolved.selected_receiver_site_by_user,
        initial.selected_receiver_site_by_user,
    )
    np.testing.assert_allclose(
        evolved.channel_taps_by_site_user,
        repeated.channel_taps_by_site_user,
    )
    assert evolved.channel_taps_by_site_user.shape == (3, 50, 6)
    assert evolved.true_snr_by_site_user_rb_db.shape == (
        3, 50, evolved.resource_blocks
    )
    np.testing.assert_allclose(
        evolved.true_snr_by_resource_block_db,
        evolved.true_snr_by_site_user_rb_db[
            initial.selected_receiver_site_by_user,
            np.arange(config.microphones),
        ],
    )
