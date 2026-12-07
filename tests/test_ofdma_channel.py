import json

import numpy as np
import pytest

from wireless_simulator.ofdma_channel import OFDMALinkConfig, build_ofdma_channel


def small_config(**overrides):
    values = {
        "microphones": 8,
        "channel_bandwidth_hz": 4_000_000.0,
        "packet_interval_ms": 5.0,
        "modulation_bits_per_symbol": 4.0,
        "fec_code_rate": 0.75,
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
        "cqi_estimation_error_db_rms": 0.0,
        "seed": 141,
    }
    values.update(overrides)
    return OFDMALinkConfig(**values)


def test_frequency_selective_channel_has_rb_quality_for_each_microphone():
    result = build_ofdma_channel(small_config())

    assert result.true_snr_by_resource_block_db.shape == (
        8,
        result.resource_blocks,
    )
    assert result.estimated_snr_by_resource_block_db.shape == (
        8,
        result.resource_blocks,
    )
    assert result.channel_response.shape == (
        8,
        result.active_subcarriers,
    )
    assert result.resource_blocks > 1
    assert result.resource_block_bandwidth_hz == pytest.approx(180_000.0)
    assert result.sample_rate_hz == pytest.approx(3_840_000.0)
    assert result.channel_taps.shape == (8, 6)
    assert result.summary()["tap_delays_us"][-1] == pytest.approx(15 / 3_840_000.0 * 1e6)
    assert result.summary()["cyclic_prefix_covers_configured_max_delay"] is True


def test_frequency_response_matches_quantized_tap_coefficients():
    result = build_ofdma_channel(small_config())
    tap_delays_s = result.tap_delays_us * 1e-6
    expected = np.sum(
        result.channel_taps[:, :, None]
        * np.exp(
            -2j * np.pi * tap_delays_s[None, :, None]
            * result.subcarrier_frequency_offsets_hz[None, None, :]
        ),
        axis=1,
    )
    np.testing.assert_allclose(result.channel_response, expected, atol=1e-12)


def test_indoor_multipath_creates_frequency_selective_fading():
    result = build_ofdma_channel(small_config())

    per_user_spread = np.ptp(result.true_snr_by_resource_block_db, axis=1)
    assert np.median(per_user_spread) > 1.0


def test_single_tap_channel_is_frequency_flat_and_has_no_finite_coherence_limit():
    result = build_ofdma_channel(
        small_config(max_delay_us=0.0, multipath_taps=1)
    )

    per_user_spread = np.ptp(result.true_snr_by_resource_block_db, axis=1)
    np.testing.assert_allclose(per_user_spread, 0.0, atol=1e-10)
    assert result.coherence_bandwidth_approx_hz is None
    json.dumps(result.summary(), allow_nan=False)


def test_channel_and_cqi_estimation_are_reproducible():
    config = small_config(seed=909, cqi_estimation_error_db_rms=2.0)
    first = build_ofdma_channel(config)
    second = build_ofdma_channel(config)

    np.testing.assert_allclose(first.channel_response, second.channel_response)
    np.testing.assert_allclose(
        first.true_snr_by_resource_block_db,
        second.true_snr_by_resource_block_db,
    )
    np.testing.assert_allclose(
        first.estimated_snr_by_resource_block_db,
        second.estimated_snr_by_resource_block_db,
    )


def test_zero_cqi_error_means_estimated_snr_equals_true_snr():
    result = build_ofdma_channel(
        small_config(cqi_estimation_error_db_rms=0.0)
    )

    np.testing.assert_allclose(
        result.estimated_snr_by_resource_block_db,
        result.true_snr_by_resource_block_db,
    )


@pytest.mark.parametrize(
    "values",
    [
        {"carrier_frequency_hz": 0},
        {"path_loss_exponent": 0},
        {"channel_model": "unsupported"},
        {"multipath_taps": 0},
        {"max_delay_us": 0, "multipath_taps": 2},
        {"delay_profile_decay_us": 0},
        {"hall_width_m": 0},
        {"cqi_estimation_error_db_rms": -1},
        {"pilot_spacing_subcarriers": 1},
        {"unknown": 1},
    ],
)
def test_invalid_frequency_selective_channel_configs_are_rejected(values):
    with pytest.raises(ValueError):
        OFDMALinkConfig.from_dict(values)



def test_multi_site_channel_builds_independent_links_and_selects_best_site():
    result = build_ofdma_channel(small_config(receiver_site_count=4))
    selected = result.selected_receiver_site_by_user
    users = np.arange(result.config.microphones)

    assert result.receiver_site_positions_m.shape == (4, 2)
    assert result.distances_by_receiver_site_m.shape == (4, 8)
    assert result.received_power_dbm_by_site_user.shape == (4, 8)
    assert result.channel_taps_by_site_user.shape == (4, 8, 6)
    assert result.channel_response_by_site_user.shape == (
        4, 8, result.active_subcarriers
    )
    assert result.true_snr_by_site_user_rb_db.shape == (
        4, 8, result.resource_blocks
    )
    assert np.all((selected >= 0) & (selected < 4))
    expected_best_sites = np.argmax(
        np.median(result.estimated_snr_by_site_user_rb_db, axis=2),
        axis=0,
    )
    np.testing.assert_array_equal(selected, expected_best_sites)
    np.testing.assert_allclose(
        result.channel_taps,
        result.channel_taps_by_site_user[selected, users],
    )
    np.testing.assert_allclose(
        result.channel_response,
        result.channel_response_by_site_user[selected, users],
    )
    np.testing.assert_allclose(
        result.true_snr_by_resource_block_db,
        result.true_snr_by_site_user_rb_db[selected, users],
    )
    summary = result.summary()
    assert summary["receiver_sites"]["count"] == 4
    assert sum(summary["receiver_sites"]["microphone_count_by_site"]) == 8
    json.dumps(summary, allow_nan=False)


def test_multi_site_channel_is_reproducible():
    config = small_config(receiver_site_count=3, seed=5150)
    first = build_ofdma_channel(config)
    second = build_ofdma_channel(config)

    np.testing.assert_array_equal(
        first.receiver_site_positions_m,
        second.receiver_site_positions_m,
    )
    np.testing.assert_allclose(
        first.channel_taps_by_site_user,
        second.channel_taps_by_site_user,
    )
    np.testing.assert_array_equal(
        first.selected_receiver_site_by_user,
        second.selected_receiver_site_by_user,
    )


@pytest.mark.parametrize(
    "values",
    [
        {"receiver_site_count": 0},
        {"receiver_site_count": 17},
        {"receiver_site_count": True},
    ],
)
def test_invalid_receiver_site_count_is_rejected(values):
    with pytest.raises(ValueError):
        OFDMALinkConfig.from_dict(values)
