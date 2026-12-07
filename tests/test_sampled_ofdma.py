import json

import numpy as np
import pytest

from wireless_simulator.ofdma_channel import OFDMALinkConfig
from wireless_simulator.sampled_ofdma import (
    qam_demodulate,
    qam_demodulate_llr,
    qam_modulate,
    simulate_sampled_ofdma_frame,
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
        "cqi_estimation_error_db_rms": 0.0,
        "seed": 20261207,
    }
    values.update(overrides)
    return OFDMALinkConfig(**values)


@pytest.mark.parametrize("bits_per_symbol", [2, 4, 6, 8])
def test_gray_qam_modulation_and_demodulation_round_trip(bits_per_symbol):
    rng = np.random.default_rng(42 + bits_per_symbol)
    bits = rng.integers(0, 2, size=bits_per_symbol * 257, dtype=np.uint8)

    symbols = qam_modulate(bits, bits_per_symbol)
    recovered = qam_demodulate(symbols, bits_per_symbol)

    np.testing.assert_array_equal(recovered, bits)
    assert np.mean(np.abs(symbols) ** 2) == pytest.approx(1.0, abs=0.08)


def test_sampled_ofdm_frame_runs_ifft_cp_fft_and_pilot_estimation():
    result = simulate_sampled_ofdma_frame(small_config())

    assert result.fft_size == 512
    assert result.sample_rate_hz == pytest.approx(7_680_000.0)
    assert result.cyclic_prefix_samples == 36
    assert result.max_channel_delay_samples == 31
    assert result.cyclic_prefix_margin_samples == 5
    assert result.pilot_resource_elements > 0
    assert result.data_resource_elements > 0
    assert result.pilot_overhead_fraction == pytest.approx(0.25)
    assert result.data_bits_tested > 0
    assert result.data_bit_errors <= max(1, int(result.data_bits_tested * 0.01))
    assert result.raw_ber_pre_fec <= 0.01
    assert result.evm_rms < 0.20
    assert result.channel_estimation_nmse < 0.05
    assert result.pilot_estimation_nmse < 0.05
    assert result.schedule.scheduled_microphones == 12
    assert result.crc_packets_tested == 12
    assert result.crc_packets_passed == 12
    assert result.packet_delivery_rate == pytest.approx(1.0)
    assert result.fec_decoded_bits > 0
    assert result.fec_bit_errors == 0
    json.dumps(result.summary(), allow_nan=False)


def test_short_cyclic_prefix_is_reported_as_insufficient():
    result = simulate_sampled_ofdma_frame(
        small_config(cyclic_prefix_us=1.0)
    )

    assert result.cyclic_prefix_margin_samples < 0
    assert result.summary()["waveform"]["cyclic_prefix_covers_channel"] is False


def test_sampled_ofdm_results_are_reproducible():
    config = small_config(seed=1717)
    first = simulate_sampled_ofdma_frame(config)
    second = simulate_sampled_ofdma_frame(config)

    assert first.raw_ber_pre_fec == second.raw_ber_pre_fec
    assert first.channel_estimation_nmse == pytest.approx(
        second.channel_estimation_nmse
    )
    assert first.evm_rms == pytest.approx(second.evm_rms)
    assert first.resource_block_estimates == second.resource_block_estimates


def test_pilot_spacing_controls_data_and_pilot_resource_elements():
    config = small_config(pilot_spacing_subcarriers=4)
    result = simulate_sampled_ofdma_frame(config)

    assert len(config.pilot_subcarrier_indices) == 4
    assert len(config.data_subcarrier_indices) == 8
    assert result.pilot_overhead_fraction == pytest.approx(4.0 / 12.0)
    assert all(row["data_bits_tested"] >= 0 for row in result.per_user)



def test_residual_cfo_is_reproducible_and_reported():
    config = small_config(residual_cfo_std_hz=5_000.0)
    first = simulate_sampled_ofdma_frame(config)
    second = simulate_sampled_ofdma_frame(config)

    np.testing.assert_array_equal(
        first.residual_cfo_hz_by_user,
        second.residual_cfo_hz_by_user,
    )
    assert np.any(np.abs(first.residual_cfo_hz_by_user) > 0.0)
    assert first.evm_rms > 0.20
    assert first.raw_ber_pre_fec > 0.01
    assert first.summary()["waveform"]["residual_cfo_std_hz"] == 5_000.0
    json.dumps(first.summary(), allow_nan=False)



@pytest.mark.parametrize("bits_per_symbol", [2, 4, 6, 8])
def test_qam_llrs_have_correct_sign_for_every_constellation_point(bits_per_symbol):
    label_count = 1 << bits_per_symbol
    shifts = np.arange(bits_per_symbol - 1, -1, -1, dtype=np.int64)
    labels = (
        (np.arange(label_count, dtype=np.int64)[:, None] >> shifts[None, :])
        & 1
    ).astype(np.uint8)
    bits = labels.reshape(-1)
    symbols = qam_modulate(bits, bits_per_symbol)
    llrs = qam_demodulate_llr(
        symbols,
        bits_per_symbol,
        noise_variance=1e-3,
    )

    assert llrs.shape == bits.shape
    np.testing.assert_array_equal((llrs < 0.0).astype(np.uint8), bits)
    assert np.min(np.abs(llrs)) > 20.0


def test_qam_llr_rejects_non_positive_noise_variance():
    with pytest.raises(ValueError):
        qam_demodulate_llr(
            np.asarray([1.0 + 1.0j]),
            2,
            noise_variance=0.0,
        )



def test_qam_llr_accepts_per_symbol_noise_variance():
    bits_per_symbol = 4
    bits = np.asarray(
        [0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0],
        dtype=np.uint8,
    )
    symbols = qam_modulate(bits, bits_per_symbol)
    variances = np.linspace(0.01, 0.08, symbols.size)
    llrs = qam_demodulate_llr(
        symbols,
        bits_per_symbol,
        noise_variance=variances,
    )

    np.testing.assert_array_equal((llrs < 0.0).astype(np.uint8), bits)
    assert np.all(np.isfinite(llrs))


def test_qam_llr_rejects_non_finite_symbols():
    with pytest.raises(ValueError):
        qam_demodulate_llr(
            np.asarray([complex(float("nan"), 0.0)]),
            2,
            noise_variance=0.1,
        )



def test_multi_site_waveforms_select_a_crc_valid_receiver_per_packet():
    result = simulate_sampled_ofdma_frame(
        small_config(receiver_site_count=2, seed=8642)
    )
    summary = result.summary()
    selection = summary["receiver_site_selection"]

    assert selection["configured_site_count"] == 2
    assert len(selection["site_positions_m"]) == 2
    assert len(selection["primary_site_by_microphone"]) == 12
    assert len(selection["packet_selected_site_by_microphone"]) == 12
    assert all(1 <= row["receiver_site_index"] <= 2 for row in result.per_user)
    assert all(
        1 <= row["primary_receiver_site_index"] <= 2
        for row in result.per_user
    )
    assert all(row["receiver_site_count"] == 2 for row in result.per_user)
    assert result.crc_packets_tested == result.schedule.scheduled_microphones
    assert result.crc_packets_passed <= result.crc_packets_tested
    assert selection["crc_passing_site_decodes"] >= result.crc_packets_passed
    assert sum(selection["crc_verified_packet_count_by_site"]) == result.crc_packets_passed
    assert sum(
        selection["scheduler_complete_packet_diagnostic_site_count"]
    ) == result.schedule.scheduled_microphones
    assert all(
        row["receiver_site_index"] in (1, 2)
        for row in result.resource_block_estimates
    )
    json.dumps(summary, allow_nan=False)
