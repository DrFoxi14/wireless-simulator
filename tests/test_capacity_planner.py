import json
import math

import pytest

from wireless_simulator.capacity_planner import CapacityConfig, evaluate_capacity


def test_capacity_budget_accounts_for_packet_headers_and_transport_overhead():
    config = CapacityConfig(
        microphones=10,
        channel_bandwidth_hz=6_000_000.0,
        audio_bitrate_bps=96_000.0,
        packet_interval_ms=5.0,
        packet_overhead_bytes=16,
        transport_overhead_fraction=0.05,
    )

    result = evaluate_capacity(config)

    assert result.packet_header_rate_bps == pytest.approx(25_600.0)
    assert result.required_rate_per_microphone_bps == pytest.approx(127_680.0)
    assert result.aggregate_required_rate_bps == pytest.approx(1_276_800.0)


def test_capacity_is_monotonic_with_bandwidth_and_audio_bitrate():
    base = CapacityConfig(microphones=100)
    wider = CapacityConfig(microphones=100, channel_bandwidth_hz=12_000_000.0)
    higher_rate = CapacityConfig(microphones=100, audio_bitrate_bps=192_000.0)

    base_result = evaluate_capacity(base)
    wider_result = evaluate_capacity(wider)
    higher_rate_result = evaluate_capacity(higher_rate)

    assert (
        wider_result.scheme_results["wmas_tdma_tdd"]["max_microphones_per_carrier"]
        > base_result.scheme_results["wmas_tdma_tdd"]["max_microphones_per_carrier"]
    )
    assert (
        higher_rate_result.scheme_results["wmas_tdma_tdd"]["max_microphones_per_carrier"]
        < base_result.scheme_results["wmas_tdma_tdd"]["max_microphones_per_carrier"]
    )


def test_tdma_guard_time_reduces_capacity():
    no_guard = CapacityConfig(microphones=100, tdma_guard_us_per_packet=0.0)
    with_guard = CapacityConfig(microphones=100, tdma_guard_us_per_packet=20.0)

    no_guard_count = evaluate_capacity(no_guard).scheme_results[
        "wmas_tdma_tdd"
    ]["max_microphones_per_carrier"]
    with_guard_count = evaluate_capacity(with_guard).scheme_results[
        "wmas_tdma_tdd"
    ]["max_microphones_per_carrier"]

    assert with_guard_count < no_guard_count


def test_cdma_capacity_is_bounded_by_processing_gain():
    config = CapacityConfig(
        microphones=1000,
        channel_bandwidth_hz=6_000_000.0,
        audio_bitrate_bps=96_000.0,
    )
    result = evaluate_capacity(config)
    cdma = result.scheme_results["dsss_cdma"]

    assert cdma["interference_limited_user_bound"] < 1000
    assert cdma["max_microphones_per_carrier"] <= cdma["interference_limited_user_bound"]
    assert cdma["single_carrier_feasible"] is False


def test_default_reference_scenario_does_not_claim_1000_links_fit_one_carrier():
    config = CapacityConfig(microphones=1000)
    result = evaluate_capacity(config)

    for scheme in ("wmas_tdma_tdd", "ofdma", "dsss_cdma", "narrowband_fdma"):
        assert result.scheme_results[scheme]["single_carrier_feasible"] is False
        assert result.scheme_results[scheme]["carriers_required"] > 1


@pytest.mark.parametrize(
    "values",
    [
        {"microphones": 0},
        {"channel_bandwidth_hz": 0},
        {"audio_bitrate_bps": -1},
        {"packet_interval_ms": 0},
        {"fec_code_rate": 0},
        {"phy_overhead_fraction": 1},
        {"uplink_time_fraction": 0},
        {"tdma_guard_us_per_packet": 5000},
        {"unknown": 1},
    ],
)
def test_invalid_capacity_configurations_are_rejected(values):
    with pytest.raises(ValueError):
        CapacityConfig.from_dict(values)


def test_required_bandwidth_and_spectral_efficiency_are_finite_for_reference_case():
    result = evaluate_capacity(CapacityConfig(microphones=100))

    assert math.isfinite(result.scheme_results["ofdma"][
        "required_bandwidth_as_one_continuous_carrier_hz"
    ])
    assert result.required_spectral_efficiency_bps_hz > 0


def test_capacity_summary_is_strict_json_safe_when_capacity_is_zero():
    config = CapacityConfig(
        microphones=5000,
        channel_bandwidth_hz=10_000.0,
        audio_bitrate_bps=1_000_000.0,
        packet_interval_ms=1.0,
        tdma_guard_us_per_packet=2.0,
    )
    summary = evaluate_capacity(config).summary()

    encoded = json.dumps(summary, allow_nan=False)
    assert '"nominal_total_bandwidth_hz": null' in encoded
    assert '"required_bandwidth_as_one_continuous_carrier_hz": null' in encoded


def test_reference_case_access_family_limits_are_reproducible():
    result = evaluate_capacity(
        CapacityConfig(
            microphones=1000,
            channel_bandwidth_hz=6_000_000.0,
            audio_bitrate_bps=96_000.0,
            packet_interval_ms=5.0,
            packet_overhead_bytes=16,
            transport_overhead_fraction=0.05,
            modulation_bits_per_symbol=4.0,
            fec_code_rate=0.75,
            phy_overhead_fraction=0.20,
            uplink_time_fraction=0.80,
            capacity_reserve_fraction=0.20,
            tdma_guard_us_per_packet=1.0,
            fdma_channel_spacing_hz=125_000.0,
            target_ebn0_db=7.0,
        )
    )
    schemes = result.scheme_results

    assert result.required_rate_per_microphone_bps == pytest.approx(127_680.0)
    assert result.aggregate_required_rate_bps == pytest.approx(127_680_000.0)
    assert result.net_payload_capacity_bps == pytest.approx(9_216_000.0)
    assert schemes["wmas_tdma_tdd"]["max_microphones_per_carrier"] == 70
    assert schemes["wmas_tdma_tdd"]["carriers_required"] == 15
    assert schemes["ofdma"]["max_microphones_per_carrier"] == 72
    assert schemes["ofdma"]["carriers_required"] == 14
    assert schemes["dsss_cdma"]["max_microphones_per_carrier"] == 10
    assert schemes["dsss_cdma"]["carriers_required"] == 100
    assert schemes["narrowband_fdma"]["max_microphones_per_carrier"] == 48
    assert schemes["narrowband_fdma"]["carriers_required"] == 21


def test_european_8mhz_reference_limits_are_reproducible():
    result = evaluate_capacity(
        CapacityConfig(
            microphones=1000,
            channel_bandwidth_hz=8_000_000.0,
            audio_bitrate_bps=96_000.0,
            packet_interval_ms=5.0,
            packet_overhead_bytes=16,
            transport_overhead_fraction=0.05,
            modulation_bits_per_symbol=4.0,
            fec_code_rate=0.75,
            phy_overhead_fraction=0.20,
            uplink_time_fraction=0.80,
            capacity_reserve_fraction=0.20,
            tdma_guard_us_per_packet=1.0,
            fdma_channel_spacing_hz=125_000.0,
            target_ebn0_db=7.0,
        )
    )
    schemes = result.scheme_results

    assert result.required_rate_per_microphone_bps == pytest.approx(127_680.0)
    assert result.net_payload_capacity_bps == pytest.approx(12_288_000.0)
    assert schemes["wmas_tdma_tdd"]["max_microphones_per_carrier"] == 93
    assert schemes["wmas_tdma_tdd"]["carriers_required"] == 11
    assert schemes["ofdma"]["max_microphones_per_carrier"] == 96
    assert schemes["ofdma"]["carriers_required"] == 11
    assert schemes["dsss_cdma"]["max_microphones_per_carrier"] == 13
    assert schemes["dsss_cdma"]["carriers_required"] == 77
    assert schemes["narrowband_fdma"]["max_microphones_per_carrier"] == 64
    assert schemes["narrowband_fdma"]["carriers_required"] == 16
