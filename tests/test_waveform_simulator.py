import numpy as np
import pytest

from wireless_simulator.waveform_simulator import (
    WaveformConfig,
    run_waveform_simulation,
)


def small_config(seed=31):
    return WaveformConfig(
        users=4,
        receivers=2,
        spreading_factor=15,
        symbols=6,
        bandwidth_hz=2_000_000.0,
        carrier_frequency_hz=2_400_000_000.0,
        near_far_span_db=12.0,
        multipath_taps=2,
        max_delay_chips=2.0,
        samples_per_chip=4,
        pulse_span_chips=8,
        max_timing_offset_samples=0.6,
        timing_estimation_error_rms_samples=0.05,
        max_cfo_hz=250.0,
        cfo_estimation_error_rms_hz=5.0,
        channel_estimation_error_rms=0.01,
        seed=seed,
    )


def test_complex_baseband_waveform_simulation_runs():
    result = run_waveform_simulation(small_config())

    assert 0.0 <= result.aggregate_ber <= 1.0
    assert result.per_user_ber.shape == (4,)
    assert result.per_user_sinr_db.shape == (4,)
    assert result.rank_min == 4
    assert result.waveform_samples_per_burst > 15 * 4
    assert result.sample_rate_hz == 2_000_000.0
    assert result.chip_rate_hz == 500_000.0
    assert result.estimated_payload_rate_bps > 0.0


def test_complex_baseband_waveform_run_is_reproducible():
    config = small_config(seed=123)
    first = run_waveform_simulation(config)
    second = run_waveform_simulation(config)

    assert first.aggregate_ber == second.aggregate_ber
    np.testing.assert_array_equal(first.per_user_ber, second.per_user_ber)
    np.testing.assert_allclose(first.per_user_sinr_db, second.per_user_sinr_db)


def test_more_symbols_reduce_ber_resolution_floor():
    short = run_waveform_simulation(small_config(seed=99))
    long_config = small_config(seed=99)
    long_config = WaveformConfig(**{**long_config.__dict__, "symbols": 12})
    long = run_waveform_simulation(long_config)

    assert np.all(short.per_user_ber * 6 == np.round(short.per_user_ber * 6))
    assert np.all(long.per_user_ber * 12 == np.round(long.per_user_ber * 12))


def test_waveform_configuration_rejects_bad_sample_rate_and_delays():
    with pytest.raises(ValueError):
        WaveformConfig(bandwidth_hz=0).validate()
    with pytest.raises(ValueError):
        WaveformConfig(max_delay_chips=-1).validate()
    with pytest.raises(ValueError):
        WaveformConfig(samples_per_chip=1).validate()
