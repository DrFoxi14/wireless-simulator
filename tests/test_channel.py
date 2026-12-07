import numpy as np

from wireless_simulator.channel import log_distance_path_loss_db, thermal_noise_dbm


def test_path_loss_increases_with_distance():
    losses = log_distance_path_loss_db(np.array([1.0, 10.0, 100.0]), 2.4e9, 2.0)
    assert losses[0] < losses[1] < losses[2]


def test_thermal_noise_increases_with_bandwidth():
    assert thermal_noise_dbm(20e6, 7.0) > thermal_noise_dbm(1e6, 7.0)


def test_rician_taps_have_unit_mean_power():
    from wireless_simulator.channel import _fading_taps

    rng = np.random.default_rng(77)
    energies = []
    for _ in range(3000):
        taps = _fading_taps(3, 6.0, "rician", np.array([0.6, 0.3, 0.1]), rng)
        energies.append(np.sum(np.abs(taps) ** 2))
    assert 0.94 < float(np.mean(energies)) < 1.06


def test_pcm_audio_rate_calculation():
    from wireless_simulator.metrics import pcm_audio_bitrate

    assert pcm_audio_bitrate(48_000, 16, 1) == 768_000
    assert pcm_audio_bitrate(48_000, 24, 1) == 1_152_000
