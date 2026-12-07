import numpy as np

from wireless_simulator.detectors import build_linear_filter


def test_mmse_recovers_well_conditioned_noiseless_system():
    rng = np.random.default_rng(4)
    h = rng.normal(size=(24, 6)) + 1j * rng.normal(size=(24, 6))
    x = rng.choice([-1.0, 1.0], size=(6, 40))
    y = h @ x
    w = build_linear_filter(h, 1e-12, "mmse")
    x_hat = w @ y
    assert np.mean(np.real(x_hat * x) < 0) == 0.0


def test_decorrelator_is_left_inverse_when_full_column_rank():
    rng = np.random.default_rng(9)
    h = rng.normal(size=(20, 5)) + 1j * rng.normal(size=(20, 5))
    w = build_linear_filter(h, 0.01, "decorrelator")
    np.testing.assert_allclose(w @ h, np.eye(5), atol=1e-10)
