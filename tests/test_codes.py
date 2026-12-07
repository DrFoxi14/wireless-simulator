import numpy as np
import pytest

from wireless_simulator.codes import generate_spreading_codes, hadamard_matrix


def test_hadamard_is_orthogonal():
    h = hadamard_matrix(16)
    np.testing.assert_allclose(h @ h.T, 16 * np.eye(16))


def test_random_codes_are_reproducible_and_bipolar():
    a = generate_spreading_codes(5, 31, "random", np.random.default_rng(42))
    b = generate_spreading_codes(5, 31, "random", np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)
    assert set(np.unique(a.real)).issubset({-1 / np.sqrt(31), 1 / np.sqrt(31)})


def test_walsh_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        hadamard_matrix(12)
