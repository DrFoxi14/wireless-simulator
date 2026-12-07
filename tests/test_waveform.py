import numpy as np
import pytest

from wireless_simulator.waveform import (
    add_awgn,
    apply_fractional_delay,
    apply_frequency_offset,
    apply_multipath,
    pulse_shape,
    root_raised_cosine,
)


def test_rrc_is_symmetric_unit_energy_and_expected_length():
    taps = root_raised_cosine(rolloff=0.25, span_symbols=8, samples_per_symbol=4)
    assert taps.size == 33
    np.testing.assert_allclose(taps, taps[::-1], atol=1e-13)
    assert np.sum(taps**2) == pytest.approx(1.0, abs=1e-13)


def test_rrc_handles_zero_rolloff_and_singular_taps():
    taps = root_raised_cosine(rolloff=0.0, span_symbols=8, samples_per_symbol=8)
    assert np.all(np.isfinite(taps))
    assert np.sum(taps**2) == pytest.approx(1.0, abs=1e-13)
    assert np.all(np.isfinite(root_raised_cosine(rolloff=1.0)))


def test_pulse_shape_has_known_group_delay_and_finite_output():
    symbols = np.array([1.0, -1.0, 1.0, 1.0], dtype=np.complex128)
    shaped = pulse_shape(symbols, samples_per_symbol=4, rolloff=0.25, span_symbols=8)
    assert shaped.samples.size == symbols.size * 4 + 32
    assert shaped.group_delay_samples == 16
    assert np.all(np.isfinite(shaped.samples))


def test_fractional_delay_preserves_record_length_and_moves_impulse():
    impulse = np.zeros(96, dtype=np.complex128)
    impulse[32] = 1.0
    delayed = apply_fractional_delay(impulse, 2.5)
    assert delayed.shape == impulse.shape
    peak = int(np.argmax(np.abs(delayed)))
    assert peak in {34, 35}


def test_frequency_offset_has_expected_phase_progression():
    signal = np.ones(10, dtype=np.complex128)
    shifted = apply_frequency_offset(signal, 1000.0, 100.0)
    expected = 2.0 * np.pi * 0.1
    phase_step = np.angle(shifted[1] * np.conj(shifted[0]))
    assert phase_step == pytest.approx(expected)


def test_sparse_multipath_delays_an_impulse():
    signal = np.array([1.0 + 0.0j, 0.0j, 0.0j])
    output = apply_multipath(
        signal,
        np.array([1.0 + 0j, 0.5 + 0j]),
        np.array([0, 2]),
    )
    np.testing.assert_allclose(output, [1.0, 0.0, 0.5, 0.0, 0.0])


def test_awgn_reports_variance_and_is_reproducible():
    signal = np.ones(4096, dtype=np.complex128)
    first, variance = add_awgn(signal, 10.0, np.random.default_rng(42))
    second, variance_again = add_awgn(signal, 10.0, np.random.default_rng(42))
    assert variance == pytest.approx(0.1)
    assert variance_again == variance
    np.testing.assert_array_equal(first, second)
