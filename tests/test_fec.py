import numpy as np
import pytest

from wireless_simulator.fec import (
    append_crc16,
    build_rate_match_mask,
    convolutional_encode_rate_matched,
    crc16_ccitt_false,
    verify_crc16,
    viterbi_decode_rate_matched,
)


def _ascii_bits(value: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(value.encode("ascii"), dtype=np.uint8))


def test_crc16_ccitt_false_matches_standard_check_value():
    assert crc16_ccitt_false(_ascii_bits("123456789")) == 0x29B1


def test_packet_crc_detects_single_bit_corruption():
    packet = append_crc16(_ascii_bits("wireless audio packet"))
    assert verify_crc16(packet)

    corrupted = packet.copy()
    corrupted[7] ^= 1
    assert not verify_crc16(corrupted)


@pytest.mark.parametrize("rate", [0.50, 0.60, 0.667, 0.75, 0.90])
def test_rate_matched_convolutional_fec_round_trip(rate):
    rng = np.random.default_rng(5500 + int(rate * 1000))
    packet = rng.integers(0, 2, size=257, dtype=np.uint8)
    steps = packet.size + 6
    transmitted_count = min(
        2 * steps,
        max(steps, int(round(steps / rate))),
    )

    encoded, mask, coded_length = convolutional_encode_rate_matched(
        packet,
        transmitted_count,
    )
    assert encoded.size == transmitted_count
    assert mask is not None
    assert int(np.count_nonzero(mask)) == coded_length

    decoded = viterbi_decode_rate_matched(
        encoded[:coded_length],
        packet.size,
        mask,
    )
    np.testing.assert_array_equal(decoded, packet)


def test_viterbi_decoder_corrects_a_single_coded_bit_error():
    rng = np.random.default_rng(991)
    packet = rng.integers(0, 2, size=300, dtype=np.uint8)
    steps = packet.size + 6
    encoded, mask, coded_length = convolutional_encode_rate_matched(
        packet,
        2 * steps,
    )
    corrupted = encoded[:coded_length].copy()
    corrupted[73] ^= 1

    decoded = viterbi_decode_rate_matched(
        corrupted,
        packet.size,
        mask,
    )
    np.testing.assert_array_equal(decoded, packet)


def test_rate_match_mask_has_exact_count_and_one_observation_per_step():
    mask = build_rate_match_mask(100, 145)
    assert mask.shape == (100, 2)
    assert int(np.count_nonzero(mask)) == 145
    assert np.all(np.sum(mask, axis=1) >= 1)


@pytest.mark.parametrize(
    "invalid_bits",
    [
        np.asarray([0, 256]),
        np.asarray([0, -1]),
        np.asarray([0, 0.5]),
    ],
)
def test_crc_rejects_non_binary_values_without_integer_wraparound(invalid_bits):
    with pytest.raises(ValueError):
        crc16_ccitt_false(invalid_bits)
