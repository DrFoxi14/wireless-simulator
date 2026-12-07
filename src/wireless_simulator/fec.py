"""Packet CRC and punctured convolutional FEC primitives.

The PHY uses CRC-16/CCITT-FALSE for packet error detection and a K=7,
rate-1/2 convolutional mother code with generators (171, 133) in octal.
Rate matching punctures the mother code deterministically to fit the exact
scheduled data-bit budget. This is a research PHY primitive, not a standardized
WMAS coding profile.
"""

from __future__ import annotations

import numpy as np

CRC16_BITS = 16
FEC_TAIL_BITS = 6
_CONSTRAINT_LENGTH = 7
_MEMORY = _CONSTRAINT_LENGTH - 1
_GENERATORS = (0o171, 0o133)
_STATE_COUNT = 1 << _MEMORY


def _validate_bits(bits: np.ndarray) -> np.ndarray:
    raw_values = np.asarray(bits).reshape(-1)
    if not np.all((raw_values == 0) | (raw_values == 1)):
        raise ValueError("bits must contain only zero and one")
    return raw_values.astype(np.uint8, copy=False)


def crc16_ccitt_false(payload_bits: np.ndarray) -> int:
    """Return CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF, xorout=0)."""
    crc = 0xFFFF
    for bit in _validate_bits(payload_bits):
        feedback = ((crc >> 15) & 1) ^ int(bit)
        crc = (crc << 1) & 0xFFFF
        if feedback:
            crc ^= 0x1021
    return crc


def append_crc16(payload_bits: np.ndarray) -> np.ndarray:
    """Append the CRC in most-significant-bit-first order."""
    payload = _validate_bits(payload_bits)
    checksum = crc16_ccitt_false(payload)
    crc_bits = np.asarray(
        [(checksum >> shift) & 1 for shift in range(15, -1, -1)],
        dtype=np.uint8,
    )
    return np.concatenate((payload, crc_bits))


def verify_crc16(packet_bits: np.ndarray) -> bool:
    """Check the final 16 bits against the preceding packet bits."""
    packet = _validate_bits(packet_bits)
    if packet.size < CRC16_BITS:
        return False
    payload = packet[:-CRC16_BITS]
    received_crc = 0
    for bit in packet[-CRC16_BITS:]:
        received_crc = (received_crc << 1) | int(bit)
    return received_crc == crc16_ccitt_false(payload)


def _trellis() -> tuple[np.ndarray, np.ndarray]:
    next_state = np.zeros((_STATE_COUNT, 2), dtype=np.int16)
    output = np.zeros((_STATE_COUNT, 2, 2), dtype=np.uint8)
    for state in range(_STATE_COUNT):
        for input_bit in (0, 1):
            register = ((state << 1) | input_bit) & ((1 << _CONSTRAINT_LENGTH) - 1)
            next_state[state, input_bit] = register & (_STATE_COUNT - 1)
            for output_index, generator in enumerate(_GENERATORS):
                output[state, input_bit, output_index] = (
                    (register & generator).bit_count() & 1
                )
    return next_state, output


_NEXT_STATE, _OUTPUT_BITS = _trellis()


def build_rate_match_mask(
    trellis_steps: int,
    transmitted_bit_count: int,
) -> np.ndarray:
    """Create a deterministic puncturing mask with an exact output length.

    At least one of the two mother-code bits is retained at every trellis step.
    Additional retained bits are spread uniformly over the frame.
    """
    if trellis_steps < 1:
        raise ValueError("trellis_steps must be >= 1")
    if not trellis_steps <= transmitted_bit_count <= 2 * trellis_steps:
        raise ValueError(
            "transmitted_bit_count must be between one and two bits per trellis step"
        )

    mask = np.zeros((trellis_steps, 2), dtype=bool)
    doubly_protected_steps = transmitted_bit_count - trellis_steps
    if doubly_protected_steps:
        positions = np.floor(
            (np.arange(doubly_protected_steps, dtype=float) + 0.5)
            * trellis_steps
            / doubly_protected_steps
        ).astype(np.int64)
        mask[positions, :] = True

    single_positions = np.flatnonzero(~np.any(mask, axis=1))
    mask[single_positions, np.arange(single_positions.size) % 2] = True
    return mask


def convolutional_encode_rate_matched(
    packet_bits: np.ndarray,
    transmitted_bit_count: int,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Encode a packet and rate-match it to an exact resource-element budget.

    Six zero tail bits return the encoder to state zero. If the scheduled
    allocation is incomplete, the transmitted waveform is a prefix of the
    mother code and no packet decoder should be attempted. If the allocation
    is larger than the mother code, known zero filler bits occupy the excess.
    """
    values = _validate_bits(packet_bits)
    if transmitted_bit_count < 0:
        raise ValueError("transmitted_bit_count cannot be negative")

    trellis_input = np.concatenate(
        (values, np.zeros(FEC_TAIL_BITS, dtype=np.uint8))
    )
    steps = trellis_input.size
    state = 0
    mother_code = np.empty(2 * steps, dtype=np.uint8)
    for index, input_bit in enumerate(trellis_input):
        register = ((state << 1) | int(input_bit)) & (
            (1 << _CONSTRAINT_LENGTH) - 1
        )
        mother_code[2 * index] = (register & _GENERATORS[0]).bit_count() & 1
        mother_code[2 * index + 1] = (register & _GENERATORS[1]).bit_count() & 1
        state = register & (_STATE_COUNT - 1)

    if transmitted_bit_count < steps:
        return mother_code[:transmitted_bit_count].copy(), None, transmitted_bit_count

    coded_length = min(transmitted_bit_count, mother_code.size)
    mask = build_rate_match_mask(steps, coded_length)
    punctured = mother_code.reshape(steps, 2)[mask]
    filler_count = transmitted_bit_count - coded_length
    if filler_count:
        punctured = np.concatenate(
            (punctured, np.zeros(filler_count, dtype=np.uint8))
        )
    return punctured, mask, coded_length


def viterbi_decode_rate_matched_soft(
    received_llrs: np.ndarray,
    packet_bit_count: int,
    puncture_mask: np.ndarray,
) -> np.ndarray:
    """Vectorized soft-input Viterbi decoder using LLR=log(P(0)/P(1))."""
    llrs = np.asarray(received_llrs, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(llrs)):
        raise ValueError("received LLRs must be finite")
    if packet_bit_count < 1:
        raise ValueError("packet_bit_count must be >= 1")

    steps = packet_bit_count + FEC_TAIL_BITS
    mask = np.asarray(puncture_mask, dtype=bool)
    if mask.shape != (steps, 2):
        raise ValueError("puncture_mask has an invalid shape")
    if np.any(np.sum(mask, axis=1) == 0):
        raise ValueError("each trellis step must retain at least one coded bit")
    if int(np.count_nonzero(mask)) != llrs.size:
        raise ValueError("received LLR count does not match the puncture mask")

    # Every target state has exactly two predecessor states. Precomputing
    # these transitions removes the inner Python loops from the trellis.
    target_states = np.arange(_STATE_COUNT, dtype=np.int64)
    input_for_target = (target_states & 1).astype(np.uint8)
    predecessor_zero = target_states >> 1
    predecessor_one = predecessor_zero + (_STATE_COUNT // 2)

    metrics = np.full(_STATE_COUNT, np.inf, dtype=np.float64)
    metrics[0] = 0.0
    trace_previous = np.full((steps, _STATE_COUNT), -1, dtype=np.int16)
    trace_input = np.zeros((steps, _STATE_COUNT), dtype=np.uint8)
    observed_index = 0

    for step in range(steps):
        retained = np.flatnonzero(mask[step])
        observed_step = llrs[observed_index : observed_index + retained.size]
        observed_index += retained.size
        cost_for_zero = np.logaddexp(0.0, -observed_step)
        cost_for_one = np.logaddexp(0.0, observed_step)

        output_zero = _OUTPUT_BITS[
            predecessor_zero, input_for_target
        ][:, retained]
        output_one = _OUTPUT_BITS[
            predecessor_one, input_for_target
        ][:, retained]
        branch_zero = np.sum(
            np.where(output_zero == 0, cost_for_zero, cost_for_one),
            axis=1,
        )
        branch_one = np.sum(
            np.where(output_one == 0, cost_for_zero, cost_for_one),
            axis=1,
        )
        candidate_zero = metrics[predecessor_zero] + branch_zero
        candidate_one = metrics[predecessor_one] + branch_one
        choose_zero = candidate_zero <= candidate_one
        next_metrics = np.minimum(candidate_zero, candidate_one)
        trace_previous[step] = np.where(
            choose_zero, predecessor_zero, predecessor_one
        )
        trace_input[step] = input_for_target

        finite = np.isfinite(next_metrics)
        if not np.any(finite):
            raise ArithmeticError(
                "Soft Viterbi decoder lost every reachable trellis state"
            )
        next_metrics[finite] -= np.min(next_metrics[finite])
        metrics = next_metrics

    if not np.isfinite(metrics[0]):
        raise ArithmeticError("Soft Viterbi decoder could not reach the terminated state")

    decoded = np.zeros(steps, dtype=np.uint8)
    state = 0
    for step in range(steps - 1, -1, -1):
        previous_state = int(trace_previous[step, state])
        if previous_state < 0:
            raise ArithmeticError("Soft Viterbi traceback encountered an unreachable state")
        decoded[step] = trace_input[step, state]
        state = previous_state
    if state != 0:
        raise ArithmeticError("Soft Viterbi traceback did not return to the initial state")
    return decoded[:packet_bit_count]


def viterbi_decode_rate_matched(
    received_bits: np.ndarray,
    packet_bit_count: int,
    puncture_mask: np.ndarray,
) -> np.ndarray:
    """Hard-decision Viterbi decoder for this module's punctured K=7 code."""
    observed = _validate_bits(received_bits)
    if packet_bit_count < 1:
        raise ValueError("packet_bit_count must be >= 1")
    steps = packet_bit_count + FEC_TAIL_BITS
    mask = np.asarray(puncture_mask, dtype=bool)
    if mask.shape != (steps, 2):
        raise ValueError("puncture_mask has an invalid shape")
    if np.any(np.sum(mask, axis=1) == 0):
        raise ValueError("each trellis step must retain at least one coded bit")
    if int(np.count_nonzero(mask)) != observed.size:
        raise ValueError("received bit count does not match the puncture mask")

    infinity = np.iinfo(np.int64).max // 4
    metrics = np.full(_STATE_COUNT, infinity, dtype=np.int64)
    metrics[0] = 0
    trace_previous = np.full((steps, _STATE_COUNT), -1, dtype=np.int16)
    trace_input = np.zeros((steps, _STATE_COUNT), dtype=np.uint8)
    observed_index = 0

    for step in range(steps):
        retained = np.flatnonzero(mask[step])
        received_step = observed[observed_index : observed_index + retained.size]
        observed_index += retained.size
        next_metrics = np.full(_STATE_COUNT, infinity, dtype=np.int64)

        for previous_state in range(_STATE_COUNT):
            base_metric = int(metrics[previous_state])
            if base_metric == infinity:
                continue
            for input_bit in (0, 1):
                next_state = int(_NEXT_STATE[previous_state, input_bit])
                expected = _OUTPUT_BITS[previous_state, input_bit, retained]
                branch_metric = int(np.count_nonzero(expected != received_step))
                candidate = base_metric + branch_metric
                if candidate < next_metrics[next_state]:
                    next_metrics[next_state] = candidate
                    trace_previous[step, next_state] = previous_state
                    trace_input[step, next_state] = input_bit

        metrics = next_metrics

    if metrics[0] == infinity:
        raise ArithmeticError("Viterbi decoder could not reach the terminated state")

    decoded = np.zeros(steps, dtype=np.uint8)
    state = 0
    for step in range(steps - 1, -1, -1):
        previous_state = int(trace_previous[step, state])
        if previous_state < 0:
            raise ArithmeticError("Viterbi traceback encountered an unreachable state")
        decoded[step] = trace_input[step, state]
        state = previous_state
    if state != 0:
        raise ArithmeticError("Viterbi traceback did not return to the initial state")
    return decoded[:packet_bit_count]
