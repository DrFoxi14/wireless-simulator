"""End-to-end Monte Carlo simulator for a shared-band multiuser uplink."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channel import build_channel
from .codes import generate_spreading_codes
from .config import SimulationConfig
from .detectors import detect
from .geometry import make_hall_layout
from .metrics import bit_error_rate, capacity_summary, post_detection_sinr_db
from .modulation import demap_symbols, generate_symbols


@dataclass(frozen=True)
class SimulationResult:
    config: SimulationConfig
    aggregate_ber: float
    per_user_ber: np.ndarray
    per_user_post_sinr_db: np.ndarray
    received_power_dbm: np.ndarray
    distances_m: np.ndarray
    tx_power_dbm_per_user: np.ndarray
    noise_power_dbm: float
    capacity: dict[str, float | bool]
    symbol_estimates: np.ndarray
    transmitted_symbols: np.ndarray
    bits: np.ndarray
    detected_bits: np.ndarray
    detector_condition_number: float
    detector_rank: int
    user_positions_m: np.ndarray
    receiver_positions_m: np.ndarray

    def summary(self) -> dict[str, object]:
        return {
            "config": self.config.to_dict(),
            "aggregate_ber": self.aggregate_ber,
            "median_user_ber": float(np.median(self.per_user_ber)),
            "worst_user_ber": float(np.max(self.per_user_ber)),
            "users_with_zero_errors": int(np.count_nonzero(self.per_user_ber == 0.0)),
            "median_post_detection_sinr_db": float(np.median(self.per_user_post_sinr_db)),
            "minimum_post_detection_sinr_db": float(np.min(self.per_user_post_sinr_db)),
            "median_received_power_dbm": float(np.median(self.received_power_dbm)),
            "weakest_received_power_dbm": float(np.min(self.received_power_dbm)),
            "strongest_received_power_dbm": float(np.max(self.received_power_dbm)),
            "noise_power_dbm": self.noise_power_dbm,
            "detector_condition_number": self.detector_condition_number,
            "detector_rank": self.detector_rank,
            "joint_observation_dimensions": self.config.receivers * self.config.spreading_factor,
            "joint_load_ratio": self.config.users / (self.config.receivers * self.config.spreading_factor),
            "per_receiver_load_ratio": self.config.users / self.config.spreading_factor,
            "capacity": self.capacity,
        }


def run_simulation(config: SimulationConfig) -> SimulationResult:
    """Run one reproducible channel realization and symbol block."""
    config.validate()
    rng = np.random.default_rng(config.seed)

    layout = make_hall_layout(
        config.users,
        config.receivers,
        config.hall_width_m,
        config.hall_depth_m,
        rng,
    )
    codes = generate_spreading_codes(
        config.users,
        config.spreading_factor,
        config.code_family,
        rng,
    )
    channel = build_channel(config, layout, codes, rng)
    bits, symbols = generate_symbols(
        config.users,
        config.symbols,
        config.modulation,
        rng,
    )

    signal = channel.true_matrix @ symbols
    noise = (
        rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)
    ) * np.sqrt(channel.noise_power_mw / 2.0)
    received = signal + noise

    detection = detect(
        received,
        channel.estimated_matrix,
        channel.true_matrix,
        channel.noise_power_mw,
        config.detector,
    )
    detected_bits = demap_symbols(detection.symbol_estimates, config.modulation)
    per_user_ber = bit_error_rate(bits, detected_bits)
    post_sinr = post_detection_sinr_db(
        detection.effective_channel,
        detection.filter_matrix,
        channel.noise_power_mw,
    )

    singular_values = np.linalg.svd(channel.estimated_matrix, compute_uv=False)
    rank = int(np.linalg.matrix_rank(channel.estimated_matrix))
    if rank < config.users or rank == 0:
        condition = float("inf")
    else:
        condition = float(singular_values[0] / singular_values[config.users - 1])

    return SimulationResult(
        config=config,
        aggregate_ber=float(np.mean(bits != detected_bits)),
        per_user_ber=per_user_ber,
        per_user_post_sinr_db=post_sinr,
        received_power_dbm=channel.received_power_dbm,
        distances_m=channel.distances_m,
        tx_power_dbm_per_user=channel.tx_power_dbm_per_user,
        noise_power_dbm=channel.noise_power_dbm,
        capacity=capacity_summary(config),
        symbol_estimates=detection.symbol_estimates,
        transmitted_symbols=symbols,
        bits=bits,
        detected_bits=detected_bits,
        detector_condition_number=condition,
        detector_rank=rank,
        user_positions_m=layout.user_positions_m,
        receiver_positions_m=layout.receiver_positions_m,
    )
