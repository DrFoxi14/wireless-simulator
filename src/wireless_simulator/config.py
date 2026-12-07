"""Validated configuration models for simulation runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SimulationConfig:
    """Physical-layer abstraction for a shared-channel multiuser uplink.

    ``bandwidth_hz`` is also used as the nominal chip rate in this DSSS abstraction.
    The model assumes symbol-block processing with a cyclic guard interval long enough
    to cover the configured chip delays. It does not model a standards-compliant PHY.
    """

    users: int = 100
    receivers: int = 4
    spreading_factor: int = 127
    symbols: int = 1500
    bandwidth_hz: float = 20_000_000.0
    carrier_frequency_hz: float = 2_400_000_000.0
    tx_power_dbm: float = -5.0
    tx_power_control: str = "off"  # off | ideal
    near_far_span_db: float = 24.0
    receiver_noise_figure_db: float = 7.0
    path_loss_exponent: float = 2.4
    shadowing_std_db: float = 4.0
    channel_model: str = "rayleigh"  # rayleigh | rician
    rician_k_db: float = 6.0
    code_family: str = "random"  # random | walsh
    asynchronous_users: bool = True
    modulation: str = "QPSK"  # BPSK | QPSK
    detector: str = "mmse"  # matched_filter | decorrelator | mmse
    multipath_taps: int = 3
    max_delay_chips: int = 4
    phase_calibration_error_deg: float = 2.0
    channel_estimation_error: float = 0.02  # RMS relative complex error; 0 = perfect CSI
    hall_width_m: float = 30.0
    hall_depth_m: float = 20.0
    seed: int = 20261207
    target_audio_bitrate_bps: float = 96_000.0
    protocol_efficiency: float = 0.82
    fec_code_rate: float = 0.80

    def validate(self) -> None:
        if self.users < 1:
            raise ValueError("users must be >= 1")
        if self.receivers < 1:
            raise ValueError("receivers must be >= 1")
        if self.spreading_factor < 2:
            raise ValueError("spreading_factor must be >= 2")
        if self.symbols < 1:
            raise ValueError("symbols must be >= 1")
        if self.bandwidth_hz <= 0 or self.carrier_frequency_hz <= 0:
            raise ValueError("bandwidth_hz and carrier_frequency_hz must be positive")
        if self.tx_power_control not in {"off", "ideal"}:
            raise ValueError("tx_power_control must be 'off' or 'ideal'")
        if self.channel_model not in {"rayleigh", "rician"}:
            raise ValueError("channel_model must be 'rayleigh' or 'rician'")
        if self.code_family not in {"random", "walsh"}:
            raise ValueError("code_family must be 'random' or 'walsh'")
        if self.modulation.upper() not in {"BPSK", "QPSK"}:
            raise ValueError("modulation must be BPSK or QPSK")
        if self.detector not in {"matched_filter", "decorrelator", "mmse"}:
            raise ValueError("detector must be matched_filter, decorrelator, or mmse")
        if self.multipath_taps < 1:
            raise ValueError("multipath_taps must be >= 1")
        if self.max_delay_chips < 0:
            raise ValueError("max_delay_chips must be >= 0")
        if self.near_far_span_db < 0 or self.shadowing_std_db < 0:
            raise ValueError("near_far_span_db and shadowing_std_db cannot be negative")
        if self.channel_estimation_error < 0:
            raise ValueError("channel_estimation_error cannot be negative")
        if not 0 <= self.protocol_efficiency <= 1:
            raise ValueError("protocol_efficiency must be between 0 and 1")
        if not 0 < self.fec_code_rate <= 1:
            raise ValueError("fec_code_rate must be in (0, 1]")
        if self.hall_width_m <= 0 or self.hall_depth_m <= 0:
            raise ValueError("hall dimensions must be positive")
        if self.code_family == "walsh":
            n = self.spreading_factor
            if n & (n - 1):
                raise ValueError("Walsh-Hadamard spreading_factor must be a power of two")
            if self.users > n:
                raise ValueError("Walsh-Hadamard family supports at most spreading_factor users")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "SimulationConfig":
        known = set(cls.__dataclass_fields__)
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(sorted(unknown))}")
        config = cls(**values)
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
