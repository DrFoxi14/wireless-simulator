"""Multi-frame pilot-CQI feedback and service-age fairness controller."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

import numpy as np

from .adaptive_ofdma import schedule_adaptive_ofdma_frame
from .ofdma_channel import (
    OFDMALinkConfig,
    OFDMAChannelRealization,
    build_ofdma_channel,
    evolve_ofdma_channel,
)
from .sampled_ofdma import SampledOFDMResult, simulate_sampled_ofdma_frame


@dataclass(frozen=True)
class OFDMAFeedbackLoopResult:
    config: OFDMALinkConfig
    frame_count: int
    temporal_correlation: float
    frames: list[dict[str, Any]]
    per_user: list[dict[str, int | float]]
    total_completed_packets: int
    total_scheduler_completed_packets: int
    unique_users_served: int
    jain_fairness_index: float
    maximum_final_service_age_frames: int
    pilot_feedback_updates: int
    final_feedback_age_max_frames: int

    def summary(self) -> dict[str, Any]:
        return {
            "model": "multi_frame_pilot_cqi_feedback_and_service_age_fairness",
            "config": asdict(self.config),
            "frame_count": self.frame_count,
            "temporal_correlation": self.temporal_correlation,
            "packet_completion_semantics": (
                "packet is counted as delivered only after sampled OFDM demodulation, "
                "hard-decision Viterbi decoding, and CRC-16 verification"
            ),
            "total_completed_packets": self.total_completed_packets,
            "total_crc_verified_packets": self.total_completed_packets,
            "total_scheduler_completed_packets": self.total_scheduler_completed_packets,
            "unique_users_served": self.unique_users_served,
            "jain_fairness_index": self.jain_fairness_index,
            "maximum_final_service_age_frames": self.maximum_final_service_age_frames,
            "pilot_feedback_updates": self.pilot_feedback_updates,
            "final_feedback_age_max_frames": self.final_feedback_age_max_frames,
            "frames": self.frames,
            "per_user": self.per_user,
            "model_boundaries": [
                "The first frame uses the statistical CQI estimate generated with the channel realization.",
                "After a frame, pilot-derived CQI updates only the user/resource-block pairs that actually carried a packet; unmeasured pairs retain stale estimates.",
                "The next frame uses the previous pilot-derived CQI, so feedback is delayed by one frame.",
                "The channel evolves as a correlated complex AR(1) process on diffuse multipath taps; geometry, path loss, shadowing and delay profile remain fixed.",
                "Service age counts consecutive frames in which a microphone did not complete its current packet. It is a fairness priority, not a retransmission queue.",
                "A scheduler-complete packet is counted as delivered only if the sampled receiver Viterbi-decodes the packet and its CRC-16 passes.",
                "Scheduler completion and CRC-verified delivery are reported separately; a packet that misses its 5 ms frame deadline or fails its CRC is not carried into the next frame.",
                "The scheduler prioritizes greater service age before median CQI, then uses a seeded tie-breaker.",
                "The model still assumes a common frame/symbol clock and no timing-advance error. Residual CFO is an optional uncorrected per-portable impairment; phase noise, Doppler beyond block fading and external co-channel interference are not modeled.",
            ],
        }


def _jain_index(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    denominator = values.size * float(np.sum(values * values))
    if denominator <= 0.0:
        return 0.0
    return float(np.sum(values) ** 2 / denominator)


def run_ofdma_feedback_loop(
    config: OFDMALinkConfig,
    frame_count: int = 5,
    temporal_correlation: float = 0.95,
) -> OFDMAFeedbackLoopResult:
    """Run consecutive OFDM frames with pilot-derived CQI and service-age fairness."""
    config.validate()
    if frame_count < 1 or frame_count > 100:
        raise ValueError("frame_count must be in [1, 100]")
    if not isfinite(temporal_correlation) or not 0.0 <= temporal_correlation < 1.0:
        raise ValueError("temporal_correlation must be in [0, 1)")

    channel: OFDMAChannelRealization = build_ofdma_channel(config)
    feedback = channel.estimated_snr_by_resource_block_db.copy()
    feedback_age = np.zeros_like(feedback, dtype=np.int64)
    service_age = np.zeros(config.microphones, dtype=np.int64)
    completed_counts = np.zeros(config.microphones, dtype=np.int64)

    frame_rows: list[dict[str, Any]] = []
    total_feedback_updates = 0
    total_scheduler_completed_packets = 0
    previous_channel: OFDMAChannelRealization | None = None

    for frame_index in range(frame_count):
        if frame_index > 0:
            previous_channel = channel
            channel = evolve_ofdma_channel(
                previous_channel,
                frame_index=frame_index,
                temporal_correlation=temporal_correlation,
            )

        service_age_before = service_age.copy()
        result: SampledOFDMResult = simulate_sampled_ofdma_frame(
            config,
            channel=channel,
            cqi_feedback_snr_db=feedback,
            service_age_frames=service_age_before,
            frame_index=frame_index,
        )

        scheduler_completed_mask = np.asarray(
            [bool(user["scheduler_packet_complete"]) for user in result.per_user],
            dtype=bool,
        )
        completed_mask = np.asarray(
            [bool(user["packet_delivered"]) for user in result.per_user],
            dtype=bool,
        )
        completed_counts += completed_mask.astype(np.int64)
        total_scheduler_completed_packets += int(np.count_nonzero(scheduler_completed_mask))
        service_age = np.where(completed_mask, 0, service_age + 1)

        pilot_feedback = result.pilot_cqi_snr_db_by_user_rb
        measured = np.isfinite(pilot_feedback)
        feedback[measured] = pilot_feedback[measured]
        feedback_age = np.where(measured, 0, feedback_age + 1)
        updates = int(np.count_nonzero(measured))
        total_feedback_updates += updates

        frame_rows.append(
            {
                "frame_index": frame_index + 1,
                "microphones_requested": config.microphones,
                "microphones_completed": int(np.count_nonzero(completed_mask)),
                "microphones_scheduler_completed": int(np.count_nonzero(scheduler_completed_mask)),
                "crc_packets_tested": result.crc_packets_tested,
                "crc_packets_passed": result.crc_packets_passed,
                "crc_packet_success_rate": result.crc_packet_success_rate,
                "fec_ber_after_viterbi": (
                    result.fec_bit_errors / result.fec_decoded_bits
                    if result.fec_decoded_bits else 0.0
                ),
                "missed_deadlines": int(config.microphones - np.count_nonzero(scheduler_completed_mask)),
                "packet_delivery_misses": int(config.microphones - np.count_nonzero(completed_mask)),
                "mean_service_age_before_scheduling": float(
                    np.mean(service_age_before)
                ),
                "maximum_service_age_before_scheduling": int(
                    np.max(service_age_before)
                ),
                "pilot_cqi_resource_blocks_measured": updates,
                "pilot_cqi_resource_blocks_stale": int(feedback_age.size - updates),
                "maximum_feedback_age_frames_after_update": int(np.max(feedback_age)),
                "raw_ber_pre_fec": result.raw_ber_pre_fec,
                "data_bit_errors_pre_fec": result.data_bit_errors,
                "channel_estimation_nmse": result.channel_estimation_nmse,
                "evm_rms": result.evm_rms,
                "residual_cfo_mean_abs_hz": float(
                    np.mean(np.abs(result.residual_cfo_hz_by_user))
                ),
                "residual_cfo_max_abs_hz": float(
                    np.max(np.abs(result.residual_cfo_hz_by_user))
                ),
                "mcs_distribution": result.schedule.mcs_distribution,
            }
        )

    per_user: list[dict[str, int | float]] = []
    for user_index, count in enumerate(completed_counts):
        per_user.append(
            {
                "microphone_id": user_index + 1,
                "completed_packets": int(count),
                "final_service_age_frames": int(service_age[user_index]),
                "final_median_cqi_feedback_db": float(np.median(feedback[user_index])),
                "mean_cqi_feedback_age_frames": float(np.mean(feedback_age[user_index])),
                "maximum_cqi_feedback_age_frames": int(np.max(feedback_age[user_index])),
            }
        )

    return OFDMAFeedbackLoopResult(
        config=config,
        frame_count=frame_count,
        temporal_correlation=temporal_correlation,
        frames=frame_rows,
        per_user=per_user,
        total_completed_packets=int(np.sum(completed_counts)),
        total_scheduler_completed_packets=total_scheduler_completed_packets,
        unique_users_served=int(np.count_nonzero(completed_counts)),
        jain_fairness_index=_jain_index(completed_counts),
        maximum_final_service_age_frames=int(np.max(service_age)),
        pilot_feedback_updates=total_feedback_updates,
        final_feedback_age_max_frames=int(np.max(feedback_age)),
    )
