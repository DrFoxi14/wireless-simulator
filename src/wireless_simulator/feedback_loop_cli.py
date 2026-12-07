"""CLI for multi-frame pilot-CQI feedback and fairness experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .feedback_loop import run_ofdma_feedback_loop
from .ofdma_channel import OFDMALinkConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wireless-ofdma-loop",
        description="Run multiple OFDM frames with pilot-CQI feedback and service-age fairness.",
    )
    parser.add_argument("--config", type=Path, help="JSON OFDMALinkConfig file")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--temporal-correlation", type=float, default=0.95)
    parser.add_argument("--out", type=Path, default=Path("results/ofdma-feedback-loop"))
    args = parser.parse_args(argv)

    values: dict[str, Any] = {}
    if args.config is not None:
        values = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration JSON must contain an object")

    config = OFDMALinkConfig.from_dict(values)
    result = run_ofdma_feedback_loop(
        config,
        frame_count=args.frames,
        temporal_correlation=args.temporal_correlation,
    )
    summary = result.summary()

    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    frames_path = args.out / "frames.csv"
    with frames_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(result.frames[0].keys()) if result.frames else [
            "frame_index",
            "microphones_requested",
            "microphones_completed",
            "missed_deadlines",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result.frames)

    users_path = args.out / "users.csv"
    with users_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(result.per_user[0].keys()) if result.per_user else [
            "microphone_id",
            "completed_packets",
            "final_service_age_frames",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result.per_user)

    print(
        json.dumps(
            {
                "model": summary["model"],
                "frame_count": result.frame_count,
                "total_completed_packets": result.total_completed_packets,
                "total_crc_verified_packets": result.total_completed_packets,
                "total_scheduler_completed_packets": result.total_scheduler_completed_packets,
                "unique_users_served": result.unique_users_served,
                "jain_fairness_index": result.jain_fairness_index,
                "maximum_final_service_age_frames": result.maximum_final_service_age_frames,
                "pilot_feedback_updates": result.pilot_feedback_updates,
                "final_feedback_age_max_frames": result.final_feedback_age_max_frames,
            },
            indent=2,
            allow_nan=False,
        )
    )
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {frames_path}")
    print(f"Saved: {users_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
