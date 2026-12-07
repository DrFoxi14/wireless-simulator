"""CLI for CQI-aware adaptive OFDMA channel and scheduler experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .ofdma_channel import OFDMALinkConfig
from .adaptive_ofdma import schedule_adaptive_ofdma_frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wireless-ofdma-adaptive",
        description="Simulate indoor frequency-selective CQI and adaptive OFDMA scheduling.",
    )
    parser.add_argument("--config", type=Path, help="JSON OFDMALinkConfig file")
    parser.add_argument("--out", type=Path, default=Path("results/ofdma-adaptive"))
    args = parser.parse_args(argv)

    values: dict[str, Any] = {}
    if args.config is not None:
        values = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration JSON must contain an object")

    config = OFDMALinkConfig.from_dict(values)
    result = schedule_adaptive_ofdma_frame(config)
    summary = result.summary()

    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    users_path = args.out / "users.csv"
    with users_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "microphone_id",
            "service_age_frames_at_scheduling",
            "median_scheduler_cqi_db",
            "distance_m",
            "received_power_dbm",
            "median_true_snr_db",
            "p05_true_snr_db",
            "p95_true_snr_db",
            "median_estimated_snr_db",
            "frequency_selectivity_db",
            "packet_bits_required",
            "packet_bits_delivered",
            "packet_complete",
            "completion_symbol",
            "completion_latency_ms",
            "resource_units_allocated",
            "successful_resource_units",
            "failed_resource_units",
            "mcs_distribution",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in result.users:
            encoded = dict(row)
            encoded["mcs_distribution"] = json.dumps(
                encoded["mcs_distribution"], sort_keys=True
            )
            writer.writerow(encoded)

    channel_path = args.out / "channel_quality.csv"
    with channel_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "microphone_id",
                "resource_block",
                "true_snr_db",
                "estimated_snr_db",
            ]
        )
        for user_index in range(config.microphones):
            for rb_index in range(result.channel.resource_blocks):
                writer.writerow(
                    [
                        user_index + 1,
                        rb_index + 1,
                        float(
                            result.channel.true_snr_by_resource_block_db[
                                user_index, rb_index
                            ]
                        ),
                        float(
                            result.channel.estimated_snr_by_resource_block_db[
                                user_index, rb_index
                            ]
                        ),
                    ]
                )

    grid_path = args.out / "resource_grid.csv"
    with grid_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ofdm_symbol"] + [
            f"rb_{index + 1}" for index in range(result.channel.resource_blocks)
        ])
        for symbol_index, row in enumerate(result.resource_grid, start=1):
            writer.writerow([symbol_index] + row)

    channel_summary = summary["channel"]
    console_report = {
        "model": summary["model"],
        "microphones_requested": config.microphones,
        "microphones_scheduled": result.scheduled_microphones,
        "missed_deadlines": result.missed_deadline_microphones,
        "allocated_resource_units": result.allocated_resource_units,
        "successful_resource_units": result.successful_resource_units,
        "failed_resource_units": result.failed_resource_units,
        "mcs_distribution": result.mcs_distribution,
        "true_snr_db_percentiles_p05_median_p95": (
            channel_summary["true_snr_db_percentiles"]
        ),
        "frequency_selectivity_db_percentiles_p05_median_p95": (
            channel_summary["per_user_frequency_selectivity_db_percentiles"]
        ),
        "cyclic_prefix_covers_configured_max_delay": (
            channel_summary["cyclic_prefix_covers_configured_max_delay"]
        ),
    }
    print(json.dumps(console_report, indent=2, allow_nan=False))
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {users_path}")
    print(f"Saved: {channel_path}")
    print(f"Saved: {grid_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
