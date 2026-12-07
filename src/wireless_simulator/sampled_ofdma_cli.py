"""CLI for sampled complex-baseband OFDMA waveform experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .ofdma_channel import OFDMALinkConfig
from .sampled_ofdma import simulate_sampled_ofdma_frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wireless-ofdma-waveform",
        description="Simulate an OFDMA complex-baseband frame with pilot channel estimation.",
    )
    parser.add_argument("--config", type=Path, help="JSON OFDMALinkConfig file")
    parser.add_argument("--out", type=Path, default=Path("results/ofdma-waveform"))
    args = parser.parse_args(argv)

    values: dict[str, Any] = {}
    if args.config is not None:
        values = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration JSON must contain an object")

    config = OFDMALinkConfig.from_dict(values)
    result = simulate_sampled_ofdma_frame(config)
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
            "residual_cfo_hz",
            "receiver_site_index",
            "primary_receiver_site_index",
            "receiver_site_count",
            "crc_sites_passed",
            "packet_complete",
            "scheduler_packet_complete",
            "packet_crc_tested",
            "packet_crc_ok",
            "packet_delivered",
            "packet_payload_bits",
            "packet_bits_with_crc",
            "fec_termination_bits",
            "fec_effective_code_rate",
            "fec_decoded_bits",
            "fec_bit_errors",
            "fec_ber",
            "completion_latency_ms",
            "resource_units_allocated",
            "data_bits_tested",
            "data_bit_errors_pre_fec",
            "raw_ber_pre_fec",
            "data_symbols_tested",
            "data_symbol_errors",
            "evm_rms",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result.per_user)

    blocks_path = args.out / "resource_block_estimates.csv"
    with blocks_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "microphone_id",
            "receiver_site_index",
            "selected_for_packet",
            "ofdm_symbol",
            "resource_block",
            "mcs",
            "true_cqi_snr_db",
            "pilot_estimated_cqi_snr_db",
            "pilot_channel_estimation_nmse",
            "data_channel_estimation_nmse",
            "raw_data_bits",
            "raw_bit_errors_pre_fec",
            "data_symbol_errors",
            "evm_rms",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result.resource_block_estimates)

    grid_path = args.out / "resource_grid.csv"
    with grid_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["ofdm_symbol"]
            + [f"rb_{index + 1}" for index in range(result.schedule.channel.resource_blocks)]
        )
        for index, row in enumerate(result.schedule.resource_grid, start=1):
            writer.writerow([index] + row)

    console_summary = {
        "model": summary["model"],
        "microphones_requested": config.microphones,
        "microphones_scheduled": result.schedule.scheduled_microphones,
        "microphones_missing_deadline": result.schedule.missed_deadline_microphones,
        "raw_ber_pre_fec": result.raw_ber_pre_fec,
        "data_bit_errors": result.data_bit_errors,
        "fec_ber_after_viterbi": (
            result.fec_bit_errors / result.fec_decoded_bits
            if result.fec_decoded_bits else 0.0
        ),
        "crc_packets_tested": result.crc_packets_tested,
        "crc_packets_passed": result.crc_packets_passed,
        "crc_packet_success_rate": result.crc_packet_success_rate,
        "packet_delivery_rate_all_microphones": result.packet_delivery_rate,
        "channel_estimation_nmse": result.channel_estimation_nmse,
        "pilot_estimation_nmse": result.pilot_estimation_nmse,
        "evm_rms": result.evm_rms,
        "cyclic_prefix_margin_samples": result.cyclic_prefix_margin_samples,
        "residual_cfo_std_hz": config.residual_cfo_std_hz,
        "receiver_site_count": config.receiver_site_count,
        "crc_sites_passed": summary["receiver_site_selection"]["crc_passing_site_decodes"],
        "mcs_distribution": result.schedule.mcs_distribution,
    }
    print(json.dumps(console_summary, indent=2, allow_nan=False))
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {users_path}")
    print(f"Saved: {blocks_path}")
    print(f"Saved: {grid_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
