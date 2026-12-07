"""Command-line entry point for the analytical capacity planner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .capacity_planner import CapacityConfig, evaluate_capacity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wireless-capacity",
        description="Compare shared-carrier wireless-audio capacity assumptions.",
    )
    parser.add_argument("--config", type=Path, help="JSON CapacityConfig file")
    parser.add_argument("--microphones", type=int, help="Override microphone count")
    parser.add_argument("--bandwidth-mhz", type=float, help="Override carrier bandwidth in MHz")
    parser.add_argument("--audio-kbps", type=float, help="Override encoded audio bitrate per mic")
    parser.add_argument("--packet-interval-ms", type=float, help="Override audio packet interval")
    parser.add_argument("--modulation-bits", type=float, help="Override bits per complex symbol")
    parser.add_argument("--fec-code-rate", type=float, help="Override FEC code rate")
    parser.add_argument("--out", type=Path, default=Path("results/capacity/summary.json"))
    args = parser.parse_args(argv)

    values: dict[str, Any] = {}
    if args.config is not None:
        values = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration JSON must contain an object")

    overrides = {
        "microphones": args.microphones,
        "audio_bitrate_bps": args.audio_kbps * 1000.0 if args.audio_kbps is not None else None,
        "packet_interval_ms": args.packet_interval_ms,
        "modulation_bits_per_symbol": args.modulation_bits,
        "fec_code_rate": args.fec_code_rate,
    }
    if args.bandwidth_mhz is not None:
        overrides["channel_bandwidth_hz"] = args.bandwidth_mhz * 1_000_000.0
    values.update({key: value for key, value in overrides.items() if value is not None})

    config = CapacityConfig.from_dict(values)
    result = evaluate_capacity(config)
    summary = result.summary()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"\nSaved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
