"""CLI for the complex-baseband waveform-level simulator."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .waveform_simulator import WaveformConfig, run_waveform_simulation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wireless-waveform-sim",
        description="Complex-baseband waveform-level multiuser wireless-audio simulator.",
    )
    parser.add_argument("--config", type=Path, help="JSON WaveformConfig file")
    parser.add_argument("--out", type=Path, default=Path("results/waveform"))
    args = parser.parse_args(argv)

    values: dict[str, Any] = {}
    if args.config is not None:
        values = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration JSON must contain an object")

    config = WaveformConfig(**values)
    result = run_waveform_simulation(config)
    args.out.mkdir(parents=True, exist_ok=True)

    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")

    user_path = args.out / "users.csv"
    with user_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "ber", "mean_post_sinr_db"])
        for index, (ber, sinr) in enumerate(
            zip(result.per_user_ber, result.per_user_sinr_db, strict=True),
            start=1,
        ):
            writer.writerow([index, float(ber), float(sinr)])

    print(json.dumps(result.summary(), indent=2))
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {user_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
