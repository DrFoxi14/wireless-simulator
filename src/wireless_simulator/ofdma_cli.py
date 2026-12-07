"""Command-line entry point for the OFDMA resource-grid scheduler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .ofdma_scheduler import OFDMAConfig, schedule_ofdma_frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wireless-ofdma-grid",
        description="Allocate audio packets on a shared OFDMA time-frequency grid.",
    )
    parser.add_argument("--config", type=Path, help="JSON OFDMAConfig file")
    parser.add_argument("--out", type=Path, default=Path("results/ofdma/grid.json"))
    args = parser.parse_args(argv)

    values: dict[str, Any] = {}
    if args.config is not None:
        values = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration JSON must contain an object")

    config = OFDMAConfig.from_dict(values)
    result = schedule_ofdma_frame(config)
    summary = result.summary()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"\nSaved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
