"""Command-line entry point for the TDMA/TDD frame scheduler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .capacity_planner import CapacityConfig
from .tdma_scheduler import schedule_tdma_frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wireless-tdma-frame",
        description="Schedule periodic wireless-audio packets in one TDMA/TDD carrier.",
    )
    parser.add_argument("--config", type=Path, help="JSON CapacityConfig file")
    parser.add_argument("--out", type=Path, default=Path("results/tdma/frame.json"))
    args = parser.parse_args(argv)

    values: dict[str, Any] = {}
    if args.config is not None:
        values = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Configuration JSON must contain an object")

    config = CapacityConfig.from_dict(values)
    result = schedule_tdma_frame(config)
    summary = result.summary()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"\nSaved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
