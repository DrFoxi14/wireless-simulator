"""Command-line interface."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from .config import SimulationConfig
from .experiments import (
    compare_detectors,
    sweep_near_far,
    sweep_receivers,
    sweep_user_loading,
)
from .output import write_diagnostic_plot, write_simulation_result, write_sweep
from .simulator import run_simulation


def _load_config(path: str | None) -> dict[str, Any]:
    if path is None:
        return {}
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Configuration JSON must contain an object")
    return values


def _add_config_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="JSON scenario configuration")
    parser.add_argument("--users", type=int)
    parser.add_argument("--receivers", type=int)
    parser.add_argument("--spreading-factor", type=int)
    parser.add_argument("--symbols", type=int)
    parser.add_argument("--bandwidth-mhz", type=float, dest="bandwidth_mhz")
    parser.add_argument("--frequency-ghz", type=float, dest="frequency_ghz")
    parser.add_argument("--tx-power-dbm", type=float)
    parser.add_argument("--near-far-span-db", type=float)
    parser.add_argument("--noise-figure-db", type=float, dest="receiver_noise_figure_db")
    parser.add_argument("--path-loss-exponent", type=float)
    parser.add_argument("--shadowing-std-db", type=float)
    parser.add_argument("--channel-model", choices=["rayleigh", "rician"])
    parser.add_argument("--rician-k-db", type=float)
    parser.add_argument("--code-family", choices=["random", "walsh"])
    parser.add_argument(
        "--asynchronous-users",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable random per-user chip phase offsets",
    )
    parser.add_argument("--modulation", choices=["BPSK", "QPSK"])
    parser.add_argument(
        "--detector", choices=["matched_filter", "decorrelator", "mmse"]
    )
    parser.add_argument("--multipath-taps", type=int)
    parser.add_argument("--max-delay-chips", type=int)
    parser.add_argument("--phase-calibration-error-deg", type=float)
    parser.add_argument("--channel-estimation-error", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--target-audio-bitrate-kbps", type=float)
    parser.add_argument("--tx-power-control", choices=["off", "ideal"])


def _apply_unit_aliases(args: argparse.Namespace, values: dict[str, Any]) -> None:
    if args.bandwidth_mhz is not None:
        values["bandwidth_hz"] = args.bandwidth_mhz * 1_000_000.0
    if args.frequency_ghz is not None:
        values["carrier_frequency_hz"] = args.frequency_ghz * 1_000_000_000.0
    if args.target_audio_bitrate_kbps is not None:
        values["target_audio_bitrate_bps"] = args.target_audio_bitrate_kbps * 1000.0


def _build_config(args: argparse.Namespace) -> SimulationConfig:
    values = _load_config(args.config)
    for item in fields(SimulationConfig):
        if hasattr(args, item.name):
            value = getattr(args, item.name)
            if value is not None:
                values[item.name] = value
    _apply_unit_aliases(args, values)
    return SimulationConfig.from_dict(values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wireless-sim",
        description="Shared-channel, multiuser wireless-audio physical-layer research simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    simulate = sub.add_parser("simulate", help="Run one reproducible multiuser simulation")
    _add_config_options(simulate)
    simulate.add_argument("--out", default="results/run", help="Output directory")
    simulate.add_argument("--plot", action="store_true", help="Write diagnostic PNG")

    near_far = sub.add_parser("sweep-near-far", help="Sweep power imbalance")
    _add_config_options(near_far)
    near_far.add_argument("--spans-db", default="0,10,20,30,40")
    near_far.add_argument("--seeds", type=int, default=3)
    near_far.add_argument("--out", default="results/near_far.csv")

    loading = sub.add_parser("sweep-users", help="Sweep simultaneous user loading")
    _add_config_options(loading)
    loading.add_argument("--user-counts", default="8,16,32,64,100")
    loading.add_argument("--seeds", type=int, default=3)
    loading.add_argument("--out", default="results/user_loading.csv")

    receivers = sub.add_parser("sweep-receivers", help="Sweep the number of distributed APs")
    _add_config_options(receivers)
    receivers.add_argument("--receiver-counts", default="1,2,4,8")
    receivers.add_argument("--seeds", type=int, default=3)
    receivers.add_argument("--out", default="results/receiver_count.csv")

    detectors = sub.add_parser("compare-detectors", help="Compare linear multiuser detectors")
    _add_config_options(detectors)
    detectors.add_argument(
        "--detectors", default="matched_filter,decorrelator,mmse"
    )
    detectors.add_argument("--seeds", type=int, default=3)
    detectors.add_argument("--out", default="results/detectors.csv")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = _build_config(args)

    if args.command == "simulate":
        result = run_simulation(config)
        summary_path = write_simulation_result(result, args.out)
        if args.plot:
            plot_path = write_diagnostic_plot(result, Path(args.out) / "diagnostics.png")
            print(f"Plot: {plot_path}")
        print(json.dumps(result.summary(), indent=2))
        print(f"\nSaved: {summary_path}")
        return 0

    seeds = [config.seed + index for index in range(args.seeds)]
    if args.command == "sweep-near-far":
        spans = [float(value) for value in args.spans_db.split(",") if value.strip()]
        rows = sweep_near_far(config, spans, seeds)
    elif args.command == "sweep-users":
        counts = [int(value) for value in args.user_counts.split(",") if value.strip()]
        rows = sweep_user_loading(config, counts, seeds)
    elif args.command == "sweep-receivers":
        counts = [int(value) for value in args.receiver_counts.split(",") if value.strip()]
        rows = sweep_receivers(config, counts, seeds)
    else:
        detector_names = [value.strip() for value in args.detectors.split(",") if value.strip()]
        rows = compare_detectors(config, detector_names, seeds)
    out = write_sweep(rows, args.out)
    print(json.dumps(rows, indent=2))
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
