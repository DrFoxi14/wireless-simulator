"""Repeatable parameter sweeps for near-far and system loading studies."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import SimulationConfig
from .simulator import run_simulation


def sweep_near_far(
    base: SimulationConfig,
    spans_db: list[float],
    seeds: list[int],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for span in spans_db:
        run_bers: list[float] = []
        run_sinr: list[float] = []
        for seed in seeds:
            cfg = replace(base, near_far_span_db=float(span), seed=int(seed))
            result = run_simulation(cfg)
            run_bers.append(result.aggregate_ber)
            run_sinr.append(float(np.median(result.per_user_post_sinr_db)))
        rows.append(
            {
                "near_far_span_db": float(span),
                "mean_ber": float(np.mean(run_bers)),
                "std_ber": float(np.std(run_bers)),
                "median_post_sinr_db": float(np.mean(run_sinr)),
                "runs": len(seeds),
                "detector": base.detector,
            }
        )
    return rows


def sweep_user_loading(
    base: SimulationConfig,
    user_counts: list[int],
    seeds: list[int],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for count in user_counts:
        run_bers: list[float] = []
        run_sinr: list[float] = []
        for seed in seeds:
            cfg = replace(base, users=int(count), seed=int(seed))
            if cfg.code_family == "walsh" and cfg.users > cfg.spreading_factor:
                continue
            result = run_simulation(cfg)
            run_bers.append(result.aggregate_ber)
            run_sinr.append(float(np.median(result.per_user_post_sinr_db)))
        if run_bers:
            rows.append(
                {
                    "users": int(count),
                    "mean_ber": float(np.mean(run_bers)),
                    "std_ber": float(np.std(run_bers)),
                    "median_post_sinr_db": float(np.mean(run_sinr)),
                    "runs": len(run_bers),
                    "detector": base.detector,
                }
            )
    return rows


def sweep_receivers(
    base: SimulationConfig,
    receiver_counts: list[int],
    seeds: list[int],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for count in receiver_counts:
        run_bers: list[float] = []
        run_sinr: list[float] = []
        for seed in seeds:
            result = run_simulation(replace(base, receivers=int(count), seed=int(seed)))
            run_bers.append(result.aggregate_ber)
            run_sinr.append(float(np.median(result.per_user_post_sinr_db)))
        rows.append(
            {
                "receivers": int(count),
                "mean_ber": float(np.mean(run_bers)),
                "std_ber": float(np.std(run_bers)),
                "median_post_sinr_db": float(np.mean(run_sinr)),
                "runs": len(seeds),
                "detector": base.detector,
            }
        )
    return rows


def compare_detectors(
    base: SimulationConfig,
    detector_names: list[str],
    seeds: list[int],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for detector in detector_names:
        run_bers: list[float] = []
        run_sinr: list[float] = []
        for seed in seeds:
            result = run_simulation(replace(base, detector=detector, seed=int(seed)))
            run_bers.append(result.aggregate_ber)
            run_sinr.append(float(np.median(result.per_user_post_sinr_db)))
        rows.append(
            {
                "detector": detector,
                "mean_ber": float(np.mean(run_bers)),
                "std_ber": float(np.std(run_bers)),
                "median_post_sinr_db": float(np.mean(run_sinr)),
                "runs": len(seeds),
            }
        )
    return rows
