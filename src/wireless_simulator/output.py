"""JSON, CSV and optional diagnostic plot output."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .simulator import SimulationResult


def write_simulation_result(result: SimulationResult, output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")

    csv_path = out / "users.csv"
    users = result.config.users
    per_ap_power = 10.0 * np.log10(
        np.mean(np.power(10.0, result.received_power_dbm / 10.0), axis=0)
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "user_id",
                "tx_power_dbm",
                "mean_received_power_dbm",
                "minimum_ap_distance_m",
                "ber",
                "post_detection_sinr_db",
            ]
        )
        for index in range(users):
            writer.writerow(
                [
                    index,
                    float(result.tx_power_dbm_per_user[index]),
                    float(per_ap_power[index]),
                    float(np.min(result.distances_m[:, index])),
                    float(result.per_user_ber[index]),
                    float(result.per_user_post_sinr_db[index]),
                ]
            )
    layout_path = out / "layout.csv"
    with layout_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kind", "id", "x_m", "y_m"])
        for index, position in enumerate(result.user_positions_m):
            writer.writerow(["microphone", index, float(position[0]), float(position[1])])
        for index, position in enumerate(result.receiver_positions_m):
            writer.writerow(["receiver", index, float(position[0]), float(position[1])])
    return summary_path


def write_sweep(rows: list[dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No sweep results to write")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_diagnostic_plot(result: SimulationResult, output_path: str | Path) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Plotting requires matplotlib; install wireless-simulator[plots]") from exc

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    avg_power = 10.0 * np.log10(
        np.mean(np.power(10.0, result.received_power_dbm / 10.0), axis=0)
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].scatter(
        result.user_positions_m[:, 0],
        result.user_positions_m[:, 1],
        s=18,
        alpha=0.65,
        label="Microphones",
    )
    axes[0].scatter(
        result.receiver_positions_m[:, 0],
        result.receiver_positions_m[:, 1],
        marker="^",
        s=90,
        label="Receive APs",
    )
    axes[0].set_xlim(0, result.config.hall_width_m)
    axes[0].set_ylim(0, result.config.hall_depth_m)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("Hall x (m)")
    axes[0].set_ylabel("Hall y (m)")
    axes[0].set_title("Indoor layout")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.2)

    zero_error = result.per_user_ber == 0.0
    resolution_floor = 0.5 / result.bits.shape[1]
    if np.any(~zero_error):
        axes[1].scatter(
            avg_power[~zero_error],
            result.per_user_ber[~zero_error],
            s=22,
            alpha=0.75,
            label="Observed errors",
        )
    if np.any(zero_error):
        axes[1].scatter(
            avg_power[zero_error],
            np.full(np.count_nonzero(zero_error), resolution_floor),
            marker="v",
            s=28,
            alpha=0.7,
            label="Zero observed (half-bit floor)",
        )
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Mean received power across APs (dBm)")
    axes[1].set_ylabel("BER per user")
    axes[1].set_title("Near-far impact")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, which="both", alpha=0.25)

    axes[2].hist(result.per_user_post_sinr_db, bins=20)
    axes[2].set_xlabel("Post-detection SINR (dB)")
    axes[2].set_ylabel("Users")
    axes[2].set_title("Post-detection SINR distribution")
    axes[2].grid(True, alpha=0.25)

    fig.suptitle(
        f"{result.config.users} users · {result.config.receivers} APs · "
        f"{result.config.detector.upper()} · BER={result.aggregate_ber:.3g}"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
