"""Deterministic indoor layouts for users and distributed receive sites."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Layout:
    user_positions_m: np.ndarray  # (users, 2)
    receiver_positions_m: np.ndarray  # (receivers, 2)


def make_hall_layout(
    users: int,
    receivers: int,
    width_m: float,
    depth_m: float,
    rng: np.random.Generator,
) -> Layout:
    """Place users uniformly in a rectangular hall and APs on a distributed grid.

    Four receivers are placed at the quarter points of a 2x2 grid. Other receiver
    counts are placed on a near-uniform grid spanning the hall.
    """
    margin_x = min(1.0, width_m * 0.05)
    margin_y = min(1.0, depth_m * 0.05)
    users_xy = np.column_stack(
        (
            rng.uniform(margin_x, width_m - margin_x, users),
            rng.uniform(margin_y, depth_m - margin_y, users),
        )
    )

    if receivers == 1:
        rx_xy = np.array([[width_m / 2.0, depth_m / 2.0]], dtype=float)
    else:
        cols = int(np.ceil(np.sqrt(receivers * width_m / depth_m)))
        rows = int(np.ceil(receivers / cols))
        xs = np.linspace(width_m * 0.18, width_m * 0.82, cols)
        ys = np.linspace(depth_m * 0.18, depth_m * 0.82, rows)
        grid = [(x, y) for y in ys for x in xs]
        # For a 4-site hall, use a balanced 2x2 layout.
        rx_xy = np.asarray(grid[:receivers], dtype=float)

    return Layout(user_positions_m=users_xy, receiver_positions_m=rx_xy)
