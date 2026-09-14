"""Shared generalized Richardson extrapolation for convergence plots."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import numpy as np


def _minimize_bounded(objective, lower: float, upper: float) -> float:
    """Minimize a scalar function using a grid bracket and golden search."""
    grid = np.linspace(lower, upper, 257)
    objective_values = np.asarray([objective(value) for value in grid])
    best = int(np.argmin(objective_values))
    if best == 0 or best == grid.size - 1:
        return float(grid[best])

    left = float(grid[best - 1])
    right = float(grid[best + 1])
    inverse_phi = (np.sqrt(5.0) - 1.0) / 2.0
    x1 = right - inverse_phi * (right - left)
    x2 = left + inverse_phi * (right - left)
    f1 = objective(x1)
    f2 = objective(x2)

    for _ in range(80):
        if f1 <= f2:
            right, x2, f2 = x2, x1, f1
            x1 = right - inverse_phi * (right - left)
            f1 = objective(x1)
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left + inverse_phi * (right - left)
            f2 = objective(x2)

    return float(0.5 * (left + right))


def richardson_reference_errors(
    cases: list[dict],
    observation_key: Callable[[dict], object],
    *,
    value_name: str = "y",
    p_bounds: tuple[float, float] = (0.001, 6.0),
    residual_scaling: str = "relative",
) -> dict:
    """Fit ``f_k(h) = f_inf,k + C_k h**p`` and return errors to ``f_inf,k``.

    The convergence order ``p`` is shared by all physical observation keys;
    each key has its own extrapolated limit and coefficient. Only observation
    keys represented at every supplied mesh level enter the fit.
    """
    if residual_scaling not in {"relative", "absolute"}:
        raise ValueError(
            "residual_scaling must be either 'relative' or 'absolute'."
        )

    mesh_sizes = sorted({float(case["h"]) for case in cases})
    if len(mesh_sizes) < 3:
        raise RuntimeError("Richardson extrapolation requires at least three mesh levels.")

    samples = defaultdict(lambda: defaultdict(list))
    for case in cases:
        h = float(case["h"])
        for observation in case["observations"]:
            value = float(observation[value_name])
            if np.isfinite(value):
                samples[observation_key(observation)][h].append(value)

    complete_series = {}
    required_sizes = set(mesh_sizes)
    for key, values_by_h in samples.items():
        if set(values_by_h) != required_sizes:
            continue
        h = np.asarray(mesh_sizes, dtype=float)
        values = np.asarray(
            [np.mean(values_by_h[h_value]) for h_value in mesh_sizes],
            dtype=float,
        )
        if np.all(np.isfinite(values)):
            complete_series[key] = (h, values)

    if not complete_series:
        raise RuntimeError(
            "No physical observation is available at every mesh level for "
            "Richardson extrapolation."
        )

    def solve_series(h: np.ndarray, values: np.ndarray, order: float):
        matrix = np.column_stack((np.ones_like(h), h**order))
        coefficients, _, _, _ = np.linalg.lstsq(matrix, values, rcond=None)
        return float(coefficients[0]), float(coefficients[1]), matrix @ coefficients

    def objective(order: float) -> float:
        residual_sum = 0.0
        for h, values in complete_series.values():
            _, _, predicted = solve_series(h, values, order)
            residual = values - predicted
            if residual_scaling == "relative":
                residual = residual / np.maximum(np.abs(values), 1e-12)
            residual_sum += float(np.sum(residual**2))
        return residual_sum

    order = _minimize_bounded(objective, *p_bounds)
    relative_errors_by_h = defaultdict(list)
    absolute_errors_by_h = defaultdict(list)
    fitted_series = []

    for key, (h, values) in complete_series.items():
        limit, coefficient, predicted = solve_series(h, values, order)
        if not np.isfinite(limit) or limit <= 1e-12:
            continue

        absolute_errors = np.abs(values - limit)
        relative_errors = absolute_errors / abs(limit)
        for h_value, absolute_error, relative_error in zip(
            h, absolute_errors, relative_errors
        ):
            absolute_errors_by_h[float(h_value)].append(float(absolute_error))
            relative_errors_by_h[float(h_value)].append(float(relative_error))

        fitted_series.append(
            {
                "key": key,
                "limit": limit,
                "coefficient": coefficient,
                "order": order,
                "h": h,
                "values": values,
                "predicted": predicted,
            }
        )

    if not fitted_series:
        raise RuntimeError("No positive finite Richardson limits were obtained.")

    return {
        "order": order,
        "number_series": len(fitted_series),
        "relative_errors_by_h": relative_errors_by_h,
        "absolute_errors_by_h": absolute_errors_by_h,
        "fitted_series": fitted_series,
    }
