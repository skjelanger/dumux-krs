#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Mesh convergence of the normalized throat conductance.

For every mesh level, the plotted quantity is the same as in
``plot_fit_conductance.py``:

    c_b / c_a = abs(c_numerical / c_single_phase).

Matched raw observations are extrapolated with
``f(h) = f_inf + C h**p``. The RMS errors are measured relative to the
Richardson-extrapolated ``h -> 0`` values and fitted with ``E(h) = C h**p``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from richardson_extrapolation import richardson_reference_errors


# ============================================================
# Configuration
# ============================================================

RUN = "P20"
G_FIXED = 0
P_LIST = [-25, 25, -50, 50]

RUN_CASES = [
    {
        "name": "coarsest",
        "mesh_quality": "pill2normalcoarsest25_quart",
        "h": 2.4,
        "color": "C5",
    },
    {
        "name": "coarser",
        "mesh_quality": "pill2normalcoarser25_quart",
        "h": 2.0,
        "color": "C4",
    },
    {
        "name": "coarse",
        "mesh_quality": "pill2normalcoarse25_quart",
        "h": 1.6,
        "color": "C2",
    },
    {
        "name": "normalokay",
        "mesh_quality": "pill2normalokay25_quart",
        "h": 1.4,
        "color": "C1",
    },
    {
        "name": "normal",
        "mesh_quality": "pill2normalnormal25_quart",
        "h": 1.2,
        "color": "C0",
    },
    {
        "name": "fine",
        "mesh_quality": "pill2normalfine25_quart",
        "h": 1.0,
        "color": "C6",
    },
    {
        "name": "finer",
        "mesh_quality": "pill2normalfiner25_quart",
        "h": 0.8,
        "color": "C3",
    },
]

MUW = 4.656e-4
FILM_THICKNESS_FACTOR = 0.99

SCATTER_SIZE = 80
MARKER_LINEWIDTH = 0.6

# ============================================================
# Paths
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DATA_DIR = (APP_DIR / "data").resolve()
MESH_BASE_DIR = (APP_DIR / "mesh").resolve()
PLOT_DIR = (APP_DIR / "plots").resolve()

OUTPUT_PATH = PLOT_DIR / "model_conductance_convergence.png"

CONVERGENCE_CSV = (
    DATA_DIR / "P20_conductance_mesh_convergence.csv"
)


# ============================================================
# Input and geometry helpers
# ============================================================

def ptag(pressure: int) -> str:
    return f"n{abs(pressure)}" if pressure < 0 else f"{pressure}"


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "25" in mesh_quality:
        return 25.0
    if "40" in mesh_quality:
        return 40.0
    if "50" in mesh_quality:
        return 50.0
    raise RuntimeError(f"Throat radius not found for {mesh_quality}")


def throat_length_um_for_mesh(mesh_quality: str) -> float:
    if "short" in mesh_quality:
        return 100.0
    if "long" in mesh_quality:
        return 300.0
    return 200.0


def load_mesh_lengths(mesh_quality: str) -> dict[int, float]:
    path = (
        MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv"
    )
    if not path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {path}")

    lengths = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                radius_um = int(round(float(row["R_um"])))
                lengths[radius_um] = float(row["bubble_length_um"])
            except (KeyError, TypeError, ValueError):
                continue

    if not lengths:
        raise RuntimeError(f"No bubble lengths found in: {path}")
    return lengths


def throat_conductance(
    throat_half_width_um: float,
    throat_length_um: float,
) -> float:
    throat_length_m = throat_length_um * 1e-6
    throat_half_width_m = throat_half_width_um * 1e-6
    throat_area_m2 = (2.0 * throat_half_width_m) ** 2
    return (
        0.5623
        * throat_area_m2**2
        / (16.0 * throat_length_m * MUW)
    )


def find_result_csv(
    mesh_quality: str,
    pressure: int,
) -> Path:
    pattern = (
        f"run{RUN}*{mesh_quality}*/"
        f"result_{mesh_quality}_{G_FIXED}G_{ptag(pressure)}Pa.csv"
    )
    matches = sorted(DATA_DIR.glob(pattern))
    if matches:
        return matches[0].resolve()

    return (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G_FIXED}G_{ptag(pressure)}Pa.csv"
    ).resolve()


def load_observations(case: dict) -> list[dict]:
    mesh_quality = case["mesh_quality"]
    lengths = load_mesh_lengths(mesh_quality)
    throat_radius_um = throat_xy_um_for_mesh(mesh_quality)
    throat_length_um = throat_length_um_for_mesh(mesh_quality)
    analytical_conductance = throat_conductance(
        throat_radius_um,
        throat_length_um,
    )

    observations = []
    for pressure in P_LIST:
        path = find_result_csv(mesh_quality, pressure)
        if not path.exists():
            continue

        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("returncode") not in ("0", 0, None, ""):
                    continue

                try:
                    row_gravity = float(row.get("gForce", G_FIXED))
                    row_pressure = float(row.get("drivingPressure", pressure))
                    radius_um = int(round(float(row["radius_um"])))
                    numerical_conductance = float(row["conductance"])
                except (KeyError, TypeError, ValueError):
                    continue

                if (
                    not np.isclose(row_gravity, G_FIXED)
                    or not np.isclose(row_pressure, pressure)
                    or radius_um not in lengths
                ):
                    continue

                x = (
                    0.5
                    * lengths[radius_um]
                    / (throat_radius_um * FILM_THICKNESS_FACTOR)
                )
                conductance_ratio = abs(
                    numerical_conductance / analytical_conductance
                )

                # Match the validity conditions used for the conductance fit.
                if not (
                    np.isfinite(x)
                    and np.isfinite(conductance_ratio)
                    and x > 0.0
                    and 0.0 < conductance_ratio < 1.0
                ):
                    continue

                observations.append(
                    {
                        "radius_um": radius_um,
                        "pressure": pressure,
                        "x": float(x),
                        "y": float(conductance_ratio),
                    }
                )

    return observations


# ============================================================
# Richardson-extrapolated reference error
# ============================================================

def observation_key(observation: dict) -> int:
    # Conductance is assumed pressure-independent in the linear regime,
    # matching the treatment in the existing convergence scripts.
    return observation["radius_um"]


def convergence_errors(cases: list[dict]) -> tuple[list[dict], dict]:
    # Every value is the same bounded, dimensionless conductance ratio.
    # Absolute residuals therefore give each observation its natural weight;
    # relative weighting would over-emphasize the smallest conductances and
    # can drive the nonlinear Richardson order to the singular p -> 0 limit.
    richardson = richardson_reference_errors(
        cases,
        observation_key,
        residual_scaling="absolute",
    )
    relative_errors_by_h = richardson["relative_errors_by_h"]
    absolute_errors_by_h = richardson["absolute_errors_by_h"]

    output = []
    for case in cases:
        h = float(case["h"])
        relative_errors = relative_errors_by_h.get(h, [])
        absolute_errors = absolute_errors_by_h.get(h, [])

        if not relative_errors:
            continue

        relative_errors = np.asarray(relative_errors, dtype=float)
        absolute_errors = np.asarray(absolute_errors, dtype=float)
        output.append(
            {
                **case,
                "richardson_order": richardson["order"],
                "number_extrapolated_series": richardson["number_series"],
                "number_observations": int(relative_errors.size),
                "mean_relative_error": float(np.mean(relative_errors)),
                "rms_relative_error": float(
                    np.sqrt(np.mean(relative_errors**2))
                ),
                "max_relative_error": float(np.max(relative_errors)),
                "mean_absolute_error": float(np.mean(absolute_errors)),
            }
        )

    return output, richardson


def write_convergence_csv(rows: list[dict]) -> None:
    fieldnames = [
        "mesh_name",
        "mesh_quality",
        "h_um",
        "richardson_order",
        "number_extrapolated_series",
        "number_observations",
        "mean_relative_error",
        "rms_relative_error",
        "max_relative_error",
        "mean_absolute_error",
    ]
    with CONVERGENCE_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "mesh_name": row["name"],
                    "mesh_quality": row["mesh_quality"],
                    "h_um": row["h"],
                    "richardson_order": row["richardson_order"],
                    "number_extrapolated_series": row["number_extrapolated_series"],
                    "number_observations": row["number_observations"],
                    "mean_relative_error": row["mean_relative_error"],
                    "rms_relative_error": row["rms_relative_error"],
                    "max_relative_error": row["max_relative_error"],
                    "mean_absolute_error": row["mean_absolute_error"],
                }
            )
    print(f"Convergence CSV written to: {CONVERGENCE_CSV}")


# ============================================================
# Plotting
# ============================================================

def draw_observations(axis, case: dict) -> None:
    for observation in case["observations"]:
        axis.scatter(
            observation["x"],
            observation["y"],
            s=SCATTER_SIZE,
            marker="o",
            color=case["color"],
            edgecolor="white",
            linewidths=MARKER_LINEWIDTH,
            zorder=2,
        )


def main() -> None:
    print()
    print("=" * 110)
    print("Throat-conductance mesh convergence")
    print("=" * 110)

    cases = []
    for configured_case in RUN_CASES:
        case = dict(configured_case)
        case["observations"] = load_observations(case)
        if not case["observations"]:
            print(
                f"WARNING: no valid observations for "
                f"{case['name']} ({case['mesh_quality']})"
            )
            continue

        pressures = sorted(
            {item["pressure"] for item in case["observations"]}
        )
        print(
            f"{case['name']:12s} h={case['h']:4.1f} um  "
            f"N={len(case['observations']):3d}  P={pressures}"
        )
        cases.append(case)

    if len(cases) < 2:
        raise RuntimeError("At least two mesh levels are required.")

    convergence_rows, richardson = convergence_errors(cases)
    if len(convergence_rows) < 3:
        raise RuntimeError("At least three convergence rows are required.")

    print()
    print("=" * 110)
    print(
        "Raw-conductance error relative to the Richardson-extrapolated "
        "h -> 0 solution"
    )
    print("=" * 110)
    print(
        f"Common Richardson order: p={richardson['order']:.4f} "
        f"from {richardson['number_series']} matched physical cases"
    )
    for row in sorted(
        convergence_rows,
        key=lambda item: item["h"],
        reverse=True,
    ):
        print(
            f"{row['name']:12s} h={row['h']:4.1f} um  "
            f"N={row['number_observations']:3d}  "
            f"mean={100.0 * row['mean_relative_error']:8.4f}%  "
            f"RMS={100.0 * row['rms_relative_error']:8.4f}%  "
            f"max={100.0 * row['max_relative_error']:8.4f}%"
        )

    write_convergence_csv(convergence_rows)

    fig, ax = plt.subplots(figsize=(4.8, 6))
    ax_conv = ax.inset_axes([0.50, 0.58, 0.48, 0.40])

    for case in sorted(cases, key=lambda item: item["h"], reverse=True):
        draw_observations(ax, case)

    ax.set_xlabel(
        r"Relative bubble length $l_{b,ij}^{*}$ [-]",
        fontsize=14,
    )
    ax.set_ylabel(
        r"Relative throat conductance $c_{b,ij}/c_{a,ij}$ [-]",
        fontsize=14,
    )
    ax.set_xlim(0.28, 2.8)
    ax.set_ylim(5e-2, 1.2)
    ax.set_yscale("log")
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.tick_params(axis="both", which="minor", labelsize=13)
    ax.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")

    mesh_handles = [
        Line2D(
            [0],
            [0],
            color=case["color"],
            linestyle="None",
            marker="o",
            markerfacecolor=case["color"],
            markeredgecolor="white",
            markeredgewidth=MARKER_LINEWIDTH,
            markersize=9,
            label=rf"${case['h']:.1f}$",
        )
        for case in RUN_CASES
        if any(item["name"] == case["name"] for item in cases)
    ]
    mesh_legend = ax.legend(
        handles=mesh_handles,
        title="$h\,[\mu\mathrm{m}]$",
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        borderaxespad=0.0,
        fontsize=13,
        title_fontsize=13,
    )
    mesh_legend._legend_box.align = "left"
    ax.add_artist(mesh_legend)

    valid_rows = [
        row
        for row in convergence_rows
        if (
            np.isfinite(row["h"])
            and np.isfinite(row["rms_relative_error"])
            and row["rms_relative_error"] > 0.0
        )
    ]
    valid_rows.sort(key=lambda item: item["h"])
    if len(valid_rows) < 2:
        raise RuntimeError(
            "At least two nonzero Richardson-reference errors are required."
        )

    h_values = np.asarray([row["h"] for row in valid_rows], dtype=float)
    error_values = 100.0 * np.asarray(
        [row["rms_relative_error"] for row in valid_rows],
        dtype=float,
    )

    error_order, log_error_coefficient = np.polyfit(
        np.log(h_values),
        np.log(error_values),
        1,
    )
    error_coefficient = float(np.exp(log_error_coefficient))
    h_fit = np.logspace(
        np.log10(float(np.min(h_values))),
        np.log10(float(np.max(h_values))),
        300,
    )
    error_fit = error_coefficient * h_fit**error_order

    ax_conv.plot(
        h_fit,
        error_fit,
        color="0.35",
        linestyle="--",
        linewidth=1.3,
        zorder=1,
    )
    for row in valid_rows:
        ax_conv.scatter(
            row["h"],
            100.0 * row["rms_relative_error"],
            s=SCATTER_SIZE,
            marker="o",
            color=row["color"],
            edgecolor="white",
            linewidths=MARKER_LINEWIDTH,
            zorder=2,
        )

    ax_conv.set_xscale("log")
    ax_conv.set_yscale("log")
    ax_conv.set_xlabel(r"$h$ [$\mu\mathrm{m}$]", fontsize=13)
    ax_conv.set_ylabel(
        r"$E_{\mathrm{RMS},\,h\to0}$ [%]",
        fontsize=13,
    )
 
    # --------------------------------------------------------
    # Dynamic inset limits
    # --------------------------------------------------------

    x_ticks = [
        0.8,
        1.2,
        1.6,
        2.0,
        2.4,
    ]

    ax_conv.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax_conv.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))

    # Never show scientific notation on minor log ticks.
    ax_conv.xaxis.set_minor_formatter(NullFormatter())
    ax_conv.set_xlim(0.7, 2.5)
    minimum_error = min(
        float(np.min(error_values)),
        float(np.min(error_fit)),
    )
    maximum_error = max(
        float(np.max(error_values)),
        float(np.max(error_fit)),
    )
    ax_conv.set_ylim(
        minimum_error / 1.25,
        maximum_error * 1.25,
    )

    y_ticks = np.geomspace(
        minimum_error,
        maximum_error,
        5,
    )
    ax_conv.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax_conv.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{y:.2g}"))

    # Remove labels such as 1.8 x 10^-1 etc.
    ax_conv.yaxis.set_minor_formatter(NullFormatter())

    # --------------------------------------------------------
    # Inset grid
    # --------------------------------------------------------

    ax_conv.grid(
        True,
        linewidth=0.5,
        alpha=0.5,
        color="0.75",
        which="major",
    )
    ax_conv.grid(
        False,
        which="minor",
        axis="both",
    )

    ax_conv.text(
        0.04,
        0.98,
        (
            # rf"Fit: $E \propto h^{{{error_order:.1f}}}$"
            # "\n"
            rf"$p={richardson['order']:.1f}$"
        ),
        transform=ax_conv.transAxes,
        fontsize=13,
        verticalalignment="top",
        horizontalalignment="left",
    )

    fig.subplots_adjust(
        left=0.18,
        right=0.97,
        bottom=0.11,
        top=0.97,
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300)
    print(f"Plot written to: {OUTPUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
