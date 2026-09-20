#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Throat-length convergence of the measured bubble resistance impact.

For each observation, the empty-throat resistance at the corresponding
throat length is removed from the measured bubbly-throat resistance:

    Delta R_b = 1/c_b - 1/c_a(L).

Hydraulic resistances are additive, so this subtraction removes the known
length-dependent resistance of the empty throat without introducing an
equivalent excess length or fitting a model. Convergence errors are evaluated
directly at bubble radii shared with the longest-throat reference case.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    NullFormatter,
)


# ============================================================
# Configuration
# ============================================================

RUN = "P20"
G_FIXED = 0
P_LIST = [-25, 25, -50, 50]

RUN_CASES = [
    {
        "name": "short",
        "mesh_quality": "pill2shortfiner25_quart",
        "throat_length_um": 100.0,
        "color": "C1",
    },
    {
        "name": "normal",
        "mesh_quality": "pill2normalfiner25_quart",
        "throat_length_um": 200.0,
        "color": "C2",
    },
    {
        "name": "long",
        "mesh_quality": "pill2longfiner25_quart",
        "throat_length_um": 300.0,
        "color": "C0",
    },
]

MUW = 4.656e-4
FILM_THICKNESS_FACTOR = 0.99
RESISTANCE_SCALE = 1e12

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

OUTPUT_PATH = PLOT_DIR / "model_conductance_length.png"

CONVERGENCE_CSV = (
    DATA_DIR / "P20_conductance_length_convergence.csv"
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
                resistance_impact = (
                    1.0 / abs(numerical_conductance)
                    - 1.0 / analytical_conductance
                )

                if not (
                    np.isfinite(x)
                    and np.isfinite(conductance_ratio)
                    and np.isfinite(resistance_impact)
                    and x > 0.0
                    and 0.0 < conductance_ratio < 1.0
                    and resistance_impact > 0.0
                ):
                    continue

                observations.append(
                    {
                        "radius_um": radius_um,
                        "pressure": pressure,
                        "x": float(x),
                        "conductance": abs(float(numerical_conductance)),
                        "empty_conductance": float(analytical_conductance),
                        "conductance_ratio": float(conductance_ratio),
                        "resistance_impact": float(resistance_impact),
                    }
                )

    return observations


# ============================================================
# Longest-throat reference error
# ============================================================

def convergence_errors(cases: list[dict]) -> list[dict]:
    reference_case = max(cases, key=lambda item: item["throat_length_um"])
    reference_length = float(reference_case["throat_length_um"])

    def mean_impact_by_radius(case: dict) -> dict[int, float]:
        samples = {}
        for observation in case["observations"]:
            samples.setdefault(observation["radius_um"], []).append(
                observation["resistance_impact"]
            )
        return {
            radius_um: float(np.mean(values))
            for radius_um, values in samples.items()
        }

    reference_values = mean_impact_by_radius(reference_case)

    output = []
    for case in cases:
        measured_values = mean_impact_by_radius(case)
        matched_radii = sorted(
            set(measured_values) & set(reference_values)
        )
        if not matched_radii:
            continue

        current = np.asarray(
            [measured_values[radius] for radius in matched_radii],
            dtype=float,
        )
        reference = np.asarray(
            [reference_values[radius] for radius in matched_radii],
            dtype=float,
        )
        valid = (
            np.isfinite(current)
            & np.isfinite(reference)
            & (reference > 0.0)
        )
        if not np.any(valid):
            continue

        absolute_errors = np.abs(current[valid] - reference[valid])
        relative_errors = absolute_errors / reference[valid]
        output.append(
            {
                **case,
                "reference_length_um": reference_length,
                "matched_radii_um": ";".join(
                    str(radius)
                    for radius, is_valid in zip(matched_radii, valid)
                    if is_valid
                ),
                "number_matched_radii": int(relative_errors.size),
                "mean_relative_error": float(np.mean(relative_errors)),
                "rms_relative_error": float(
                    np.sqrt(np.mean(relative_errors**2))
                ),
                "max_relative_error": float(np.max(relative_errors)),
                "mean_absolute_resistance_error": float(
                    np.mean(absolute_errors)
                ),
            }
        )

    return output


def write_convergence_csv(rows: list[dict]) -> None:
    fieldnames = [
        "mesh_name",
        "mesh_quality",
        "throat_length_um",
        "reference_length_um",
        "matched_radii_um",
        "number_matched_radii",
        "mean_relative_error",
        "rms_relative_error",
        "max_relative_error",
        "mean_absolute_resistance_error",
    ]
    with CONVERGENCE_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "mesh_name": row["name"],
                    "mesh_quality": row["mesh_quality"],
                    "throat_length_um": row["throat_length_um"],
                    "reference_length_um": row["reference_length_um"],
                    "matched_radii_um": row["matched_radii_um"],
                    "number_matched_radii": row["number_matched_radii"],
                    "mean_relative_error": row["mean_relative_error"],
                    "rms_relative_error": row["rms_relative_error"],
                    "max_relative_error": row["max_relative_error"],
                    "mean_absolute_resistance_error":
                        row["mean_absolute_resistance_error"],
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
            observation["resistance_impact"] / RESISTANCE_SCALE,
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
    print("Bubble-induced hydraulic-resistance throat-length convergence")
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
            f"{case['name']:12s} L={case['throat_length_um']:5.0f} um  "
            f"N={len(case['observations']):3d}  P={pressures}"
        )
        cases.append(case)

    if len(cases) < 2:
        raise RuntimeError("At least two throat lengths are required.")

    convergence_rows = convergence_errors(cases)
    if len(convergence_rows) < 3:
        raise RuntimeError("At least three convergence rows are required.")

    print()
    print("=" * 110)
    print(
        "Measured bubble-resistance error relative to the longest throat "
        f"(L={max(case['throat_length_um'] for case in cases):g} um)"
    )
    print("=" * 110)
    for row in sorted(
        convergence_rows,
        key=lambda item: item["throat_length_um"],
    ):
        print(
            f"{row['name']:12s} L={row['throat_length_um']:5.0f} um  "
            f"N_match={row['number_matched_radii']:3d}  "
            f"mean={100.0 * row['mean_relative_error']:8.4f}%  "
            f"RMS={100.0 * row['rms_relative_error']:8.4f}%  "
            f"max={100.0 * row['max_relative_error']:8.4f}%"
        )

    write_convergence_csv(convergence_rows)

    fig, ax = plt.subplots(figsize=(4.8, 6))
    ax_conv = ax.inset_axes([0.50, 0.15, 0.48, 0.40])

    for case in sorted(cases, key=lambda item: item["throat_length_um"]):
        draw_observations(ax, case)

    ax.set_xlabel(
        r"Relative bubble length $l_{b,ij}^{*}$ [-]",
        fontsize=14,
    )
    ax.set_ylabel(
        r"Bubble resistance impact $\left(c_{b,ij}^{-1}-c_{a,ij}^{-1}\right)$ "
        r"[$10^{12}\,\mathrm{Pa\,s\,m^{-3}}$]",
        fontsize=14,
    )
    ax.set_xlim(0.28, 2.8)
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
            label=rf"${case['throat_length_um']:.0f}$",
        )
        for case in RUN_CASES
        if any(item["name"] == case["name"] for item in cases)
    ]
    mesh_legend = ax.legend(
        handles=mesh_handles,
        title="$l_{ij}\,[\mu\mathrm{m}]$",
        loc="lower right",
        bbox_to_anchor=(0.98, 0.60),
        borderaxespad=0.0,
        fontsize=13,
        title_fontsize=13,
    )
    mesh_legend._legend_box.align = "left"
    ax.add_artist(mesh_legend)

    valid_rows = sorted(convergence_rows, key=lambda item: item["throat_length_um"])
    for row in valid_rows:
        ax_conv.scatter(
            row["throat_length_um"],
            100.0 * row["rms_relative_error"],
            s=SCATTER_SIZE,
            marker="o",
            color=row["color"],
            edgecolor="white",
            linewidths=MARKER_LINEWIDTH,
            zorder=2,
        )

    ax_conv.set_xlabel(r"$l_{ij}$ [$\mu\mathrm{m}$]", fontsize=13)
    ax_conv.set_ylabel(
        r"$E_{\mathrm{RMS},\,l_{\mathrm{ref}}}$ [%]",
        fontsize=13,
    )
    ax_conv.tick_params(axis="both", which="major", labelsize=13)

    h_ticks = sorted({float(row["throat_length_um"]) for row in convergence_rows})
    ax_conv.xaxis.set_major_locator(FixedLocator(h_ticks))
    ax_conv.xaxis.set_major_formatter(
        FuncFormatter(lambda value, position: f"{value:.0f}")
    )
    ax_conv.xaxis.set_minor_formatter(NullFormatter())

    error_values = 100.0 * np.asarray([row["rms_relative_error"] for row in valid_rows])
    maximum_error = float(np.max(error_values))
    ax_conv.set_xlim(
        min(h_ticks) - 15.0,
        max(h_ticks) + 15.0,
    )
    ax_conv.set_ylim(
        -0.05 * maximum_error,
        1.15 * maximum_error,
    )

    y_ticks = MaxNLocator(nbins=4).tick_values(
        0.0,
        maximum_error,
    )
    y_ticks = y_ticks[
        (y_ticks >= 0.0)
        & (y_ticks <= 1.15 * maximum_error)
    ]
    ax_conv.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax_conv.yaxis.set_major_formatter(
        FuncFormatter(lambda value, position: f"{value:.2g}")
    )
    ax_conv.yaxis.set_minor_formatter(NullFormatter())

    ax_conv.grid(
        True,
        linewidth=0.5,
        alpha=0.5,
        color="0.75",
        which="major",
    )
    ax_conv.grid(False, which="minor", axis="both")
    ax_conv.text(
        0.04, 0.04,
        rf"$l_\mathrm{{ref}}={{{max(h_ticks):g}}}\,\mu\mathrm{{m}}$",
        transform=ax_conv.transAxes,
        fontsize=13,
        verticalalignment="bottom",
        horizontalalignment="left",
    )

    fig.subplots_adjust(
        left=0.19,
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
