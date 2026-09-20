#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare closure data directly with its two analytical endpoint limits.

Only observations in the endpoint regions are plotted:

* ``l_b* < 0.5``: deviation from the Faxen small-bubble limit.
* ``l_b* > 1.0``: deviation from the corner-flow plateau.

Both the normalnormal and normalfiner datasets are included. Their throat
geometries are pooled visually: colour identifies the dataset family, while
marker shape identifies pressure or buoyancy forcing. The observations use
the same normalizations as ``plot_fit_double.py``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


# ============================================================
# Configuration
# ============================================================

PRESSURE_RUN = "P20"
GRAVITY_RUN = "G21"

MESH_CASES = [
    {
        "mesh_quality": "pill2normalnormal25_quart",
        "dataset": "Normal",
        "color": "C1",
    },
    {
        "mesh_quality": "pill2normalfiner25_quart",
        "dataset": "Finer",
        "color": "C0",
    },
    {
        "mesh_quality": "pill2normalnormal40_quart",
        "dataset": "Normal",
        "color": "C1",
    },
    {
        "mesh_quality": "pill2normalfiner40_quart",
        "dataset": "Finer",
        "color": "C0",
    },
]

THROAT_LENGTH_UM = 200.0
LOW_X_MAX = 0.5
HIGH_X_MIN = 1.0

DENSITY_DIFFERENCE = 983.19 - 1.156
GRAVITY = 9.81
PATZEK_KG = 0.5623 / 16.0

FILM = 0.01
FAXEN_INTERCEPT = 2.09626
FAXEN_CURVATURE = 1.0 / (24.0 * PATZEK_KG)
CORNER_VELOCITY_RATIO = 0.428
MIN_CLEARANCE = 0.05

SCATTER_SIZE = 80
MARKER_LINEWIDTH = 0.6


# ============================================================
# Paths
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DATA_DIR = APP_DIR / "data"
MESH_BASE_DIR = APP_DIR / "mesh"
PLOT_DIR = APP_DIR / "plots"
OUTPUT_PATH = PLOT_DIR / "model_analytical_limit_deviation.png"


# ============================================================
# Data loading
# ============================================================

def throat_radius_um(mesh_quality: str) -> float:
    if "25" in mesh_quality:
        return 25.0
    if "40" in mesh_quality:
        return 40.0
    raise RuntimeError(f"Throat radius not found for {mesh_quality}")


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


def load_pressure_corrections() -> dict[tuple[str, int, int], float]:
    path = DATA_DIR / f"pressure_correction_summary_run{GRAVITY_RUN}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Pressure-correction summary not found: {path}")

    corrections = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                key = (
                    row["mesh_quality"],
                    int(round(float(row["gravity"]))),
                    int(round(float(row["radius_um"]))),
                )
                corrections[key] = float(row["pressureCorrection"])
            except (KeyError, TypeError, ValueError):
                continue
    return corrections


def valid_result_rows(path: Path):
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("returncode") not in ("0", 0, None, ""):
                continue
            yield row


def dimensionless_position(
    radius_um: int,
    lengths: dict[int, float],
    throat_radius: float,
) -> float | None:
    bubble_length_um = lengths.get(radius_um)
    if bubble_length_um is None:
        return None
    return 0.5 * bubble_length_um / (throat_radius * (1.0 - FILM))


def valid_observation(x: float, value: float, clearance: float) -> bool:
    return (
        np.isfinite(x)
        and np.isfinite(value)
        and x > 0.0
        and value > 0.0
        and clearance >= MIN_CLEARANCE
    )


def load_pressure_observations(
    mesh_quality: str,
    lengths: dict[int, float],
) -> list[dict]:
    directory = DATA_DIR / f"run{PRESSURE_RUN}_{mesh_quality}"
    radius = throat_radius_um(mesh_quality)
    area_m2 = (2.0 * radius * 1e-6) ** 2
    observations = []

    for path in sorted(directory.glob(f"result_{mesh_quality}_0G_*Pa.csv")):
        for row in valid_result_rows(path):
            try:
                force = int(round(float(row["drivingPressure"])))
                bubble_radius_um = int(round(float(row["radius_um"])))
                bubble_velocity = float(row["bubbleVelocity"])
                water_flux = float(row["waterFlux"])
            except (KeyError, TypeError, ValueError):
                continue

            x = dimensionless_position(bubble_radius_um, lengths, radius)
            if x is None:
                continue
            clearance = (
                THROAT_LENGTH_UM - lengths[bubble_radius_um]
            ) / (2.0 * radius)
            liquid_velocity = water_flux / area_m2
            value = abs(bubble_velocity / liquid_velocity)

            if valid_observation(x, value, clearance):
                observations.append(
                    {
                        "kind": "pressure",
                        "mesh_quality": mesh_quality,
                        "force": force,
                        "x": float(x),
                        "y": float(value),
                    }
                )

    return observations


def load_gravity_observations(
    mesh_quality: str,
    lengths: dict[int, float],
    corrections: dict[tuple[str, int, int], float],
) -> list[dict]:
    directory = DATA_DIR / f"run{GRAVITY_RUN}_{mesh_quality}"
    radius = throat_radius_um(mesh_quality)
    area_m2 = (2.0 * radius * 1e-6) ** 2
    observations = []

    for path in sorted(directory.glob(f"result_{mesh_quality}_*G_0Pa.csv")):
        for row in valid_result_rows(path):
            try:
                force = int(round(float(row["gForce"])))
                bubble_radius_um = int(round(float(row["radius_um"])))
                bubble_volume_m3 = 4.0 * float(row["bubbleVolume"])
                row_correction = row.get("pressureCorrection")
                if row_correction in (None, ""):
                    pressure_correction = corrections[
                        (mesh_quality, force, bubble_radius_um)
                    ]
                else:
                    pressure_correction = float(row_correction)
            except (KeyError, TypeError, ValueError):
                continue

            x = dimensionless_position(bubble_radius_um, lengths, radius)
            if x is None:
                continue
            clearance = (
                THROAT_LENGTH_UM - lengths[bubble_radius_um]
            ) / (2.0 * radius)
            value = (
                abs(pressure_correction / force)
                * area_m2
                / (DENSITY_DIFFERENCE * GRAVITY * bubble_volume_m3)
            )

            if valid_observation(x, value, clearance):
                observations.append(
                    {
                        "kind": "gravity",
                        "mesh_quality": mesh_quality,
                        "force": force,
                        "x": float(x),
                        "y": float(value),
                    }
                )

    return observations


# ============================================================
# Analytical limits and deviations
# ============================================================

def corner_radius(x):
    x = np.asarray(x, dtype=float)
    return np.where(
        x <= 1.0,
        x,
        0.499 + 0.472 * np.maximum(x, 1.0) ** -3.487,
    )


def areas(x):
    x = np.asarray(x, dtype=float)
    wall_films = 4.0 - (2.0 * (1.0 - FILM)) ** 2
    corners = 4.0 * (1.0 - np.pi / 4.0) * corner_radius(x) ** 2
    sphere = np.pi * np.minimum(x, 1.0) ** 2
    spherical = x <= 1.0 - FILM
    return (
        np.where(spherical, sphere, 4.0 - wall_films - corners),
        np.where(spherical, 4.0 - sphere, wall_films + corners),
    )


def corner_flow_limit(k: float = CORNER_VELOCITY_RATIO) -> float:
    bubble_area, liquid_area = (float(area) / 4.0 for area in areas(1e6))
    return 1.0 / (bubble_area + k * liquid_area)


def faxen_limit(x):
    x = np.asarray(x, dtype=float)
    lambda_square = (1.0 - FILM) * x
    return FAXEN_INTERCEPT - FAXEN_CURVATURE * lambda_square**2


def analytical_limit(x: float) -> tuple[str, float] | None:
    if x < LOW_X_MAX:
        return "faxen", float(faxen_limit(x))
    if x > HIGH_X_MIN:
        return "corner", corner_flow_limit()
    return None


def relative_deviation(measured: float, reference: float) -> float:
    return 100.0 * (measured / reference - 1.0)


def marker_for(kind: str) -> str:
    return "o" if kind == "pressure" else "^"


# ============================================================
# Plotting
# ============================================================

def dataset_legend_handles(loaded_datasets: set[str]) -> list[Line2D]:
    unique_datasets = {}
    for case in MESH_CASES:
        unique_datasets.setdefault(
            case["dataset"],
            case["color"],
        )
    return [
        Line2D(
            [0],
            [0],
            color=color,
            linestyle="None",
            marker="s",
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=9,
            label=dataset,
        )
        for dataset, color in unique_datasets.items()
        if dataset in loaded_datasets
    ]


def forcing_legend_handles(observations: list[dict]) -> list[Line2D]:
    kinds = {observation["kind"] for observation in observations}
    handles = []
    if "pressure" in kinds:
        handles.append(
            Line2D(
                [0], [0], color="0.25", linestyle="None", marker="o",
                markeredgecolor="white", markeredgewidth=0.8,
                markersize=9, label="Pressure runs",
            )
        )
    if "gravity" in kinds:
        handles.append(
            Line2D(
                [0], [0], color="0.25", linestyle="None", marker="^",
                markeredgecolor="white", markeredgewidth=0.8,
                markersize=9, label="Buoyancy runs",
            )
        )
    return handles


def main() -> None:
    corrections = load_pressure_corrections()
    style_by_mesh = {
        case["mesh_quality"]: case
        for case in MESH_CASES
    }
    observations = []
    loaded_datasets = set()

    print()
    print("=" * 100)
    print("Deviation from the Faxen and corner-flow analytical limits")
    print("=" * 100)
    print(f"Faxen curvature: {FAXEN_CURVATURE:.8g}")
    print(f"Corner-flow limit: {corner_flow_limit():.8g}")

    for case in MESH_CASES:
        mesh_quality = case["mesh_quality"]
        lengths = load_mesh_lengths(mesh_quality)
        mesh_observations = load_pressure_observations(mesh_quality, lengths)
        mesh_observations.extend(
            load_gravity_observations(mesh_quality, lengths, corrections)
        )

        selected = []
        for observation in mesh_observations:
            limit = analytical_limit(observation["x"])
            if limit is None:
                continue
            region, reference = limit
            selected.append(
                {
                    **observation,
                    "region": region,
                    "reference": reference,
                    "deviation": relative_deviation(
                        observation["y"],
                        reference,
                    ),
                }
            )

        if not selected:
            print(f"No endpoint observations for {mesh_quality}")
            continue

        observations.extend(selected)
        loaded_datasets.add(case["dataset"])

        for region, label in (("faxen", "Faxen"), ("corner", "corner")):
            deviations = np.asarray([
                item["deviation"]
                for item in selected
                if item["region"] == region
            ])
            if deviations.size == 0:
                continue
            print(
                f"{mesh_quality:34s} {label:6s} "
                f"N={deviations.size:2d}  "
                f"mean={np.mean(deviations):7.3f}%  "
                f"mean|.|={np.mean(np.abs(deviations)):7.3f}%  "
                f"max|.|={np.max(np.abs(deviations)):7.3f}%"
            )

    if not observations:
        raise RuntimeError("No observations were available in either endpoint region.")

    fig, (ax_low, ax_high) = plt.subplots(
        1,
        2,
        figsize=(8.8, 4.8),
        sharey=True,
        gridspec_kw={"width_ratios": [1.0, 2.0], "wspace": 0.08},
    )

    for observation in observations:
        axis = ax_low if observation["region"] == "faxen" else ax_high
        style = style_by_mesh[observation["mesh_quality"]]
        axis.scatter(
            observation["x"],
            observation["deviation"],
            s=SCATTER_SIZE,
            marker=marker_for(observation["kind"]),
            color=style["color"],
            edgecolor="white",
            linewidths=MARKER_LINEWIDTH,
            zorder=3,
        )

    for axis in (ax_low, ax_high):
        axis.axhline(0.0, color="0.5", linewidth=1.0, zorder=1)
        axis.grid(
            True,
            linewidth=0.5,
            alpha=0.5,
            color="0.75",
            which="major",
        )
        axis.grid(False, which="minor", axis="both")
        axis.tick_params(axis="both", which="major", labelsize=12)

    low_x = np.asarray([
        item["x"] for item in observations if item["region"] == "faxen"
    ])
    high_x = np.asarray([
        item["x"] for item in observations if item["region"] == "corner"
    ])
    if low_x.size:
        ax_low.set_xlim(max(0.0, float(np.min(low_x)) - 0.03), LOW_X_MAX)
    else:
        ax_low.set_xlim(0.0, LOW_X_MAX)
    ax_low.set_xticks([0.3, 0.4])
    ax_high.set_xlim(HIGH_X_MIN, float(np.max(high_x)) + 0.08)

    deviations = np.abs(np.asarray([
        observation["deviation"]
        for observation in observations
    ]))
    y_limit = max(1.0, 0.5 * np.ceil(2.0 * 1.15 * np.max(deviations)))
    ax_low.set_ylim(-y_limit, y_limit)

    ax_low.set_title(
        rf"Faxén limit ($l_{{b,ij}}^*<{LOW_X_MAX:g}$)",
        fontsize=13,
    )
    ax_high.set_title(
        rf"Corner-flow limit ($l_{{b,ij}}^*>{HIGH_X_MIN:g}$)",
        fontsize=13,
    )
    fig.supxlabel(
        r"Relative bubble length $l_{b,ij}^*$ [-]",
        fontsize=14,
        y=0.02,
    )
    fig.supylabel(
        r"Deviation from analytical limit [%]",
        fontsize=14,
        x=0.02,
    )

    dataset_legend = ax_high.legend(
        handles=dataset_legend_handles(loaded_datasets),
        loc="lower right",
        bbox_to_anchor=(0.59, 0.02),
        borderaxespad=0.0,
        fontsize=11,
        title_fontsize=11,
    )
    dataset_legend._legend_box.align = "left"
    ax_high.add_artist(dataset_legend)

    forcing_legend = ax_high.legend(
        handles=forcing_legend_handles(observations),
        loc="lower right",
        bbox_to_anchor=(0.98, 0.02),
        borderaxespad=0.0,
        fontsize=11,
    )
    forcing_legend._legend_box.align = "left"
    ax_high.add_artist(forcing_legend)

    fig.subplots_adjust(
        left=0.13,
        right=0.97,
        bottom=0.16,
        top=0.90,
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300)
    print(f"Plot written to: {OUTPUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
