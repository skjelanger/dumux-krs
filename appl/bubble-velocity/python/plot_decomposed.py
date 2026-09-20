#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plot selected pressure, gravity, and combined datasets for one mesh.

Color identifies the run, observations are scatter points, and dashed lines
show the current fitted models.  The buoyancy component is the direct Stokes-
normalized fit from ``plot_fit_gvelocity.py``.  The advection
component is obtained from the closure fitted by
``plot_fit_double.py`` as ``U_b,adv = Phi U_w``; the water velocity is supplied
by the conductance fit in ``plot_fit_conductance.py``.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import matplotlib
import numpy as np

if "MPLBACKEND" not in os.environ:
    matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DATA_DIR = (APP_DIR / "data").resolve()
PLOT_DIR = (APP_DIR / "plots").resolve()
MESH = "pill2normalfiner25_quart"
PLOT_G_FORCE = 50.0
PLOT_PRESSURE_PA = -10.0
MESH_SUMMARY_PATH = (
    APP_DIR
    / "mesh"
    / MESH
    / f"mesh_summary_{MESH}.csv"
).resolve()

RUNS = {
    "P": {
        "directory": DATA_DIR / f"runP20_{MESH}",
        "color": "C1",
        "gravity": 0.0,
        "pressure": PLOT_PRESSURE_PA,
    },
    "G": {
        "directory": DATA_DIR / f"runG21_{MESH}",
        "color": "C0",
        "gravity": PLOT_G_FORCE,
        "pressure": 0.0,
    },
    "PG": {
        "directory": DATA_DIR / f"runPG21_{MESH}",
        "color": "C2",
        "gravity": PLOT_G_FORCE,
        "pressure": PLOT_PRESSURE_PA,
    },
}

OUTPUT_PATH = Path(
    os.environ.get(
        "BUBBLE_VELOCITY_DECOMPOSED_OUTPUT",
        PLOT_DIR / "decomposed_results_runs.png",
    )
)

MODEL_LINESTYLE = "--"
MODEL_LINEWIDTH = 1.5
MODEL_ALPHA = 0.95
SCATTER_SIZE = 38

# Fluid properties and geometry used by the current fit scripts.
MU_W = 4.656e-4
DELTA_RHO = 983.19 - 1.156
G_0 = 9.81
FILM_FACTOR = 0.99

# pill2normalfiner25_quart geometry.
THROAT_RADIUS_UM = 25.0
THROAT_LENGTH_UM = 200.0
THROAT_AREA_M2 = (2.0 * THROAT_RADIUS_UM * 1e-6) ** 2

# Direct buoyancy fit from plot_fit_gvelocity.py (STOKES=True).
BUOYANCY_A = 8.10571321
BUOYANCY_N = 1.33346378
BUOYANCY_M = 1.86419463
BUOYANCY_XC = FILM_FACTOR
FILM_AREA = 4.0 - (2.0 * BUOYANCY_XC) ** 2
BOHLIN_SQ = 2.10444
HAPPEL_SQ = 1.903266
BOHLIN_HAPPEL_EQUIV = BOHLIN_SQ / HAPPEL_SQ
WALL_INV = (1.0, 2.10443, 4.42863)
RC_INF = 0.51389196
RC_COEFFICIENT = 0.48602611
RC_EXPONENT = 3.65354073

# Common pressure/gravity closure from plot_fit_double.py.
PATZEK_KG = 0.5623 / 16.0
FAXEN_INTERCEPT = 2.09626
FAXEN_CURVATURE = 1.0 / (24.0 * PATZEK_KG)
PHI_INF = 1.0437849337444292
PHI_C4 = 0.46587984073463723
PHI_CP = 0.5684990356759765
PHI_POWER = 15.554476689696967

# Bubble conductance fit from plot_fit_conductance.py.
CONDUCTANCE_C1 = 0.70813146
CONDUCTANCE_C2 = 0.16002551
CONDUCTANCE_C3 = 0.053870704
CONDUCTANCE_L_INF = 0.29252075
CONDUCTANCE_LAMBDA = 0.20898198


def _successful(row: dict[str, str]) -> bool:
    value = row.get("returncode", "")
    if value in (None, ""):
        return True
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _single_value(values: np.ndarray, name: str, csv_path: Path) -> float:
    unique = np.unique(values)
    if unique.size != 1:
        raise RuntimeError(
            f"Expected one {name} value in {csv_path}, found {unique.tolist()}"
        )
    return float(unique[0])


def load_run(run_name: str) -> dict[str, np.ndarray | float | Path]:
    run_dir = RUNS[run_name]["directory"]
    csv_files = sorted(run_dir.glob("result_*.csv"))
    if not csv_files:
        raise RuntimeError(
            f"No result CSV files found in {run_dir}"
        )

    target_gravity = float(RUNS[run_name]["gravity"])
    target_pressure = float(RUNS[run_name]["pressure"])
    rows: list[dict[str, float]] = []
    matching_paths: set[Path] = set()
    for csv_path in csv_files:
        with csv_path.open(newline="") as handle:
            for raw in csv.DictReader(handle):
                if not _successful(raw):
                    continue
                try:
                    row = {
                        "radius": float(raw["radius_um"]),
                        "velocity": float(raw["bubbleVelocity"]),
                        "flux": float(raw["waterFlux"]),
                        "gravity": float(raw["gForce"]),
                        "pressure": float(raw["drivingPressure"]),
                    }
                except (KeyError, TypeError, ValueError):
                    continue
                if not all(np.isfinite(value) for value in row.values()):
                    continue
                if not np.isclose(row["gravity"], target_gravity):
                    continue
                if not np.isclose(row["pressure"], target_pressure):
                    continue
                rows.append(row)
                matching_paths.add(csv_path)

    if not rows:
        raise RuntimeError(
            f"No usable observations for G={target_gravity:g}, "
            f"P={target_pressure:g} Pa in {run_dir}"
        )
    if len(matching_paths) != 1:
        raise RuntimeError(
            f"Expected one matching result CSV in {run_dir}, found "
            f"{[str(path) for path in sorted(matching_paths)]}"
        )
    csv_path = next(iter(matching_paths))

    rows.sort(key=lambda row: row["radius"])
    radius = np.asarray([row["radius"] for row in rows])
    velocity = np.asarray([row["velocity"] for row in rows])
    flux = np.asarray([row["flux"] for row in rows])
    gravity = np.asarray([row["gravity"] for row in rows])
    pressure = np.asarray([row["pressure"] for row in rows])

    return {
        "radius": radius,
        "velocity": velocity,
        "flux": flux,
        "gravity": _single_value(gravity, "gravity", csv_path),
        "pressure": _single_value(pressure, "pressure", csv_path),
        "path": csv_path,
    }


def load_mesh_lengths() -> tuple[np.ndarray, np.ndarray]:
    """Load the measured bubble lengths used by the current fit scripts."""
    rows = []
    with MESH_SUMMARY_PATH.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                radius = float(row["R_um"])
                length = float(row["bubble_length_um"])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(radius) and np.isfinite(length):
                rows.append((radius, length))

    if not rows:
        raise RuntimeError(f"No usable bubble lengths in {MESH_SUMMARY_PATH}")

    rows.sort()
    return (
        np.asarray([row[0] for row in rows]),
        np.asarray([row[1] for row in rows]),
    )


MESH_RADII_UM, MESH_LENGTHS_UM = load_mesh_lengths()


def bubble_length_from_radius(radius_um: np.ndarray) -> np.ndarray:
    """Interpolate mesh-summary lengths over the available radius range."""
    return np.interp(
        np.asarray(radius_um, dtype=float),
        MESH_RADII_UM,
        MESH_LENGTHS_UM,
    )


def relative_bubble_length(radius_um: np.ndarray) -> np.ndarray:
    """Return x = l_b/(2 r_ij 0.99), exactly as in the fit scripts."""
    return (
        0.5
        * bubble_length_from_radius(radius_um)
        / (THROAT_RADIUS_UM * FILM_FACTOR)
    )


def stokes_velocity(radius_um: np.ndarray, gravity: float) -> np.ndarray:
    radius_m = np.asarray(radius_um, dtype=float) * 1e-6
    return (
        (2.0 / 9.0)
        * radius_m**2
        * (G_0 * gravity)
        * DELTA_RHO
        / MU_W
    )


def corner_radius_ratio(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)
    mask = x > BUOYANCY_XC
    result[mask] = RC_INF + RC_COEFFICIENT * x[mask] ** (-RC_EXPONENT)
    return result


def bubble_and_wetting_areas(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return areas normalized by the effective throat radius squared."""
    x = np.asarray(x, dtype=float)
    corners = 4.0 * (1.0 - np.pi / 4.0) * corner_radius_ratio(x) ** 2
    spherical_bubble = np.pi * np.minimum(x, 1.0) ** 2
    pill_bubble = 4.0 - FILM_AREA - corners
    return (
        np.where(x <= BUOYANCY_XC, spherical_bubble, pill_bubble),
        np.where(x <= BUOYANCY_XC, 4.0 - spherical_bubble, FILM_AREA + corners),
    )


def buoyancy_factor(x: np.ndarray) -> np.ndarray:
    """Current fitted |U_b/U_Stokes| from plot_fit_gvelocity.py."""
    x = np.asarray(x, dtype=float)
    bubble_area, wetting_area = bubble_and_wetting_areas(x)
    lam = FILM_FACTOR * x / BOHLIN_HAPPEL_EQUIV
    wall = WALL_INV[0] + WALL_INV[1] * lam + WALL_INV[2] * lam**2
    bypass = (
        BUOYANCY_A
        * (bubble_area / wetting_area) ** BUOYANCY_N
        * (2.0 * x) ** BUOYANCY_M
    )
    return 1.0 / (wall + bypass)


def gravity_velocity_model(radius_um: np.ndarray, gravity: float) -> np.ndarray:
    x = relative_bubble_length(radius_um)
    return buoyancy_factor(x) * stokes_velocity(radius_um, gravity)


def empty_throat_conductance() -> float:
    return (
        0.5623
        * THROAT_AREA_M2**2
        / (16.0 * THROAT_LENGTH_UM * 1e-6 * MU_W)
    )


def excess_sphere_length(x: np.ndarray) -> np.ndarray:
    x_geometric = FILM_FACTOR * np.asarray(x, dtype=float)
    one_minus_x = np.maximum(1.0 - x_geometric, 1e-12)
    geometric = (
        CONDUCTANCE_C1
        * (np.pi / 3.0)
        * x_geometric**3
        * (1.0 + CONDUCTANCE_C2 * x_geometric / one_minus_x)
    )
    return geometric / FILM_FACTOR


def cap_fraction(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    exponent = -np.clip(
        (x - 1.0) / CONDUCTANCE_LAMBDA,
        -50.0,
        50.0,
    )
    cap_length = (
        CONDUCTANCE_L_INF
        + (1.0 - CONDUCTANCE_L_INF) * np.exp(exponent)
    )
    return np.clip(cap_length / np.maximum(x, 1e-12), 0.0, 1.0)


def excess_length(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    excess_at_transition = excess_sphere_length(np.asarray(1.0))
    transition_conductance = 1.0 / (1.0 + excess_at_transition / 2.0)
    cap_weight = cap_fraction(x)
    low = excess_sphere_length(np.minimum(x, 1.0))
    high = 2.0 * x * (
        cap_weight / transition_conductance
        + (1.0 - cap_weight) / CONDUCTANCE_C3
        - 1.0
    )
    return np.where(x <= 1.0, low, high)


def conductance_ratio(x: np.ndarray) -> np.ndarray:
    aspect = (FILM_FACTOR * THROAT_RADIUS_UM) / THROAT_LENGTH_UM
    return 1.0 / (1.0 + aspect * excess_length(x))


def pressure_flux_model(radius_um: np.ndarray, pressure: float) -> np.ndarray:
    x = relative_bubble_length(radius_um)
    # Positive drivingPressure produces negative waterFlux in these runs.
    return -empty_throat_conductance() * conductance_ratio(x) * pressure


def advection_closure(x: np.ndarray) -> np.ndarray:
    """Return Phi(x) from the common fit in plot_fit_double.py."""
    x = np.asarray(x, dtype=float)
    span = FAXEN_INTERCEPT - PHI_INF
    lam_square = FILM_FACTOR * x
    exponent = (
        (FAXEN_CURVATURE / span) * lam_square**2
        + PHI_C4 * x**4
        + PHI_CP * x**PHI_POWER
    )
    return PHI_INF + span * np.exp(-np.clip(exponent, 0.0, 700.0))


def pressure_velocity_model(radius_um: np.ndarray, pressure: float) -> np.ndarray:
    x = relative_bubble_length(radius_um)
    water_velocity = pressure_flux_model(radius_um, pressure) / THROAT_AREA_M2
    return advection_closure(x) * water_velocity


def forcing_label(run_name: str, data: dict[str, object]) -> str:
    gravity = float(data["gravity"])
    pressure = float(data["pressure"])
    if gravity != 0.0 and pressure != 0.0:
        return rf"{run_name} ($\Gamma={gravity:g}$, $\Delta P={pressure:g}$ Pa)"
    if gravity != 0.0:
        return rf"{run_name} ($\Gamma={gravity:g}$)"
    return rf"{run_name} ($\Delta P={pressure:g}$ Pa)"


def main() -> None:
    datasets = {name: load_run(name) for name in RUNS}
    for name, data in datasets.items():
        print(
            f"Loaded {name}: {len(data['radius'])} observations, "
            f"G={data['gravity']:g}, P={data['pressure']:g} Pa, "
            f"from {data['path']}"
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.set_xlabel(r"Relative bubble length $l_{b,ij}^{*}$")
    ax.set_ylabel("Velocity [m/s]")
    ax.tick_params(direction="in", top=True, right=True)
    ax.set_xlim(0.0, 2.8)
    ax.grid(True, linewidth=0.5, alpha=0.5, color="0.75")
    # A symmetric-log scale supports either pressure direction while retaining
    # visibility of the much smaller velocity magnitudes near zero.
    ax.set_yscale("symlog", linthresh=1e-4, linscale=1.0)

    # The fit variables use measured mesh-summary lengths.  Restrict the
    # curves to that radius interval instead of extrapolating the geometry.
    radius_model = np.linspace(MESH_RADII_UM.min(), MESH_RADII_UM.max(), 600)
    relative_length_model = relative_bubble_length(radius_model)
    series = (
        (
            "G",
            lambda radius, data: gravity_velocity_model(radius, data["gravity"]),
        ),
        (
            "P",
            lambda radius, data: pressure_velocity_model(radius, data["pressure"]),
        ),
        (
            "PG",
            lambda radius, data: (
                gravity_velocity_model(radius, data["gravity"])
                + pressure_velocity_model(radius, data["pressure"])
            ),
        ),
    )

    for run_name, velocity_model in series:
        data = datasets[run_name]
        color = RUNS[run_name]["color"]
        radius = data["radius"]
        relative_length = relative_bubble_length(radius)

        ax.scatter(
            relative_length,
            data["velocity"],
            s=SCATTER_SIZE,
            color=color,
            edgecolors="black",
            linewidths=0.7,
            zorder=3,
        )

        ax.plot(
            relative_length_model,
            velocity_model(radius_model, data),
            color=color,
            linestyle=MODEL_LINESTYLE,
            linewidth=MODEL_LINEWIDTH,
            alpha=MODEL_ALPHA,
            zorder=4,
        )

    # Compare the combined run with the superposition of the two separate
    # runs.  If their pressure magnitudes differ, linear Stokes scaling maps
    # the pressure-only velocity to the pressure used by the combined run.
    pressure_data = datasets["P"]
    gravity_data = datasets["G"]
    combined_data = datasets["PG"]
    shared_radii = np.intersect1d(
        np.intersect1d(pressure_data["radius"], gravity_data["radius"]),
        combined_data["radius"],
    )
    pressure_by_radius = dict(zip(pressure_data["radius"], pressure_data["velocity"]))
    gravity_by_radius = dict(zip(gravity_data["radius"], gravity_data["velocity"]))
    pressure_scale = combined_data["pressure"] / pressure_data["pressure"]
    superposed_velocity = np.asarray(
        [
            gravity_by_radius[radius]
            + pressure_scale * pressure_by_radius[radius]
            for radius in shared_radii
        ]
    )
    ax.scatter(
        relative_bubble_length(shared_radii),
        superposed_velocity,
        s=58,
        marker="x",
        color="black",
        linewidths=1.3,
        zorder=6,
    )

    run_handles = [
        Line2D(
            [0],
            [0],
            color=RUNS[name]["color"],
            marker="o",
            markeredgecolor="black",
            markeredgewidth=0.7,
            linestyle="None",
            markersize=8,
            label=forcing_label(name, datasets[name]),
        )
        for name in ("P", "G", "PG")
    ]
    style_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor="0.65",
            markeredgecolor="black",
            linestyle="None",
            markersize=8,
            label="Simulation",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            linestyle=MODEL_LINESTYLE,
            linewidth=MODEL_LINEWIDTH,
            label="Model",
        ),
        Line2D(
            [0],
            [0],
            color="black",
            marker="x",
            linestyle="None",
            markersize=7,
            markeredgewidth=1.3,
            label=(
                r"Superposition: $G+P$"
                if np.isclose(pressure_scale, 1.0)
                else rf"Superposition: $G+{pressure_scale:g}P$"
            ),
        ),
    ]

    fig.legend(
        handles=run_handles,
        title="Forcing (color)",
        loc="upper left",
        bbox_to_anchor=(0.75, 0.96),
        ncol=1,
        fontsize=9,
        title_fontsize=10,
    )
    fig.legend(
        handles=style_handles,
        title="Data type",
        loc="upper left",
        bbox_to_anchor=(0.75, 0.52),
        ncol=1,
        fontsize=9,
        title_fontsize=10,
    )

    fig.tight_layout(rect=[0.0, 0.0, 0.74, 1.0])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300)
    print(f"Saved {OUTPUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
