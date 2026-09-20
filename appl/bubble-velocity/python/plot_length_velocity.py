#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare bubble-velocity data across throat lengths.

Color encodes throat length and marker encodes pressure or gravity. For equal
forcing and matching relative bubble length x, the longest available throat is
the fully developed-flow reference solution.
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    NullFormatter,
)
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from collections import defaultdict

# ============================================================
# Configuration
# ============================================================

RUN_MODE = "G"  # "P" = pressure/advection, "G" = gravity/buoyancy.

# Pressure and gravity length studies were produced in separate campaigns.
PRESSURE_RUN = 20
GRAVITY_RUN = 21

P_VALUES = [25, 50]
G_VALUES = [1, 50, 100]
G_FIXED_FOR_P = 0.0
P_FIXED_FOR_G = 0.0

FILM_THICKNESS_FACTOR = 0.99
THROAT_RADIUS_UM = 25.0

RHO_W = 983.19
RHO_G = 1.156
MU_W = 4.656e-4
G0 = 9.81
DELTA_RHO = RHO_W - RHO_G

RUN_CASES = [
    {
        "name": "short",
        "mesh_quality": "pill2shortfiner25_quart",
        "throat_length_um": 100.0,
        "color": "C1",
        "marker": "o" if RUN_MODE == "P" else "^",
    },
    {
        "name": "normal",
        "mesh_quality": "pill2normalfiner25_quart",
        "throat_length_um": 200.0,
        "color": "C2",
        "marker": "d" if RUN_MODE == "P" else "<",
    },
    {
        "name": "long",
        "mesh_quality": "pill2longfiner25_quart",
        "throat_length_um": 300.0,
        "color": "C0",
        "marker": "p" if RUN_MODE == "P" else ">",
    },
]

SCATTER_SIZE = 90
MARKER_LINEWIDTH = 0.0

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DATA_DIR = (APP_DIR / "data").resolve()
MESH_BASE_DIR = (APP_DIR / "mesh").resolve()
PLOT_DIR = (APP_DIR / "plots").resolve()

if RUN_MODE == "P":
    RUN_LABEL = f"P{PRESSURE_RUN}"
    RUN_PREFIX = f"runP{PRESSURE_RUN}"
    FORCING_VALUES = P_VALUES
    Y_LABEL = r"Advection velocity $f_{\mathrm{adv},ij}$ [-]"
    OUTPUT_BASENAME = "model_pvelocity_length"
    CSV_BASENAME = f"P{PRESSURE_RUN}_advection_length_convergence.csv"
    Y_LIMITS = (1.0, 2.1)
elif RUN_MODE == "G":
    RUN_LABEL = f"G{GRAVITY_RUN}"
    RUN_PREFIX = f"runG{GRAVITY_RUN}"
    FORCING_VALUES = G_VALUES
    Y_LABEL = r"Buoyancy velocity $f_{\mathrm{buoy},ij}$ [-]"
    OUTPUT_BASENAME = "model_gvelocity_length"
    CSV_BASENAME = f"G{GRAVITY_RUN}_buoyancy_length_convergence.csv"
    Y_LIMITS = (5e-5, 1.0)
else:
    raise ValueError("RUN_MODE must be either 'P' or 'G'.")

OUTPUT_PATH = PLOT_DIR / f"{OUTPUT_BASENAME}.png"
CONVERGENCE_CSV = DATA_DIR / CSV_BASENAME


# ============================================================
# IO and geometry helpers
# ============================================================

def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    """Load bubble geometry, indexed by initial radius in um."""
    path = MESH_BASE_DIR / mesh_quality / f"mesh_summary_{mesh_quality}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {path}")

    summary = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                radius_um = int(round(float(row["R_um"])))
                summary[radius_um] = {
                    "bubble_length_um": float(row["bubble_length_um"]),
                    "curvature_radius_um": float(row["curvature_radius_um"]),
                }
            except (KeyError, TypeError, ValueError):
                continue

    if not summary:
        raise RuntimeError(f"No valid mesh summary data found in: {path}")
    return summary


def load_dataset(run_dir: str, mesh_quality: str):
    """Load every selected forcing result for one throat-length case."""
    directory = DATA_DIR / run_dir
    paths = sorted(directory.glob(f"result_{mesh_quality}_*G_*Pa.csv"))
    if not paths:
        return None, directory

    radii, bubble_velocities, water_fluxes, pressures, gravities = [], [], [], [], []
    for path in paths:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("returncode") not in ("0", 0, None, ""):
                    continue
                try:
                    radius_um = float(row["radius_um"])
                    bubble_velocity = float(row["bubbleVelocity"])
                    pressure = float(row["drivingPressure"])
                    gravity = float(row["gForce"])
                except (KeyError, TypeError, ValueError):
                    continue

                if RUN_MODE == "P":
                    selected = (
                        np.isclose(gravity, G_FIXED_FOR_P)
                        and any(np.isclose(pressure, value) for value in P_VALUES)
                    )
                else:
                    selected = (
                        np.isclose(pressure, P_FIXED_FOR_G)
                        and any(np.isclose(gravity, value) for value in G_VALUES)
                    )
                if not selected or not np.isfinite(radius_um) or not np.isfinite(bubble_velocity):
                    continue

                try:
                    water_flux = float(row["waterFlux"])
                except (KeyError, TypeError, ValueError):
                    water_flux = np.nan
                if RUN_MODE == "P" and not np.isfinite(water_flux):
                    continue

                radii.append(radius_um)
                bubble_velocities.append(bubble_velocity)
                water_fluxes.append(water_flux)
                pressures.append(pressure)
                gravities.append(gravity)

    if not radii:
        return None, paths

    order = np.lexsort((np.asarray(radii), np.asarray(gravities), np.asarray(pressures)))
    return (
        np.asarray(radii, dtype=float)[order],
        np.asarray(bubble_velocities, dtype=float)[order],
        np.asarray(water_fluxes, dtype=float)[order],
        np.asarray(pressures, dtype=float)[order],
        np.asarray(gravities, dtype=float)[order],
    ), paths


def relative_bubble_length(radii_um, summary):
    """Return x = 0.5 l_b / (0.99 r_ij)."""
    x = np.full_like(radii_um, np.nan, dtype=float)
    for index, radius_um in enumerate(radii_um):
        record = summary.get(int(round(float(radius_um))))
        if record is not None:
            x[index] = (
                0.5 * record["bubble_length_um"]
                / (FILM_THICKNESS_FACTOR * THROAT_RADIUS_UM)
            )
    return x


def reference_values_at_matching_x(x_reference, y_reference, x_query):
    """Return reference values only where an x value is exactly shared."""
    matched_values = np.full_like(x_query, np.nan, dtype=float)
    matching_errors = np.full_like(x_query, np.nan, dtype=float)
    valid_reference = (
        np.isfinite(x_reference)
        & np.isfinite(y_reference)
        & (x_reference > 0.0)
        & (y_reference > 0.0)
    )
    x_reference = x_reference[valid_reference]
    y_reference = y_reference[valid_reference]

    for index, x_value in enumerate(x_query):
        matches = np.isclose(x_reference, x_value, rtol=0.0, atol=1e-12)
        if np.any(matches):
            matched_values[index] = np.mean(y_reference[matches])
            matching_errors[index] = np.max(np.abs(x_reference[matches] - x_value))
    return matched_values, matching_errors


def values_for_case_and_forcing(rows, case_name, forcing):
    matching_rows = [
        row for row in rows
        if row["case_name"] == case_name and np.isclose(row["forcing"], forcing)
    ]
    if not matching_rows:
        return np.array([]), np.array([]), np.array([])
    return (
        np.concatenate([row["x"] for row in matching_rows]),
        np.concatenate([row["f_value"] for row in matching_rows]),
        np.concatenate([row["bubble_length_um"] for row in matching_rows]),
    )


def forcing_label(value):
    return f"{value:g} Pa" if RUN_MODE == "P" else f"{value:g} G"


# ============================================================
# Load all throat-length cases
# ============================================================

rows = []
loaded_cases = set()
loaded_forcing_values = set()
missing_datasets = []
throat_area_m2 = (2.0 * THROAT_RADIUS_UM * 1e-6) ** 2

print()
print("=" * 100)
print(f"Loading {RUN_LABEL} throat-length datasets in {RUN_MODE} mode")
print("=" * 100)

for case in RUN_CASES:
    run_dir = f"{RUN_PREFIX}_{case['mesh_quality']}"
    print(f"\n{case['name']:8s}: L={case['throat_length_um']:.0f} um  {run_dir}")
    summary = load_mesh_summary(case["mesh_quality"])
    dataset, paths = load_dataset(run_dir, case["mesh_quality"])
    if dataset is None:
        print(f"  No selected rows found in: {paths}")
        missing_datasets.append({"case": case, "path": paths})
        continue

    radii_um, bubble_velocity, water_flux, pressures, gravities = dataset
    x = relative_bubble_length(radii_um, summary)
    bubble_lengths_um = np.asarray([
        summary[int(round(float(radius_um)))]["bubble_length_um"]
        for radius_um in radii_um
    ])

    if RUN_MODE == "P":
        with np.errstate(divide="ignore", invalid="ignore"):
            f_value = np.abs(bubble_velocity / (water_flux / throat_area_m2))
        forcing_values = pressures
    else:
        bubble_radius_m = radii_um * 1e-6
        stokes_velocity = (
            (2.0 / 9.0)
            * DELTA_RHO
            * np.abs(gravities) * G0
            * bubble_radius_m**2
            / MU_W
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            f_value = np.abs(bubble_velocity / stokes_velocity)
        forcing_values = gravities

    for forcing in sorted(np.unique(forcing_values)):
        mask = np.isclose(forcing_values, forcing)
        valid_count = np.count_nonzero(
            np.isfinite(x[mask]) & np.isfinite(f_value[mask]) & (f_value[mask] > 0.0)
        )
        print(f"  {forcing_label(forcing):>8s}: {valid_count} points")
        rows.append({
            "case_name": case["name"],
            "mesh_quality": case["mesh_quality"],
            "throat_length_um": case["throat_length_um"],
            "color": case["color"],
            "marker": case["marker"],
            "forcing": forcing,
            "R": radii_um[mask],
            "x": x[mask],
            "f_value": f_value[mask],
            "bubble_length_um": bubble_lengths_um[mask],
        })
        loaded_forcing_values.add(forcing)
    loaded_cases.add(case["name"])

if not rows:
    raise RuntimeError("No valid throat-length datasets were loaded.")

if missing_datasets:
    print("\nUnavailable throat-length datasets:")
    for dataset in missing_datasets:
        print(f"  {dataset['case']['name']:8s}: {dataset['path']}")


# ============================================================
# Throat-length convergence relative to longest simulated throat
# ============================================================

REFERENCE_CASE = max(
    RUN_CASES,
    key=lambda case: case["throat_length_um"],
)

REFERENCE_NAME = REFERENCE_CASE["name"]
REFERENCE_LENGTH = float(
    REFERENCE_CASE["throat_length_um"]
)

print()
print("=" * 110)
print(
    f"Throat-length convergence relative to "
    f"l_ref = {REFERENCE_LENGTH:.0f} um"
)
print("=" * 110)


# ------------------------------------------------------------
# Average normalized response for each (case, radius).
#
# This permits multiple forcing amplitudes if present.
# ------------------------------------------------------------

values_by_case_radius = defaultdict(list)

for row in rows:

    radii = np.asarray(
        row["R"],
        dtype=float,
    )

    values = np.asarray(
        row["f_value"],
        dtype=float,
    )

    for radius_um, value in zip(radii, values):

        if not (
            np.isfinite(radius_um)
            and np.isfinite(value)
            and value > 0.0
        ):
            continue

        radius_key = int(round(radius_um))

        values_by_case_radius[
            (row["case_name"], radius_key)
        ].append(float(value))


mean_value = {
    key: float(np.mean(values))
    for key, values in values_by_case_radius.items()
}


# ------------------------------------------------------------
# Radii available in the reference case.
# ------------------------------------------------------------

reference_radii = {
    radius
    for case_name, radius in mean_value
    if case_name == REFERENCE_NAME
}


convergence_rows = []

for case in RUN_CASES:

    case_name = case["name"]
    length = float(case["throat_length_um"])

    common_radii = sorted(
        radius
        for radius in reference_radii
        if (case_name, radius) in mean_value
    )

    if not common_radii:
        continue

    current = np.asarray(
        [
            mean_value[(case_name, radius)]
            for radius in common_radii
        ],
        dtype=float,
    )

    reference = np.asarray(
        [
            mean_value[(REFERENCE_NAME, radius)]
            for radius in common_radii
        ],
        dtype=float,
    )

    valid = (
        np.isfinite(current)
        & np.isfinite(reference)
        & (reference != 0.0)
    )

    if not np.any(valid):
        continue

    difference = current[valid] - reference[valid]
    pointwise_relative_error = (
        difference / reference[valid]
    )
    rms_relative_error = float(
        np.sqrt(np.mean(pointwise_relative_error**2))
    )

    max_absolute_difference = float(
        np.max(np.abs(difference))
    )
    max_relative_error = float(
        np.max(np.abs(pointwise_relative_error))
    )

    print(
        f"{case_name:8s} "
        f"L={length:5.0f} um  "
        f"N={np.count_nonzero(valid):3d}  "
        f"RMS relative error={100.0*rms_relative_error:8.4f}%  "
        f"max relative error={100.0*max_relative_error:8.4f}%  "
        f"max |df|={max_absolute_difference:.6e}"
    )

    convergence_rows.append({
        "run_mode": RUN_MODE,
        "mesh_name": case_name,
        "throat_length_um": length,
        "reference_length_um": REFERENCE_LENGTH,
        "number_matched_radii": int(np.count_nonzero(valid)),
        "rms_relative_error": rms_relative_error,
        "max_relative_error": max_relative_error,
        "max_absolute_difference": max_absolute_difference,
    })

# ============================================================
# Plot data overlap and deviations from the long-throat reference
# ============================================================

fig, ax = plt.subplots(figsize=(4.8, 6))
ax_error = ax.inset_axes([0.50, 0.58, 0.48, 0.40])

for row in rows:
    mask = (
        np.isfinite(row["x"])
        & np.isfinite(row["f_value"])
        & (row["x"] > 0.0)
        & (row["f_value"] > 0.0)
    )
    ax.scatter(
        row["x"][mask], row["f_value"][mask], s=SCATTER_SIZE,
        marker=row['marker'], color=row["color"], edgecolor="white",
        linewidths=MARKER_LINEWIDTH,
    )

ax.set_xlabel(r"Relative bubble length $l_{b,ij}^{*}$ [-]", fontsize=14)
ax.set_ylabel(Y_LABEL, fontsize=14)
ax.set_xlim(0.0, 2.8)
ax.set_ylim(*Y_LIMITS)
ax.grid(
    True,
    linewidth=0.5,
    alpha=0.5,
    color="0.75",
    which="major",
)
ax.tick_params(axis="both", which="major", labelsize=13)
ax.tick_params(axis="both", which="minor", labelsize=13)
if RUN_MODE == "G":
    ax.set_yscale("log")

length_handles = [
    Line2D(
        [0], [0], color=case["color"], linestyle="None", marker=case['marker'],
        markerfacecolor=case["color"], markeredgecolor="white",
        markeredgewidth=MARKER_LINEWIDTH, markersize=9,
        label=rf"${case['throat_length_um']:.0f}$",
    )
    for case in RUN_CASES if case["name"] in loaded_cases
]
length_legend = ax.legend(
    handles=length_handles, 
    title="$l_{ij}\,[\mu \mathrm{m}]$", loc="lower left",
    bbox_to_anchor=(0.02, 0.02), borderaxespad=0.0, fontsize=13, title_fontsize=13,
)
length_legend._legend_box.align = "left"
ax.add_artist(length_legend)

if convergence_rows:

    convergence_rows.sort(
        key=lambda row: row["throat_length_um"]
    )

    for result in convergence_rows:

        length = result["throat_length_um"]

        error = (
            100.0
            * result["rms_relative_error"]
        )

        case = next(
            case
            for case in RUN_CASES
            if case["name"] == result["mesh_name"]
        )

        ax_error.scatter(
            length,
            error,
            s=SCATTER_SIZE,
            marker=case['marker'],
            color=case["color"],
            edgecolor="white",
            linewidths=MARKER_LINEWIDTH,
            zorder=2,
        )

ax_error.set_xlabel(
    r"$l_{ij}$ [$\mu\mathrm{m}$]",
    fontsize=13,
)

ax_error.set_ylabel(
    r"$E_{\mathrm{RMS},\,l_{\mathrm{ref}}}$ [%]",
    fontsize=13,
)

h_ticks = sorted({
    float(row["throat_length_um"])
    for row in convergence_rows
})
ax_error.set_xlim(
    min(h_ticks) - 15.0,
    max(h_ticks) + 15.0,
)
ax_error.xaxis.set_major_locator(
    FixedLocator(h_ticks)
)

ax_error.xaxis.set_major_formatter(
    FuncFormatter(lambda value, _: f"{value:.0f}")
)
ax_error.xaxis.set_minor_formatter(
    NullFormatter()
)

error_values = 100.0 * np.asarray([
    row["rms_relative_error"]
    for row in convergence_rows
])
maximum_error = float(np.max(error_values))
ax_error.set_ylim(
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
ax_error.yaxis.set_major_locator(
    FixedLocator(
        y_ticks
    )
)

ax_error.yaxis.set_major_formatter(
    FuncFormatter(
        lambda value, position:
            f"{value:.2g}"
    )
)
ax_error.yaxis.set_minor_formatter(
    NullFormatter()
)

ax_error.grid(
    True,
    linewidth=0.5,
    alpha=0.5,
    color="0.75",
    which="major",
)
ax_error.grid(
    False,
    which="minor",
    axis="both",
)

ax_error.tick_params(
    axis="both",
    which="major",
    labelsize=13,
)
reference_h = max(h_ticks)
ax_error.text(
    0.04,
    0.04,
    rf"$l_\mathrm{{ref}}={{{reference_h:g}}}\,\mu\mathrm{{m}}$",
    transform=ax_error.transAxes,
    fontsize=13,
    verticalalignment="bottom",
    horizontalalignment="left",
)

with CONVERGENCE_CSV.open("w", newline="") as handle:
    fieldnames = list(convergence_rows[0]) if convergence_rows else []
    if fieldnames:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(convergence_rows)
        print(f"Convergence CSV written to: {CONVERGENCE_CSV}")

PLOT_DIR.mkdir(parents=True, exist_ok=True)
fig.subplots_adjust(left=0.19, 
                    right=0.97, 
                    bottom=0.11, 
                    top=0.97)
fig.savefig(OUTPUT_PATH, dpi=300)
print(f"\nPlot written to: {OUTPUT_PATH}")

plt.show()
