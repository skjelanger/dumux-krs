#!/usr/bin/env python3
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
from matplotlib.ticker import FuncFormatter, NullFormatter

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

RUN_MODE = "G"  # "P" = pressure/advection, "G" = gravity/buoyancy.

# Pressure and gravity length studies were produced in separate campaigns.
PRESSURE_RUN = 20
GRAVITY_RUN = 20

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
        "mesh_quality": "pill2shortnormal25_quart",
        "throat_length_um": 100.0,
        "color": "C1",
    },
    {
        "name": "normal",
        "mesh_quality": "pill2normalnormal25_quart",
        "throat_length_um": 200.0,
        "color": "C2",
    },
    {
        "name": "long",
        "mesh_quality": "pill2longnormal25_quart",
        "throat_length_um": 300.0,
        "color": "C0",
    },
]

MARKER_SEQUENCE = ["<", "^", "s", "D", "v", "P", "X", "*"]
SCATTER_SIZE = 60
MARKER_LINEWIDTH = 1.8

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()
PAPER_DIR = Path("/mnt/c/Users/Kristoffer/Pictures/paper2")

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

FORCING_MARKERS = {
    value: MARKER_SEQUENCE[index % len(MARKER_SEQUENCE)]
    for index, value in enumerate(FORCING_VALUES)
}

OUTPUT_PATH = PAPER_DIR / f"{OUTPUT_BASENAME}.png"
ERROR_OUTPUT_PATH = PAPER_DIR / f"{OUTPUT_BASENAME}_error.png"
CONVERGENCE_CSV = SCRIPT_DIR / CSV_BASENAME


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
    """Return x = 0.5 L_b / (0.99 r_ij)."""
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
            "forcing": forcing,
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
# Compare every shorter throat with the longest available throat
# ============================================================

reference_case = max(
    (case for case in RUN_CASES if case["name"] in loaded_cases),
    key=lambda case: case["throat_length_um"],
)
reference_name = reference_case["name"]
print(f"\nReference throat: {reference_name} (L={reference_case['throat_length_um']:.0f} um)")
print("A comparison is reported only for equal forcing and matching x values.")

convergence_rows = []
for case in RUN_CASES:
    if case["name"] not in loaded_cases or case["name"] == reference_name:
        continue
    for forcing in sorted(loaded_forcing_values):
        x_case, y_case, bubble_lengths_case = values_for_case_and_forcing(rows, case["name"], forcing)
        x_reference, y_reference, _ = values_for_case_and_forcing(rows, reference_name, forcing)
        if not len(x_case):
            continue
        if not len(x_reference):
            print(f"  {case['name']:8s}, {forcing_label(forcing):>8s}: reference forcing unavailable")
            continue

        y_reference_at_x, x_errors = reference_values_at_matching_x(x_reference, y_reference, x_case)
        valid = (
            np.isfinite(y_case)
            & np.isfinite(y_reference_at_x)
            & (y_case > 0.0)
            & (y_reference_at_x > 0.0)
        )
        if not np.any(valid):
            print(f"  {case['name']:8s}, {forcing_label(forcing):>8s}: no matching x values")
            continue

        relative_errors = np.abs(y_case[valid] - y_reference_at_x[valid]) / y_reference_at_x[valid]
        result = {
            "run_mode": RUN_MODE,
            "forcing": forcing,
            "mesh_name": case["name"],
            "throat_length_um": case["throat_length_um"],
            "reference_mesh_name": reference_name,
            "reference_throat_length_um": reference_case["throat_length_um"],
            "number_matching_points": int(np.count_nonzero(valid)),
            "mean_relative_error": float(np.mean(relative_errors)),
            "rms_relative_error": float(np.sqrt(np.mean(relative_errors**2))),
            "max_relative_error": float(np.max(relative_errors)),
            "max_bubble_to_throat_length": float(
                np.max(bubble_lengths_case[valid] / case["throat_length_um"])
            ),
            "max_x_matching_error": float(np.max(x_errors[valid])),
        }
        convergence_rows.append(result)
        print(
            f"  {case['name']:8s}, {forcing_label(forcing):>8s}: "
            f"N={result['number_matching_points']:2d}  "
            f"RMS={100.0 * result['rms_relative_error']:.3f}%  "
            f"max(Lb/Lt)={result['max_bubble_to_throat_length']:.3f}"
        )

if convergence_rows:
    with CONVERGENCE_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(convergence_rows[0]))
        writer.writeheader()
        writer.writerows(convergence_rows)
    print(f"\nLength-comparison statistics written to: {CONVERGENCE_CSV}")
else:
    print("\nNo valid matched-length comparisons were available.")


# ============================================================
# Plot data overlap and deviations from the long-throat reference
# ============================================================

fig, ax = plt.subplots(figsize=(6, 5))
fig_error, ax_error = plt.subplots(figsize=(6, 5))

for row in rows:
    mask = (
        np.isfinite(row["x"])
        & np.isfinite(row["f_value"])
        & (row["x"] > 0.0)
        & (row["f_value"] > 0.0)
    )
    ax.scatter(
        row["x"][mask], row["f_value"][mask], s=SCATTER_SIZE,
        marker=FORCING_MARKERS.get(row["forcing"], "o"),
        color=row["color"], linewidths=MARKER_LINEWIDTH,
    )

ax.set_xlabel(r"Relative bubble length $l_{b,ij}^{*}$ [-]", fontsize=14)
ax.set_ylabel(Y_LABEL, fontsize=14)
ax.set_xlim(0.0, 2.8)
ax.set_ylim(*Y_LIMITS)
ax.grid(True)
ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)
if RUN_MODE == "G":
    ax.set_yscale("log")

length_handles = [
    Line2D(
        [0], [0], color=case["color"], linestyle="None", marker="o",
        markeredgewidth=2.0, markersize=7,
        label=rf"$L_t={case['throat_length_um']:.0f}\,\mu\mathrm{{m}}$",
    )
    for case in RUN_CASES if case["name"] in loaded_cases
]
forcing_handles = [
    Line2D(
        [0], [0], color="k", linestyle="None",
        marker=FORCING_MARKERS.get(forcing, "o"), markersize=7,
        label=forcing_label(forcing),
    )
    for forcing in sorted(loaded_forcing_values)
]
length_legend = ax.legend(
    handles=length_handles, title="Throat length", loc="upper right",
    bbox_to_anchor=(0.98, 0.98), borderaxespad=0.0, fontsize=12, title_fontsize=12,
)
length_legend._legend_box.align = "left"
ax.add_artist(length_legend)
forcing_legend = ax.legend(
    handles=forcing_handles, title="Forcing", loc="lower left",
    bbox_to_anchor=(0.02, 0.02), borderaxespad=0.0, fontsize=12, title_fontsize=12,
)
forcing_legend._legend_box.align = "left"
ax.add_artist(forcing_legend)

if convergence_rows:
    for forcing in sorted({row["forcing"] for row in convergence_rows}):
        forcing_results = sorted(
            (row for row in convergence_rows if np.isclose(row["forcing"], forcing)),
            key=lambda row: row["throat_length_um"],
        )
        lengths = np.asarray([row["throat_length_um"] for row in forcing_results])
        errors = 100.0 * np.asarray([row["rms_relative_error"] for row in forcing_results])
        ax_error.plot(lengths, errors, color="0.35", linewidth=1.0, alpha=0.6, zorder=1)
        for result, length, error in zip(forcing_results, lengths, errors):
            case = next(case for case in RUN_CASES if case["name"] == result["mesh_name"])
            ax_error.scatter(
                length, error, s=SCATTER_SIZE,
                marker=FORCING_MARKERS.get(forcing, "o"),
                color=case["color"], linewidths=MARKER_LINEWIDTH, zorder=2,
            )

ax_error.set_xlabel(r"Throat length $L_t [\mu\mathrm{m}]$", fontsize=14)
ax_error.set_ylabel(r"$E_{\mathrm{RMS}}$ vs longest throat [%]", fontsize=14)
ax_error.set_xscale("log")
ax_error.set_yscale("log")
ax_error.set_xlim(80.0, 350.0)
ax_error.set_ylim(0.1, 100.0)
ax_error.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
ax_error.xaxis.set_minor_formatter(NullFormatter())
ax_error.yaxis.set_minor_formatter(NullFormatter())
ax_error.grid(True, which="major", alpha=0.5)
ax_error.grid(False, which="minor")
ax_error.tick_params(axis="both", which="major", labelsize=12)
ax_error.text(
    0.98, 0.02,
    rf"$L_{{t,\mathrm{{ref}}}}={reference_case['throat_length_um']:.0f}\,\mu\mathrm{{m}}$",
    transform=ax_error.transAxes, fontsize=12, verticalalignment="bottom", horizontalalignment="right",
)

PAPER_DIR.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig_error.tight_layout()
fig.savefig(OUTPUT_PATH, dpi=300)
fig_error.savefig(ERROR_OUTPUT_PATH, dpi=300)
print(f"\nPlot written to: {OUTPUT_PATH}")
print(f"Plot written to: {ERROR_OUTPUT_PATH}")

plt.show()