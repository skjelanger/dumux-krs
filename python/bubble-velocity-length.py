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
from collections import defaultdict
from scipy.optimize import minimize_scalar

# ============================================================
# Configuration
# ============================================================

RUN_MODE = "P"  # "P" = pressure/advection, "G" = gravity/buoyancy.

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

SCATTER_SIZE = 80
MARKER_LINEWIDTH = 0.8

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

DATA_MARKER = "o" if RUN_MODE == "P" else "^"

OUTPUT_PATH = PAPER_DIR / f"{OUTPUT_BASENAME}.png"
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
# Asymptotic throat-length fit
#
# For each bubble radius:
#
#     f_r(L) = f_inf,r + C_r L^(-p)
#
# One common convergence order p is fitted across all bubble
# radii. Each radius has its own f_inf,r and C_r.
#
# Only radii available for every throat length are included.
# Different forcing magnitudes are combined after normalization.
# ============================================================

FIT_P_MIN = 0.001
FIT_P_MAX = 6.0
MIN_FIT_POINTS = len(RUN_CASES)

def fit_common_length_scale(point_series):
    """
    Fit

        f_r(L) = f_inf,r + C_r exp(-L/lambda)

    using one common decay length lambda for all bubble radii.
    Each radius has its own f_inf and C.
    """

    complete_series = {}

    for radius_key, samples in point_series.items():

        by_length = defaultdict(list)

        for sample in samples:
            by_length[
                sample["throat_length_um"]
            ].append(sample["f"])

        if len(by_length) < MIN_FIT_POINTS:
            continue

        lengths = np.asarray(
            sorted(by_length),
            dtype=float,
        )

        values = np.asarray(
            [
                np.mean(by_length[length])
                for length in lengths
            ],
            dtype=float,
        )

        complete_series[radius_key] = (
            lengths,
            values,
        )

    if not complete_series:
        raise RuntimeError(
            "No complete throat-length series available."
        )

    def solve_radius(lengths, values, decay_length):

        decay = np.exp(
            -lengths / decay_length
        )

        A = np.column_stack([
            np.ones_like(lengths),
            decay,
        ])

        coeff, _, _, _ = np.linalg.lstsq(
            A,
            values,
            rcond=None,
        )

        f_inf = coeff[0]
        C = coeff[1]
        predicted = A @ coeff

        return f_inf, C, predicted

    def objective(log_decay_length):

        # Optimize log(lambda), which guarantees lambda > 0.
        decay_length = np.exp(log_decay_length)

        total = 0.0

        for lengths, values in complete_series.values():

            f_inf, C, predicted = solve_radius(
                lengths,
                values,
                decay_length,
            )

            scale = np.maximum(
                np.abs(values),
                1e-12,
            )

            total += np.sum(
                (
                    (values - predicted)
                    / scale
                )**2
            )

        return total

    min_length = min(
        case["throat_length_um"]
        for case in RUN_CASES
    )

    max_length = max(
        case["throat_length_um"]
        for case in RUN_CASES
    )

    # Broad diagnostic bounds.
    LAMBDA_MIN = 0.05 * min_length
    LAMBDA_MAX = 20.0 * max_length

    result = minimize_scalar(
        objective,
        bounds=(
            np.log(LAMBDA_MIN),
            np.log(LAMBDA_MAX),
        ),
        method="bounded",
    )

    if not result.success:
        raise RuntimeError(
            "Common length-scale fit failed."
        )

    decay_length = float(
        np.exp(result.x)
    )

    bound_tol = 1.01

    if (
        decay_length <= bound_tol * LAMBDA_MIN
        or decay_length >= LAMBDA_MAX / bound_tol
    ):
        print(
            "\nWARNING: fitted decay length is near a bound: "
            f"lambda={decay_length:.6g} um, "
            f"bounds=[{LAMBDA_MIN:g}, {LAMBDA_MAX:g}] um"
        )

    fits = []

    for radius_key, (
        lengths,
        values,
    ) in sorted(complete_series.items()):

        f_inf, C, predicted = solve_radius(
            lengths,
            values,
            decay_length,
        )

        if (
            not np.isfinite(f_inf)
            or f_inf <= 0.0
        ):
            continue

        fits.append({
            "radius_um": radius_key,
            "f_inf": float(f_inf),
            "C": float(C),
            "decay_length_um": decay_length,
            "lengths": lengths,
            "f": values,
            "predicted": predicted,
            "rmse": float(
                np.sqrt(
                    np.mean(
                        (values - predicted)**2
                    )
                )
            ),
        })

    return decay_length, fits

# ------------------------------------------------------------
# Collect the same bubble radius across throat lengths.
# ------------------------------------------------------------

point_series = defaultdict(list)

for row in rows:

    throat_length_um = float(
        row["throat_length_um"]
    )

    forcing = float(
        row["forcing"]
    )

    radii = np.asarray(
        row["R"],
        dtype=float,
    )

    values = np.asarray(
        row["f_value"],
        dtype=float,
    )

    for radius_um, value in zip(
        radii,
        values,
    ):

        if not (
            np.isfinite(radius_um)
            and np.isfinite(value)
            and value > 0.0
        ):
            continue

        radius_key = int(
            round(radius_um)
        )

        point_series[radius_key].append({
            "throat_length_um": throat_length_um,
            "f": float(value),
            "forcing": forcing,
        })


# ------------------------------------------------------------
# Fit the common asymptotic length dependence.
# ------------------------------------------------------------

print()
print("=" * 110)
print(
    "Asymptotic throat-length convergence: "
    "f_r(L) = f_inf,r + C_r L^(-p)"
)
print("=" * 110)

decay_length_um, length_fits = (
    fit_common_length_scale(
        point_series
    )
)

if not length_fits:
    raise RuntimeError(
        "No valid throat-length convergence fits were obtained."
    )

print()
print(
    "Asymptotic throat-length model: "
    "f_r(L) = f_inf,r + C_r exp(-L/lambda)"
)

print(
    f"Common fitted decay length: "
    f"lambda = {decay_length_um:.3f} um"
)

for fit in length_fits:
    print(
        f"R={fit['radius_um']:3d} um  "
        f"f_inf={fit['f_inf']:.8g}  "
        f"C={fit['C']:.8g}  "
        f"RMSE={fit['rmse']:.3e}"
    )

for fit in length_fits:

    print(
        f"R={fit['radius_um']:3d} um  "
        f"f_inf={fit['f_inf']:.8g}  "
        f"C={fit['C']:.8g}  "
        f"RMSE={fit['rmse']:.3e}"
    )


# ============================================================
# Actual error at each simulated throat length relative to
# the extrapolated L -> infinity solution.
# ============================================================

errors_by_length = defaultdict(list)
absolute_errors_by_length = defaultdict(list)

for fit in length_fits:

    f_inf = fit["f_inf"]

    for length, value in zip(
        fit["lengths"],
        fit["f"],
    ):

        abs_error = abs(
            value - f_inf
        )

        rel_error = (
            abs_error
            / abs(f_inf)
        )

        errors_by_length[
            float(length)
        ].append(rel_error)

        absolute_errors_by_length[
            float(length)
        ].append(abs_error)


convergence_rows = []

print()
print("=" * 110)
print(
    "Throat-length error relative to "
    "extrapolated L -> infinity solution"
)
print("=" * 110)

for case in RUN_CASES:

    length = float(
        case["throat_length_um"]
    )

    rel_errors = np.asarray(
        errors_by_length.get(
            length,
            [],
        ),
        dtype=float,
    )

    abs_errors = np.asarray(
        absolute_errors_by_length.get(
            length,
            [],
        ),
        dtype=float,
    )

    if len(rel_errors) == 0:
        continue

    mean_rel = float(
        np.mean(rel_errors)
    )

    rms_rel = float(
        np.sqrt(
            np.mean(
                rel_errors**2
            )
        )
    )

    max_rel = float(
        np.max(rel_errors)
    )

    mean_abs = float(
        np.mean(abs_errors)
    )

    print(
        f"{case['name']:8s} "
        f"L={length:5.0f} um  "
        f"N={len(rel_errors):3d}  "
        f"mean={100.0*mean_rel:8.4f}%  "
        f"RMS={100.0*rms_rel:8.4f}%  "
        f"max={100.0*max_rel:8.4f}%"
    )

    convergence_rows.append({
        "run_mode": RUN_MODE,
        "mesh_name": case["name"],
        "throat_length_um": length,
        "number_fitted_points": len(rel_errors),
        "mean_relative_error": mean_rel,
        "rms_relative_error": rms_rel,
        "max_relative_error": max_rel,
        "mean_absolute_error": mean_abs,
        "decay_length_um": decay_length_um,
    })


if convergence_rows:

    with CONVERGENCE_CSV.open(
        "w",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(
                convergence_rows[0]
            ),
        )

        writer.writeheader()
        writer.writerows(
            convergence_rows
        )

    print()
    print(
        "Length-convergence statistics "
        f"written to: {CONVERGENCE_CSV}"
    )

# ============================================================
# Plot data overlap and deviations from the long-throat reference
# ============================================================

fig, ax = plt.subplots(figsize=(6, 5))
ax_error = ax.inset_axes([0.50, 0.50, 0.48, 0.48])

for row in rows:
    mask = (
        np.isfinite(row["x"])
        & np.isfinite(row["f_value"])
        & (row["x"] > 0.0)
        & (row["f_value"] > 0.0)
    )
    ax.scatter(
        row["x"][mask], row["f_value"][mask], s=SCATTER_SIZE,
        marker=DATA_MARKER, color=row["color"], edgecolor="white",
        linewidths=MARKER_LINEWIDTH,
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
        [0], [0], color=case["color"], linestyle="None", marker=DATA_MARKER,
        markerfacecolor=case["color"], markeredgecolor="white",
        markeredgewidth=MARKER_LINEWIDTH, markersize=9,
        label=rf"${case['throat_length_um']:.0f}\,\mu\mathrm{{m}}$",
    )
    for case in RUN_CASES if case["name"] in loaded_cases
]
length_legend = ax.legend(
    handles=length_handles, title="Throat length", loc="lower left",
    bbox_to_anchor=(0.02, 0.02), borderaxespad=0.0, fontsize=12, title_fontsize=12,
)
length_legend._legend_box.align = "left"
ax.add_artist(length_legend)

if convergence_rows:

    convergence_rows.sort(
        key=lambda row:
            row["throat_length_um"]
    )

    lengths = np.asarray(
        [
            row["throat_length_um"]
            for row in convergence_rows
        ],
        dtype=float,
    )

    errors = (
        100.0
        * np.asarray(
            [
                row["rms_relative_error"]
                for row in convergence_rows
            ],
            dtype=float,
        )
    )

    # --------------------------------------------------------
    # Smooth asymptotic RMS curve.
    #
    # For each radius:
    #
    #     f_r(L) = f_inf,r + C_r L^(-p)
    #
    # so
    #
    #     e_r(L) = |C_r| L^(-p) / |f_inf,r|.
    #
    # Therefore
    #
    #     E_RMS(L)
    #       = sqrt(mean[(C_r/f_inf,r)^2]) L^(-p).
    # --------------------------------------------------------

    length_fit = np.logspace(
        np.log10(min(lengths)),
        np.log10(max(lengths)),
        300,
    )

    relative_coefficients = np.asarray(
        [
            np.abs(fit["C"])
            / np.abs(fit["f_inf"])
            for fit in length_fits
        ],
        dtype=float,
    )

    rms_coefficient = np.sqrt(
        np.mean(
            relative_coefficients**2
        )
    )

    rms_fit_curve = (
        100.0
        * rms_coefficient
        * np.exp(
            -length_fit / decay_length_um
        )
    )

    ax_error.plot(
        length_fit,
        rms_fit_curve,
        color="0.35",
        linewidth=1.2,
        alpha=0.8,
        zorder=1,
    )

    # Actual numerical errors at L=100, 200, 300 um.
    for result, length, error in zip(
        convergence_rows,
        lengths,
        errors,
    ):

        case = next(
            case
            for case in RUN_CASES
            if case["name"]
            == result["mesh_name"]
        )

        ax_error.scatter(
            length,
            error,
            s=SCATTER_SIZE,
            marker=DATA_MARKER,
            color=case["color"],
            edgecolor="white",
            linewidths=MARKER_LINEWIDTH,
            zorder=2,
        )

ax_error.set_xlabel(r"$L_{ij}$ [$\mu\mathrm{m}$]", fontsize=12)
ax_error.set_ylabel(r"$E_{\mathrm{RMS},\,L\to\infty}$ [%]", fontsize=12)
ax_error.set_xscale("log")
ax_error.set_yscale("log")
ax_error.set_xlim(80.0, 350.0)
# ax_error.set_ylim(0.01, 1.0)
ax_error.set_xticks([100.0, 200.0, 300.0])
ax_error.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
ax_error.xaxis.set_minor_formatter(NullFormatter())
ax_error.yaxis.set_minor_formatter(NullFormatter())
ax_error.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")
ax_error.grid(False, which="minor")
ax_error.tick_params(axis="both", which="major", labelsize=10)
ax_error.text(
    0.04,
    0.98,
    rf"$E\propto e^{{-L/\lambda}}$, $\lambda={decay_length_um:.0f}\,\mu\mathrm{{m}}$",
    transform=ax_error.transAxes,
    fontsize=9,
    verticalalignment="top",
    horizontalalignment="left",
)

PAPER_DIR.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(OUTPUT_PATH, dpi=300)
print(f"\nPlot written to: {OUTPUT_PATH}")

plt.show()