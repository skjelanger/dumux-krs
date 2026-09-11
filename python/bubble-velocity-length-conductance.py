#!/usr/bin/env python3
"""Throat-length convergence of the dimensionless excess hydraulic length.

For every mesh level, the plotted quantity is the same as in
``bubble-velocity-fit-conductance.py``:

    E_hat = (l_ij/r_ij*) * (c_a/c_b - 1).

The excess-length model is fitted separately for each throat length. Its
fitted curve is compared with the longest-throat fitted curve on the common
relative-bubble-length domain.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter


# ============================================================
# Configuration
# ============================================================

RUN = "P20"
G_FIXED = 0
P_LIST = [-25, 25, -50, 50]

RUN_CASES = [
    {
        "name": "short", "mesh_quality": "pill2shortnormal25_quart",
        "throat_length_um": 100.0, "color": "C1",
    },
    {
        "name": "normal", "mesh_quality": "pill2normalnormal25_quart",
        "throat_length_um": 200.0, "color": "C2",
    },
    {
        "name": "long", "mesh_quality": "pill2longnormal25_quart",
        "throat_length_um": 300.0, "color": "C0",
    },
]

MUW = 4.656e-4
FILM_THICKNESS_FACTOR = 0.99
MAXFEV = 600000
XC = 1.0

SCATTER_SIZE = 80
MARKER_LINEWIDTH = 0.6

# ============================================================
# Paths
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()

OUTPUT_PATH = Path(
    "/mnt/c/Users/Kristoffer/Pictures/paper2/"
    "model_conductance_length.png"
)

CONVERGENCE_CSV = (
    SCRIPT_DIR / "P20_conductance_length_convergence.csv"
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


# This is the excess-length model used by
# bubble-velocity-fit-conductance.py.
def excess_sphere_effective(x, c1, c2):
    x_geom = FILM_THICKNESS_FACTOR * np.asarray(x, dtype=float)
    one_minus_x = np.maximum(1.0 - x_geom, 1e-12)
    return (
        c1 * (np.pi / 3.0) * x_geom**3
        * (1.0 + c2 * x_geom / one_minus_x)
        / FILM_THICKNESS_FACTOR
    )


def cap_fraction(x, l_inf, lam):
    x = np.asarray(x, dtype=float)
    exponent = -np.clip((x - XC) / lam, -50.0, 50.0)
    l_cap = l_inf + (XC - l_inf) * np.exp(exponent)
    return np.clip(l_cap / np.maximum(x, 1e-12), 0.0, 1.0)


def excess_length(x, c1, c2, c3, l_inf, lam):
    x = np.asarray(x, dtype=float)
    excess_at_transition = excess_sphere_effective(XC, c1, c2)
    kappa_at_transition = 1.0 / (
        1.0 + excess_at_transition / (2.0 * XC)
    )
    weight = cap_fraction(x, l_inf, lam)
    low = excess_sphere_effective(np.minimum(x, XC), c1, c2)
    high = 2.0 * x * (
        weight / kappa_at_transition + (1.0 - weight) / c3 - 1.0
    )
    return np.where(x <= XC, low, high)


def conductance_ratio_model(x, aspect, *parameters):
    return 1.0 / (1.0 + aspect * excess_length(x, *parameters))


def fit_conductance_curve(observations: list[dict], aspect: float):
    x = np.asarray([item["x"] for item in observations], dtype=float)
    y = np.asarray([item["y"] for item in observations], dtype=float)
    excess = (1.0 / y - 1.0) / aspect
    valid = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(excess)
        & (x > 0.0) & (y > 0.0) & (y < 1.0) & (excess > 0.0)
    )
    x, y, excess = x[valid], y[valid], excess[valid]
    if x.size < 5:
        raise RuntimeError("At least five valid observations are required for a conductance fit.")

    def log_model(x_values, c1, c2, c3, l_inf, lam):
        return np.log(np.maximum(
            excess_length(x_values, c1, c2, c3, l_inf, lam), 1e-300
        ))

    parameters, covariance = curve_fit(
        log_model, x, np.log(excess),
        p0=[1.0, 0.1, 0.05, 0.2, 0.14],
        bounds=([0.1, 0.0, 0.005, 0.02, 0.005],
                [10.0, 50.0, 0.3, 1.5, 2.0]),
        sigma=1.0 / np.sqrt(np.clip(1.0 - y, 1e-10, None)),
        maxfev=MAXFEV,
    )
    return parameters, covariance, float(np.min(x)), float(np.max(x))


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
# Longest-throat reference error
# ============================================================

def convergence_errors(cases: list[dict]) -> list[dict]:
    reference_case = max(cases, key=lambda item: item["throat_length_um"])
    reference_length = float(reference_case["throat_length_um"])
    common_x_min = max(case["fit_x_min"] for case in cases)
    common_x_max = min(case["fit_x_max"] for case in cases)
    if common_x_max <= common_x_min:
        raise RuntimeError("The fitted conductance curves have no common x-domain.")
    x_comparison = np.linspace(common_x_min, common_x_max, 1000)
    reference_values = excess_length(
        x_comparison, *reference_case["fit_parameters"]
    )

    output = []
    for case in cases:
        measured_values = excess_length(
            x_comparison, *case["fit_parameters"]
        )
        absolute_errors = np.abs(measured_values - reference_values)
        relative_errors = absolute_errors / np.abs(reference_values)
        output.append(
            {
                **case,
                "reference_length_um": reference_length,
                "comparison_x_min": common_x_min,
                "comparison_x_max": common_x_max,
                "number_comparison_points": int(relative_errors.size),
                "mean_relative_error": float(np.mean(relative_errors)),
                "rms_relative_error": float(
                    np.sqrt(np.mean(relative_errors**2))
                ),
                "max_relative_error": float(np.max(relative_errors)),
                "mean_absolute_error": float(np.mean(absolute_errors)),
            }
        )

    return output


def write_convergence_csv(rows: list[dict]) -> None:
    fieldnames = [
        "mesh_name",
        "mesh_quality",
        "throat_length_um",
        "reference_length_um",
        "comparison_x_min",
        "comparison_x_max",
        "number_comparison_points",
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
                    "throat_length_um": row["throat_length_um"],
                    "reference_length_um": row["reference_length_um"],
                    "comparison_x_min": row["comparison_x_min"],
                    "comparison_x_max": row["comparison_x_max"],
                    "number_comparison_points": row["number_comparison_points"],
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
        excess = (1.0 / observation["y"] - 1.0) / case["aspect"]
        axis.scatter(
            observation["x"],
            excess,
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
    print("Excess-hydraulic-length throat-length convergence")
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

        throat_radius_um = throat_xy_um_for_mesh(case["mesh_quality"])
        case["aspect"] = (
            FILM_THICKNESS_FACTOR * throat_radius_um
            / case["throat_length_um"]
        )
        (
            case["fit_parameters"],
            case["fit_covariance"],
            case["fit_x_min"],
            case["fit_x_max"],
        ) = fit_conductance_curve(case["observations"], case["aspect"])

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
        "Fitted excess-length error relative to the longest throat "
        f"(L={max(case['throat_length_um'] for case in cases):g} um)"
    )
    print("=" * 110)
    for row in sorted(
        convergence_rows,
        key=lambda item: item["throat_length_um"],
    ):
        print(
            f"{row['name']:12s} L={row['throat_length_um']:5.0f} um  "
            f"N_curve={row['number_comparison_points']:4d}  "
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
        r"Dimensionless excess length $\widehat{E}_{ij}$ [-]",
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
        r"$E_{\mathrm{RMS},\,l_{\max}}$ [%]",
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

    y_ticks = np.linspace(0.0, 3, 4)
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
        left=0.17,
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
