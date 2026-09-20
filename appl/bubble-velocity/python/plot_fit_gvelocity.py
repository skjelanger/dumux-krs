#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fit normalized buoyancy-driven bubble velocities.

Gravity-run observations are normalized by the selected Stokes or
Hadamard--Rybczynski velocity. The fitted model combines wall resistance with
corner bypass flow and writes the pressure-correction summary used elsewhere.
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

RUN = "G21"
P_FIXED = 0
G_LIST = [1, 50, 100]
STOKES = True

MESH_LIST = [
    "pill2normalfiner25_quart",
    "pill2shortfiner25_quart",
    "pill2longfiner25_quart",
    "pill2normalfiner40_quart",
    "pill2shortfiner40_quart",
]

mesh_styles = {
    "pill2normalfiner25_quart": dict(color="C0"),
    "pill2shortfiner25_quart": dict(color="C1"),
    "pill2longfiner25_quart": dict(color="C2"),
    "pill2normalfiner40_quart": dict(color="C4"),
    "pill2shortfiner40_quart": dict(color="C5"),
}

g_markers = {
    1: "^",
    50: "^",
    100: "D",
}

MODEL_COLOR = "k"
MODEL_ALPHA = 0.8
MODEL_LW = 1.6

muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81
sigma = 0.0662

film_thickness_factor = 0.99

MAXFEV = 200000

# Pill geometry and analytical small-bubble wall corrections.
XC = film_thickness_factor
FILM_AREA = 4.0 - (2.0 * XC) ** 2
BOHLIN_SQ = 2.10444
HAPPEL_SQ = 1.903266
EQUIV = BOHLIN_SQ / HAPPEL_SQ
WALL_INV = (1.0, 2.10443, 4.42863)

# Curvature-radius fit from plot_rclb.py, with x = l_b^*.
RC_INF = 0.51389196
RC_COEFFICIENT = 0.48602611
RC_EXPONENT = 3.65354073

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DATA_DIR = (APP_DIR / "data").resolve()
MESH_BASE_DIR = (APP_DIR / "mesh").resolve()
PLOT_DIR = (APP_DIR / "plots").resolve()
OUTPUT_PATH = PLOT_DIR / "model_gvelocity.png"
PRESSURE_CORRECTION_SUMMARY_CSV = (
    DATA_DIR / f"pressure_correction_summary_run{RUN}.csv"
).resolve()

# ============================================================
# IO helpers
# ============================================================

def gtag(G: int) -> str:
    return f"n{abs(G)}" if G < 0 else f"{G}"


def write_pressure_correction_summary_csv(rows, out_path, owned_meshes):
    """Update the shared correction table without removing other mesh families."""
    owned_meshes = set(owned_meshes)
    summary_by_key = {}

    if out_path.exists():
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    mesh_quality = row["mesh_quality"]
                    gravity = int(round(float(row["gravity"])))
                    radius_um = float(row["radius_um"])
                    pressure_correction = float(row["pressureCorrection"])
                except (KeyError, TypeError, ValueError):
                    continue

                if mesh_quality in owned_meshes:
                    continue

                key = (mesh_quality, gravity, radius_um)
                summary_by_key[key] = {
                    "mesh_quality": mesh_quality,
                    "gravity": gravity,
                    "radius_um": radius_um,
                    "pressureCorrection": pressure_correction,
                }

    for row in rows:
        try:
            mesh_quality = row["mesh_quality"]
            gravity = int(round(float(row["gravity"])))
            radius_um = float(row["radius_um"])
            pressure_correction = float(row["pressureCorrection"])
        except (KeyError, TypeError, ValueError):
            continue

        if not np.isfinite(pressure_correction):
            continue

        key = (mesh_quality, gravity, radius_um)
        summary_by_key[key] = {
            "mesh_quality": mesh_quality,
            "gravity": gravity,
            "radius_um": radius_um,
            "pressureCorrection": pressure_correction,
        }

    if not summary_by_key:
        print("No pressure corrections to export.")
        return

    fieldnames = [
        "mesh_quality",
        "gravity",
        "radius_um",
        "pressureCorrection",
    ]
    summary_rows = [summary_by_key[key] for key in sorted(summary_by_key)]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(
        f"Saved pressure correction summary: {out_path} "
        f"({len(rows)} current-script rows, {len(summary_rows)} total rows)"
    )


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "normal25" in mesh_quality or "finer25" in mesh_quality:
        return 25.0
    if "normal40" in mesh_quality or "finer40" in mesh_quality:
        return 40.0
    if "normal50" in mesh_quality or "finer50" in mesh_quality:
        return 50.0
    raise RuntimeError(f"Throat radius not found for {mesh_quality}")


def throat_L_um_for_mesh(mesh_quality: str) -> float:
    if "normalfiner" in mesh_quality:
        return 200.0
    if "short" in mesh_quality:
        return 100.0
    if "long" in mesh_quality:
        return 300.0
    raise RuntimeError(f"Throat length not found for {mesh_quality}")


def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    summary_path = (
        MESH_BASE_DIR / mesh_quality / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {summary_path}")

    out = {}

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                r_key = int(round(float(row["R_um"])))
                L_um = float(row["bubble_length_um"])
                Rc_um = float(row["curvature_radius_um"])
            except Exception:
                continue

            try:
                Aw_um2 = float(row["cross_section_area_z0"]) * 4.0 * 1e12
            except Exception:
                try:
                    Aw_um2 = float(row["wetting_area_z0"]) * 4.0 * 1e12
                except Exception:
                    Aw_um2 = float(row["wetting_area_zmid"]) * 1e12

            out[r_key] = {
                "bubble_length_um": L_um,
                "curvature_radius_um": Rc_um,
                "wetting_area_um2": Aw_um2,
            }

    if not out:
        raise RuntimeError(f"No valid mesh summary data found in: {summary_path}")

    return out


def load_dataset(mesh_quality: str, G: int, P: int = 0):
    csv_path = (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{gtag(G)}G_{P_FIXED}Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r, ub, vb, qw, c, pcorr = [], [], [], [], [], []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue

            try:
                gf = float(row.get("gForce", G))
                dpf = float(row.get("drivingPressure", P))

                if abs(gf - G) > 1e-9:
                    continue
                if abs(dpf - P) > 1e-9:
                    continue

                r_val = float(row["radius_um"])
                ub_val = float(row["bubbleVelocity"])
                qw_val = float(row["waterFlux"])
                c_val = float(row["conductance"])
            except Exception:
                continue

            try:
                pcorr_val = float(row["pressureCorrection"])
            except (KeyError, TypeError, ValueError):
                pcorr_val = np.nan

            try:
                # Keep the same full-volume conversion used in your script.
                vb_val = 4.0 * float(row["bubbleVolume"]) * (1e6)**3
            except Exception:
                vb_val = (4.0 / 3.0) * np.pi * r_val**3

            if (
                not np.isfinite(r_val)
                or not np.isfinite(ub_val)
                or not np.isfinite(qw_val)
            ):
                continue

            r.append(r_val)
            ub.append(ub_val)
            vb.append(vb_val)
            qw.append(qw_val)
            c.append(c_val)
            pcorr.append(pcorr_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)

    return (
        np.asarray(r, dtype=float)[order],
        np.asarray(ub, dtype=float)[order],
        np.asarray(vb, dtype=float)[order],
        np.asarray(qw, dtype=float)[order],
        np.asarray(c, dtype=float)[order],
        np.asarray(pcorr, dtype=float)[order],
    ), csv_path


def occupied_fraction_from_summary(R_um, summary_lookup, throat_xy_um):
    R_um = np.asarray(R_um, dtype=float)
    x = np.full_like(R_um, np.nan, dtype=float)

    Rt = throat_xy_um

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Lb = row["bubble_length_um"]
        x[i] = 0.5 * Lb / (Rt*film_thickness_factor)

    return x


# ============================================================
# Velocity scales
# ============================================================

def HR_velocity(Vb_um3: np.ndarray, G: float = 1.0) -> np.ndarray:
    """Hadamard-Rybczynski terminal velocity [m/s]."""
    Vb_um3 = np.asarray(Vb_um3, dtype=float)

    if np.any(Vb_um3 < 0.0):
        raise ValueError("Bubble volume must be non-negative.")

    R_um = ((3.0 * Vb_um3) / (4.0 * np.pi))**(1.0 / 3.0)
    R_m = R_um * 1e-6

    viscosity_factor = (muw + mun) / (2.0 * muw + 3.0 * mun)

    return (
        (2.0 / 3.0)
        * R_m**2
        * (g0 * G)
        * drho
        / muw
        * viscosity_factor
    )


def stokes_velocity(Vb_um3: np.ndarray, G: float = 1.0) -> np.ndarray:
    """Stokes terminal velocity [m/s] for a no-slip sphere."""
    Vb_um3 = np.asarray(Vb_um3, dtype=float)

    if np.any(Vb_um3 < 0.0):
        raise ValueError("Bubble volume must be non-negative.")

    R_um = ((3.0 * Vb_um3) / (4.0 * np.pi))**(1.0 / 3.0)
    R_m = R_um * 1e-6

    return (
        (2.0 / 9.0)
        * R_m**2
        * (g0 * G)
        * drho
        / muw
    )


# ============================================================
# Fit helpers
# ============================================================

def rmse_log(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & (y_true > 0.0)
        & (y_pred > 0.0)
    )

    if np.count_nonzero(mask) == 0:
        return np.inf

    return float(np.sqrt(np.mean((np.log(y_true[mask]) - np.log(y_pred[mask]))**2)))


def make_log_fit_func(func):
    def wrapped(x, *params):
        y = func(x, *params)
        return np.log(np.maximum(y, 1e-300))

    return wrapped


def rc_over_r(x):
    """Pill corner curvature radius normalized by the effective throat radius."""
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)
    mask = x > XC
    result[mask] = (RC_INF + RC_COEFFICIENT * x[mask] ** (-RC_EXPONENT))
    return result


def areas(x):
    """Bubble and wetting areas normalized by the effective throat radius squared."""
    x = np.asarray(x, dtype=float)
    corner = 4.0 * (1.0 - np.pi / 4.0) * rc_over_r(x) ** 2
    sphere_bubble = np.pi * np.minimum(x, 1.0) ** 2
    pill_bubble = 4.0 - FILM_AREA - corner

    return (
        np.where(x <= XC, sphere_bubble, pill_bubble),
        np.where(x <= XC, 4.0 - sphere_bubble, FILM_AREA + corner),
    )


def lambda_square(x):
    """Sphere confinement based on the physical square-duct half-width."""
    return film_thickness_factor * np.asarray(x, dtype=float)


def f_buoy_happel(x, a, n, m):
    """Happel-Bart square-duct wall resistance plus corner bypass."""
    x = np.asarray(x, dtype=float)
    bubble_area, wetting_area = areas(x)
    wall = 1.0 + HAPPEL_SQ * lambda_square(x)
    bypass = a * (bubble_area / wetting_area) ** n * (2.0 * x) ** m
    return 1.0 / (wall + bypass)


def f_buoy_happel_limit(x):
    """Direct Happel-Bart square-duct limit without corner bypass."""
    return 1.0 / (1.0 + HAPPEL_SQ * lambda_square(x))


def f_buoy_bohlin(x, a, n, m):
    """Rescaled Bohlin-inspired wall resistance plus corner bypass."""
    x = np.asarray(x, dtype=float)
    bubble_area, wetting_area = areas(x)
    lam = lambda_square(x) / EQUIV
    wall = WALL_INV[0] + WALL_INV[1] * lam + WALL_INV[2] * lam**2
    bypass = a * (bubble_area / wetting_area) ** n * (2.0 * x) ** m
    return 1.0 / (wall + bypass)


def f_buoy_bohlin_limit(x):
    """Rescaled Bohlin-inspired quadratic resistance without corner bypass."""
    x = np.asarray(x, dtype=float)
    lam = lambda_square(x) / EQUIV
    return 1.0 / (WALL_INV[0] + WALL_INV[1] * lam + WALL_INV[2] * lam**2)


# ============================================================
# Load data
# ============================================================

rows = []
pressure_correction_rows = []
plotted_meshes = set()
plotted_gravities = set()

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Rt_um = throat_xy_um

    for G in G_LIST:
        data, csv_path = load_dataset(mesh_q, G, P_FIXED)

        if data is None:
            print(
                f"Missing dataset: {mesh_q}_{gtag(G)}G_{P_FIXED}Pa "
                f"-> {csv_path}"
            )
            continue

        R_um, Ub, Vb, Qw, C, Pcorr = data

        for radius_um, pressure_correction in zip(R_um, Pcorr):
            if not np.isfinite(pressure_correction):
                continue
            pressure_correction_rows.append({
                "mesh_quality": mesh_q,
                "gravity": G,
                "radius_um": float(radius_um),
                "pressureCorrection": float(pressure_correction),
            })

        x = occupied_fraction_from_summary(
            R_um,
            summary_lookup,
            throat_xy_um,
        )

        if STOKES:
            Uscale = stokes_velocity(Vb, G)
        else:
            Uscale = HR_velocity(Vb, G)

        base_y = np.abs(Ub / Uscale)

        rows.append({
            "mesh_q": mesh_q,
            "G": G,
            "x": x,
            "base_y": base_y,
        })

        plotted_meshes.add(mesh_q)
        plotted_gravities.add(G)

if not rows:
    raise RuntimeError("No data loaded.")

write_pressure_correction_summary_csv(
    pressure_correction_rows,
    PRESSURE_CORRECTION_SUMMARY_CSV,
    MESH_LIST,
)


# ============================================================
# Fit direct velocity normalization
# ============================================================

def collect_fit_data(rows):
    all_x = []
    all_y = []
    per_row_plot = []

    for row in rows:
        x = np.asarray(row["x"], dtype=float)
        y = np.asarray(row["base_y"], dtype=float)

        base_mask = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x > 0.0)
            & (y > 0.0)
        )

        all_x.extend(x[base_mask].tolist())
        all_y.extend(y[base_mask].tolist())

        per_row_plot.append({
            "mesh_q": row["mesh_q"],
            "G": row["G"],
            "x": x,
            "y": y,
        })

    return (
        np.asarray(all_x, dtype=float),
        np.asarray(all_y, dtype=float),
        per_row_plot,
    )

normalization_label = "|Ub/Us|" if STOKES else "|Ub/UHR|"
x_fit_data, y_fit_data, per_row_plot = collect_fit_data(rows)

if len(x_fit_data) < 4:
    raise RuntimeError("Not enough valid data for the rescaled Bohlin buoyancy fit.")

bohlin_parameters, bohlin_covariance = curve_fit(
    make_log_fit_func(f_buoy_bohlin),
    x_fit_data,
    np.log(y_fit_data),
    p0=(1.0, 1.0, 1.0),
    bounds=((0.0, 0.0, 0.0), (1e6, 20.0, 20.0)),
    maxfev=MAXFEV,
)

a_fit, n_fit, m_fit = bohlin_parameters
fit_rmse = rmse_log(
    y_fit_data,
    f_buoy_bohlin(x_fit_data, *bohlin_parameters),
)

print(f"Fitting direct buoyancy velocity normalization: {normalization_label}")
print("\nRescaled Bohlin-inspired wall-correction fit")
print("=" * 100)
print(f"RMSE [log] : {fit_rmse:.8g}")
print(f"a          : {a_fit:.8g}")
print(f"n          : {n_fit:.8g}")
print(f"m          : {m_fit:.8g}")
print("\nf_buoy(x) = 1 / [1 + 2.10443 lambda + 4.42863 lambda^2")
print("                 + a (Ab/Aw)^n (2x)^m]")
print(f"lambda_square = {film_thickness_factor} x")
print(f"lambda = lambda_square / {EQUIV:.8g}")

# ============================================================
# Plot best split case
# ============================================================

fig, (ax, ax_error) = plt.subplots(
    2,
    1,
    figsize=(6, 6),
    height_ratios=[2.5, 1.0],
    sharex=True,
)

relative_errors = []

for drow in per_row_plot:
    mesh_q = drow["mesh_q"]
    G = drow["G"]
    x = np.asarray(drow["x"], dtype=float)
    y = np.asarray(drow["y"], dtype=float)

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > 0.0)
        & (y > 0.0)
    )

    ax.scatter(
        x[mask],
        y[mask],
        s=92,
        marker=g_markers.get(G, "o"),
        color=mesh_styles[mesh_q]["color"],
        edgecolor="white",
        linewidths=0.6,
    )

    y_model = f_buoy_bohlin(x[mask], *bohlin_parameters)
    relative_error = 100.0 * (y[mask] / y_model - 1.0)
    relative_errors.extend(relative_error.tolist())

    ax_error.scatter(
        x[mask],
        relative_error,
        s=87,
        marker=g_markers.get(G, "o"),
        color=mesh_styles[mesh_q]["color"],
        edgecolor="white",
        linewidths=0.6,
        zorder=2,
    )


xfit = np.linspace(0.0, max(3.0, float(np.max(x_fit_data))), 800)
yfit = f_buoy_bohlin(xfit, *bohlin_parameters)
valid_fit = np.isfinite(yfit) & (yfit > 0.0)

ax.plot(
    xfit[valid_fit],
    yfit[valid_fit],
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    label="Model fit",
    alpha=MODEL_ALPHA,
)

xfit_limits = np.linspace(0.0, XC, 400)
ax.plot(
    xfit_limits,
    f_buoy_bohlin_limit(xfit_limits),
    color="C3",
    linestyle="--",
    linewidth=2.0,
    label="Bohlin limit",
    zorder=10,
)

# ax.plot(
#     xfit_limits,
#     f_buoy_happel_limit(xfit_limits),
#     color="C6",
#     linestyle="--",
#     linewidth=2.0,
#     label="Happel-Bart limit",
#     zorder=9,
# )


# ax.set_title("Bubble buoyancy velocity", fontsize=12,)

if STOKES:
    ax.set_ylabel(r"Buoyancy velocity $f_{buoy,ij}$ [-]", fontsize=14)
else:
    ax.set_ylabel(r"Buoyancy velocity $f_{buoy,ij}$ [-]", fontsize=14)

ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)

ax.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")
ax.set_yscale("log")
ax.set_ylim(1.0e-4, 1.0)
ax.set_xlim(0.0, 2.8)

relative_errors = np.asarray(relative_errors, dtype=float)
error_limit = max(5.0, 5.0 * np.ceil(np.max(np.abs(relative_errors)) / 5.0))
ax_error.axhline(0.0, color="0.6", linewidth=1.0, zorder=1)
ax_error.set_xlabel(r"Relative bubble length $l_{b,ij}^*$ [-]", fontsize=14)
ax_error.set_ylabel("Fit error [%]", fontsize=14)
ax_error.tick_params(axis="both", which="major", labelsize=12)
ax_error.tick_params(axis="both", which="minor", labelsize=12)
ax_error.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")
ax_error.set_xlim(0.0, 2.8)
ax_error.set_ylim(-10, 10)


def unique_by_label(handles):
    out = {}

    for handle in handles:
        label = handle.get_label()
        if label not in out:
            out[label] = handle

    return list(out.values())


# Throat-geometry handles
mesh_handles = []

for mesh_q in MESH_LIST:
    if mesh_q not in plotted_meshes:
        continue

    Lt = throat_L_um_for_mesh(mesh_q)
    Rt = throat_xy_um_for_mesh(mesh_q)

    mesh_handles.append(
        Line2D(
            [0],
            [0],
            color=mesh_styles[mesh_q]["color"],
            linestyle="None",
            marker="^",
            markerfacecolor=mesh_styles[mesh_q]["color"],
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=9,
            label=rf"${Lt:.0f}\qquad {Rt:.0f}$",
        )
    )


g_handles = [
    Line2D(
        [0],
        [0],
        color="k",
        linestyle="None",
        marker=g_markers.get(G, "o"),
        markersize=9,
        markeredgecolor="k",
        label=f"{G}G",
    )
    for G in G_LIST
    if G in plotted_gravities
]

mesh_bbox = (0.98, 0.98)
g_bbox = (0.02, 0.02)
l_bbox = (0.02, 0.02)

mesh_legend = ax.legend(
    handles=mesh_handles,
    title=(
        "$\quad l_{ij}\,[\mu\mathrm{m}]"
        "\quad r_{ij}\,[\mu\mathrm{m}]$"
    ),
    loc="upper right",
    bbox_to_anchor=mesh_bbox,
    borderaxespad=0.0,
    fontsize=12,
    title_fontsize=12,
)

mesh_legend._legend_box.align = "left"
ax.add_artist(mesh_legend)

# g_legend = ax.legend(
#     handles=g_handles,
#     title="Gravity",
#     loc="lower left",
#     bbox_to_anchor=g_bbox,
#     borderaxespad=0.0,
#     fontsize=12,
#     title_fontsize=12,
# )

# g_legend._legend_box.align = "left"
# ax.add_artist(g_legend)

# Fit handles
fit_handles = [
    Line2D(
        [0],
        [0],
        color=MODEL_COLOR,
        linestyle="--",
        linewidth=MODEL_LW,
        label="Model fit",
        alpha=MODEL_ALPHA,
    ),
    Line2D(
        [0],
        [0],
        color="C3",
        linestyle="--",
        linewidth=2.0,
        label="Bohlin limit",
    ),
    # Line2D(
    #     [0],
    #     [0],
    #     color="C6",
    #     linestyle="--",
    #     linewidth=2.0,
    #     label="Happel-Bart",
    # ),
]

lines_legend = ax.legend(
    handles=fit_handles,
    loc="lower left",
    bbox_to_anchor=l_bbox,
    borderaxespad=0.0,
    fontsize=12,
)

plt.tight_layout()
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300)
print(f"Saved figure: {OUTPUT_PATH}")
plt.show()
