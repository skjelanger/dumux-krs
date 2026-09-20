#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fit bubble length from generated pill-bubble mesh summaries.

Several candidate functions are compared across throat geometries. The script
ranks the fits, reports their errors, and plots bubble length against the
equivalent bubble radius using the best model.
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

MESH_LIST = [
    "pill2normalnormal25_quart",
    "pill2shortnormal25_quart",
    "pill2longnormal25_quart",
    "pill2normalnormal40_quart",
    "pill2shortnormal40_quart",
]

mesh_styles = {
    "pill2normalnormal25_quart": dict(color="C0"),
    "pill2shortnormal25_quart": dict(color="C1"),
    "pill2longnormal25_quart": dict(color="C2"),
    "pill2normalnormal40_quart": dict(color="C4"),
    "pill2shortnormal40_quart": dict(color="C5"),
}

mesh_labels = {
    "pill2normalnormal25_quart": "$r_{ij}: 25µm,\, l_{ij}: 200µm$",
    "pill2shortnormal25_quart": "$r_{ij}: 25µm,\, l_{ij}: 100µm$",
    "pill2longnormal25_quart": "$r_{ij}: 25µm,\, l_{ij}: 300µm$",
    "pill2normalnormal40_quart": "$r_{ij}: 40µm,\, l_{ij}: 200µm$",
    "pill2shortnormal40_quart": "$r_{ij}: 40µm,\, l_{ij}: 100µm$",
}


MAXFEV = 50000
XCUT = (1.0)

MODEL_COLOR = "k"
MODEL_ALPHA = 0.8
MODEL_LW = 1.5

# Keep the canvas and axes rectangle identical to plot_rclb.py.  Using
# tight_layout() here would make the axes size depend on the label/tick widths.
FIGSIZE = (6, 5)
FIG_DPI = 300
SUBPLOT_MARGINS = dict(left=0.14, right=0.97, bottom=0.14, top=0.97)

SCRIPT_DIR = Path(__file__).resolve().parent
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "normal25" in mesh_quality or "pill2short25_quart" in mesh_quality:
        return 25.0
    if "normal40" in mesh_quality or "pill2short40_quart" in mesh_quality:
        return 40.0
    if "normal50" in mesh_quality:
        return 50.0
    raise RuntimeError(f"Throat radius not found for {mesh_quality}")


def throat_L_um_for_mesh(mesh_quality: str) -> float:
    if "normalnormal" in mesh_quality or "pill2normal" in mesh_quality:
        return 200.0
    if "short" in mesh_quality:
        return 100.0
    if "long" in mesh_quality:
        return 300.0
    raise RuntimeError(f"Throat length not found for {mesh_quality}")


def load_mesh_summary(mesh_quality: str):
    summary_path = (
        MESH_BASE_DIR / mesh_quality / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {summary_path}")

    R_list, Lb_list, Ra_list = [], [], []

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                R_um = float(row["R_um"])
                Lb_um = float(row["bubble_length_um"])
                Ra_um = float(row["curvature_radius_um"])
            except Exception:
                continue

            if (
                np.isfinite(R_um)
                and np.isfinite(Lb_um)
                and np.isfinite(Ra_um)
                and R_um > 0.0
                and Lb_um > 0.0
                and Ra_um > 0.0
            ):
                R_list.append(R_um)
                Lb_list.append(Lb_um)
                Ra_list.append(Ra_um)

    if len(Lb_list) == 0:
        raise RuntimeError(f"No valid data found in: {summary_path}")

    order = np.argsort(R_list)

    return (
        np.asarray(R_list, dtype=float)[order],
        np.asarray(Lb_list, dtype=float)[order],
        np.asarray(Ra_list, dtype=float)[order],
    )


# ============================================================
# Fit functions
# ============================================================

def fit_constant(x, A):
    x = np.asarray(x, dtype=float)
    return A + 0.0 * x


def fit_linear(x, A, B):
    x = np.asarray(x, dtype=float)
    return A * x + B


def fit_quadratic(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B * x + C * x**2


def fit_power_law(x, A, n, B):
    x = np.asarray(x, dtype=float)
    return A * x**n + B


def fit_power_no_offset(x, A, n):
    x = np.asarray(x, dtype=float)
    return A * x**n


def fit_power_fixed_offset(x, A, n):
    x = np.asarray(x, dtype=float)
    return A * x**n + 0.5


def fit_inverse_power_offset(x, y0, A, n):
    x = np.asarray(x, dtype=float)
    return y0 + A / x**n


def fit_exponential_offset(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B * np.exp(C * x)


def fit_exponential_decay(x, y0, A, lam):
    x = np.asarray(x, dtype=float)
    lam = float(lam)
    return y0 + A * np.exp(-x / lam)


def fit_logarithm(x, A, B):
    x = np.asarray(x, dtype=float)
    return A + B * np.log(x)


def fit_saturating_exp(x, y0, A, lam):
    x = np.asarray(x, dtype=float)
    lam = float(lam)
    return y0 + A * (1.0 - np.exp(-x / lam))


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)

    if np.count_nonzero(mask) == 0:
        return np.inf

    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)

    if np.count_nonzero(mask) == 0:
        return np.inf

    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)

    if np.count_nonzero(mask) < 2:
        return np.nan

    yt = y_true[mask]
    yp = y_pred[mask]

    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)

    if ss_tot <= 0.0:
        return np.nan

    return float(1.0 - ss_res / ss_tot)


fit_specs = [
    {
        "name": "constant",
        "func": fit_constant,
        "p0": (1.0,),
        "bounds": ([0.0], [np.inf]),
    },
    {
        "name": "linear",
        "func": fit_linear,
        "p0": (1.0, 0.0),
        "bounds": ([-np.inf, -np.inf], [np.inf, np.inf]),
    },
    {
        "name": "quadratic",
        "func": fit_quadratic,
        "p0": (0.0, 1.0, 0.0),
        "bounds": ([-np.inf, -np.inf, -np.inf], [np.inf, np.inf, np.inf]),
    },
    {
        "name": "power law + offset",
        "func": fit_power_law,
        "p0": (0.5, 3.0, 0.5),
        "bounds": ([0.0, -20.0, -np.inf], [np.inf, 20.0, np.inf]),
    },
    {
        "name": "power law",
        "func": fit_power_no_offset,
        "p0": (0.5, 3.0),
        "bounds": ([0.0, -20.0], [np.inf, 20.0]),
    },
    {
        "name": "power law + fixed 0.5 offset",
        "func": fit_power_fixed_offset,
        "p0": (0.5, 3.0),
        "bounds": ([0.0, -20.0], [np.inf, 20.0]),
    },
    {
        "name": "inverse power + offset",
        "func": fit_inverse_power_offset,
        "p0": (0.5, 1.0, 2.0),
        "bounds": ([0.0, -np.inf, 0.0], [np.inf, np.inf, 20.0]),
    },
    {
        "name": "exponential offset",
        "func": fit_exponential_offset,
        "p0": (0.5, 1.0, 0.5),
        "bounds": ([-np.inf, -np.inf, -100.0], [np.inf, np.inf, 100.0]),
    },
    {
        "name": "exponential decay",
        "func": fit_exponential_decay,
        "p0": (0.5, 1.0, 1.0),
        "bounds": ([0.0, -np.inf, 0.0], [np.inf, np.inf, 100.0]),
    },
    {
        "name": "saturating exponential",
        "func": fit_saturating_exp,
        "p0": (0.5, 1.0, 1.0),
        "bounds": ([-np.inf, -np.inf, 0.0], [np.inf, np.inf, 100.0]),
    },
    {
        "name": "logarithm",
        "func": fit_logarithm,
        "p0": (0.5, 1.0),
        "bounds": ([-np.inf, -np.inf], [np.inf, np.inf]),
    },
]


def format_equation(name, popt):
    if name == "constant":
        A, = popt
        return rf"$y={A:.3g}$"

    if name == "linear":
        A, B = popt
        return rf"$y={A:.3g}x+{B:.3g}$"

    if name == "quadratic":
        A, B, C = popt
        return rf"$y={A:.3g}+{B:.3g}x+{C:.3g}x^2$"

    if name == "power law + offset":
        A, n, B = popt
        return rf"$y={A:.3g}x^{{{n:.3g}}}+{B:.3g}$"

    if name == "power law":
        A, n = popt
        return rf"$y={A:.3g}x^{{{n:.3g}}}$"

    if name == "power law + fixed 0.5 offset":
        A, n = popt
        return rf"$y={A:.3g}x^{{{n:.3g}}}+0.5$"

    if name == "inverse power + offset":
        y0, A, n = popt
        return rf"$y={y0:.3g}+{A:.3g}/x^{{{n:.3g}}}$"

    if name == "exponential offset":
        A, B, C = popt
        return rf"$y={A:.3g}+{B:.3g}\exp({C:.3g}x)$"

    if name == "exponential decay":
        y0, A, lam = popt
        return rf"$y={y0:.3g}+{A:.3g}\exp(-x/{lam:.3g})$"

    if name == "saturating exponential":
        y0, A, lam = popt
        return rf"$y={y0:.3g}+{A:.3g}(1-\exp(-x/{lam:.3g}))$"

    if name == "logarithm":
        A, B = popt
        return rf"$y={A:.3g}+{B:.3g}\log(x)$"

    return f"{name}: {np.array2string(popt, precision=4)}"


# ============================================================
# Load and plot data
# ============================================================

fig, ax = plt.subplots(figsize=FIGSIZE)
fig.subplots_adjust(**SUBPLOT_MARGINS)

plotted_meshes = set()
all_x = []
all_y = []

for mesh_q in MESH_LIST:
    R_um, Lb_um, Ra_um = load_mesh_summary(mesh_q)
    Rt = throat_xy_um_for_mesh(mesh_q)
    Lt = throat_L_um_for_mesh(mesh_q)

    x = R_um / (Rt*0.99)
    y = 0.5 * Lb_um / (Rt*0.99)

    ax.scatter(
        x,
        y,
        s=80,
        edgecolor="white",
        linewidths=0.6,
        label=mesh_labels.get(mesh_q, mesh_q),
        **mesh_styles.get(mesh_q, {}),
    )

    all_x.extend(x.tolist())
    all_y.extend(y.tolist())
    plotted_meshes.add(mesh_q)

all_x = np.asarray(all_x, dtype=float)
all_y = np.asarray(all_y, dtype=float)

mask = (
    np.isfinite(all_x)
    & np.isfinite(all_y)
    & (all_x > XCUT)
    & (all_y > 0.0)
)

x_data = all_x[mask]
y_data = all_y[mask]

if len(x_data) < 4:
    raise RuntimeError("Not enough valid points for fitting.")


# ============================================================
# Fit all candidates
# ============================================================

results = []

print("\nBubble-length fit ranking")
print("=" * 120)

for spec in fit_specs:
    try:
        popt, _ = curve_fit(
            spec["func"],
            x_data,
            y_data,
            p0=spec["p0"],
            bounds=spec["bounds"],
            maxfev=MAXFEV,
        )

        y_pred = spec["func"](x_data, *popt)

        result = {
            "name": spec["name"],
            "func": spec["func"],
            "popt": popt,
            "rmse": rmse(y_data, y_pred),
            "mae": mae(y_data, y_pred),
            "r2": r2_score(y_data, y_pred),
        }

        results.append(result)

    except Exception as e:
        print(f"FAILED: {spec['name']}: {e}")

if not results:
    raise RuntimeError("All fits failed.")

results = sorted(results, key=lambda d: d["rmse"])

for i, res in enumerate(results, start=1):
    print(
        f"{i:2d}. {res['name']:32s} "
        f"RMSE={res['rmse']:.8g}  "
        f"MAE={res['mae']:.8g}  "
        f"R2={res['r2']:.8g}  "
        f"params={np.array2string(res['popt'], precision=8)}"
    )

best = results[0]

print("\nBest fit")
print("=" * 120)
print(f"Model : {best['name']}")
print(f"RMSE  : {best['rmse']:.8g}")
print(f"MAE   : {best['mae']:.8g}")
print(f"R2    : {best['r2']:.8g}")
print(f"Pars  : {best['popt']}")
print(f"Eqn   : {format_equation(best['name'], best['popt'])}")


# ============================================================
# Plot best fit
# ============================================================

xfit = np.linspace(np.min(x_data), np.max(x_data), 800)
yfit = best["func"](xfit, *best["popt"])
valid_fit = np.isfinite(yfit)

ax.plot(
    xfit[valid_fit],
    yfit[valid_fit],
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    alpha=MODEL_ALPHA,
    label=f"Model fit",
)

ax.set_xlabel(r"Relative bubble radius $r_{b}/r_{ij}^*$ [-]", fontsize=14)
ax.set_ylabel(r"Relative bubble length $l_{b,ij}^*$ [-]", fontsize=14)

ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)

ax.set_xticks([0.0, 0.5,1.0,1.5,2.0])

ax.set_xlim(0.0, 2.0)
ax.set_ylim(0.0, 2.8)
ax.grid(True)

mesh_bbox = (0.98, 0.02)
l_bbox = (0.02, 0.98)

# pressure and throat handles
mesh_handles = []
for k in MESH_LIST:
    if k not in plotted_meshes:
        continue

    Lt = throat_L_um_for_mesh(k)
    Rt = throat_xy_um_for_mesh(k)

    mesh_handles.append(
        Line2D(
            [0], [0],
            color=mesh_styles[k]["color"],
            linestyle="None",
            marker="o",
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=9,
            label=rf"${Lt:.0f}\qquad {Rt:.0f}$",
        )
    )

mesh_legend = ax.legend(
    handles=mesh_handles,
    title=(
        #"Throat geometry\n"
        r"$\quad l_{ij}\,[\mu\mathrm{m}]\quad r_{ij}\,[\mu\mathrm{m}]$"
    ),
    loc="lower right",
    bbox_to_anchor=mesh_bbox,
    borderaxespad=0.0,
    fontsize=12,
    title_fontsize=12,
)

mesh_legend._legend_box.align = "left"
ax.add_artist(mesh_legend)

# fit legends
fit_handles = [
    # Line2D(
    #     [0], [0],
    #     color="k",
    #     linestyle=":",
    #     linewidth=1.5,
    #     label=rf"$x_c={XCUT}$",
    # ),
    Line2D(
        [0], [0],
        color=MODEL_COLOR,
        linestyle="--",
        linewidth=MODEL_LW,
        alpha=MODEL_ALPHA,
        label=f"Model fit",
    ),
]

lines_legend = ax.legend(
    handles= fit_handles,
    #title="Model fits",
    loc="upper left",
    bbox_to_anchor=l_bbox,
    borderaxespad=0.0,
    fontsize=12
)

ax.add_artist(lines_legend)

# text
fit_text = (
    format_equation(best["name"], best["popt"])
    + "\n"
    + rf"RMSE $= {best['rmse']:.3g}$"
)

# ax.text(
#     0.96,
#     0.04,
#     fit_text,
#     transform=ax.transAxes,
#     fontsize=12.0,
#     verticalalignment="bottom",
#     horizontalalignment="right",
#     bbox=dict(
#         boxstyle="round",
#         facecolor="white",
#         edgecolor="black",
#         alpha=0.9,
#     ),
# )

fig.savefig('/mnt/c/Users/Kristoffer/Pictures/paper2/bubble_length.png', dpi=FIG_DPI)
plt.show()
