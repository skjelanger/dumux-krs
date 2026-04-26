#!/usr/bin/env python3
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

# ============================================================
# Plot curvature radius Ra versus bubble length Lb
# Shared power-law fit across all meshes
# ============================================================

MESH_LIST = [
    "pill2normal25_quart",
    "pill2normal40_quart",
    "pill2normal50_quart",
]

mesh_labels = {
    "pill2normal25_quart": "25µm",
    "pill2normal40_quart": "40µm",
    "pill2normal50_quart": "50µm",
}

mesh_q_markers = {
    "pill2normal25_quart": "o",
    "pill2normal40_quart": "o",
    "pill2normal50_quart": "o",
}

mesh_styles = {
    "pill2normal25_quart": dict(color="C1", marker="o"),
    "pill2normal40_quart": dict(color="C2", marker="o"),
    "pill2normal50_quart": dict(color="C0", marker="o"),
}

SCRIPT_DIR = Path(__file__).resolve().parent
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()


def throat_xy_um_for_mesh(mesh_quality: str, delta=0.00) -> float:
    if "pill2normal25_quart" in mesh_quality:
        return 25.0 #* (1.0 - delta)
    elif "pill2normal40_quart" in mesh_quality:
        return 40.0 #* (1.0 - delta)
    elif "pill2normal50_quart" in mesh_quality:
        return 50.0 #* (1.0 - delta)
    else:
        raise RuntimeError(f"Throat radius not found for {mesh_quality}")


def load_mesh_summary(mesh_quality: str):
    summary_path = (
        MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {summary_path}")

    R_list = []
    Lb_list = []
    Ra_list = []

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                R_um = float(row["R_um"])
                Lb_um = float(row["bubble_length_um"])
                Ra_um = float(row["curvature_radius_um"])
            except Exception:
                continue

            if not (
                np.isfinite(R_um)
                and np.isfinite(Lb_um)
                and np.isfinite(Ra_um)
                and Lb_um > 0.0
                and Ra_um > 0.0
            ):
                continue

            R_list.append(R_um)
            Lb_list.append(Lb_um)
            Ra_list.append(Ra_um)

    if len(Lb_list) == 0:
        raise RuntimeError(f"No valid data found in: {summary_path}")

    order = np.argsort(Lb_list)

    return (
        np.asarray(R_list, dtype=float)[order],
        np.asarray(Lb_list, dtype=float)[order],
        np.asarray(Ra_list, dtype=float)[order],
    )


def fit_power_law(x, R_inf, A, n):
    """
    Ra/Rt = R_inf + A / x^n

    where:
        x = 0.5 Lb / Rt

    As x -> infinity:
        Ra/Rt -> R_inf
    """
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    return R_inf + A / x_safe**n


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ----------------------------
# Plot data
# ----------------------------
fig, ax = plt.subplots(figsize=(7.5, 5.5))

plotted_meshes = set()
all_x = []
all_y = []

for mesh_q in MESH_LIST:
    R_um, Lb_um, Ra_um = load_mesh_summary(mesh_q)
    Rt = throat_xy_um_for_mesh(mesh_q)

    x = 0.5 * Lb_um / Rt
    y = Ra_um / Rt

    ax.scatter(
        x,
        y,
        s=60,
        edgecolors="k",
        linewidths=0.6,
        alpha=0.8,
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
    & (all_x >= 0.99)
    & (all_y > 0.0)
)

x_data = all_x[mask]
y_data = all_y[mask]

if len(x_data) < 4:
    raise RuntimeError("Not enough valid points for power-law fitting.")

y_min = float(np.min(y_data))
y_max = float(np.max(y_data))

R_inf0 = 0.95 * y_min
A0 = y_max - R_inf0
n0 = 2.0

popt, pcov = curve_fit(
    fit_power_law,
    x_data,
    y_data,
    p0=(R_inf0, A0, n0),
    bounds=(
        [0.0, 0.0, 0.0],
        [y_min, np.inf, 20.0],
    ),
    maxfev=50000,
)

R_inf_fit, A_fit, n_fit = popt
y_pred = fit_power_law(x_data, R_inf_fit, A_fit, n_fit)
fit_rmse = rmse(y_data, y_pred)

print(
    f"Power-law fit: Ra/Rt = {R_inf_fit:.6g} "
    f"+ {A_fit:.6g} / x^{n_fit:.6g}"
)
print(f"RMSE = {fit_rmse:.6g}")

xfit = np.linspace(np.min(x_data), np.max(x_data), 600)
yfit = fit_power_law(xfit, R_inf_fit, A_fit, n_fit)

ax.plot(
    xfit,
    yfit,
    color="k",
    linestyle="--",
    linewidth=2.0,
    label="Power-law fit",
)

ax.axhline(
    R_inf_fit,
    color="k",
    linestyle=":",
    linewidth=1.5,
    alpha=0.9,
)

# ----------------------------
# Text box with fitted parameters
# ----------------------------
fit_text = (
    r"Power-law fit:" "\n"
    r"$R_a/R_t = R_\infty + A x^{-n}$" "\n"
    rf"$R_\infty = {R_inf_fit:.4f}$" "\n"
    rf"$A = {A_fit:.4f}$" "\n"
    rf"$n = {n_fit:.4f}$" "\n"
    rf"RMSE $= {fit_rmse:.4g}$"
)

ax.text(
    0.97,
    0.97,
    fit_text,
    transform=ax.transAxes,
    fontsize=10.5,
    verticalalignment="top",
    horizontalalignment="right",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        edgecolor="black",
        alpha=0.9,
    ),
)

ax.set_title("Curvature radius versus bubble length")
ax.set_xlabel(r"Relative bubble half-length $x = 0.5L_b/R_t$ [-]")
ax.set_ylabel(r"Relative curvature radius $R_c/R_t$ [-]")
ax.grid(True)

legend_handles = [
    Line2D(
        [0], [0],
        color=mesh_styles[m]["color"],
        marker=mesh_styles[m]["marker"],
        linestyle="None",
        markersize=7,
        markeredgecolor="k",
        label=mesh_labels.get(m, m),
    )
    for m in MESH_LIST
    if m in plotted_meshes
]

fit_handle = Line2D(
    [0], [0],
    color="k",
    linestyle="--",
    linewidth=2.0,
    label="Shared power-law fit",
)

asymptote_handle = Line2D(
    [0], [0],
    color="k",
    linestyle=":",
    linewidth=1.5,
    label=fr"Asymptote $R_\infty={R_inf_fit:.3f}$",
)

ax.legend(
    handles=legend_handles + [fit_handle, asymptote_handle],
    loc="best",
)

plt.tight_layout()
plt.show()