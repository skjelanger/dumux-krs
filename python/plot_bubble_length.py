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
# Plot bubble length Lb versus bubble radius R
# Shared fit across all meshes
#
# x-axis:
#   R/Rt
#
# y-axis:
#   0.5 Lb/Rt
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


def throat_xy_um_for_mesh(mesh_quality: str, delta=0.01) -> float:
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
                and R_um > 0.0
                and Lb_um > 0.0
                and Ra_um > 0.0
            ):
                continue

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

def fit_power_law(x, A, n, B):
    """
    Bubble length model:

        0.5 Lb/Rt = A * (R/Rt)^n + B

    where:
        x = R/Rt
    """
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    return A * x_safe**n + B


def fit_power_no_offset(x, A, n):
    """
    Bubble length model:

        0.5 Lb/Rt = A * (R/Rt)^n
    """
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    return A * x_safe**n


def fit_linear(x, A, B):
    """
    Bubble length model:

        0.5 Lb/Rt = A * (R/Rt) + B
    """
    x = np.asarray(x, dtype=float)
    return A * x + B


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ============================================================
# Plot data
# ============================================================

fig, ax = plt.subplots(figsize=(7.5, 5.5))

plotted_meshes = set()
all_x = []
all_y = []

for mesh_q in MESH_LIST:
    R_um, Lb_um, Ra_um = load_mesh_summary(mesh_q)
    Rt = throat_xy_um_for_mesh(mesh_q, delta=0.01)

    x = R_um / Rt
    y = 0.5 * Lb_um / Rt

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
    raise RuntimeError("Not enough valid points for fitting.")


# ============================================================
# Fit several candidate length models
# ============================================================

fit_specs = [
    {
        "name": "power law + offset",
        "func": fit_power_law,
        "p0": (1.0, 3.0, 0.0),
        "bounds": ([0.0, 0.0, -np.inf], [np.inf, 10.0, np.inf]),
        "style": dict(color="k", linestyle="--", linewidth=2.0),
    },
    {
        "name": "power law",
        "func": fit_power_no_offset,
        "p0": (1.0, 3.0),
        "bounds": ([0.0, 0.0], [np.inf, 10.0]),
        "style": dict(color="C3", linestyle="-.", linewidth=1.8),
    },
    {
        "name": "linear",
        "func": fit_linear,
        "p0": (1.0, 0.0),
        "bounds": ([-np.inf, -np.inf], [np.inf, np.inf]),
        "style": dict(color="C4", linestyle=":", linewidth=2.0),
    },
]

results = []

print("\nBubble-length fit results")
print("=" * 90)

for spec in fit_specs:
    try:
        popt, pcov = curve_fit(
            spec["func"],
            x_data,
            y_data,
            p0=spec["p0"],
            bounds=spec["bounds"],
            maxfev=50000,
        )

        y_pred = spec["func"](x_data, *popt)
        err = rmse(y_data, y_pred)

        results.append({
            "name": spec["name"],
            "func": spec["func"],
            "popt": popt,
            "rmse": err,
            "style": spec["style"],
        })

        print(f"{spec['name']:22s} RMSE = {err:.6g}    params = {popt}")

    except Exception as e:
        print(f"{spec['name']:22s} FAILED: {e}")

if not results:
    raise RuntimeError("All fits failed.")

results = sorted(results, key=lambda d: d["rmse"])
best = results[0]

print("=" * 90)
print(f"Best fit: {best['name']}    RMSE = {best['rmse']:.6g}")
print("=" * 90)

xfit = np.linspace(np.min(x_data), np.max(x_data), 600)

# Plot only best fit
yfit = best["func"](xfit, *best["popt"])

ax.plot(
    xfit,
    yfit,
    color="k",
    linestyle="--",
    linewidth=2.0,
    label=f"Best fit: {best['name']}",
)


# ============================================================
# Text box with fitted parameters
# ============================================================

if best["name"] == "power law + offset":
    A_fit, n_fit, B_fit = best["popt"]
    fit_text = (
        r"Best fit:" "\n"
        r"$0.5L_b/R_t = A(R/R_t)^n + B$" "\n"
        rf"$A = {A_fit:.4f}$" "\n"
        rf"$n = {n_fit:.4f}$" "\n"
        rf"$B = {B_fit:.4f}$" "\n"
        rf"RMSE $= {best['rmse']:.4g}$"
    )
elif best["name"] == "power law":
    A_fit, n_fit = best["popt"]
    fit_text = (
        r"Best fit:" "\n"
        r"$0.5L_b/R_t = A(R/R_t)^n$" "\n"
        rf"$A = {A_fit:.4f}$" "\n"
        rf"$n = {n_fit:.4f}$" "\n"
        rf"RMSE $= {best['rmse']:.4g}$"
    )
else:
    A_fit, B_fit = best["popt"]
    fit_text = (
        r"Best fit:" "\n"
        r"$0.5L_b/R_t = A(R/R_t) + B$" "\n"
        rf"$A = {A_fit:.4f}$" "\n"
        rf"$B = {B_fit:.4f}$" "\n"
        rf"RMSE $= {best['rmse']:.4g}$"
    )

ax.text(
    0.9,
    0.3,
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


# ============================================================
# Formatting
# ============================================================

ax.set_title("Bubble length versus bubble radius")
ax.set_xlabel(r"Relative bubble radius $R/R_t$ [-]")
ax.set_ylabel(r"Relative bubble half-length $0.5L_b/R_t$ [-]")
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
    label=f"Best fit: {best['name']}",
)

ax.legend(
    handles=legend_handles + [fit_handle],
    loc="best",
)

plt.tight_layout()
plt.show()