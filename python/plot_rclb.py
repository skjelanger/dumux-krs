#!/usr/bin/env python3
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ============================================================
# Plot curvature radius Ra versus bubble length Lb
# ============================================================

# ----------------------------
# Configuration
# ----------------------------
MESH_LIST = [
    "pill2normal25_quart",
    "pill2normal50_quart",
]

mesh_labels = {
    "pill2normal25_quart": "25 µm",
    "pill2normal50_quart": "50 µm",
}

mesh_styles = {
    "pill2normal25_quart": dict(color="C1", marker="o"),
    "pill2normal50_quart": dict(color="C2", marker="o"),
}

# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()

# ----------------------------
# Helpers
# ----------------------------

def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pill2normal25_quart" in mesh_quality:
        return 25.0
    elif "pill2normal50_quart" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError("Throat radius not found.")

def load_mesh_summary(mesh_quality: str):
    summary_path = (
        MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {summary_path}")

    Lb_list = []
    Ra_list = []
    R_list = []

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
                and Lb_um > 0
                and Ra_um > 0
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

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_meshes = set()

for mesh_q in MESH_LIST:
    R_um, Lb_um, Ra_um = load_mesh_summary(mesh_q)
    Rt = throat_xy_um_for_mesh(mesh_q)
    ax.scatter(
        0.5*Lb_um/Rt,
        Ra_um/Rt,
        s=60,
        edgecolors="k",
        linewidths=0.6,
        alpha=0.8,
        label=mesh_labels.get(mesh_q, mesh_q),
        **mesh_styles.get(mesh_q, {}),
    )

    plotted_meshes.add(mesh_q)

ax.set_title("Curvature radius versus bubble length")
ax.set_xlabel(r"Bubble length $0.5 \cdot L_b/R_t$ [$\mu$m]")
ax.set_ylabel(r"Curvature radius $R_a/R_t$ [$\mu$m]")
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

ax.legend(handles=legend_handles, title="Throat radius", loc="best")

plt.tight_layout()
plt.show()