# ============================================================
# Plot pressureCorrection vs bubble radius
#
# VALID ONLY FOR DATASETS WITH P = 0
#
# Loads datasets from:
#   bubble-velocity-data/run{RUN}_{mesh_quality}/result_{mesh_quality}_{G}G_0Pa.csv
#
# Plots:
#   pressureCorrection vs bubble radius
#
# Different line styles represent different gravity strengths.
# ============================================================

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ----------------------------
# Configuration
# ----------------------------
RUN = "G6"
MESH_QUALITY = "coarse_quart"

# Gravity strengths to plot
G_list = [1, 50, 100]

# This script is ONLY for P = 0 datasets
P_REQUIRED = 0

# ----------------------------
# Plot styles
# ----------------------------
mesh_styles = {
    "coarse_quart": dict(color="C1"),
    "normal_quart": dict(color="C0"),
}

g_linestyles = {
    1:   ":",
    50:  "-",
    100: "--",
    200: "-.",
}

# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()

# ----------------------------
# Helper
# ----------------------------
def load_pressure_dataset(mesh_quality: str, G: int):
    """
    Load radius and pressureCorrection from CSV.
    Only keeps rows where:
        returncode == 0
        drivingPressure ≈ 0
    """

    csv_path = (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_0Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r = []
    pcorr = []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:

            if str(row.get("returncode", "")).strip() != "0":
                continue

            # Guard: enforce P = 0 rows
            try:
                dp = float(row.get("drivingPressure", 0))
                if abs(dp) > 1e-9:
                    continue
            except Exception:
                continue

            try:
                r_val = float(row["radius_um"])
                p_val = float(row["pressureCorrection"])
            except Exception:
                continue

            if not np.isfinite(r_val) or not np.isfinite(p_val):
                continue

            r.append(r_val)
            pcorr.append(p_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r)[order]
    Pcorr = np.asarray(pcorr)[order]

    return (R, Pcorr), csv_path


# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(8, 5))

plotted_g = set()

base_style = mesh_styles.get(MESH_QUALITY, dict(color="C0"))

for G in G_list:

    data, csv_path = load_pressure_dataset(MESH_QUALITY, G)

    if data is None:
        print(f"No valid P=0 data: mesh={MESH_QUALITY}, G={G} -> {csv_path}")
        continue

    R, Pcorr = data

    ls = g_linestyles.get(G, "-")

    ax.plot(
        R,
        Pcorr,
        linestyle=ls,
        marker="o",
        lw=1.6,
        ms=5,
        label=f"{G}G",
        **base_style
    )

    plotted_g.add(G)

# ----------------------------
# Labels / layout
# ----------------------------
ax.set_title(f"Pressure correction vs bubble radius ({MESH_QUALITY}, run {RUN}, P=0)")
ax.set_xlabel("Bubble radius R (µm)")
ax.set_ylabel("Pressure correction [Pa]")

ax.set_xlim(left=0)
ax.grid(True)

# ----------------------------
# Legend
# ----------------------------
g_legend = [
    Line2D([0], [0],
           color="k",
           linestyle=g_linestyles.get(g, "-"),
           lw=2,
           label=f"{g}G")
    for g in sorted(plotted_g)
]

mesh_legend = [
    Line2D([0], [0],
           color=base_style.get("color", "C0"),
           lw=2,
           label=MESH_QUALITY)
]

leg1 = ax.legend(handles=mesh_legend, title="Mesh", loc="upper left")
ax.add_artist(leg1)

if g_legend:
    ax.legend(handles=g_legend, title="Gravity", loc="upper right")

plt.tight_layout()
plt.show()