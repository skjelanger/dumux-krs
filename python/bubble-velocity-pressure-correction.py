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
# Different colors represent mesh type.
# Different line styles represent gravity strength.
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
RUN = "G7"
MESH_QUALITIES = ["coarse_quart", "coarse25_quart", "pillcoarse25_quart", "pillcoarse_quart"]

# Gravity strengths to plot
G_list = [1, 50, 100]

# This script is ONLY for P = 0 datasets
P_REQUIRED = 0

# ----------------------------
# Plot styles
# ----------------------------
mesh_styles = {
    "coarse_quart": dict(color="C1"),
    "coarse25_quart": dict(color="C3"),
    "pillcoarse_quart": dict(color="C0"),
    "pillcoarse25_quart": dict(color="C4"),
    "normal_quart": dict(color="C2"),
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
plotted_meshes = set()
export_rows = []

for mesh_quality in MESH_QUALITIES:
    base_style = mesh_styles.get(mesh_quality, dict(color="C0"))

    for G in G_list:
        data, csv_path = load_pressure_dataset(mesh_quality, G)

        if data is None:
            print(f"No valid P=0 data: mesh={mesh_quality}, G={G} -> {csv_path}")
            continue

        R, Pcorr = data

        for r, p in zip(R, Pcorr):
            export_rows.append({
                "mesh_quality": mesh_quality,
                "gravity": G,
                "radius_um": float(r),
                "pressureCorrection": float(p),
            })

        ls = g_linestyles.get(G, "-")

        ax.plot(
            R,
            -Pcorr,
            linestyle=ls,
            marker="o",
            lw=1.6,
            ms=5,
            **base_style
        )

        plotted_g.add(G)
        plotted_meshes.add(mesh_quality)


# ----------------------------
# Export combined dataset
# ----------------------------
export_path = DATA_DIR / f"pressure_correction_summary_run{RUN}.csv"

with open(export_path, "w", newline="") as f:
    fieldnames = ["mesh_quality", "gravity", "radius_um", "pressureCorrection"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(export_rows)

print(f"\nExported combined dataset to:\n{export_path}")

# ----------------------------
# Labels / layout
# ----------------------------
mesh_label_str = ", ".join(MESH_QUALITIES)
ax.set_title(f"Pressure correction vs bubble radius (run {RUN}, P=0)")
ax.set_xlabel("Bubble radius R (µm)")
ax.set_ylabel("Pressure correction [Pa]")

ax.set_xlim(left=0)
ax.grid(True)

# ----------------------------
# Legend
# ----------------------------
mesh_legend = [
    Line2D([0], [0],
           color=mesh_styles.get(mesh, {}).get("color", "C0"),
           lw=2,
           label=mesh)
    for mesh in MESH_QUALITIES if mesh in plotted_meshes
]

g_legend = [
    Line2D([0], [0],
           color="k",
           linestyle=g_linestyles.get(g, "-"),
           lw=2,
           label=f"{g}G")
    for g in sorted(plotted_g)
]

if mesh_legend:
    leg1 = ax.legend(handles=mesh_legend, title="Mesh", loc="upper left")
    ax.add_artist(leg1)

if g_legend:
    ax.legend(handles=g_legend, title="Gravity", loc="upper right")

plt.tight_layout()
plt.show()