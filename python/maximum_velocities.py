import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ============================================================
# Plot ONLY the velocities read directly from the data files:
#   - bubble velocity
#   - water velocity
#
# Purpose:
#   Highlight min and max bubble/water velocities in the system.
#
# x-axis:
#   bubble radius [um]
#
# y-axis:
#   velocity [m/s]
# ============================================================

# ----------------------------
# Configuration
# ----------------------------
RUN = "12"

G_LIST = [0, 1, 50, 100]
P_LIST = [-100, -50, -25, 0, 25, 50, 100]
MESH_LIST = [
    "normal50_quart",
    "normal25_quart",
    "pillnormal50_quart",
    "pillnormal25_quart",
]

# ----------------------------
# Styles
# ----------------------------
mesh_labels = {
    "normal50_quart": "normal50",
    "normal25_quart": "normal25",
    "pillnormal50_quart": "pillnormal50",
    "pillnormal25_quart": "pillnormal25",
}

p_markers = {
    -100: "^",
    -50: "v",
    -25: "D",
    0: "o",
    25: "p",
    50: "<",
    100: ">",
}

mesh_styles = {
    "normal50_quart": dict(color="C1"),
    "normal25_quart": dict(color="C4"),
    "pillnormal50_quart": dict(color="C6"),
    "pillnormal25_quart": dict(color="C7"),
}

g_linestyles = {
    0: "-",
    1: "--",
    50: ":",
    100: "-.",
}

# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()

# ----------------------------
# Helpers
# ----------------------------
def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def find_run_name(G: int, P: int) -> str:
    if (G == 0 and P!= 0):
        return "P" + RUN
    elif (G != 0 and P== 0):
        return "G" + RUN
    elif (G != 0 and P!= 0):
        return "PG" + RUN
    return None

def load_dataset(mesh_quality: str, G: int, P: int = 0):
    """
    Returns:
        (R_um, Ub, Uw), csv_path

    Ub and Uw are read directly from the CSV file.

    Logic:
      - G == 0  -> load from RUN      (e.g. P14)
      - G != 0  -> load from G14
    """
    run_name = find_run_name(G, P)

    csv_path = (
        DATA_DIR
        / f"run{run_name}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r_list = []
    ub_list = []
    uw_list = []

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
            except Exception:
                continue

            try:
                r_val = float(row["radius_um"])
                ub_val = float(row["bubbleVelocity"])
                uw_val = float(row["waterVelocity"])
            except Exception:
                continue

            if not (np.isfinite(r_val) and np.isfinite(ub_val) and np.isfinite(uw_val)):
                continue

            r_list.append(r_val)
            ub_list.append(ub_val)
            uw_list.append(uw_val)

    if len(r_list) == 0:
        return None, csv_path

    order = np.argsort(r_list)
    R_um = np.asarray(r_list, dtype=float)[order]
    Ub = np.asarray(ub_list, dtype=float)[order]
    Uw = np.asarray(uw_list, dtype=float)[order]

    return (R_um, Ub, Uw), csv_path

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(8.5, 6))

plotted_meshes = set()
plotted_p = set()
plotted_g = set()

for mesh_q in MESH_LIST:
    for G in G_LIST:
        for P in P_LIST:
            if (G==0 and P==0):
                continue
            data, csv_path = load_dataset(mesh_q, G, P)

            if data is None:
                print(f"Missing dataset: {mesh_q}_{G}G_{ptag(P)}Pa -> {csv_path}")
                continue

            R_um, Ub, Uw = data
            color = mesh_styles[mesh_q]["color"]
            marker = p_markers.get(P, "o")
            linestyle = g_linestyles.get(G, "-")

            # Bubble velocities
            ax.scatter(
                R_um,
                Ub,
                s=48,
                marker=marker,
                edgecolors="k",
                linewidths=0.6,
                alpha=0.85,
                color=color,
            )

            # Water velocities
            ax.scatter(
                R_um,
                Uw,
                s=48,
                marker=marker,
                facecolors="none",
                edgecolors=color,
                linewidths=1.4,
                alpha=0.95,
            )

            # Connecting lines: line style indicates G
            ax.plot(R_um, Ub, lw=1.0, alpha=0.45, color=color, linestyle=linestyle)
            ax.plot(R_um, Uw, lw=1.0, alpha=0.45, color=color, linestyle=linestyle)

            plotted_meshes.add(mesh_q)
            plotted_p.add(P)
            plotted_g.add(G)

# ----------------------------
# Labels / legends
# ----------------------------
ax.set_title("Bubble and water velocities from CSV")
ax.set_xlabel(r"Bubble radius [$\mu$m]")
ax.set_ylabel("Velocity [m/s]")
ax.grid(True)

mesh_legend = [
    Line2D(
        [0], [0],
        color=mesh_styles[k]["color"],
        lw=2.0,
        label=mesh_labels.get(k, k)
    )
    for k in MESH_LIST if k in plotted_meshes
]

pressure_legend = [
    Line2D(
        [0], [0],
        color="k",
        marker=p_markers.get(p, "o"),
        linestyle="None",
        markersize=6,
        label=f"{p} Pa"
    )
    for p in sorted(plotted_p)
]

g_legend = [
    Line2D(
        [0], [0],
        color="k",
        lw=1.5,
        linestyle=g_linestyles.get(g, "-"),
        label=f"G={g}"
    )
    for g in sorted(plotted_g)
]

type_legend = [
    Line2D(
        [0], [0],
        color="k",
        marker="o",
        linestyle="None",
        markersize=7,
        markerfacecolor="k",
        label="Bubble velocity"
    ),
    Line2D(
        [0], [0],
        color="k",
        marker="o",
        linestyle="None",
        markersize=7,
        markerfacecolor="none",
        markeredgewidth=1.4,
        label="Water velocity"
    ),
]

leg1 = ax.legend(handles=mesh_legend, title="Mesh / model", loc="upper left")
ax.add_artist(leg1)

leg2 = ax.legend(handles=pressure_legend, title="Pressure", loc="upper right")
ax.add_artist(leg2)

leg3 = ax.legend(handles=g_legend, title="Gravity", loc="lower left")
ax.add_artist(leg3)

ax.legend(handles=type_legend, title="Quantity", loc="lower right")

plt.tight_layout()
plt.show()