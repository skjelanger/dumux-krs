# ============================================================
# Automated plotting (only choose G and P)
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
import csv
import re

import matplotlib
matplotlib.use('Agg') # no UI backend

SCRIPT_DIR = Path(__file__).resolve().parent
#DATA_DIR = (SCRIPT_DIR / "../build-cmake/appl/bubble-velocity/sweep_runs").resolve()
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data/").resolve()

# parameters
muw = 4.656e-4          # liquid viscosity
mun = 2.253e-5          # gas viscosity
drho = 983.19 - 1.156   # density difference

def HR_velocity(R_um):
    """Hadamard–Rybczynski terminal velocity [m/s] as function of R in µm."""
    R_m = R_um * 1e-6
    factor = (muw + mun) / (2*muw + 3*mun)
    return ((2/3) * R_m**2 * 9.81 * drho / muw) * factor

# Create smooth curve for the model.
R_fitlin = np.linspace(1, 50, 400)
HR_fitlin = HR_velocity(R_fitlin)
phi_fit = 1.0 - np.pi * R_fitlin**2 / 100.0**2
bubble_velocity = 0.862075 * (phi_fit**3.268933) * HR_fitlin
# ---- configure what you want to plot ----
G_list = [1, 100, 200]       # gravities to include
P_list = [-100, 100]         # pressures to include (negative = n###Pa)
# ----------------------------------------

# Map mesh_quality -> style
mesh_styles = {
    "original":     dict(color="C0", linestyle="--"),
    "coarse_quart": dict(color="C1", linestyle="-."),
    "normal_quart": dict(color="C2", linestyle="-."),
    "fine_quart":   dict(color="C3", linestyle="-."),
    "coarse":       dict(color="C4", linestyle="-."),
    "supercoarse_quart": dict(color="C1", linestyle="-."),
}

# Marker per gravity
g_markers = {1: "o", 100: "s", 200: "v"}

# Nice display labels (optional)
mesh_labels = {
    "original": "original",
    "coarse_quart": "coarse quart",
    "normal_quart": "normal quart",
    "fine_quart": "fine quart",
    "coarse": "coarse",
}

# ----------------------------
# Helpers
# ----------------------------
def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def newest_matching_csv(data_dir: Path, mesh_quality: str, G: int, P: int) -> Path | None:
    """
    Find newest CSV matching: result_<mesh_quality>_<G>G_<pTag>Pa.csv anywhere under data_dir.
    """
    pattern = f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv"
    matches = list(data_dir.rglob(pattern))
    if not matches:
        return None
    # pick newest by modification time
    return max(matches, key=lambda p: p.stat().st_mtime)

def load_csv_points_from_file(csv_file: Path, G: int, P: int):
    r, vb, C, vw = [], [], [], []
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # skip failed runs if present
            if row.get("returncode") not in ("0", 0, None, ""):
                continue

            # optional filters (in case CSV contains mixed values)
            try:
                gf = float(row.get("gForce", G))
                dp = float(row.get("drivingPressure", P))
                if abs(gf - G) > 1e-9:
                    continue
                if abs(dp - P) > 1e-9:
                    continue
            except Exception:
                pass

            r.append(float(row["radius_um"]))

            # bubble velocity (fallback to -wallVelocity)
            try:
                vb.append(float(row["bubbleVelocity"]))
            except Exception:
                vb.append(-float(row["wallVelocity"]))

            C.append(float(row["conductance"]))

            # optional
            try:
                vw.append(float(row["waterVelocity"]))
            except Exception:
                vw.append(np.nan)

    if len(r) == 0:
        return None

    order = np.argsort(r)
    r = np.array(r)[order]
    vb = np.array(vb)[order]
    C = np.array(C)[order]
    vw = np.array(vw)[order] if len(vw) else None
    return r, vb, C, vw

def load_dataset(data_dir: Path, mesh_quality: str, G: int, P: int):
    csv_path = newest_matching_csv(data_dir, mesh_quality, G, P)
    if csv_path is None:
        return None, None
    data = load_csv_points_from_file(csv_path, G, P)
    return data, csv_path

# ============================================================
# Figure + axes
# ============================================================
fig, axs = plt.subplots(2, 2, figsize=(15, 10), sharex=True)

# Which subplot corresponds to which pressure sign:
# "water flowing up" in your old code corresponds to negative drivingPressure
# "water flowing down" corresponds to positive drivingPressure
P_up_candidates = [p for p in P_list if p < 0]
P_down_candidates = [p for p in P_list if p > 0]

P_up = P_up_candidates[0] if P_up_candidates else None
P_down = P_down_candidates[0] if P_down_candidates else None

# Plot controls: (ax, P, y extractor)
plots = []

# (a) Velocity – water flowing up (P negative)
if P_up is not None:
    plots.append(("a_vel_up", axs[0, 0], P_up, lambda d: d[1], "Velocity [m/s]"))
# (b) Conductance – water flowing up
if P_up is not None:
    plots.append(("b_C_up", axs[0, 1], P_up, lambda d: np.abs(d[2]), "Conductance [m³/(s·Pa)]"))
# (c) Velocity – water flowing down (P positive)
if P_down is not None:
    plots.append(("c_vel_down", axs[1, 0], P_down, lambda d: d[1], "Velocity [m/s]"))
# (d) Conductance – water flowing down
if P_down is not None:
    plots.append(("d_C_down", axs[1, 1], P_down, lambda d: np.abs(d[2]), "Conductance [m³/(s·Pa)]"))

# ============================================================
# Load + plot everything that exists
# ============================================================
mesh_order = ["original", "coarse_quart", "normal_quart", "fine_quart", "coarse"]

# track what we actually plotted so legends don’t lie
plotted_meshes = set()
plotted_g = set()

for mesh_q in mesh_order:
    if mesh_q not in mesh_styles:
        continue
    for G in G_list:
        for (tag, ax, P, yfun, ylabel) in plots:
            data, csv_path = load_dataset(DATA_DIR, mesh_q, G, P)
            if data is None:
                continue

            r, vb, C, vw = data
            y = yfun((r, vb, C, vw))

            ax.plot(
                r, y,
                marker=g_markers.get(G, "o"),
                lw=0.8,
                **mesh_styles[mesh_q],
            )

            plotted_meshes.add(mesh_q)
            plotted_g.add(G)

            # Optional: print what was used
            print(f"[plot] {tag}: mesh={mesh_q}, G={G}, P={P} -> {csv_path}")

# ============================================================
# Axis formatting (kept close to your original)
# ============================================================
# Titles
axs[0, 0].set_title("(a) Velocity – water flowing up")
axs[0, 1].set_title("(b) Conductance – water flowing up")
axs[1, 0].set_title("(c) Velocity – water flowing down")
axs[1, 1].set_title("(d) Conductance – water flowing down")

# Labels
axs[0, 0].set_ylabel("Velocity [m/s]")
axs[1, 0].set_xlabel("Bubble radius R (µm)")
axs[1, 0].set_ylabel("Velocity [m/s]")
axs[1, 1].set_xlabel("Bubble radius R (µm)")

axs[0, 1].set_ylabel("Conductance [m³/(s·Pa)]")
axs[1, 1].set_ylabel("Conductance [m³/(s·Pa)]")

# Limits / grids (adjust if needed)
for ax in axs.flat:
    ax.set_xlim(0, 50)
    ax.grid(True)

# Your old ranges (feel free to tweak)
axs[0, 0].set_ylim(0.3, 1.6)
axs[1, 0].set_ylim(-0.9, 0.3)
axs[0, 1].set_ylim(2e-11, 9e-11)
axs[1, 1].set_ylim(0, 5e-11)

# Analytical line (if desired)
q_analytical = 3.77403e-11
axs[0, 1].axhline(q_analytical, linestyle=":", color="k", lw=2.0, alpha=0.6)
axs[1, 1].axhline(q_analytical, linestyle=":", color="k", lw=2.0, alpha=0.6)

# ============================================================
# Custom legends (shared) — only show what was plotted
# ============================================================
mesh_legend = [
    Line2D([0], [0],
           color=mesh_styles[k]["color"],
           linestyle=mesh_styles[k]["linestyle"],
           lw=1.5,
           label=mesh_labels.get(k, k))
    for k in mesh_order if k in plotted_meshes
]

g_legend = [
    Line2D([0], [0],
           color="k",
           marker=g_markers.get(g, "o"),
           linestyle="None",
           markersize=7,
           label=f"{g}G")
    for g in sorted(plotted_g)
]

# Put them next to each other, centered at the top
leg1 = fig.legend(
    handles=mesh_legend,
    title="Mesh type (color)",
    loc="upper center",
    bbox_to_anchor=(0.43, 0.99),
    ncol=min(5, len(mesh_legend)) if len(mesh_legend) else 1,
    fontsize=9,
    title_fontsize=10,
)

leg2 = fig.legend(
    handles=g_legend,
    title="Gravity (marker)",
    loc="upper center",
    bbox_to_anchor=(0.78, 0.99),
    ncol=min(3, len(g_legend)) if len(g_legend) else 1,
    fontsize=9,
    title_fontsize=10,
)

plt.tight_layout(rect=[0, 0, 1, 0.94])

print("SAVING")
plt.savefig("matplotlib.png")  #savefig, don't show
print("SHOWING")

plt.show()
