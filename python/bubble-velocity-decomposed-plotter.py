# ============================================================
# Automated plotting: 2x3 layout (a..f)
#   runG_*  : P=0, sweep G  -> (a)=V, (d)=Q
#   runP_*  : G=0, sweep P  -> (b)=V, (e)=Q
#   combined: c=a+b (V), f=d+e (Q)
#
# Added model overlays:
#   (a) bubble velocity model for buoyancy only
#   (b) bubble velocity model for advection only
#   (e) wetting phase flux model for pressure only
#
# Model curves use bubble_length_from_radius(R_um) to compute phi(R).
# ============================================================

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
import csv

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data/").resolve()

# ----------------------------------------
# Choose what you want to sweep
# ----------------------------------------
G_list = [0, 1, 100, 200]                 # for runG_* (P fixed to 0)
P_list = [-100, -50, 0, 50, 100]          # for runP_* (G fixed to 0)
MESH_LIST = ["coarse50_quart", "normal25_quart", "pillfine50_quart", "pillfine25_quart"]
RUN = "13"

# ----------------------------------------
# Physical parameters
# ----------------------------------------
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81

# geometry (CAN BE OVERWRITTEN LATER FOR EACH MESH)
THROAT_XY_UM = 50.0
THROAT_Z_UM = 200.0
A_THROAT_M2 = (THROAT_XY_UM * 1e-6) * (THROAT_XY_UM * 1e-6)

# ----------------------------------------
# Fitted model parameters
# ----------------------------------------
# (1) Gravity velocity model (buoyancy)
#B_GRAVITY = 6.418615

B_GRAVITY = 6.466634

# (2) Pressure velocity model (pressure / advection)
#VEL_P_YMAX = 8.173361
#VEL_P_YMIN = 2.603548
#VEL_P_B    = 14.014206
#VEL_P_C    = 0.452541

VEL_P_YMAX = 8.198474
VEL_P_YMIN = 2.600089
VEL_P_B    = 13.040288
VEL_P_C    = 0.454823

# (3) Pressure flux model (pressure)
#FLUX_P_YMAX = 4.024260
#FLUX_P_YMIN = 2.642765
#FLUX_P_B    = 45.340380
#FLUX_P_C    = 0.497870

FLUX_P_YMAX = 16.040839
FLUX_P_YMIN = 10.822182
FLUX_P_B    = 49.998407
FLUX_P_C    = 0.499112

# ----------------------------------------
# Styles
# ----------------------------------------
mesh_styles = {
    "coarse50_quart":      dict(color="C1"),
    "normal25_quart":      dict(color="C4"),
    "pillfine50_quart":  dict(color="C6"),
    "pillfine25_quart":  dict(color="C7"),
}

# linestyle per gravity
g_linestyles = {
    0:   "-",
    1:   ":",
    100: "--",
    200: "-.",
}

# marker per pressure
p_markers = {
    -100: "v",
    -50:  "s",
    0:  "+",
     50:  "o",
    100: "D",
}

mesh_labels = {
    "coarse50_quart": f"coarse50",
    "normal25_quart": f"normal25",
    "pillfine50_quart": f"pillfine50",
    "pillfine25_quart": f"pillfine25",
}

MODEL_COLOR = "C2"
MODEL_ALPHA = 0.6
MODEL_LW = 1.5

SUPERPOSITION_COLOR = "C0"
SUPERPOSITION_ALPHA = 0.9

def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

# ----------------------------
# CSV loading
# ----------------------------
def load_csv_points_from_file(csv_file: Path, G: int, P: int):
    r, vb, C, q = [], [], [], []

    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue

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
            vb.append(float(row["bubbleVelocity"]))

            try:
                C.append(float(row["conductance"]))
            except Exception:
                C.append(np.nan)

            q.append(float(row["waterFlux"]))

    if len(r) == 0:
        return None

    order = np.argsort(r)
    r = np.asarray(r, dtype=float)[order]
    vb = np.asarray(vb, dtype=float)[order]
    C = np.asarray(C, dtype=float)[order]
    q = np.asarray(q, dtype=float)[order]

    #print("Loaded", csv_file)
    return r, vb, C, q

# ----------------------------
# Path builders
# ----------------------------
def csv_path_runG(data_dir: Path, mesh_quality: str, G: int):
    path = (data_dir / f"runG{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{G}G_{ptag(0.0)}Pa.csv").resolve()
    if not path.exists():
        path = (data_dir / f"runG{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{G}G_{ptag(0)}Pa.csv").resolve()
    return path

def csv_path_runP(data_dir: Path, mesh_quality: str, P: int):
    path = (data_dir / f"runP{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{0.0}G_{ptag(P)}Pa.csv").resolve()
    if not path.exists():
        path = (data_dir / f"runP{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{0}G_{ptag(P)}Pa.csv").resolve()
    return path

def load_runG(data_dir: Path, mesh_quality: str, G: int):
    path = csv_path_runG(data_dir, mesh_quality, G)
    try:
        data = load_csv_points_from_file(path, G=G, P=0)
        return data, path
    except Exception:
        #print("Could not load runG CSV:", path)
        return None, path

def load_runP(data_dir: Path, mesh_quality: str, P: int):
    path = csv_path_runP(data_dir, mesh_quality, P)
    try:
        data = load_csv_points_from_file(path, G=0, P=P)
        return data, path
    except Exception:
        #print("Could not load runP CSV:", path)
        return None, path

def csv_path_runPG(data_dir: Path, mesh_quality: str, G: int, P: int):
    return (data_dir / f"runPG{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv").resolve()

def load_runPG(data_dir: Path, mesh_quality: str, G: int, P: int):
    path = csv_path_runPG(data_dir, mesh_quality, G, P)
    try:
        data = load_csv_points_from_file(path, G=G, P=P)
        return data, path
    except Exception:
        #print("Could not load runPG CSV:", path)
        return None, None

# ----------------------------
# Combining helper
# ----------------------------
def combine_curves_on_rG(rG, yG, rP, yP):
    yP_on_rG = np.interp(rG, rP, yP, left=np.nan, right=np.nan)
    return rG, (yG + yP_on_rG)

# ============================================================
# Bubble-length and model helpers
# ============================================================

def bubble_length_from_radius(R_um, R_THROAT_UM):
    """
    Empirical fitted relation:
        L/R = 3.852 - 4.611*(R/Rt) + 2.757*(R/Rt)^2
    so
        L = (...) * R
    """
    R_um = np.asarray(R_um, dtype=float)
    rr = R_um / R_THROAT_UM
    return (3.131783 - 3.398290 * rr + 2.239250 * rr**2) * R_um

def phi_from_radius(R_um, R_THROAT_M2):
    """
    phi = V_b / V_t
    with
        V_b = (1/3) * pi * R^3      (quarter bubble)
        V_t = R_t^2 * L_b
    all in micrometers
    """
    R = np.asarray(R_um, dtype=float) * 1e-6
    L = bubble_length_from_radius(R_um, R_THROAT_M2/1e-6) * 1e-6
    V_bub = (1.0 / 3.0) * np.pi * R**3
    V_throat = R_THROAT_M2**2 * L
    return V_bub / V_throat

def HR_velocity(R_um, G):
    """
    Hadamard–Rybczynski terminal velocity for buoyancy-driven bubble motion.
    """
    R_m = np.asarray(R_um, dtype=float) * 1e-6
    factor = (muw + mun) / (2.0 * muw + 3.0 * mun)
    return ((2.0 / 3.0) * R_m**2 * (g0 * G) * drho / muw) * factor

def average_inlet_water_velocity(P, A_THROAT_M2):
    """
    Analytical average inlet water velocity in the square throat.
    """
    return analyticalGij(A_THROAT_M2) * float(P) / A_THROAT_M2

def analytical_wetting_flux(P, A_THROAT_M2):
    """
    Analytical wetting phase volumetric flux in the square throat.
    """
    return analyticalGij(A_THROAT_M2) * float(P)

def analyticalGij(A_THROAT_M2):
    return -(0.5623 * A_THROAT_M2**2) / (16.0 * muw * THROAT_Z_UM * 1e-6)

def logistic(phi, y_max, y_min, B, C):
    phi = np.asarray(phi, dtype=float)
    z = B * (phi - C)
    return y_min + (y_max - y_min) / (1.0 + np.exp(z))

def bubble_velocity_model_gravity(R_um, G, A_THROAT_M2):
    phi = phi_from_radius(R_um, np.sqrt(A_THROAT_M2))
    return HR_velocity(R_um, G) * (1.0 - phi)**B_GRAVITY

def bubble_velocity_model_pressure(R_um, P, A_THROAT_M2):
    phi = phi_from_radius(R_um, np.sqrt(A_THROAT_M2))
    ratio = logistic(phi, VEL_P_YMAX, VEL_P_YMIN, VEL_P_B, VEL_P_C)
    return ratio * average_inlet_water_velocity(P, A_THROAT_M2)

def wetting_flux_model_pressure(R_um, P, A_THROAT_M2):
    phi = phi_from_radius(R_um, np.sqrt(A_THROAT_M2))
    ratio = logistic(phi, FLUX_P_YMAX, FLUX_P_YMIN, FLUX_P_B, FLUX_P_C)
    return ratio * analytical_wetting_flux(P, A_THROAT_M2)

# ============================================================
# Figure + axes: 2 rows x 3 cols
# ============================================================
fig, axs = plt.subplots(2, 3, figsize=(18, 10), sharex=True)

ax_a, ax_b, ax_c = axs[0, 0], axs[0, 1], axs[0, 2]
ax_d, ax_e, ax_f = axs[1, 0], axs[1, 1], axs[1, 2]

# Titles
ax_a.set_title("(a) Velocity - G sweep (P = 0)")
ax_b.set_title("(b) Velocity - P sweep (G = 0)")
ax_c.set_title("(c) Velocity - combined (G + P)")

ax_d.set_title("(d) Volumetric flux - G sweep (P = 0)")
ax_e.set_title("(e) Volumetric flux - P sweep (G = 0)")
ax_f.set_title("(f) Volumetric flux - combined (G + P)")

# Labels
ax_a.set_ylabel("Velocity [m/s]")
ax_d.set_ylabel("Volumetric flux q [m³/s]")
for ax in axs[1, :]:
    ax.set_xlabel("Bubble radius R (µm)")

# Limits / grids
for ax in axs.flat:
    ax.set_xlim(0, 65)
    ax.grid(True)

# ax_a.set_ylim(-0.2, 0.2)
# ax_b.set_ylim(-1.0, 1.0)
# ax_c.set_ylim(-1.0, 1.0)

# ax_d.set_ylim(-4e-15, 4e-15)
# ax_e.set_ylim(-4e-9, 4e-9)
# ax_f.set_ylim(-4e-9, 4e-9)

ax_a.set_yscale("log")
ax_e.set_yscale("log")


# ============================================================
# Plot data
# ============================================================
plotted_meshes = set()
plotted_g = set()
plotted_p = set()
r_model = np.linspace(1.0, 65.0, 600)

for mesh_q in MESH_LIST:
    if mesh_q not in mesh_styles:
        print("ERROR - Could not find mesh style:", mesh_q)
        continue

    # geometry
    THROAT_XY_UM = 50.0
    if ("25" in mesh_q):
        THROAT_XY_UM = 25.0
    elif ("50" not in mesh_q):
        raise RuntimeError(f"Throat radius not found in mesh quality {mesh_q}.")
        
    # analytical average inlet velocity / flux constants
    A_THROAT_M2 = (THROAT_XY_UM * 1e-6) * (THROAT_XY_UM * 1e-6)
    Gij = analyticalGij(A_THROAT_M2)

    # ---- (a,d) runG: sweep G at P=0 ----
    for G in G_list:
        dataG, pathG = load_runG(DATA_DIR, mesh_q, G)
        if dataG is None:
            print("Missing runG:", pathG)
            continue

        rG, vbG, CG, qG = dataG

        ax_a.plot(
            rG, vbG,
            linestyle=g_linestyles.get(G, "-"),
            marker="o",
            lw=1.4,
            **mesh_styles[mesh_q],
        )

        ax_d.plot(
            rG, qG,
            linestyle=g_linestyles.get(G, "-"),
            marker="o",
            lw=1.4,
            **mesh_styles[mesh_q],
        )

        plotted_meshes.add(mesh_q)
        plotted_g.add(G)

        # (a) buoyancy-only bubble velocity model
        ax_a.plot(
            r_model,
            bubble_velocity_model_gravity(r_model, G, A_THROAT_M2),
            color=MODEL_COLOR,
            linestyle=g_linestyles.get(G, "-"),
            lw=MODEL_LW,
            alpha=MODEL_ALPHA,
            zorder=5,
        )

    # ---- (b,e) runP: sweep P at G=0 ----
    for P in P_list:
        dataP, pathP = load_runP(DATA_DIR, mesh_q, P)
        if dataP is None:
            print("Missing runP:", pathP)
            continue

        rP, vbP, CP, qP = dataP

        ax_b.plot(
            rP, vbP,
            marker=p_markers.get(P, "o"),
            linestyle="-",
            lw=1.4,
            color=mesh_styles[mesh_q]["color"],
        )

        ax_e.plot(
            rP, qP,
            linestyle="-",
            marker=p_markers.get(P, "o"),
            lw=1.4,
            color=mesh_styles[mesh_q]["color"],
        )

        plotted_meshes.add(mesh_q)
        plotted_p.add(P)

        # (b) pressure-only bubble velocity model
        ax_b.plot(
            r_model,
            bubble_velocity_model_pressure(r_model, P, A_THROAT_M2),
            color=MODEL_COLOR,
            linestyle="-",
            lw=MODEL_LW,
            alpha=MODEL_ALPHA,
            zorder=5,
        )
        
        # (e) pressure-only wetting phase flux model
        ax_e.plot(
            r_model,
            wetting_flux_model_pressure(r_model, P, A_THROAT_M2),
            color=MODEL_COLOR,
            linestyle="-",
            lw=MODEL_LW,
            alpha=MODEL_ALPHA,
            zorder=5,
        )

    # ---- (c,f) combined: for each (G,P) do (runG(G)+runP(P)) ----
    for G in G_list:
        dataG, pathG = load_runG(DATA_DIR, mesh_q, G)
        if dataG is None:
            continue

        rG, vbG, CG, qG = dataG

        for P in P_list:
            dataP, pathP = load_runP(DATA_DIR, mesh_q, P)
            if dataP is None:
                continue

            rP, vbP, CP, qP = dataP

            # combine velocity and flux on rG grid
            rV, vbSum = combine_curves_on_rG(rG, vbG, rP, vbP)
            rQ, qSum  = combine_curves_on_rG(rG, qG, rP, qP)

            ax_c.scatter(
                rV, vbSum,
                marker=p_markers.get(P, "o"),
                s=25,
                color=SUPERPOSITION_COLOR,
                alpha=SUPERPOSITION_ALPHA,
                zorder=6,
            )

            ax_f.scatter(
                rQ, qSum,
                marker=p_markers.get(P, "o"),
                s=25,
                color=SUPERPOSITION_COLOR,
                alpha=SUPERPOSITION_ALPHA,
                zorder=6,
            )

            # ---- True combined run overlay ----
            dataGP, pathGP = load_runPG(DATA_DIR, mesh_q, G, P)
            if dataGP is not None:
                rGP, vbGP, CGP, qPG = dataGP

                ax_c.plot(
                    rGP, vbGP,
                    linestyle=g_linestyles.get(G, "-"),
                    marker=p_markers.get(P, "o"),
                    lw=2.4,
                    color=mesh_styles[mesh_q]["color"],
                    alpha=1.0,
                )

                ax_f.plot(
                    rGP, qPG,
                    linestyle=g_linestyles.get(G, "-"),
                    marker=p_markers.get(P, "o"),
                    lw=2.4,
                    color=mesh_styles[mesh_q]["color"],
                    alpha=1.0,
                )

            plotted_meshes.add(mesh_q)
            plotted_g.add(G)
            plotted_p.add(P)

            # (c) bubble velocity model
            ax_c.plot(
                r_model,
                bubble_velocity_model_pressure(r_model, P, A_THROAT_M2) + bubble_velocity_model_gravity(r_model, G, A_THROAT_M2),
                color=MODEL_COLOR,
                linestyle="-",
                lw=MODEL_LW,
                alpha=MODEL_ALPHA,
                zorder=5,
            )
            
            # (f) wetting phase flux model
            ax_f.plot(
                r_model,
                wetting_flux_model_pressure(r_model, P, A_THROAT_M2),
                color=MODEL_COLOR,
                linestyle="-",
                lw=MODEL_LW,
                alpha=MODEL_ALPHA,
                zorder=5,
            )

# ============================================================
# Legends
# ============================================================
mesh_legend = [
    Line2D([0], [0],
           color=mesh_styles[k]["color"],
           linestyle="-",
           lw=2.0,
           label=mesh_labels.get(k, k))
    for k in MESH_LIST if k in plotted_meshes
] + [
    Line2D([0], [0],
           color=MODEL_COLOR,
           linestyle="-",
           lw=MODEL_LW,
           label="Model")
] + [
    Line2D([0], [0],
           color=SUPERPOSITION_COLOR,
           linestyle="-",
           lw=2.0,
           label="Superpos")
]

g_legend = [
    Line2D([0], [0],
           color="k",
           linestyle=g_linestyles[g],
           lw=2.0,
           label=f"{g}G")
    for g in sorted(plotted_g)
]

p_legend = [
    Line2D([0], [0],
           color="k",
           marker=p_markers[p],
           linestyle="None",
           markersize=7,
           label=f"{p} Pa")
    for p in sorted(plotted_p)
]

fig.legend(
    handles=g_legend,
    title="Gravity (linestyle)",
    loc="upper center",
    bbox_to_anchor=(0.20, 0.99),
    ncol=max(1, min(5, len(g_legend))),
    fontsize=9,
    title_fontsize=10,
)
fig.legend(
    handles=p_legend,
    title="Pressure (marker)",
    loc="upper center",
    bbox_to_anchor=(0.52, 0.99),
    ncol=max(1, min(6, len(p_legend))),
    fontsize=9,
    title_fontsize=10,
)
fig.legend(
    handles=mesh_legend,
    title=f"Run {RUN}",
    loc="upper center",
    bbox_to_anchor=(0.84, 0.99),
    ncol=max(1, min(4, len(mesh_legend))),
    fontsize=9,
    title_fontsize=10,
)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.show()