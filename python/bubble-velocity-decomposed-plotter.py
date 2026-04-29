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
G_list = [0, 1, 50, 100]                 # for runG_* (P fixed to 0)
P_list = [-50, -25, 0, 25, 50]          # for runP_* (G fixed to 0)
MESH_LIST = [
    "pill2normal25_quart",
    "pill2normal40_quart",
    "pill2normal50_quart",
]
RUN = "16"

# ----------------------------------------
# Physical parameters
# ----------------------------------------
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81

# geometry (CAN BE OVERWRITTEN LATER FOR EACH MESH)
THROAT_Z_UM = 200.0
VEL_XCUT = (np.pi/6) * (1-0.01)**3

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
    "pill2normal25_quart": dict(color="C1"),
    "pill2normal40_quart": dict(color="C2"),
    "pill2normal50_quart": dict(color="C0"),
    }

# linestyle per gravity
g_linestyles = {
    0:   "-",
    1:   ":",
    50: "-.",
    100: "--",
    200: "-.",
}

# marker per pressure
p_markers = {
    -100: "v",
    -50:  "s",
    -25:  "^",
    0:    "+",
    25:   "x",
    50:   "o",
    100:  "D",
}

mesh_labels = {
    "coarse50_quart": f"coarse50",
    "normal25_quart": f"normal25",
    "pillfine50_quart": f"pillfine50",
    "pillfine25_quart": f"pillfine25",
    "pill2normal25_quart": "25µm throat",
    "pill2normal40_quart": "40µm throat",
    "pill2normal50_quart": "50µm throat",
}

MODEL_COLOR = "C3"
MODEL_ALPHA = 0.9
MODEL_LW = 1.6

SUPERPOSITION_COLOR = "C4"
SUPERPOSITION_ALPHA = 0.9

def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pill2normal25_quart" in mesh_quality:
        return 25.0
    elif "pill2normal40_quart" in mesh_quality:
        return 40.0
    elif "pill2normal50_quart" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError(f"Throat radius not found for {mesh_quality}")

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
    Rb = np.asarray(R_um, dtype=float)
    Rt = float(R_THROAT_UM)
    x = Rb / Rt

    # fitted pill/elongated branch: returns full Lb
    Lb_fit = 2.0 * (1.737358 - 2.98129545 * x + 2.24492379 * x**2) * Rt

    # small spherical branch: Lb = diameter = 2R
    Lb_sphere = 2.0 * Rb

    return np.where(Rb < Rt, Lb_sphere, Lb_fit)

def ra_over_rt_model(x_len):
    x_len = np.asarray(x_len, dtype=float)
    x_safe = np.maximum(x_len, 1e-12)

    Ra_fit = 0.4997 + 0.4716 * x_safe**(-3.5159)
    Ra_sphere = x_len
    return np.where(x_len < 1.0, Ra_sphere, Ra_fit)

def phi_from_radius(R_um, A_THROAT_M2):
    """
    phi = V_b / V_t
    with
        V_b = (4/3) * pi * R^3
        V_t = A_t * L_b
    """
    Rb = np.asarray(R_um, dtype=float) * 1e-6
    Lb_m = bubble_length_from_radius(R_um, (np.sqrt(A_THROAT_M2)*0.5/1e-6)) * 1e-6
    V_bub = (4.0 / 3.0) * np.pi * Rb**3
    V_throat = A_THROAT_M2* Lb_m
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
    phi = phi_from_radius(R_um, A_THROAT_M2)
    UHR = HR_velocity(R_um, G)

    f_low = -0.02532848 + 0.97602012  * np.exp(-6.38506915 * phi)
    f_high = 5.48822266e-05 + 1.22786413e+01 * np.exp(-1.32600595e+01 * phi)

    f = np.where(phi < VEL_XCUT, f_low, f_high)
    return f * UHR

def bubble_velocity_model_pressure(R_um, P, A_THROAT_M2):
    R_um = np.asarray(R_um, dtype=float)
    phi = phi_from_radius(R_um, A_THROAT_M2)

    # pressure-velocity ratio fit: Ub/Uw
    ratio_low = 2.08129702 + 0.03470364 * phi - 3.10338531 * phi**2
    ratio_high = 1.05397374 + 0.01376867 * phi**(-4.14778095)
  
    ratio = np.where(phi < VEL_XCUT, ratio_low, ratio_high)

    # conductance model uses x_len = 0.5Lb/Rt, not phi
    Rt_um = np.sqrt(A_THROAT_M2) * 0.5 / 1e-6
    Lb_um = bubble_length_from_radius(R_um, Rt_um)
    x_len = 0.5 * Lb_um / Rt_um

    Uw = throat_conductance_model(x_len, A_THROAT_M2) * float(P) / A_THROAT_M2

    return ratio * Uw

def wetting_flux_model_pressure(R_um, P, A_THROAT_M2):
    R_um = np.asarray(R_um, dtype=float)

    Rt_um = np.sqrt(A_THROAT_M2) * 0.5 / 1e-6
    Lb_um = bubble_length_from_radius(R_um, Rt_um)
    x_len = 0.5 * Lb_um / Rt_um

    return throat_conductance_model(x_len, A_THROAT_M2) * float(P)

def throat_conductance(A_THROAT_M2):
    return -(0.5623 * A_THROAT_M2**2) / (16.0 * muw * THROAT_Z_UM * 1e-6)

def throat_conductance_model(x_len, A_THROAT_M2):
    x_len = np.asarray(x_len, dtype=float)

    COND_Y0 =  0.03962326  
    COND_XC = 0.90548011 
    COND_A  = 19.86058567  
    COND_N  = 0.91623542

    z = (x_len / COND_XC )- 1.0
    f_scaled = COND_Y0 + ((1.0 + COND_A * z) ** (-COND_N))

    Rt_um = np.sqrt(A_THROAT_M2) * 0.5 / 1e-6
    ra_rt = ra_over_rt_model(x_len)

    shape_factor = ra_rt / x_len
    throat_factor = (Rt_um / THROAT_Z_UM) ** (1.0 / 3.0)

    ratio_fit = f_scaled / (shape_factor * throat_factor)

    Cw = throat_conductance(A_THROAT_M2)

    return Cw * np.where(x_len < 0.96, 1.0, ratio_fit)


# ============================================================
# Figure + axes: 2 rows x 3 cols
# ============================================================
fig, axs = plt.subplots(2, 3, figsize=(18, 10), sharex=True)

ax_a, ax_b, ax_c = axs[0, 0], axs[0, 1], axs[0, 2]
ax_d, ax_e, ax_f = axs[1, 0], axs[1, 1], axs[1, 2]

# Titles
ax_a.set_title("(a) Buoyancy velocity (P = 0)")
ax_b.set_title("(b) Advection velocity (G = 0)")
ax_c.set_title("(c) Combined velocity (G + P)")

ax_d.set_title("(d) Buoyancy flux (P = 0)")
ax_e.set_title("(e) Advection flux (G = 0)")
ax_f.set_title("(f) Combined flux (G + P)")

# Labels
ax_a.set_ylabel("Velocity [m/s]")
ax_d.set_ylabel(r"Volumetric flux $Q$ [$m^3/s$]")
for ax in axs[1, :]:
    ax.set_xlabel("Bubble radius $R$ [µm] ")

# Limits / grids
for ax in axs.flat:
    ax.set_xlim(0, 70)
    ax.grid(True)

# ax_a.set_ylim(-0.2, 0.2)
# ax_b.set_ylim(-1.0, 1.0)
# ax_c.set_ylim(-1.0, 1.0)

# ax_d.set_ylim(-4e-15, 4e-15)
# ax_e.set_ylim(-4e-9, 4e-9)
# ax_f.set_ylim(-4e-9, 4e-9)

ax_a.set_yscale("log")
# ax_e.set_yscale("log")


# ============================================================
# Plot data
# ============================================================
plotted_meshes = set()
plotted_g = set()
plotted_p = set()
r_model = np.linspace(1.0, 70.0, 600)

for mesh_q in MESH_LIST:
    if mesh_q not in mesh_styles:
        print("ERROR - Could not find mesh style:", mesh_q)
        continue

    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    A_THROAT_M2 = (2 * throat_xy_um * 1e-6) **2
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

        for P in P_list:
            dataP, pathP = load_runP(DATA_DIR, mesh_q, P)

            # ---- superposition only if both separate runs exist ----
            if dataG is not None and dataP is not None:
                rG, vbG, CG, qG = dataG
                rP, vbP, CP, qP = dataP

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

            # ---- true combined run should be checked independently ----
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


            # ---- model is plotted if both of the runs exist, or if the combined run exists ----
            if (dataG is not None and dataP is not None) or (dataGP is not None):
                ax_c.plot(
                    r_model,
                    bubble_velocity_model_pressure(r_model, P, A_THROAT_M2)
                    + bubble_velocity_model_gravity(r_model, G, A_THROAT_M2),
                    color=MODEL_COLOR,
                    linestyle="-",
                    lw=MODEL_LW,
                    alpha=MODEL_ALPHA,
                    zorder=5,
                )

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
           label="Superposition")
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
    title=f"Simulation",
    loc="upper center",
    bbox_to_anchor=(0.84, 0.99),
    ncol=max(1, min(4, len(mesh_legend))),
    fontsize=9,
    title_fontsize=10,
)

run_text = (f"run {RUN}")

ax.text(
    0.96,
    0.01,
    run_text,
    transform=ax.transAxes,
    fontsize=8.0,
    verticalalignment="bottom",
    horizontalalignment="right",
)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.show()