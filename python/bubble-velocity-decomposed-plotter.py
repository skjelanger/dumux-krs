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
RUN = "16"

MESH_LIST = [
    "pill2normal25_quart",
    "pill2short25_quart",
    "pill2normal40_quart",
    "pill2short40_quart",
    "pill2normal50_quart",
]

mesh_labels = {
    "pill2normal25_quart": "$R_t 25µm,\, L_t 200µm$",
    "pill2short25_quart": "$R_t 25µm,\, L_t 100µm$",
    "pill2normal40_quart": "$R_t 40µm,\, L_t 200µm$",
    "pill2short40_quart": "$R_t 40µm,\, L_t 100µm$",
    "pill2normal50_quart": "$R_t 50µm,\, L_t 200µm$",
}

mesh_styles = {
    "pill2normal25_quart": dict(color="C1"),
    "pill2normal40_quart": dict(color="C2"),
    "pill2normal50_quart": dict(color="C0"),
    "pill2short25_quart": dict(color="C5"),
    "pill2short40_quart": dict(color="C6"),
}

MODEL_COLOR = "C3"
MODEL_ALPHA = 0.9
MODEL_LINESTYLE = '--'
MODEL_LW = 1.8

SUPERPOSITION_COLOR = "C4"
SUPERPOSITION_ALPHA = 1.0

# ----------------------------------------
# Physical parameters
# ----------------------------------------
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81

# geometry (CAN BE OVERWRITTEN LATER FOR EACH MESH)
VEL_XCUT = (np.pi/6) * (1-0.01)**3

# ----------------------------------------
# Styles
# ----------------------------------------
# linestyle per gravity
g_fillstyles = {
    0:   "full",
    1:   "left",
    50:  "right",
    100: "bottom",
}

# marker per pressure
p_markers = {
    0:    "o",
    -50:  "s",
    -25:  "^",
    25:   "v",
    50:   "D",
}

def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pill2normal25_quart" in mesh_quality or "pill2short25_quart" in mesh_quality:
        return 25.0
    elif "pill2normal40_quart" in mesh_quality or "pill2short40_quart" in mesh_quality:
        return 40.0
    elif "pill2normal50_quart" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError(f"Throat radius not found for {mesh_quality}")


def throat_L_um_for_mesh(mesh_quality: str) -> float:
    if "normal" in mesh_quality:
        return 200.0
    elif "short" in mesh_quality:
        return 100.0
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
    Lb_fit = 2.0 * (1.72997102 -2.9692941 * x + 2.24028309 * x**2) * Rt

    # small spherical branch: Lb = diameter = 2R
    Lb_sphere = 2.0 * Rb

    return np.where(Rb < Rt, Lb_sphere, Lb_fit)

def ra_over_rt_model(x_len):
    x_len = np.asarray(x_len, dtype=float)
    x_safe = np.maximum(x_len, 1e-12)
 
    Ra_fit = 0.4718388 * x_safe**(-3.48675645) + 0.49909267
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


def logistic(phi, y_max, y_min, B, C):
    phi = np.asarray(phi, dtype=float)
    z = B * (phi - C)
    return y_min + (y_max - y_min) / (1.0 + np.exp(z))

def bubble_velocity_model_gravity(R_um, G, A_THROAT_M2):
    phi = phi_from_radius(R_um, A_THROAT_M2)
    UHR = HR_velocity(R_um, G)

    f_low = -0.02594381 + 0.96934704 * np.exp(-6.34845398 * phi)    
    f_high = 5.62835853e-05 + 1.22580781e+01 * np.exp(-1.32529473e+01 * phi)

    f = np.where(phi < VEL_XCUT, f_low, f_high)
    return f * UHR

def bubble_velocity_model_pressure(R_um, P, A_THROAT_M2, Lt):
    R_um = np.asarray(R_um, dtype=float)
    phi = phi_from_radius(R_um, A_THROAT_M2)

    f_low = 2.08168825 + 0.04184127*phi - 3.12400854 * phi**2
    f_high = 1.05495262 + 0.0133638 * np.exp(-4.18747504 * phi)     
  
    f = np.where(phi < VEL_XCUT, f_low, f_high)

    # conductance model uses x_len = 0.5Lb/Rt, not phi
    Rt_um = np.sqrt(A_THROAT_M2) * 0.5 / 1e-6
    Lb_um = bubble_length_from_radius(R_um, Rt_um)
    x_len = 0.5 * Lb_um / Rt_um

    Uw = throat_conductance_model(x_len, A_THROAT_M2, Lt) * float(P) / A_THROAT_M2

    return f * Uw

def wetting_flux_model_pressure(R_um, P, A_THROAT_M2, Lt):
    R_um = np.asarray(R_um, dtype=float)

    Rt_um = np.sqrt(A_THROAT_M2) * 0.5 / 1e-6
    Lb_um = bubble_length_from_radius(R_um, Rt_um)
    x_len = 0.5 * Lb_um / Rt_um

    return throat_conductance_model(x_len, A_THROAT_M2, Lt) * float(P)

def throat_conductance(A_THROAT_M2, Lt):
    return -(0.5623 * A_THROAT_M2**2) / (16.0 * muw * Lt * 1e-6)

def throat_conductance_model(x_len, A_THROAT_M2, Lt):
    x_len = np.asarray(x_len, dtype=float)

    COND_Y0 = 0.03955165
    COND_XC = 0.90059522
    COND_A  = 19.01622677
    COND_N  = 0.92475311

    z = (x_len / COND_XC )- 1.0
    f_scaled = COND_Y0 + ((1.0 + COND_A * z) ** (-COND_N))

    Rt_um = np.sqrt(A_THROAT_M2) * 0.5 / 1e-6
    ra_rt = ra_over_rt_model(x_len)

    shape_factor = ra_rt / x_len
    throat_factor = (Rt_um / Lt) ** (1.0 / 3.0)

    ratio_fit = f_scaled / (shape_factor * throat_factor)

    Cw = throat_conductance(A_THROAT_M2, Lt)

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
plotted_p.add(0)
plotted_g.add(0)

r_model = np.linspace(1.0, 70.0, 600)

for mesh_q in MESH_LIST:
    if mesh_q not in mesh_styles:
        print("ERROR - Could not find mesh style:", mesh_q)
        continue

    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Lt = throat_L_um_for_mesh(mesh_q)
    A_THROAT_M2 = (2 * throat_xy_um * 1e-6) **2

    # ---- (a,d) runG: sweep G at P=0 ----
    for G in G_list:
        dataG, pathG = load_runG(DATA_DIR, mesh_q, G)
        if dataG is None:
            print("Missing runG:", pathG)
            continue

        rG, vbG, CG, qG = dataG

        ax_a.plot(
            rG, vbG,
            linestyle="None",
            marker=p_markers.get(0),
            markersize=8,
            fillstyle=g_fillstyles.get(G),
            markerfacecolor=mesh_styles[mesh_q]["color"],
            markeredgecolor="k",
            markeredgewidth=0.8,
        )

        ax_d.plot(
            rG, qG,
            linestyle="None",
            marker=p_markers.get(0),
            markersize=8,
            fillstyle=g_fillstyles.get(G),
            markerfacecolor=mesh_styles[mesh_q]["color"],
            markeredgecolor="k",
            markeredgewidth=0.8,
        )

        plotted_meshes.add(mesh_q)
        plotted_g.add(G)

        # (a) buoyancy-only bubble velocity model
        ax_a.plot(
            r_model,
            bubble_velocity_model_gravity(r_model, G, A_THROAT_M2),
            color=mesh_styles[mesh_q]["color"],
            linestyle=MODEL_LINESTYLE,
            lw=MODEL_LW,
            alpha=MODEL_ALPHA,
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
            linestyle="None",
            marker=p_markers.get(P),
            markersize=8,
            fillstyle=g_fillstyles.get(0),
            markerfacecolor=mesh_styles[mesh_q]["color"],
            markeredgecolor="k",
            markeredgewidth=0.8,
        )

        ax_e.plot(
            rP, qP,
            linestyle="None",
            marker=p_markers.get(P),
            markersize=8,
            fillstyle=g_fillstyles.get(0),
            markerfacecolor=mesh_styles[mesh_q]["color"],
            markeredgecolor="k",
            markeredgewidth=0.8,
        )

        plotted_meshes.add(mesh_q)
        plotted_p.add(P)

        # (b) pressure-only bubble velocity model
        ax_b.plot(
            r_model,
            bubble_velocity_model_pressure(r_model, P, A_THROAT_M2, Lt),
            color=mesh_styles[mesh_q]["color"],
            linestyle=MODEL_LINESTYLE,
            lw=MODEL_LW,
            alpha=MODEL_ALPHA,
        )
        
        # (e) pressure-only wetting phase flux model
        ax_e.plot(
            r_model,
            wetting_flux_model_pressure(r_model, P, A_THROAT_M2, Lt),
            color=mesh_styles[mesh_q]["color"],
            linestyle=MODEL_LINESTYLE,
            lw=MODEL_LW,
            alpha=MODEL_ALPHA,
        )

    # ---- (c,f) combined: for each (G,P) do (runG(G)+runP(P)) ----
    for G in G_list:
        dataG, pathG = load_runG(DATA_DIR, mesh_q, G)

        for P in P_list:
            dataP, pathP = load_runP(DATA_DIR, mesh_q, P)

            # ---- superposition only if both separate runs exist ----
            if dataG is not None and dataP is not None:
                if (G==0) or (G==1) or (P==0):
                    continue
                rG, vbG, CG, qG = dataG
                rP, vbP, CP, qP = dataP

                rV, vbSum = combine_curves_on_rG(rG, vbG, rP, vbP)
                rQ, qSum  = combine_curves_on_rG(rG, qG, rP, qP)

                ax_c.plot(
                    rV, vbSum,
                    linestyle="None",
                    marker=p_markers.get(P),
                    markersize=8,
                    fillstyle=g_fillstyles.get(G),
                    color=SUPERPOSITION_COLOR,
                    alpha=SUPERPOSITION_ALPHA,
                    markeredgecolor="k",
                    markeredgewidth=0.8,
                )

                ax_f.plot(
                    rQ, qSum,
                    linestyle="None",
                    marker=p_markers.get(P),
                    markersize=8,
                    fillstyle=g_fillstyles.get(G),
                    color=SUPERPOSITION_COLOR,
                    alpha=SUPERPOSITION_ALPHA,
                    markeredgecolor="k",
                    markeredgewidth=0.8,
                )

            # ---- true combined run should be checked independently ----
            dataGP, pathGP = load_runPG(DATA_DIR, mesh_q, G, P)

            if dataGP is not None:
                rGP, vbGP, CGP, qPG = dataGP

                ax_c.plot(
                    rGP, vbGP,
                    linestyle="None",
                    marker=p_markers.get(P),
                    markersize=8,
                    fillstyle=g_fillstyles.get(G),
                    markerfacecolor=mesh_styles[mesh_q]["color"],
                    markeredgecolor="k",
                    markeredgewidth=0.8,
                    )

                ax_f.plot(
                    rGP, qPG,
                    linestyle="None",
                    marker=p_markers.get(P),
                    markersize=8,
                    fillstyle=g_fillstyles.get(G),
                    markerfacecolor=mesh_styles[mesh_q]["color"],
                    markeredgecolor="k",
                    markeredgewidth=0.8,
                )

                plotted_meshes.add(mesh_q)
                plotted_g.add(G)
                plotted_p.add(P)


            # ---- model is plotted if both of the runs exist, or if the combined run exists ----
            if (dataG is not None and dataP is not None) or (dataGP is not None):
                ax_c.plot(
                    r_model,
                    bubble_velocity_model_pressure(r_model, P, A_THROAT_M2, Lt)
                    + bubble_velocity_model_gravity(r_model, G, A_THROAT_M2),
                    color=mesh_styles[mesh_q]["color"],
                    linestyle=MODEL_LINESTYLE,
                    lw=MODEL_LW,
                    alpha=MODEL_ALPHA,
                )

                ax_f.plot(
                    r_model,
                    wetting_flux_model_pressure(r_model, P, A_THROAT_M2, Lt),
                    color=mesh_styles[mesh_q]["color"],
                    linestyle=MODEL_LINESTYLE,
                    lw=MODEL_LW,
                    alpha=MODEL_ALPHA,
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
           color=SUPERPOSITION_COLOR,
           linestyle="-",
           lw=2.0,
           label="Superpos.")
]

model_legend = [Line2D([0], [0],
           color='k',
           linestyle=MODEL_LINESTYLE,
           lw=MODEL_LW,
           label="Model")
]

g_legend = [
    Line2D([0], [0],
            marker=p_markers.get(0),
            markersize=8,
            fillstyle=g_fillstyles.get(G),
            markerfacecolor=mesh_styles[mesh_q]["color"],
            linestyle="None",
            markeredgecolor="k",
            markeredgewidth=0.8,
           label=f"{G}G")
    for G in sorted(plotted_g)
]

p_legend = [
    Line2D([0], [0],
            marker=p_markers.get(P),
            markersize=8,
            fillstyle=g_fillstyles.get(0),
            markerfacecolor=mesh_styles[mesh_q]["color"],
            linestyle="None",
            markeredgecolor="k",
            markeredgewidth=0.8,
           label=f"{P} Pa")
    for P in sorted(plotted_p)
]

fig.legend(
    handles=g_legend,
    title="Gravity (markerfill)",
    loc="upper center",
    bbox_to_anchor=(0.24, 0.992),
    ncol=max(1, min(5, len(g_legend))),
    fontsize=9,
    title_fontsize=10,
)
fig.legend(
    handles=p_legend,
    title="Pressure (markershape)",
    loc="upper center",
    bbox_to_anchor=(0.52, 0.992),
    ncol=max(1, min(6, len(p_legend))),
    fontsize=9,
    title_fontsize=10,
)
fig.legend(
    handles=mesh_legend,
    title=f"Geometry (color)",
    loc="upper center",
    bbox_to_anchor=(0.84, 0.992),
    ncol=max(1, min(3, len(mesh_legend))),
    fontsize=9,
    title_fontsize=10,
)

fig.legend(
    handles=model_legend,
    title=f"Model fit (linestyle)",
    loc="upper center",
    bbox_to_anchor=(0.08, 0.992),
    ncol=max(1, min(3, len(model_legend))),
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
plt.savefig('/mnt/c/Users/Kristoffer/Pictures/paper2/decomposed_results.png')
plt.show()