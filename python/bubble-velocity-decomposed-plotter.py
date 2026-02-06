# ============================================================
# Automated plotting: 2x3 layout (a..f)
#   runG_* : P=0, sweep G  -> (a)=V, (d)=C
#   runP_* : G=0, sweep P  -> (b)=V, (e)=C
#   combined: c=a+b (V), f=d+e (C)
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
import csv

import matplotlib
matplotlib.use("QtAgg")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data/").resolve()

# ----------------------------------------
# Choose what you want to sweep
# ----------------------------------------
G_list = [1, 100, 200]                 # for runG_* (P fixed to 0)
P_list = [-100, -50, 50, 100]          # for runP_* (G fixed to 0)
MESH_LIST = ["coarse_quart", "pillcoarse_quart"]
RUN = "4"
# ----------------------------------------
# Styles
# ----------------------------------------
mesh_styles = {
    "coarse_quart":      dict(color="C1"),
    "pillcoarse_quart":  dict(color="C6"),
}

# linestyle per gravity
g_linestyles = {
    1:   ":",
    100: "--",
    200: "-.",
}

# marker per pressure
p_markers = {
    -100: "v",
    -50:  "s",
     50:  "o",
    100: "D",
}

mesh_labels = {
    "coarse_quart": f"run{RUN}_coarse quart",
    "pillcoarse_quart": f"run{RUN}_pillcoarse quart",
}

def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

# ----------------------------
# CSV loading (your original, unchanged)
# ----------------------------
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
            vb.append(float(row["bubbleVelocity"]))
            try:
                C.append(float(row["conductance"]))
            except:
                C.append(np.nan)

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
    print("Loaded ", csv_file)
    return r, vb, C, vw


# OLD RR CONDUCTANCE
def rr_conductance(mesh_quality: str, r_um_array: np.ndarray) -> np.ndarray:
    ra = np.array([ra_m(mesh_quality, r) for r in r_um_array], dtype=float)
    L  = np.array([bubble_length(mesh_quality, r) for r in r_um_array], dtype=float)
    Ac = np.array([corner_area(mesh_quality, r) for r in r_um_array], dtype=float)
    beta = beta_zhou(alpha=np.pi/4, theta=np.deg2rad(0), f=0.0)

    # Avoid division by zero / nans
    out = np.full_like(ra, np.nan, dtype=float)
    m = np.isfinite(ra) & np.isfinite(L) & np.isfinite(Ac) & (L > 0) & (muw > 0)
    out[m] = (ra[m]**2) * (4*Ac[m]) / (muw * L[m] * beta)
    return out

def beta_zhou(alpha, theta, f=0.0):
    """
    Crevice resistance factor beta from Zhou et al. (1997), eq. 19;
    Singh & Mohanty (2002), eq. 8.

    Parameters
    ----------
    alpha : float or array
        Corner half-angle [rad]
    theta : float or array
        Contact angle [rad]
    f : float
        Boundary condition factor (0 = free interface)
    """
    alpha = np.asarray(alpha, dtype=float)
    theta = np.asarray(theta, dtype=float)
    f = float(f)

    sinAlpha = np.sin(alpha)
    sinSum   = np.sin(alpha + theta)
    cosSum   = np.cos(alpha + theta)

    # Zhou definitions
    phi1 = cosSum*cosSum + cosSum*sinSum*np.tan(alpha)
    phi2 = 1.0 - theta/(np.pi/2 - alpha)
    phi3 = cosSum / np.cos(alpha)
    B    = (np.pi/2 - alpha) * np.tan(alpha)

    # This is the algebraically simplified form of your C++ expression
    t = (phi1 - B*phi2)
    num = 12.0 * (sinAlpha**2) * ((1.0 - B)**2) * (phi3 + f*B*phi2)**2
    den = ((1.0 - sinAlpha)**2) * (B**2) * (t**2)

    return num/den

# ----------------------------
# Path builders for your new folder structure
# ----------------------------
def csv_path_runG(data_dir: Path, mesh_quality: str, G: int):
    # runG_<mesh>/... with P=0
    path = (data_dir / f"runG{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{G}G_{ptag(0.0)}Pa.csv").resolve()
    if not path.exists():
        path = (data_dir / f"runG{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{G}G_{ptag(0)}Pa.csv").resolve()
    return path

def csv_path_runP(data_dir: Path, mesh_quality: str, P: int):
    # runP_<mesh>/... with G=0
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
        print("Could not load runG CSV:", path)
        return None, path

def load_runP(data_dir: Path, mesh_quality: str, P: int):
    path = csv_path_runP(data_dir, mesh_quality, P)
    try:
        data = load_csv_points_from_file(path, G=0, P=P)
        return data, path
    except Exception:
        print("Could not load runP CSV:", path)
        return None, path

def csv_path_runPG(data_dir: Path, mesh_quality: str, G: int, P: int):
    # true combined runs: run_<mesh>/...
    csv_path = (data_dir / f"runPG{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv").resolve()
    return csv_path

def load_runPG(data_dir: Path, mesh_quality: str, G: int, P: int):
    path = csv_path_runPG(data_dir, mesh_quality, G, P)
    try:
        data = load_csv_points_from_file(path, G=G, P=P)
        return data, path
    except Exception as e:
        print("Could not load runPG CSV:", path)
        #print("  ->", type(e).__name__, e)
        return None, None

# ----------------------------
# Combining helper: y_comb(r) = yG(r) + yP(r)
# Interpolates yP onto rG (or vice versa). Here we use rG as the base grid.
# ----------------------------
def combine_curves_on_rG(rG, yG, rP, yP):
    # Ensure monotonic radius arrays (they should be after sorting)
    # Interpolate yP onto rG
    yP_on_rG = np.interp(rG, rP, yP, left=np.nan, right=np.nan)

    # Keep only radii where interpolation is valid
    m = ~np.isnan(yP_on_rG)
    return rG[m], (yG[m] + yP_on_rG[m])


# ============================================================
# Ransohoff–Radke (RR) corner conductance (approx.)
# Uses:
#   ra(R) from curvature_radius_scaled (pill meshes, R>=50)
#   L(R)  from bubble_length (pill meshes, all R in file)
#   Ath(R) from cross_section_area_z0 (pill meshes, all R in file)
#
# Model (approx):
#   g_RR(R) = ra(R)^2 / (muw * L(R)) * A_corner(R) *beta
# where we approximate:
#   A_corner(R) ~ Ath(R) - pi * R^2
# ============================================================

# Single phase transmissibility
muw = 4.656e-4  # wetting viscosity
k = 0.5623
G = 1/16
l  = 200e-6
A_tot = (101e-6)**2

q_analytical = (k * G * A_tot**2) / ( muw * l)   # m^3/(s*Pa)

PILL_MESH_SUMMARY = (SCRIPT_DIR / "../appl/bubble-velocity/mesh/pillcoarse_quart/mesh_summary_pillcoarse_quart.csv").resolve()

CHANNEL_WIDTH_M = 50e-6
A_THROAT_M2 = CHANNEL_WIDTH_M * CHANNEL_WIDTH_M

def load_pill_summary(csv_file: Path):
    """
    Returns dict: R_um (int) -> dict with keys:
      ra_m, L_m, Ab_m2
    """
    if not csv_file.exists():
        print("RR: pill mesh summary not found:", csv_file)
        return {}

    lut = {}
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                R_um = int(round(float(row["R_um"])))
                ra = float(row["curvature_radius_scaled"])
                L  = float(row["bubble_length"]) * 1e-4
                Ab   = float(row["bubble_area_z0"])
                lut[R_um] = dict(ra=ra, L=L, Ab=Ab)
            except Exception:
                continue
    return lut

_PILL_LUT = load_pill_summary(PILL_MESH_SUMMARY)

def ra_m(mesh_quality: str, R_um: float) -> float:
    if "pill" in mesh_quality:
        key = int(round(R_um))
        if key in _PILL_LUT:
            return _PILL_LUT[key]["ra"]
    return R_um * 1e-6

def bubble_length(mesh_quality: str, R_um: float) -> float:
    if "pill" in mesh_quality:
        key = int(round(R_um))
        if key in _PILL_LUT:
            return _PILL_LUT[key]["L"]
    return 2.0 * R_um * 1e-6

def bubble_area_z0(mesh_quality: str, R_um: float) -> float:
    if "pill" in mesh_quality:
        key = int(round(R_um))
        if key in _PILL_LUT and "Ab" in _PILL_LUT[key]:
            return _PILL_LUT[key]["Ab"]
    return np.pi * (R_um * 1e-6)**2 / 4

def corner_area(mesh_quality: str, R_um: float) -> float:
    Ab = bubble_area_z0(mesh_quality, R_um)
    return max(A_THROAT_M2 - Ab, 0.0)

def rr_conductance(mesh_quality: str, r_um_array: np.ndarray) -> np.ndarray:
    ra = np.array([ra_m(mesh_quality, r) for r in r_um_array], dtype=float)
    L  = np.array([bubble_length(mesh_quality, r) for r in r_um_array], dtype=float)
    Ac = np.array([corner_area(mesh_quality, r) for r in r_um_array], dtype=float)
    beta = beta_zhou(alpha=np.pi/4, theta=np.deg2rad(0), f=0.0)

    # Avoid division by zero / nans
    out = np.full_like(ra, np.nan, dtype=float)
    m = np.isfinite(ra) & np.isfinite(L) & np.isfinite(Ac) & (L > 0) & (muw > 0)
    out[m] = (ra[m]**2) * (4*Ac[m]) / (muw * L[m] * beta)
    return out

def beta_zhou(alpha, theta, f=0.0):
    """
    Crevice resistance factor beta from Zhou et al. (1997), eq. 19;
    Singh & Mohanty (2002), eq. 8.

    Parameters
    ----------
    alpha : float or array
        Corner half-angle [rad]
    theta : float or array
        Contact angle [rad]
    f : float
        Boundary condition factor (0 = free interface)
    """
    alpha = np.asarray(alpha, dtype=float)
    theta = np.asarray(theta, dtype=float)
    f = float(f)

    sinAlpha = np.sin(alpha)
    sinSum   = np.sin(alpha + theta)
    cosSum   = np.cos(alpha + theta)

    # Zhou definitions
    phi1 = cosSum*cosSum + cosSum*sinSum*np.tan(alpha)
    phi2 = 1.0 - theta/(np.pi/2 - alpha)
    phi3 = cosSum / np.cos(alpha)
    B    = (np.pi/2 - alpha) * np.tan(alpha)

    # This is the algebraically simplified form of your C++ expression
    t = (phi1 - B*phi2)
    num = 12.0 * (sinAlpha**2) * ((1.0 - B)**2) * (phi3 + f*B*phi2)**2
    den = ((1.0 - sinAlpha)**2) * (B**2) * (t**2)

    return num/den

# ============================================================
# Figure + axes: 2 rows x 3 cols
# ============================================================
fig, axs = plt.subplots(2, 3, figsize=(18, 10), sharex=True)

ax_a, ax_b, ax_c = axs[0, 0], axs[0, 1], axs[0, 2]
ax_d, ax_e, ax_f = axs[1, 0], axs[1, 1], axs[1, 2]

# Titles
ax_a.set_title("(a) Velocity- G sweep (P = 0)")
ax_b.set_title("(b) Velocity- P sweep (G = 0)")
ax_c.set_title("(c) Velocity- combined (G + P)")

ax_d.set_title("(d) Volumetric flux- G sweep (P = 0)")
ax_e.set_title("(e) Volumetric flux- P sweep (G = 0)")
ax_f.set_title("(f) Volumetric flux- combined (G + P)")

# Labels
ax_a.set_ylabel("Velocity [m/s]")
ax_d.set_ylabel("Volumetric flux q [m³/s]")
for ax in axs[1, :]:
    ax.set_xlabel("Bubble radius R (µm)")

# Limits / grids
for ax in axs.flat:
    ax.set_xlim(0, 65)
    ax.grid(True)

ax_a.set_ylim(-1.0, 1.25)
ax_b.set_ylim(-1.0, 1.25)
ax_c.set_ylim(-1.0, 1.25)

ax_d.set_ylim(-5e-9, 7e-9)
ax_e.set_ylim(-5e-9, 7e-9)
ax_f.set_ylim(-5e-9, 7e-9)



#ax_d.axhline(q_analytical, linestyle=":", color="k", lw=2.0, alpha=0.6)
#ax_e.axhline(q_analytical, linestyle=":", color="k", lw=2.0, alpha=0.6)
#ax_f.axhline(q_analytical, linestyle=":", color="k", lw=2.0, alpha=0.6)

# ============================================================
# Plot everything
# ============================================================
plotted_meshes = set()
plotted_g = set()
plotted_p = set()

rr_plotted_d = set()
rr_plotted_e = set()
rr_plotted_f = set()

for mesh_q in MESH_LIST:
    if mesh_q not in mesh_styles:
        print("ERROR - Could not find mesh style:", mesh_q)
        continue

    # ---- (a,d) runG: sweep G at P=0 ----
    for G in G_list:
        dataG, pathG = load_runG(DATA_DIR, mesh_q, G)
        if dataG is None:
            print("Missing runG:", pathG)
            continue

        rG, vbG, CG, vwG = dataG

        qG = vwG * (100e-6 * 100e-6)

        ax_a.plot(
            rG, vbG,
            linestyle=g_linestyles.get(G, "-"),
            marker="o",
            lw=1.4,
            **mesh_styles[mesh_q],
        )

        ax_d.plot(rG, qG, linestyle=g_linestyles.get(G, "-"), marker="o", lw=1.4, **mesh_styles[mesh_q])

        plotted_meshes.add(mesh_q)
        plotted_g.add(G)

    # ---- (b,e) runP: sweep P at G=0 ----
    for P in P_list:
        dataP, pathP = load_runP(DATA_DIR, mesh_q, P)
        if dataP is None:
            print("Missing runP:", pathP)
            continue

        rP, vbP, CP, vwP = dataP
        qP = vwP * (100e-6 * 100e-6)

        ax_b.plot(
            rP, vbP,
            marker=p_markers.get(P, "o"),
            linestyle="-",
            lw=1.4,
            color=mesh_styles[mesh_q]["color"],
        )

        ax_e.plot(rP, qP, linestyle="-", marker=p_markers.get(P, "o"), lw=1.4, color=mesh_styles[mesh_q]["color"])

        plotted_meshes.add(mesh_q)
        plotted_p.add(P)

    # ---- (c,f) combined: for each (G,P) do (runG(G)+runP(P)) ----
    for G in G_list:
        dataG, pathG = load_runG(DATA_DIR, mesh_q, G)
        if dataG is None:
            continue
        rG, vbG, CG, vwG = dataG
        qG = vwG * (100e-6 * 100e-6)

        for P in P_list:
            dataP, pathP = load_runP(DATA_DIR, mesh_q, P)
            if dataP is None:
                continue
            rP, vbP, CP, vwP = dataP
            qP = vwP * (100e-6 * 100e-6)

            # combine velocity and conductance on rG grid
            rV, vbSum = combine_curves_on_rG(rG, vbG, rP, vbP)
            rQ, qSum = combine_curves_on_rG(rG, qG, rP, qP)

            ax_c.scatter(
                rV, vbSum,
                marker=p_markers.get(P, "o"),
                s=25,
                color="C2",
                alpha=0.6,
                zorder=3,
            )

            ax_f.scatter(rQ, qSum, marker=p_markers.get(P, "o"), s=25, color="C2", alpha=0.6, zorder=3)

            # ---- True combined run overlay (run_<mesh>) ----
            dataGP, pathGP = load_runPG(DATA_DIR, mesh_q, G, P)
            if dataGP is not None:
                rGP, vbGP, CGP, vwPG = dataGP
                qPG = vwPG * (100e-6 * 100e-6)
                #continue
                # velocity (c)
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

# ============================================================
# Legends (shared): mesh color, G marker, P linestyle
# ============================================================
mesh_legend = [
    Line2D([0], [0],
           color=mesh_styles[k]["color"],
           linestyle="-",
           lw=2.0,
           label=mesh_labels.get(k, k))
    for k in MESH_LIST if k in plotted_meshes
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

# Put three legends across the top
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
    title="Mesh (color)",
    loc="upper center",
    bbox_to_anchor=(0.84, 0.99),
    ncol=max(1, min(4, len(mesh_legend))),
    fontsize=9,
    title_fontsize=10,
)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.show()
