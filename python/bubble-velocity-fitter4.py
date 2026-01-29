# ============================================================
# Automated plotting: 2x3 layout (a..f)  -- ALL PANELS = WATER FLUX
#
# What is plotted (ALL are water volumetric flux Qw):
#   (a) Qw vs R : G sweep at P=0   (no pressure)   + FIT (HR * (1-phi)^b)
#   (d) Qw vs R : G sweep at P=0   (no pressure)   + FIT (HR * (1-phi)^b)  [same as (a)]
#
#   (b) Qw vs R : P sweep at G=0, P<=0 (no gravity) + FIT (baseline + a*(Ab/At)) through-origin on excess
#   (e) Qw vs R : P sweep at G=0, P>=0 (no gravity) + FIT (baseline + a*(Ab/At)) through-origin on excess
#
#   (c) Qw combined (G+P) for P<0   (both gravity+pressure) [no fit]
#   (f) Qw combined (G+P) for P>0   (both gravity+pressure) [no fit]
#
# Water volumetric flux:
#   Qw = waterVelocity * (100µm * 100µm) = waterVelocity * (100e-6)^2
#
# Fits used:
#   (a,d) "HR-like" fit on waterVelocity (then converted to flux):
#         |Uw| ≈ a*(psi^b)*U_HR(G), with a fixed to 1
#         psi = 1 - phi
#         phi = V_bubble / V_channel, V_channel = A_chan*(2R)
#         U_HR is Hadamard–Rybczynski velocity scale (depends on G)
#         We preserve the sign of Uw by multiplying the fitted magnitude by sign(median(Uw)).
#
#   (b,e) Linear through-origin fit on EXCESS flux:
#         baseline(P) = -Q0(P) where Q0(P)=P*q_analytical
#         excess = Qw - baseline
#         excess ≈ a * (Ab/At)
#         => Q_fit(R) = baseline + a*(Ab(R)/At)
#
# Notes:
#   - c/f still show the "sum curve" points and optionally the true runPG overlay if present.
#   - This script only fits/overlays in a,b,d,e as requested.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
import csv
from scipy.optimize import least_squares

import matplotlib
matplotlib.use("QtAgg")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data/").resolve()

# ----------------------------------------
# Choose what you want to sweep
# ----------------------------------------
G_list = [1, 50, 100]                 # runG_* (P fixed to 0)
P_list_all = [-100, -50, 50, 100]   # runP_* (G fixed to 0)
P_list_up   = [p for p in P_list_all if p <= 0]   # (b) includes 0
P_list_down = [p for p in P_list_all if p >= 0]   # (e) includes 0
MESH_LIST = ["coarse_quart"]
RUN = "4"
PLOT_VELOCITY = False
SEPERATE_AXES = True
# ----------------------------------------
# Styles
# ----------------------------------------
mesh_styles = {
    "coarse_quart":      dict(color="C1"),
    "pillcoarse_quart":  dict(color="C6"),
    "normal_quart":      dict(color="C1"),
    "pillnormal_quart":  dict(color="C6"),
}

g_linestyles = {
    1:   ":",
    50: "-.",
    100: "--",
}

p_markers = {
    -100: "v",
    -50:  "s",
     0:   "x",
     50:  "o",
    100:  "D",
}

mesh_labels = {
    "coarse_quart": f"run{RUN}_coarse quart",
    "pillcoarse_quart": f"run{RUN}_pillcoarse quart",
    "normal_quart": f"run{RUN}_normal quart",
    "pillcnormal_quart": f"run{RUN}_pillnormal quart",
}

def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

# ============================================================
# Geometry + analytical baseline
# ============================================================
UM_TO_M = 1e-6

# For the volume fraction in the HR-like fit, your earlier snippets used 101µm throat width.
A_CHAN = (101e-6) ** 2     # [m^2]

# Baseline transmissibility constant [m^3/(s*Pa)]
k = 0.5623
muw = 4.656e-4
G_const = 1/16
l  = 200e-6
q_analytical = (k * G_const * A_CHAN**2) / (muw * l)   # m^3/(s*Pa)

def Q0_from_P(P_pa: float) -> float:
    """Analytical single-phase flux [m^3/s] at pressure P (Pa)."""
    return float(P_pa) * float(q_analytical)

def baseline_flux_for_P(P_pa: float) -> float:
    """
    Baseline as USED IN YOUR CURRENT P-SWEEP PLOTS:
      you were drawing axhline(-Q0_from_P(P))
    so baseline = -Q0(P)
    """
    return -Q0_from_P(P_pa)

# ============================================================
# Utilities: geometry fractions
# ============================================================

def bubble_volume_from_R_um(R_um):
    R_m = np.asarray(R_um, float) * UM_TO_M
    return (4.0/3.0) * np.pi * R_m**3

def channel_volume_from_R_um(R_um):
    """V_channel = A_CHAN * (2R)."""
    R_m = np.asarray(R_um, float) * UM_TO_M
    L_m = 2.0 * R_m
    return A_CHAN * L_m

def phi_from_R_um(R_um):
    """phi = V_bubble / V_channel."""
    Vbub = bubble_volume_from_R_um(R_um)
    Vchan = channel_volume_from_R_um(R_um)
    with np.errstate(divide="ignore", invalid="ignore"):
        return Vbub / Vchan

def psi_from_volume_fraction(R_um):
    """psi = 1 - phi."""
    return 1.0 - phi_from_R_um(R_um)
    

# ============================================================
# CSV loading
# ============================================================
def load_csv_points_from_file(csv_file: Path, G: int, P: int):
    r, vb, C, vw = [], [], [], []
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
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
            except Exception:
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
    vw = np.array(vw)[order]
    #print("Loaded", csv_file)
    return r, vb, C, vw

# ============================================================
# Path helpers
# ============================================================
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

def csv_path_runPG(data_dir: Path, mesh_quality: str, G: int, P: int):
    return (data_dir / f"runPG{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv").resolve()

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

def load_runPG(data_dir: Path, mesh_quality: str, G: int, P: int):
    path = csv_path_runPG(data_dir, mesh_quality, G, P)
    try:
        data = load_csv_points_from_file(path, G=G, P=P)
        return data, path
    except Exception:
        #print("Could not load runPG CSV:", path)
        return None, None

# ============================================================
# Combine helper for c/f: y(G,P) ≈ y(G,0) + y(0,P)
# ============================================================
def combine_curves_on_rG(rG, yG, rP, yP):
    yP_on_rG = np.interp(rG, rP, yP, left=np.nan, right=np.nan)
    m = ~np.isnan(yP_on_rG)
    return rG[m], (yG[m] + yP_on_rG[m])

# ============================================================
# Fit b e
#   (b,e): Through-origin fit on excess flux:
#          excess = Qw - baseline(P) = a*(Ab/At)
# ============================================================

def fit_Q0_times_1plus_phi3_phi5(R_um, Q_meas, P_pa, eps=1e-30):
    """
    Fit multiplicative model:
        Q = Q0 * (1 + c3*phi^3 + c5*phi^5)

    Solve least squares on:
        y = Q/Q0 - 1 = c3*phi^3 + c5*phi^5
    """
    Q0 = baseline_flux_for_P(P_pa)
    if abs(Q0) < eps:
        raise ValueError(f"Q0 is ~0 for P={P_pa}; multiplicative fit ill-posed.")

    phi = phi_from_R_um(R_um)

    m = np.isfinite(phi) & np.isfinite(Q_meas)
    phi_m = phi[m]
    y = (Q_meas[m] / Q0) - 1.0

    A = np.column_stack([phi_m**3, phi_m**5])
    (c3, c5), *_ = np.linalg.lstsq(A, y, rcond=None)

    y_pred = A @ np.array([c3, c5])
    rmse = float(np.sqrt(np.mean((y - y_pred)**2)))
    return float(c3), float(c5), rmse


def model_Q0_times_1plus_phi3_phi5(R_um, P_pa, c3, c5):
    Q0 = baseline_flux_for_P(P_pa)
    phi = phi_from_R_um(R_um)
    return Q0 * (1.0 + c3*phi**3 + c5*phi**5)

# ============================================================
# FIT a d
#   (a,d): HR-like fit on waterVelocity magnitude:
#          |Uw| = a*(psi^b)*U_HR
# ============================================================

# --- HR constants (from your snippet) ---
muw_fit = 4.656e-4
mun_fit = 2.253e-5
drho_fit = 983.19 - 1.156
g0 = 9.81

def Vb_model(R_um, g_force):
    """
    Vb = (1 - Vbubble/Vthroat)^2.25 * VHR
    Here we interpret Vbubble/Vthroat as your existing volume fraction phi.
    """
    phi = phi_from_R_um(R_um)  # Vbubble/Vchannel (your current definition)
    psi = 1.0 - phi
    return (psi ** 2.268) * HR_velocity(R_um, g_force)

def Abubble(R_um):
    """Bubble cross-sectional area."""
    R_m = np.asarray(R_um, float) * UM_TO_M
    return np.pi * R_m**2

def predictor_X(R_um, g_force):
    """X = Vb * Abubble  [m^3/s]"""
    return Vb_model(R_um, g_force) * Abubble(R_um)

def HR_velocity(R_um, g_force):
    """Hadamard–Rybczynski scale velocity for a clean bubble (your formula)."""
    R_m = np.asarray(R_um, float) * UM_TO_M
    factor = (muw_fit + mun_fit) / (2 * muw_fit + 3 * mun_fit)
    return ((2/3) * R_m**2 * (g_force * g0) * drho_fit / muw_fit) * factor

def fit_linear_Q(R_um, Qw, g_force):
    """
    Fit |Q| ≈ a * X where X = predictor_X(R,G) = Vb*Abubble.
    Through-origin least squares in linear space.
    Returns a_hat, rmse(|Q|)
    """
    R_um = np.asarray(R_um, float)
    Qw = np.asarray(Qw, float)

    x = predictor_X(R_um, g_force)
    y = np.abs(Qw)

    denom = float(np.dot(x, x))
    a_hat = float(np.dot(x, y) / denom) if denom > 0 else np.nan

    y_pred = a_hat * x
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
    return a_hat, rmse

# ============================================================
# Figure + axes: 2 rows x 3 cols
# ============================================================
fig, axs = plt.subplots(2, 3, figsize=(18, 10), sharex=True)

ax_a, ax_b, ax_c = axs[0, 0], axs[0, 1], axs[0, 2]
ax_d, ax_e, ax_f = axs[1, 0], axs[1, 1], axs[1, 2]

ax_a.set_title("(a) Water flux - G sweep (P = 0) + fit")
ax_b.set_title("(b) Water flux - P sweep (G = 0, P<=0) + fit")
ax_c.set_title("(c) Water flux - combined (G + P, P<0) [no fit]")

ax_d.set_title("(d) Water flux - G sweep (P = 0) + fit")
ax_e.set_title("(e) Water flux - P sweep (G = 0, P>=0) + fit")
ax_f.set_title("(f) Water flux - combined (G + P, P>0) [no fit]")

ax_a.set_ylabel("Volumetric flux Qw [m³/s]")
ax_d.set_ylabel("Volumetric flux Qw [m³/s]")
for ax in axs[1, :]:
    ax.set_xlabel("Bubble radius R (µm)")

for ax in axs.flat:
    ax.set_xlim(0, 50)
    ax.set_ylim(-7e-9, 7e-9)
    ax.grid(True)


if SEPERATE_AXES:
    ax_a.set_ylim(-0.5e-9, 3e-9)
    ax_b.set_ylim(3e-9, 7e-9)
    ax_c.set_ylim(3e-9, 7e-9)
    ax_d.set_ylim(-0.5e-9, 3e-9)
    ax_e.set_ylim(-5e-9, -1e-9)
    ax_f.set_ylim(-5e-9, -1e-9)


# Twin y-axes for bubble velocity ONLY in (a) and (d)
ax_a_vb = ax_a.twinx()
ax_d_vb = ax_d.twinx()
ax_b_vb = ax_b.twinx()
ax_e_vb = ax_e.twinx()
ax_a_vb.set_ylabel("Bubble velocity $U_b$ [m/s]")
ax_d_vb.set_ylabel("Bubble velocity $U_b$ [m/s]")
ax_b_vb.set_ylabel("Bubble velocity $U_b$ [m/s]")
ax_e_vb.set_ylabel("Bubble velocity $U_b$ [m/s]")
ax_a_vb.grid(False)
ax_d_vb.grid(False)
ax_b_vb.grid(False)
ax_e_vb.grid(False)


# LPOT HELEPRS:
def model_Q_fit_G(R_um, mesh_q, G):
    """Return the fitted G-sweep flux curve Q_fit_G(R) for this mesh,G."""
    a_hat = fit_info_G[(mesh_q, G)]["a"]
    sign_q = fit_info_Gsign[(mesh_q, G)]
    X = predictor_X(R_um, g_force=G)
    return sign_q * a_hat * X

def model_Q_fit_P(R_um, mesh_q, P):
    c3, c5 = fit_info_Pcoef[(mesh_q, P)]
    return model_Q0_times_1plus_phi3_phi5(R_um, P_pa=P, c3=c3, c5=c5)

# ============================================================
# Plot everything
# ============================================================
plotted_meshes = set()
plotted_g = set()
plotted_p = set()
fit_info_G = {}  # key: (mesh_q, G) -> dict(a=..., b=..., rmse=...)
fit_info_P = {}  # key: (mesh_q, P) -> dict(b=..., rmse=...)
fit_info_Gsign = {}
fit_info_Pcoef = {}

for mesh_q in MESH_LIST:
    if mesh_q not in mesh_styles:
        print("ERROR - Could not find mesh style:", mesh_q)
        continue

    # ---- (a,d) runG: sweep G at P=0  (NO PRESSURE) + FIT ----
    for G in G_list:
        dataG, pathG = load_runG(DATA_DIR, mesh_q, G)
        if dataG is None:
            print("Missing runG:", pathG)
            continue

        rG, vbG, CG, vwG = dataG
        qG = vwG * A_CHAN

        # data
        ax_a.plot(
            rG, qG,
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


       # Bubble velocity on twin axis (m/s)
        if PLOT_VELOCITY:
            ax_a_vb.plot(
                rG, vbG,
                color="C3",
                linestyle=g_linestyles.get(G, "-"),
                lw=1.6,
                marker="s", ms=4, alpha=0.5
            )

            ax_d_vb.plot(
                rG, vbG,
                color="C3",
                linestyle=g_linestyles.get(G, "-"),
                lw=1.6,
                marker="s", ms=4, alpha=0.5
            )

        # FIT waterVelocity -> flux
        a_hat, rmse_q = fit_linear_Q(rG, qG, g_force=G)

        fit_info_G[(mesh_q, G)] = dict(a=a_hat, rmse=rmse_q)

        sign_q = float(np.sign(np.nanmedian(qG))) if np.isfinite(np.nanmedian(qG)) else 1.0
        if sign_q == 0:
            sign_q = 1.0
        fit_info_Gsign[(mesh_q, G)] = sign_q

        R_fit = np.linspace(np.nanmin(rG), np.nanmax(rG), 500)
        X_fit = predictor_X(R_fit, g_force=G)
        Q_fit_mag = a_hat * X_fit
        Q_fit = sign_q * Q_fit_mag

        ax_a.plot(R_fit, Q_fit, linestyle=g_linestyles.get(G, "-"), lw=2.6, color="C2", alpha=0.35)
        ax_d.plot(R_fit, Q_fit, linestyle=g_linestyles.get(G, "-"), lw=2.6, color="C2", alpha=0.35)

        print(f"FIT (a/d) | mesh={mesh_q} G={G}: Q ~ a*(Vb*Ab), a={a_hat:.6g}, RMSE(|Q|)={rmse_q:.3e}")

        plotted_meshes.add(mesh_q)
        plotted_g.add(G)
        plotted_p.add(0)

    # ---- (b) runP upward: P<=0 at G=0 (NO GRAVITY) + FIT ----
    for P in P_list_up:
        dataP, pathP = load_runP(DATA_DIR, mesh_q, P)
        if dataP is None:
            print("Missing runP:", pathP)
            continue

        rP, vbP, CP, vwP = dataP
        qP = vwP * A_CHAN

        ax_b.plot(
            rP, qP,
            marker=p_markers.get(P, "o"),
            linestyle="-",
            lw=1.4,
            color=mesh_styles[mesh_q]["color"],
        )

        if PLOT_VELOCITY:
            ax_b_vb.plot(rP, vbP,
            color="C3",
            linestyle="-",
            lw=1.4, 
            marker=p_markers.get(P, "o"), ms=4, alpha=0.5)

        # keep your baseline line if you want (optional)
        base = baseline_flux_for_P(P)
        ax_b.axhline(base, linestyle=":", color=mesh_styles[mesh_q]["color"], lw=1.5, alpha=0.25)


        # B FIT
        c3_hat, c5_hat, rmse_q = fit_Q0_times_1plus_phi3_phi5(rP, qP, P_pa=P)
        fit_info_P[(mesh_q, P)] = dict(c3=c3_hat, c5=c5_hat, rmse=rmse_q)
        fit_info_Pcoef[(mesh_q, P)] = (c3_hat, c5_hat)

        R_fit = np.linspace(np.nanmin(rP), np.nanmax(rP), 600)
        Q_fit = model_Q0_times_1plus_phi3_phi5(R_fit, P_pa=P, c3=c3_hat, c5=c5_hat)
        ax_b.plot(R_fit, Q_fit, linestyle="-", lw=2.6, color="C2", alpha=0.35)
        print(f"FIT (b) | mesh={mesh_q} P={P}: Q ~ Q0 + ({c3_hat:.6g} phi^3 + {c5_hat:.6g} phi^5), RMSE(|Q|)={rmse_q:.3e}")

        plotted_meshes.add(mesh_q)
        plotted_p.add(P)

    # ---- (e) runP downward: P>=0 at G=0 (NO GRAVITY) + FIT ----
    for P in P_list_down:
        dataP, pathP = load_runP(DATA_DIR, mesh_q, P)
        if dataP is None:
            print("Missing runP:", pathP)
            continue

        rP, vbP, CP, vwP = dataP
        qP = vwP * A_CHAN

        ax_e.plot(
            rP, qP,
            marker=p_markers.get(P, "o"),
            linestyle="-",
            lw=1.4,
            color=mesh_styles[mesh_q]["color"],
        )

        if PLOT_VELOCITY:
            ax_e_vb.plot(rP, vbP,
            color="C3",
            linestyle="-",
            lw=1.4, 
            marker=p_markers.get(P, "o"), ms=4, alpha=0.5)

        # baseline for this P (faint)
        base = baseline_flux_for_P(P)
        ax_e.axhline(base, linestyle=":", color=mesh_styles[mesh_q]["color"], lw=1.5, alpha=0.25)

        # e FIT
        c3_hat, c5_hat, rmse_q = fit_Q0_times_1plus_phi3_phi5(rP, qP, P_pa=P)
        fit_info_P[(mesh_q, P)] = dict(c3=c3_hat, c5=c5_hat, rmse=rmse_q)
        fit_info_Pcoef[(mesh_q, P)] = (c3_hat, c5_hat)

        R_fit = np.linspace(np.nanmin(rP), np.nanmax(rP), 600)
        Q_fit = model_Q0_times_1plus_phi3_phi5(R_fit, P_pa=P, c3=c3_hat, c5=c5_hat)
        ax_e.plot(R_fit, Q_fit, linestyle="-", lw=2.6, color="C2", alpha=0.35)
        print(f"FIT (e) | mesh={mesh_q} P={P}: Q ~ Q0 + ({c3_hat:.6g} phi^3 + {c5_hat:.6g} phi^5), RMSE(|Q|)={rmse_q:.3e}")

        plotted_meshes.add(mesh_q)
        plotted_p.add(P)

    # ---- (c,f) combined flux (runG + runP), plus true combined overlay runPG ----
    for G in G_list:
        dataG, pathG = load_runG(DATA_DIR, mesh_q, G)
        if dataG is None:
            continue
        rG, vbG, CG, vwG = dataG
        qG = vwG * A_CHAN

        # (c) P<0
        for P in [p for p in P_list_up if p < 0]:
            dataP, pathP = load_runP(DATA_DIR, mesh_q, P)
            if dataP is None:
                continue
            rP, vbP, CP, vwP = dataP
            qP = vwP * A_CHAN

            rQ, qSum = combine_curves_on_rG(rG, qG, rP, qP)
            ax_c.scatter(
                rQ, qSum,
                marker=p_markers.get(P, "o"),
                s=30,
                color="C0",
                alpha=1.0,
                zorder=5,
            )

            dataGP, pathGP = load_runPG(DATA_DIR, mesh_q, G, P)
            if dataGP is not None:
                rGP, vbGP, CGP, vwPG = dataGP
                qPG = vwPG * A_CHAN
                ax_c.plot(
                    rGP, qPG,
                    linestyle=g_linestyles.get(G, "-"),
                    marker=p_markers.get(P, "o"),
                    lw=2.4,
                    color=mesh_styles[mesh_q]["color"],
                    alpha=1.0,
                )

            # --- summed-fit overlay: Q_fit(G,P) = Q_fit_G + Q_fit_P
            if (mesh_q, G) in fit_info_G and (mesh_q, P) in fit_info_Pcoef:
                R_fit = np.linspace(np.nanmin(rQ), np.nanmax(rQ), 600)
                Q_fit_sum = model_Q_fit_G(R_fit, mesh_q, G) + model_Q_fit_P(R_fit, mesh_q, P)
                ax_c.plot(
                    R_fit, Q_fit_sum,
                    linestyle=g_linestyles.get(G, "-"),
                    lw=2.6,
                    color="C2",
                    alpha=0.35,
                )

            plotted_meshes.add(mesh_q)
            plotted_g.add(G)
            plotted_p.add(P)

        # (f) P>0
        for P in [p for p in P_list_down if p > 0]:
            dataP, pathP = load_runP(DATA_DIR, mesh_q, P)
            if dataP is None:
                continue
            rP, vbP, CP, vwP = dataP
            qP = vwP * A_CHAN

            rQ, qSum = combine_curves_on_rG(rG, qG, rP, qP)
            ax_f.scatter(
                rQ, qSum,
                marker=p_markers.get(P, "o"),
                s=30,
                color="C0",
                alpha=1.0,
                zorder=5,
            )

            dataGP, pathGP = load_runPG(DATA_DIR, mesh_q, G, P)
            if dataGP is not None:
                rGP, vbGP, CGP, vwPG = dataGP
                qPG = vwPG * A_CHAN
                ax_f.plot(
                    rGP, qPG,
                    linestyle=g_linestyles.get(G, "-"),
                    marker=p_markers.get(P, "o"),
                    lw=2.4,
                    color=mesh_styles[mesh_q]["color"],
                    alpha=1.0,
                )

            if (mesh_q, G) in fit_info_G and (mesh_q, P) in fit_info_Pcoef:
                R_fit = np.linspace(np.nanmin(rQ), np.nanmax(rQ), 600)
                Q_fit_sum = model_Q_fit_G(R_fit, mesh_q, G) + model_Q_fit_P(R_fit, mesh_q, P)
                ax_f.plot(
                    R_fit, Q_fit_sum,
                    linestyle=g_linestyles.get(G, "-"),
                    lw=2.6,
                    color="C2",
                    alpha=0.35,
                )

            plotted_meshes.add(mesh_q)
            plotted_g.add(G)
            plotted_p.add(P)

# ============================================================
# Boxes
# ============================================================
def add_fit_box(ax, mesh_q):
    # Build a multi-line label with equation + coefficients per G
    lines = []
    lines.append(r"$|Q| = a\,(U_b A_b)$")
    lines.append(r"$U_b = (1-\phi)^{2.268}\,V_{HR}$")
    lines.append(r"$\phi = V_b/V_{\mathrm{chan}}$")

    for G in G_list:
        key = (mesh_q, G)
        if key not in fit_info_G:
            continue
        a = fit_info_G[key]["a"]
        rmse = fit_info_G[key]["rmse"]
        lines.append(f"{G}G: a={a:.3g} - RMSE={rmse:.2e}")

    txt = "\n".join(lines)

    ax.text(
        0.02, 0.7, txt,
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.3", alpha=0.85),
    )


def add_fit_box_P(ax, mesh_q, P_list):
    lines = []
    lines.append(r"$Q = Q_0(P)\,\left(1 + c_3\,\phi^3 + c_5\,\phi^5\right)$")
    lines.append(r"$\phi = V_b/V_{\mathrm{chan}}$")

    for P in P_list:
        key = (mesh_q, P)
        if key not in fit_info_P:
            continue
        c3 = fit_info_P[key]["c3"]
        c5 = fit_info_P[key]["c5"]
        rmse = fit_info_P[key]["rmse"]
        lines.append(f"{P:+d} Pa: c3={c3:.4g}, c5={c5:.4g} - RMSE={rmse:.2e}")

    ax.text(
        0.02, 0.7, "\n".join(lines),
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.3", alpha=0.85),
    )

# add box to both G-sweep panels (for each mesh; if multiple meshes, you can call once per mesh or combine)
for mesh_q in MESH_LIST:
    add_fit_box(ax_a, mesh_q)
    add_fit_box(ax_d, mesh_q)
    add_fit_box_P(ax_b, mesh_q, P_list_up)
    add_fit_box_P(ax_e, mesh_q, P_list_down)

# ============================================================
# Legends
# ============================================================

style_legend = [
    Line2D([0], [0],
           color="C0", marker="v", linestyle="None",
           markersize=7, label="Sum"),
    Line2D([0], [0],
           color="C2",  linestyle="-", label="Fit"),
]

mesh_legend = [
    Line2D([0], [0],
           color=mesh_styles[k]["color"],
           linestyle="-",
           lw=2.0,
           label=mesh_labels.get(k, k))
    for k in MESH_LIST if k in plotted_meshes
] + style_legend

if PLOT_VELOCITY:
    mesh_legend = mesh_legend + [Line2D([0], [0], color="C3", marker="s", linestyle="-", markersize=7, alpha=0.5, label="Bubble velocity $U_b$")]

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
    title="Mesh (color)",
    loc="upper center",
    bbox_to_anchor=(0.84, 0.99),
    ncol=max(1, min(4, len(mesh_legend))),
    fontsize=9,
    title_fontsize=10,
)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("bubble-waterflux-plotter-2x3-with-fits-a-b-d-e.png", dpi=200)
plt.show()
