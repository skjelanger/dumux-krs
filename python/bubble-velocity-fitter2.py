# ============================================================
# Fit on ONE dataset:
#   Bubble: Vb = a_v * phi(R)^b_v * U + A_HR * phi(R)^B_HR * HR(R,G)
#
# Flux (NEW, separate fit):
#   Qw = a_q * phiA(R),    phiA(R) = Ab/At = 1 - phi(R)
#   Qw_data = waterVelocity * AREA  (or (C*dp)/AREA * AREA = C*dp if waterVelocity missing)
#
# Fit (a_v,b_v) and (a_q) on ONE dataset (mesh_fit, G_fit, P_fit),
# then plot models on ALL datasets using each dataset's own U.
# ============================================================

import csv
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

matplotlib.use("QtAgg")

# ----------------------------
# What to plot / fit config
# ----------------------------
G_list = [1, 100, 200]
P_list = [-100, 100]
MESH_QUALITY = "coarse_quart"

G_fit = 1
P_fit = 100
RUN = "PG4"

# Styles
mesh_styles = {
    "normal_quart":     dict(color="C1"),
    "normal_quart_fit": dict(color="C2"),
    "coarse_quart":     dict(color="C1"),
    "coarse_quart_fit": dict(color="C2"),
}

# Gravity -> linestyle
g_linestyles = {
    1:   ":",
    100: "--",
    200: "-.",
}

# Pressure -> marker
p_markers = {
    -100: "v",
     100: "o",
}

# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()

# ----------------------------
# Geometry / constants
# ----------------------------
CHANNEL_W = 101e-6
CHANNEL_H = 100e-6
AREA = CHANNEL_W * CHANNEL_H        # m^2
THROAT_UM = 100.0                   # um (used in phi)

# HR term (kept fixed exactly like your code)
A_HR = 0.8621
B_HR = 3.2689

# ----------------------------
# Physical parameters (HR)
# ----------------------------
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81

# Single phase transmissibility
k = 0.5623
G = 1/16
l  = 200e-6
A_tot = (101e-6)**2

q_analytical = (k * G * A_tot**2) / ( muw * l)   # m^3/(s*Pa)

def Q0_from_P(P_pa: float) -> float:
    """Analytical single-phase flux [m^3/s] at pressure P (Pa)."""
    return float(P_pa) * float(q_analytical)

def HR_velocity(R_um: np.ndarray, G: float = 1.0) -> np.ndarray:
    """Hadamard–Rybczynski terminal velocity [m/s] as function of R in µm and gravity multiple G."""
    R_m = np.asarray(R_um, dtype=float) * 1e-6
    factor = (muw + mun) / (2 * muw + 3 * mun)
    return ((2 / 3) * R_m**2 * (g0 * G) * drho / muw) * factor

def phi_from_R(R_um: np.ndarray) -> np.ndarray:
    """phi = 1 - Ab/At, with At = THROAT^2 (square)."""
    R_um = np.asarray(R_um, dtype=float)
    return 1.0 - np.pi * (R_um**2) / (THROAT_UM**2)

def phiA_from_R(R_um: np.ndarray) -> np.ndarray:
    """phiA = Ab/At = 1 - phi"""
    return 1.0 - phi_from_R(R_um)

def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def water_velocity_from_data(C, dp, vw):
    """Uw from column if present, else Uw = (C*dp)/AREA."""
    U_calc = (C * dp) / AREA
    return np.where(np.isfinite(vw), vw, U_calc)

def load_dataset(mesh_quality: str, G: int, P: int):
    """Return arrays: R_um, Vb, C, dp, vw (vw may contain NaNs)."""
    csv_path = (DATA_DIR / f"run{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv").resolve()

    if not csv_path.exists():
        return None, csv_path

    r, vb, C, dp, vw = [], [], [], [], []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue

            # Optional filter if the CSV has mixed conditions
            try:
                gf = float(row.get("gForce", G))
                dpf = float(row.get("drivingPressure", P))
                if abs(gf - G) > 1e-9:
                    continue
                if abs(dpf - P) > 1e-9:
                    continue
            except Exception:
                pass

            r.append(float(row["radius_um"]))

            try:
                vb.append(float(row["bubbleVelocity"]))
            except Exception:
                vb.append(-float(row["wallVelocity"]))

            C.append(float(row["conductance"]))
            dp.append(float(row.get("drivingPressure", P)))

            try:
                vw.append(float(row["waterVelocity"]))
            except Exception:
                vw.append(np.nan)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.array(r)[order]
    Vb = np.array(vb)[order]
    C = np.array(C)[order]
    dp = np.array(dp)[order]
    vw = np.array(vw)[order]
    return (R, Vb, C, dp, vw), csv_path

# ----------------------------
# Bubble model + fitting
# ----------------------------
def model_bubble_velocity(R_um, U, G, a_v, b_v):
    phi = phi_from_R(R_um)  # open fraction
    HR = HR_velocity(R_um, G)
    return a_v * (phi**b_v) * U + A_HR * (phi**B_HR) * HR

def fit_ab_single_dataset(mesh_q: str, G: int, P: int):
    data, csv_path = load_dataset(mesh_q, G, P)
    if data is None:
        raise RuntimeError(f"No data found for fit dataset: mesh={mesh_q}, G={G}, P={P}. CSV: {csv_path}")

    R, Vb, C, dp, vw = data
    U = water_velocity_from_data(C, dp, vw)
    phi = phi_from_R(R)

    m = np.isfinite(R) & np.isfinite(Vb) & np.isfinite(U) & np.isfinite(phi)
    m &= (phi > 0)

    R = R[m]; Vb = Vb[m]; U = U[m]

    from scipy.optimize import least_squares

    def residuals(p):
        ln_a, b = p
        a = np.exp(ln_a)  # enforce a>0
        return model_bubble_velocity(R, U, G, a, b) - Vb

    p0 = np.array([0.0, 1.0], dtype=float)  # a=1, b=1
    lb = np.array([np.log(1e-3), -10.0], dtype=float)
    ub = np.array([np.log(1e3),  10.0], dtype=float)

    res = least_squares(residuals, p0, bounds=(lb, ub), method="trf")
    ln_a, b = res.x
    a = float(np.exp(ln_a))
    rmse = float(np.sqrt(np.mean(res.fun**2)))

    print("===== Bubble fit: Vb = a_v * phi^b_v * U + A_HR*phi^B_HR*HR =====")
    print(f"Fit dataset: mesh={mesh_q}, G={G}G, P={P}Pa")
    print(f"CSV: {csv_path}")
    print(f"a_v = {a:.6f}")
    print(f"b_v = {b:.6f}")
    print(f"RMSE = {rmse:.6e}")
    return a, b, rmse

# ----------------------------
# Flux model + fitting (NEW)
# ----------------------------
def model_flux(R_um, P, s_q, beta_q):
    """
    Qw = Q0(P) + s_q * phiA(R)^beta_q
    phiA = Ab/At >= 0.
    """
    phiA = phiA_from_R(R_um)
    phiA = np.clip(phiA, 0.0, None)
    Q0 = Q0_from_P(P)
    return -Q0 - s_q * (phiA ** beta_q)

def fit_flux_single_dataset(mesh_q: str, G: int, P: int):
    data, csv_path = load_dataset(mesh_q, G, P)
    if data is None:
        raise RuntimeError(f"No data found for flux fit dataset: mesh={mesh_q}, G={G}, P={P}. CSV: {csv_path}")

    R, Vb, C, dp, vw = data
    U = water_velocity_from_data(C, dp, vw)
    Qw = U * AREA                      # measured flux [m^3/s], can be +/-.
    phiA = phiA_from_R(R)
    Q0 = Q0_from_P(P)                  # fixed intercept (can be +/-)

    m = np.isfinite(Qw) & np.isfinite(phiA) & np.isfinite(R)
    # Keep phiA >= 0; remove exact 0 so phiA**beta has gradient issues if beta<1
    m &= (phiA > 1e-12)

    Rm = R[m]
    Qm = Qw[m]
    xm = phiA[m]

    from scipy.optimize import least_squares

    # Fit s_q with sign allowed, beta_q positive
    def residuals(p):
        s_q, ln_beta = p
        beta_q = np.exp(ln_beta)       # enforce beta>0
        Q_pred = -Q0 - s_q * (xm ** beta_q)
        return Q_pred - Qm

    # initial guesses:
    # beta ~ 1 (your old linear-in-phiA model) and s from slope-ish
    beta0 = 1.0
    # rough s0: use end points in phiA space
    s0 = (Qm[-1] - Q0) / (xm[-1] ** beta0) if xm[-1] > 0 else 0.0
    p0 = np.array([s0, np.log(beta0)], dtype=float)

    # bounds: s free, beta in [1e-3, 10]
    lb = np.array([-np.inf, np.log(1e-3)], dtype=float)
    ub = np.array([ np.inf, np.log(10.0)], dtype=float)

    res = least_squares(residuals, p0, bounds=(lb, ub), method="trf")
    s_q, ln_beta = res.x
    beta_q = float(np.exp(ln_beta))
    rmse = float(np.sqrt(np.mean(res.fun**2)))

    print("===== Flux fit: Qw = Q0(P) + s_q*(Ab/At)^beta_q =====")
    print(f"Fit dataset: mesh={mesh_q}, G={G}G, P={P}Pa")
    print(f"CSV: {csv_path}")
    print(f"Q0 = {Q0:.6e}  [m^3/s]")
    print(f"s_q = {s_q:.6e}  [m^3/s]")
    print(f"beta_q = {beta_q:.6f}")
    print(f"RMSE = {rmse:.6e}  [m^3/s]")
    return s_q, beta_q, rmse


# ----------------------------
# Fit once (bubble + flux)
# ----------------------------
a_v_fit, b_v_fit, rmse_v = fit_ab_single_dataset(MESH_QUALITY, G_fit, P_fit)
s_q_fit, beta_q_fit, rmse_q = fit_flux_single_dataset(MESH_QUALITY, G_fit, P_fit)

# ----------------------------
# Plot (2x2): left = Vb, right = Qw
# ----------------------------
fig, axs = plt.subplots(2, 2, figsize=(15, 10), sharex=True)

P_up = next((p for p in P_list if p < 0), None)
P_down = next((p for p in P_list if p > 0), None)

plots = []
if P_up is not None:
    plots += [("a_vel_up",  axs[0, 0], P_up,  "vel"),
              ("b_qw_up",   axs[0, 1], P_up,  "flux")]
if P_down is not None:
    plots += [("c_vel_dn",  axs[1, 0], P_down, "vel"),
              ("d_qw_dn",   axs[1, 1], P_down, "flux")]

plotted_g = set()
plotted_p = set()

for G in G_list:
    for (_, ax, P, kind) in plots:
        data, csv_path = load_dataset(MESH_QUALITY, G, P)
        if data is None:
            print("Missing:", f"{MESH_QUALITY}_{G}G_{ptag(P)}Pa", "->", csv_path)
            continue

        R, Vb, C, dp, vw = data
        U = water_velocity_from_data(C, dp, vw)
        Qw = U * AREA

        plotted_g.add(G)
        plotted_p.add(P)

        ls = g_linestyles.get(G, "-")
        mk = p_markers.get(P, "o")

        if kind == "vel":
            ax.plot(R, Vb, linestyle=ls, marker=mk, lw=1.2, **mesh_styles[MESH_QUALITY])
            V_pred = model_bubble_velocity(R, U, G, a_v_fit, b_v_fit)
            ax.plot(R, V_pred, linestyle=ls, marker=None, lw=1.6, **mesh_styles[MESH_QUALITY + "_fit"])
        elif kind == "flux":
            ax.plot(R, Qw, linestyle=ls, marker=mk, lw=1.2, **mesh_styles[MESH_QUALITY])
            Q_pred = model_flux(R, P, s_q_fit, beta_q_fit)
            ax.plot(R, Q_pred, linestyle=ls, marker=None, lw=1.6, **mesh_styles[MESH_QUALITY + "_fit"])
            ax.axhline(-Q0_from_P(P), linestyle=":", color="k", lw=1.5, alpha=0.5)

# Titles/labels
axs[0, 0].set_title("(a) Bubble velocity – water flowing up")
axs[0, 1].set_title("(b) Volumetric flux – water flowing up")
axs[1, 0].set_title("(c) Bubble velocity – water flowing down")
axs[1, 1].set_title("(d) Volumetric flux – water flowing down")

axs[0, 0].set_ylabel("Velocity [m/s]")
axs[1, 0].set_ylabel("Velocity [m/s]")
axs[0, 1].set_ylabel(r"Flux $Q_w$ [m$^3$/s]")
axs[1, 1].set_ylabel(r"Flux $Q_w$ [m$^3$/s]")

axs[1, 0].set_xlabel("Bubble radius R (µm)")
axs[1, 1].set_xlabel("Bubble radius R (µm)")

for ax in axs.flat:
    ax.set_xlim(0, 50)
    ax.grid(True)

# --- Add equation text (optional but nice) ---
# Put in top-left corner of each column (once per column)
eq_vel = (
    r"$V_b = a_v\,\phi^{b_v} U + A_{HR}\,\phi^{B_{HR}} HR$" "\n"
    rf"$a_v={a_v_fit:.3g},\; b_v={b_v_fit:.3g}$" "\n"
    rf"$\mathrm{{RMSE}}={rmse_v:.2e}$"
)
axs[0, 0].text(
    0.03, 0.97, eq_vel,
    transform=axs[0, 0].transAxes,
    va="top", fontsize=9,
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
)

eq_qw = (
    r"$Q_w = Q_0(P) + s_q\,(A_b/A_t)^{\beta_q}$" "\n"
    r"$Q_0(P)=P\,q_{\mathrm{analytical}}$" "\n"
    rf"$s_q={s_q_fit:.3e}\ \mathrm{{m^3/s}},\ \beta_q={beta_q_fit:.3g}$" "\n"
    rf"$\mathrm{{RMSE}}={rmse_q:.2e}$"
)

axs[0, 1].text(
    0.03, 0.97, eq_qw,
    transform=axs[0, 1].transAxes,
    va="top", fontsize=9,
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
)

# Legends
model_legend = [
    Line2D([0], [0], color=mesh_styles[MESH_QUALITY]["color"], lw=1.5, label=MESH_QUALITY),
    Line2D([0], [0], color=mesh_styles[MESH_QUALITY+"_fit"]["color"], lw=1.8, label="Model fit"),
]
g_legend = [
    Line2D([0], [0], color="k", linestyle=g_linestyles[g], lw=2.0, label=f"{g}G")
    for g in sorted(plotted_g)
]
p_legend = [
    Line2D([0], [0], color="k", marker=p_markers[p], linestyle="None", markersize=7, label=f"{p} Pa")
    for p in sorted(plotted_p)
]

fig.legend(handles=model_legend, title=MESH_QUALITY,
           loc="upper center", bbox_to_anchor=(0.25, 0.99),
           ncol=2, fontsize=9, title_fontsize=10)

fig.legend(handles=g_legend, title="Gravity (linestyle)",
           loc="upper center", bbox_to_anchor=(0.60, 0.99),
           ncol=min(3, len(g_legend)), fontsize=9, title_fontsize=10)

fig.legend(handles=p_legend, title="Pressure (marker)",
           loc="upper center", bbox_to_anchor=(0.85, 0.99),
           ncol=min(3, len(p_legend)), fontsize=9, title_fontsize=10)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()
