# ============================================================
# Fit on ONE dataset:
#   Vb = a * phi(R)^b * U + A_HR * phi(R)^B_HR * HR(R,G)
#
# phi(R) = 1 - pi*R^2 / THROAT^2
# U      = waterVelocity (if missing: conductance*dp/AREA)
#
# Fit (a,b) on ONE dataset (mesh_fit, G_fit, P_fit),
# then plot model on ALL datasets using each dataset's own U.
# ============================================================

import csv
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import least_squares

matplotlib.use("QtAgg")

# ----------------------------
# What to plot / fit config
# ----------------------------
G_list = [1, 100, 200]
P_list = [-100, 100]
MESH_QUALITY = "coarse_quart"

G_fit = 1
P_fit = 100
RUN = "PG3"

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

# analytical conductance
muw = 4.656e-4  # wetting viscosity
k = 0.5623
G = 1/16
l  = 200e-6
A_tot = (101e-6)**2

q_analytical = (k * G * A_tot**2) / ( muw * l)   # m^3/(s*Pa)

# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()

# ----------------------------
# Geometry / constants
# ----------------------------
CHANNEL_W = 100e-6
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

def HR_velocity(R_um: np.ndarray, G: float = 1.0) -> np.ndarray:
    """Hadamard–Rybczynski terminal velocity [m/s] as function of R in µm and gravity multiple G."""
    R_m = np.asarray(R_um, dtype=float) * 1e-6
    factor = (muw + mun) / (2 * muw + 3 * mun)
    return ((2 / 3) * R_m**2 * (g0 * G) * drho / muw) * factor

def phi_from_R(R_um: np.ndarray) -> np.ndarray:
    """phi = 1 - Ab/At, with At = THROAT^2 (square)."""
    R_um = np.asarray(R_um, dtype=float)
    return 1.0 - np.pi * (R_um**2) / (THROAT_UM**2)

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
# Model + fitting
# ----------------------------
def model_velocity(R_um, U, G, a, b):
    phi = phi_from_R(R_um) # phi = 1-(Ab/At), phi-> 1 as R->0, and phi->0 as R->infty
    HR = HR_velocity(R_um, G)
    return a * (phi**b) * U + A_HR * (phi**B_HR) * HR

def fit_gravity_single_dataset(mesh_q: str, G: int, P: int):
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
        return model_velocity(R, U, G, a, b) - Vb

    # start: a=1, b=1
    p0 = np.array([0.0, 1.0], dtype=float)

    # a in [1e-3, 1e3], b in [-10, 10]
    lb = np.array([np.log(1e-3), -10.0], dtype=float)
    ub = np.array([np.log(1e3),  10.0], dtype=float)

    res = least_squares(residuals, p0, bounds=(lb, ub), method="trf")
    ln_a, b = res.x
    a = float(np.exp(ln_a))

    rmse = float(np.sqrt(np.mean(res.fun**2)))

    print("===== Fit results: Vb = a * phi^b * U + A_HR*phi^B_HR*HR =====")
    print(f"Fit dataset: mesh={mesh_q}, G={G}G, P={P}Pa")
    print(f"CSV: {csv_path}")
    print(f"a = {a:.6f}")
    print(f"b = {b:.6f}")
    print(f"RMSE = {rmse:.6e}")
    return a, b


def model_conductance(R_um, P, c0, bC):
    return -P * model_conductance_overP(R_um, c0, bC)

def model_conductance_overP(R_um, c0, bC):
    # predicts (-C/P)
    Ab = np.pi * (R_um**2) 
    At = (THROAT_UM**2)
    phi = phi_from_R(R_um) # phi = 1-(Ab/At), phi-> 1 as R->0, and phi->0 as R->infty
    return q_analytical * c0 * (phi**bC) # choose any function form you want here

def fit_conductance_single_dataset(mesh_q: str, G: int, P: int):
    """
    Fit (c0, bC) on ONE dataset at (mesh,G,P).
    We fit Y = C/P to enforce linearity in P.
    """
    if P == 0:
        raise ValueError("Cannot fit conductance with P=0 because model is linear in P.")

    data, csv_path = load_dataset(mesh_q, G, P)
    if data is None:
        raise RuntimeError(f"No data found for conductance fit dataset: mesh={mesh_q}, G={G}, P={P}. CSV: {csv_path}")

    R, Vb, C, dp, vw = data
    phi = phi_from_R(R)

    # Fit target: C/P (should be mostly positive if sign(C)=sign(P))
    Y = -C / float(P)   # target is (-C/P)

    def residuals(p):
        ln_c0, bC = p
        c0 = np.exp(ln_c0)
        return model_conductance_overP(R, c0, bC) - Y

    p0 = np.array([np.log(1e-13), 1.0], dtype=float)   # reasonable start scale
    lb = np.array([np.log(1e-20), -10.0], dtype=float)
    ub = np.array([np.log(1e-6),   10.0], dtype=float)

    res = least_squares(residuals, p0, bounds=(lb, ub), method="trf")
    ln_c0, bC = res.x
    c0 = float(np.exp(ln_c0))
    rmse = float(np.sqrt(np.mean(res.fun**2)))

    print("===== Fit results: C = P * c0 * phi^bC =====")
    print(f"Fit dataset: mesh={mesh_q}, G={G}G, P={P}Pa")
    print(f"CSV: {csv_path}")
    print(f"c0 = {c0:.6e}")
    print(f"bC = {bC:.6f}")
    print(f"RMSE(C/P) = {rmse:.6e}")
    return c0, bC


# ----------------------------
# Fit once
# ----------------------------
a_fit, b_fit = fit_gravity_single_dataset(MESH_QUALITY, G_fit, P_fit)
c0_fit, bC_fit = fit_conductance_single_dataset(MESH_QUALITY, G_fit, P_fit)

# ----------------------------
# Plot (2x2)
# ----------------------------
fig, axs = plt.subplots(2, 2, figsize=(15, 10), sharex=True)

P_up = next((p for p in P_list if p < 0), None)
P_down = next((p for p in P_list if p > 0), None)

plots = []
if P_up is not None:
    plots += [("a_vel_up", axs[0, 0], P_up, True),
              ("b_C_up",   axs[0, 1], P_up, False)]
if P_down is not None:
    plots += [("c_vel_dn", axs[1, 0], P_down, True),
              ("d_C_dn",   axs[1, 1], P_down, False)]

plotted_g = set()
plotted_p = set()

for G in G_list:
    for (_, ax, P, is_velocity) in plots:
        data, csv_path = load_dataset(MESH_QUALITY, G, P)
        if data is None:
            print("Missing:", f"{MESH_QUALITY}_{G}G_{ptag(P)}Pa", "->", csv_path)
            continue

        R, Vb, C, dp, vw = data
        U = water_velocity_from_data(C, dp, vw)

        plotted_g.add(G)
        plotted_p.add(P)

        ls = g_linestyles.get(G, "-")     # gravity linestyle
        mk = p_markers.get(P, "o")        # pressure marker

        if is_velocity:
            ax.plot(R, Vb, linestyle=ls, marker=mk, lw=1.2, **mesh_styles[MESH_QUALITY])
            V_pred = model_velocity(R, U, G, a_fit, b_fit)
            ax.plot(R, V_pred, linestyle=ls, marker=None, lw=1.6, **mesh_styles[MESH_QUALITY + "_fit"])
        else:
            ax.plot(R, C, linestyle=ls, marker=mk, lw=1.2, **mesh_styles[MESH_QUALITY])

            C_pred = model_conductance(R, P, c0_fit, bC_fit)
            ax.plot(R, C_pred, linestyle=ls, marker=None, lw=1.6, **mesh_styles[MESH_QUALITY + "_fit"])

# Titles/labels
axs[0, 0].set_title("(a) Bubble velocity – water flowing up")
axs[0, 1].set_title("(b) Conductance – water flowing up")
axs[1, 0].set_title("(c) Bubble velocity – water flowing down")
axs[1, 1].set_title("(d) Conductance – water flowing down")

axs[0, 0].set_ylabel("Velocity [m/s]")
axs[1, 0].set_ylabel("Velocity [m/s]")
axs[1, 0].set_xlabel("Bubble radius R (µm)")
axs[1, 1].set_xlabel("Bubble radius R (µm)")

axs[0, 1].set_ylabel("Conductance [m³/(s·Pa)]")
axs[1, 1].set_ylabel("Conductance [m³/(s·Pa)]")

for ax in axs.flat:
    ax.set_xlim(0, 50)
    ax.grid(True)

# Analytical conductance line (optional)
axs[0, 1].axhline(q_analytical, linestyle=":", color="k", lw=2.0, alpha=0.6)
axs[1, 1].axhline(-q_analytical, linestyle=":", color="k", lw=2.0, alpha=0.6)

# Legends
model_legend = [
    Line2D([0], [0],
           color=mesh_styles[MESH_QUALITY]["color"],
           lw=1.5, label=MESH_QUALITY),
    Line2D([0], [0],
           color=mesh_styles[MESH_QUALITY+"_fit"]["color"],
           lw=1.8, label="Model fit"),
]
g_legend = [
    Line2D([0], [0], color="k",
           linestyle=g_linestyles[g],
           lw=2.0, label=f"{g}G")
    for g in sorted(plotted_g)
]

p_legend = [
    Line2D([0], [0], color="k",
           marker=p_markers[p],
           linestyle="None",
           markersize=7, label=f"{p} Pa")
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
#plt.savefig("bubble-velocity-fit_a_phi_b_U.png")
plt.show()
