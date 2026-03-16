# THIS IS AN OLDER CODE WHICH IS NOT CURENTLY IN USE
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
G_list = [1, 50, 100]
P_list = [-100, 100]
MESH_QUALITY = "coarse_quart"

G_fit = 1
P_fit = 100
RUN = "PG7"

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
AREA = (101e-6)**2        # m^2

# HR term (kept fixed exactly like your code)
B_HR = 6.410254

# ----------------------------
# Physical parameters (HR)
# ----------------------------
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81

k = 0.5623
G_const = 1/16
l  = 200e-6
q_analytical = (k * G_const * AREA**2) / (muw * l)   # m^3/(s*Pa)

def water_velocity_analytical(dp):
    # q_analytical is your constant Q0 [m^3/(s*Pa)]
    Q = q_analytical * dp          # [m^3/s]
    return -Q / AREA                # [m/s]

def HR_velocity(R_um: np.ndarray, G: float = 1.0) -> np.ndarray:
    """Hadamard–Rybczynski terminal velocity [m/s] as function of R in µm and gravity multiple G."""
    R_m = np.asarray(R_um, dtype=float) * 1e-6
    factor = (muw + mun) / (2 * muw + 3 * mun)
    return ((2 / 3) * R_m**2 * (g0 * G) * drho / muw) * factor

def phi_from_R(R_um: np.ndarray) -> np.ndarray:
    """phi = 1 - Vbubble/Vchannel, with Vchannel = AREA*(2R)."""
    R_m = np.asarray(R_um, dtype=float) * 1e-6
    V_bub = (4.0/3.0) * np.pi * R_m**3
    V_chan = AREA * (2.0 * R_m)
    return 1-(V_bub / V_chan)

def phiA_from_R(R_um: np.ndarray) -> np.ndarray:
    """psi = 1 - Abubble/Achannel."""
    R_m = np.asarray(R_um, dtype=float) * 1e-6
    A_bub = np.pi * R_m**2
    A_chan = AREA
    return 1- (A_bub/A_chan)

def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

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
    phi = phi_from_R(R_um) # phi = 1-(Vb/Vt), phi-> 1 as R->0, and phi->0 as R->infty
    phiA = phiA_from_R(R_um)
    HR = HR_velocity(R_um, G)
    return a * (phiA**b) * U + (phi**B_HR) * HR

def fit_ab_single_dataset(mesh_q: str, G: int, P: int):
    data, csv_path = load_dataset(mesh_q, G, P)
    if data is None:
        raise RuntimeError(f"No data found for fit dataset: mesh={mesh_q}, G={G}, P={P}. CSV: {csv_path}")

    R, Vb, C, dp, vw = data
    U = water_velocity_analytical(dp)
    print("analytical water velociy: ", U)
    print("actual water velociy: ", vw)

    def residuals(p):
        ln_a, b = p
        a = np.exp(ln_a)  # enforce a>0
        return model_velocity(R, U, G, a, b) - Vb

    # start: a=1, b=1
    p0 = np.array([0.0, 1.0], dtype=float)

    # a in [1e-3, 1e3], b in [-10, 10]
    lb = np.array([-100, -100.0], dtype=float)
    ub = np.array([100,  100.0], dtype=float)

    res = least_squares(residuals, p0, bounds=(lb, ub), method="trf")
    ln_a, b = res.x
    a = float(np.exp(ln_a))

    rmse = float(np.sqrt(np.mean(res.fun**2)))

    print("===== Fit results: Vb = a * phiA^b * U + phi^B_HR*HR =====")
    print(f"Fit dataset: mesh={mesh_q}, G={G}G, P={P}Pa")
    print(f"CSV: {csv_path}")
    print(f"a = {a:.6f}")
    print(f"b = {b:.6f}")
    print(f"RMSE = {rmse:.6e}")
    return a, b

def rmse_for_dataset(mesh_q: str, G: int, P: int, a: float, b: float):
    data, _ = load_dataset(mesh_q, G, P)
    if data is None:
        return np.nan
    R, Vb, C, dp, vw = data
    U = water_velocity_analytical(dp)
    V_pred = model_velocity(R, U, G, a, b)

    m = np.isfinite(Vb) & np.isfinite(V_pred)
    if np.count_nonzero(m) < 2:
        return np.nan
    return float(np.sqrt(np.mean((Vb[m] - V_pred[m])**2)))

# ----------------------------
# Fit once
# ----------------------------
a_fit, b_fit = fit_ab_single_dataset(MESH_QUALITY, G_fit, P_fit)
rmse_fit = rmse_for_dataset(MESH_QUALITY, G_fit, P_fit, a_fit, b_fit)

# ----------------------------
# Plot (2x2)
# ----------------------------
fig, axs = plt.subplots(1, 2, figsize=(10, 5), sharex=True)

P_up = next((p for p in P_list if p < 0), None)
P_down = next((p for p in P_list if p > 0), None)

plots = [("a_vel_up", axs[0], P_up),
        ("c_vel_dn", axs[1], P_down)]

plotted_g = set()
plotted_p = set()

for G in G_list:
    for (_, ax, P) in plots:
        data, csv_path = load_dataset(MESH_QUALITY, G, P)
        if data is None:
            print("Missing:", f"{MESH_QUALITY}_{G}G_{ptag(P)}Pa", "->", csv_path)
            continue

        R, Vb, C, dp, vw = data
        U = water_velocity_analytical(dp)

        plotted_g.add(G)
        plotted_p.add(P)

        ls = g_linestyles.get(G, "-")     # gravity linestyle
        mk = p_markers.get(P, "o")        # pressure marker

        ax.plot(R, Vb, linestyle=ls, marker=mk, lw=1.2, **mesh_styles[MESH_QUALITY])
        V_pred = model_velocity(R, U, G, a_fit, b_fit)
        ax.plot(R, V_pred, linestyle=ls, marker=None, lw=1.6, **mesh_styles[MESH_QUALITY + "_fit"])


# Titles/labels
axs[0].set_title("(a) Bubble velocity – water flowing up")
axs[1].set_title("(c) Bubble velocity – water flowing down")

axs[0].set_ylabel("Velocity [m/s]")
axs[1].set_ylabel("Velocity [m/s]")
axs[1].set_xlabel("Bubble radius R (µm)")

for ax in axs.flat:
    ax.set_xlim(0, 50)
    ax.grid(True)

# Analytical conductance line (optional)
muw = 4.656e-4  # wetting viscosity
k = 0.5623
G = 1/16
l  = 200e-6
A_tot = (101e-6)**2

def add_fit_box_velocity(ax, a_fit: float, b_fit: float, B_HR: float, G_fit: int, P_fit: int, rmse_fit: float):
    lines = []
    lines.append(r"$U_b = a\,\phi_A^{\,b}\,U_w(P) \;+\; \phi^{\,B_{HR}}\,U_{HR}(G)$")
    lines.append(r"$\phi_A = 1-\dfrac{A_b}{A}, \; \phi = 1-\dfrac{V_b}{V_{chan}}$")
    lines.append("")
    lines.append(f"$a$ = {a_fit:.4g}, $b$ = {b_fit:.4g}")
    lines.append(f"$B$ = {B_HR:.5g} (fixed)")
    lines.append("")
    lines.append(f"Fit dataset: G={G_fit}G, P={P_fit} Pa")
    lines.append(f"RMSE(fit) = {rmse_fit:.3e} m/s")

    ax.text(
        0.02, 0.05, "\n".join(lines),
        transform=ax.transAxes,
        ha="left", va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.3", alpha=0.85),
    )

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

add_fit_box_velocity(axs[0], a_fit, b_fit, B_HR, G_fit, P_fit, rmse_fit)

fig.legend(handles=model_legend, title=MESH_QUALITY,
           loc="upper center", bbox_to_anchor=(0.25, 0.99),
           ncol=2, fontsize=9, title_fontsize=10)

fig.legend(handles=g_legend, title="Gravity (linestyle)",
           loc="upper center", bbox_to_anchor=(0.60, 0.99),
           ncol=min(3, len(g_legend)), fontsize=9, title_fontsize=10)

fig.legend(handles=p_legend, title="Pressure (marker)",
           loc="upper center", bbox_to_anchor=(0.85, 0.99),
           ncol=min(3, len(p_legend)), fontsize=9, title_fontsize=10)


plt.tight_layout(rect=[0, 0, 1, 0.9])
plt.show()
