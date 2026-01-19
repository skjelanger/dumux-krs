# ============================================================
# Automated plotting + single-dataset fit
# Model: V = a * phi^b * HR(G) + c * U
# where U = water velocity = (conductance * drivingPressure) / Area
#
# Fit ONLY on ONE dataset: (mesh_fit, G_fit, P_fit).
# Then plot the model for EVERY velocity dataset using that dataset's G and U.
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

# ----------------------------
# Geometry
# ----------------------------
CHANNEL_W = 100e-6
CHANNEL_H = 100e-6
AREA = CHANNEL_W * CHANNEL_H  # 1e-8 m^2

# ----------------------------
# Physical parameters
# ----------------------------
muw = 4.656e-4          # liquid viscosity
mun = 2.253e-5          # gas viscosity
drho = 983.19 - 1.156   # density difference
g0 = 9.81

A0 = 0.86
B0 = 3.26

def HR_velocity(R_um, G=1.0):
    """Hadamard–Rybczynski terminal velocity [m/s] as function of R in µm and gravity multiple G."""
    R_m = R_um * 1e-6
    factor = (muw + mun) / (2*muw + 3*mun)
    return ((2/3) * R_m**2 * (g0 * G) * drho / muw) * factor

def phi_from_R(R_um):
    return 1.0 - np.pi * (R_um**2) / (100.0**2)

# ----------------------------
# What to plot
# ----------------------------
G_list = [1, 100, 200]
P_list = [-100, 100]
MESH_LIST = ["normal_quart"]

# ----------------------------
# Fit configuration (single dataset)
# ----------------------------
mesh_fit = "normal_quart"
G_fit = 1
P_fit = 100  # set to -100 if you actually want n100

# ----------------------------
# Styling
# ----------------------------
mesh_styles = {
    "coarse_quart": dict(color="C0", linestyle="-."),
    "normal_quart": dict(color="C1", linestyle="-."),
    "normal_quart_fit": dict(color="C2", linestyle="-."),
}
g_markers = {1: "d", 100: "s", 200: "v"}
mesh_labels = {
    "coarse_quart": "coarse quart",
    "normal_quart": "normal quart",
    "normal_quart_fit": "normal quart_fit",
}

# ----------------------------
# Helpers
# ----------------------------
def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def load_csv_points_from_file(csv_file: Path, G: int, P: int):
    r, vb, C, dp, vw = [], [], [], [], []
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue

            # optional filters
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

            # bubble velocity (fallback to -wallVelocity)
            try:
                vb.append(float(row["bubbleVelocity"]))
            except Exception:
                vb.append(-float(row["wallVelocity"]))

            C.append(float(row["conductance"]))
            dp.append(float(row.get("drivingPressure", P)))

            # waterVelocity optional; if missing we'll compute later from C*dp/A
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
    dp = np.array(dp)[order]
    vw = np.array(vw)[order]
    return r, vb, C, dp, vw

def load_dataset(data_dir: Path, mesh_quality: str, G: int, P: int):
    csv_path = (data_dir / f"run_{mesh_quality}/result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv").resolve()
    try:
        data = load_csv_points_from_file(csv_path, G, P)
    except Exception:
        print("Could not load CSV:", csv_path)
        return None, csv_path
    return data, csv_path

def water_velocity_from_data(C, dp, vw):
    """
    Return water velocity U.
    Prefer vw column; if NaN, compute U = (C * dp) / AREA.
    """
    U_calc = (C * dp) / AREA
    U = np.where(np.isfinite(vw), vw, U_calc)
    return U

# ----------------------------
# Model + fitting
# ----------------------------
def model_velocity(R_um, U, G, c, d=1.0):
    HR = HR_velocity(R_um, G=G)
    phi = phi_from_R(R_um)
    flow = np.sign(U) * (np.abs(U) ** d)
    return A0 * (phi**B0) * HR + c * flow


def fit_c_only(data_dir: Path, mesh_q: str, G: int, P: int):
    data, csv_path = load_dataset(data_dir, mesh_q, G, P)
    if data is None:
        raise RuntimeError(f"No data found for fit dataset: {mesh_q}, {G}G, {P}Pa. CSV: {csv_path}")

    R, V, C, dp, vw = data
    U = water_velocity_from_data(C, dp, vw)

    HR = HR_velocity(R, G=G)
    phi = phi_from_R(R)

    m = np.isfinite(R) & np.isfinite(V) & np.isfinite(U) & np.isfinite(HR) & np.isfinite(phi)
    m &= (HR > 0) & (phi > 0)

    R = R[m]; V = V[m]; U = U[m]

    from scipy.optimize import least_squares

    def residuals(p):
        (c,) = p
        return model_velocity(R, U, G, c) - V

    p0 = np.array([1.0], dtype=float)  # start near 1
    res = least_squares(residuals, p0, method="trf")

    c = float(res.x[0])
    rss = float(np.sum(res.fun**2))
    rmse = float(np.sqrt(rss / max(1, len(V))))

    print("===== Fit results (frozen a,b; fit c only) =====")
    print(f"Fit dataset: mesh={mesh_q}, G={G}G, P={P}Pa")
    print(f"CSV: {csv_path}")
    print(f"a = {A0:.6f} (fixed)")
    print(f"b = {B0:.6f} (fixed)")
    print(f"c = {c:.6f}")
    print(f"RSS  = {rss:.6e}")
    print(f"RMSE = {rmse:.6e}")
    return c

# ----------------------------
# Perform the fit once
# ----------------------------
c_fit = fit_c_only(DATA_DIR, mesh_fit, G_fit, P_fit)
a_fit, b_fit = A0, B0

# ============================================================
# Figure + axes
# ============================================================
fig, axs = plt.subplots(2, 2, figsize=(15, 10), sharex=True)

P_up_candidates = [p for p in P_list if p < 0]
P_down_candidates = [p for p in P_list if p > 0]
P_up = P_up_candidates[0] if P_up_candidates else None
P_down = P_down_candidates[0] if P_down_candidates else None

plots = []
if P_up is not None:
    plots.append(("a_vel_up", axs[0, 0], P_up,  lambda d: d[1], "Velocity [m/s]", True))
    plots.append(("b_C_up",   axs[0, 1], P_up,  lambda d: d[2], "Conductance [m³/(s·Pa)]", False))
if P_down is not None:
    plots.append(("c_vel_down", axs[1, 0], P_down, lambda d: d[1], "Velocity [m/s]", True))
    plots.append(("d_C_down",   axs[1, 1], P_down, lambda d: d[2], "Conductance [m³/(s·Pa)]", False))

# ============================================================
# Plot data + model overlays
# ============================================================
plotted_meshes = set()
plotted_g = set()
any_model_plotted = False

for mesh_q in MESH_LIST:
    if mesh_q not in mesh_styles:
        print("ERROR - Could not find mesh:", mesh_q)
        continue

    for G in G_list:
        for (tag, ax, P, yfun, ylabel, is_velocity) in plots:
            data, csv_path = load_dataset(DATA_DIR, mesh_q, G, P)
            if data is None:
                print("ERROR - could not find data for", f"{mesh_q}_{G}G_{ptag(P)}Pa")
                print("CSV location:", csv_path)
                continue

            r, vb, C, dp, vw = data
            y = yfun((r, vb, C, vw))

            # data
            ax.plot(
                r, y,
                marker=g_markers.get(G, "o"),
                lw=1.2,
                **mesh_styles[mesh_q],
            )

            # model overlay (velocity only)
            if is_velocity:
                U = water_velocity_from_data(C, dp, vw)  # uses dataset's P via dp
                v_pred = model_velocity(r, U, G, c_fit)
                ax.plot(
                    r, v_pred,
                    lw=1.6,
                    **mesh_styles[mesh_q+"_fit"],
                )
                any_model_plotted = True

            plotted_meshes.add(mesh_q)
            plotted_meshes.add(mesh_q+"_fit")
            plotted_g.add(G)

            print(f"[plot] {tag}: mesh={mesh_q}, G={G}, P={P}.")

# ============================================================
# Axis formatting
# ============================================================
axs[0, 0].set_title("(a) Velocity – water flowing up")
axs[0, 1].set_title("(b) Conductance – water flowing up")
axs[1, 0].set_title("(c) Velocity – water flowing down")
axs[1, 1].set_title("(d) Conductance – water flowing down")

axs[0, 0].set_ylabel("Velocity [m/s]")
axs[1, 0].set_xlabel("Bubble radius R (µm)")
axs[1, 0].set_ylabel("Velocity [m/s]")
axs[1, 1].set_xlabel("Bubble radius R (µm)")

axs[0, 1].set_ylabel("Conductance [m³/(s·Pa)]")
axs[1, 1].set_ylabel("Conductance [m³/(s·Pa)]")

for ax in axs.flat:
    ax.set_xlim(0, 65)
    ax.grid(True)

q_analytical = 3.77403e-11
axs[0, 1].axhline(q_analytical, linestyle=":", color="k", lw=2.0, alpha=0.6)
axs[1, 1].axhline(q_analytical, linestyle=":", color="k", lw=2.0, alpha=0.6)

# ============================================================
# Legends
# ============================================================
mesh_legend = [
    Line2D([0], [0],
           color=mesh_styles[k]["color"],
           linestyle=mesh_styles[k]["linestyle"],
           lw=1.5,
           label=mesh_labels.get(k, k))
    for k in sorted(plotted_meshes)
    if k in mesh_styles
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

fit_legend = []
if any_model_plotted:
    fit_legend = [
        Line2D([0], [0], color="k", linestyle="--", lw=1.8,
               label=f"Model (fit on {mesh_fit}, {G_fit}G, {P_fit}Pa): V=a·phi^b·HR(G)+c·U")
    ]

fig.legend(handles=mesh_legend, title="Mesh type (color)",
           loc="upper center", bbox_to_anchor=(0.23, 0.99),
           ncol=min(5, len(mesh_legend)) if len(mesh_legend) else 1,
           fontsize=9, title_fontsize=10)

fig.legend(handles=g_legend, title="Gravity (marker)",
           loc="upper center", bbox_to_anchor=(0.55, 0.99),
           ncol=min(3, len(g_legend)) if len(g_legend) else 1,
           fontsize=9, title_fontsize=10)

if fit_legend:
    fig.legend(handles=fit_legend,
               loc="upper center", bbox_to_anchor=(0.86, 0.99),
               ncol=1, fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("bubble-velocity-plotter.png")
plt.show()
