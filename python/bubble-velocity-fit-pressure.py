import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

# ============================================================
# Plot dimensionless bubble velocity using occupied
# cross-sectional area fraction as normalization.
#
# x-axis:
#   phi_A = A_bub / A_throat
#
# y-axis:
#   U_b / u_w,max
#
# Shared fit:
#   y = 0.5 + 0.5 / (1 + (x/x0)^k)
#
# with:
#   y -> 1   as x -> 0
#   y -> 0.5 as x -> infinity
# ============================================================

# ----------------------------
# Configuration
# ----------------------------
RUN = "P14"
G_FIXED = 0
P_LIST = [-25, 50]
MESH_LIST = [
    "normal50_quart",
    "normal25_quart",
    "pillnormal50_quart",
    "pillnormal25_quart",
]

THROAT_Z_UM = 200.0
muw = 4.656e-4  # liquid viscosity [Pa s]

# ----------------------------
# Styles
# ----------------------------
mesh_labels = {
    "normal50_quart": "normal50",
    "normal25_quart": "normal25",
    "pillnormal50_quart": "pillnormal50",
    "pillnormal25_quart": "pillnormal25",
}

p_markers = {
    -100: "^",
    -50: "v",
    50: "<",
    100: ">",
    -25: "D",
}

mesh_styles = {
    "normal50_quart": dict(color="C1"),
    "normal25_quart": dict(color="C4"),
    "pillnormal50_quart": dict(color="C6"),
    "pillnormal25_quart": dict(color="C7"),
}

# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()

# ----------------------------
# Helpers
# ----------------------------
def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "25" in mesh_quality:
        return 25.0
    elif "50" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError("Throat radius not found.")

def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    """
    Returns:
        radius_um -> {
            "bubble_length_um": ...,
            "curvature_radius_um": ...,
            "cross_section_area_um2": ...,
            "bubble_area_um2": ...
        }
    """
    summary_path = (
        MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {summary_path}")

    out = {}

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                r_key = int(round(float(row["R_um"])))
            except Exception:
                continue

            try:
                L_um = float(row["bubble_length_um"])
                Rc_um = float(row["curvature_radius_um"])
                A_cross_um2 = float(row["cross_section_area_z0"]) * 1e12
                A_bubble_um2 = float(row["bubble_area_z0"]) * 1e12 * 4
            except Exception:
                L_um = float(2 * r_key)
                Rc_um = float(r_key)
                A_cross_um2 = float(np.pi * r_key**2)
                A_bubble_um2 = float(row["bubble_cross_section_area_m2"]) * 1e12 * 4

            out[r_key] = {
                "bubble_length_um": L_um,
                "curvature_radius_um": Rc_um,
                "cross_section_area_um2": A_cross_um2,
                "bubble_area_um2": A_bubble_um2,
            }

    if not out:
        raise RuntimeError(f"No valid mesh summary data found in: {summary_path}")

    return out

def load_dataset(mesh_quality: str, G: int, P: int = 0):
    """
    Returns:
        R_um, Ub
    """
    csv_path = (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r, ub = [], []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue

            try:
                gf = float(row.get("gForce", G))
                dpf = float(row.get("drivingPressure", P))
                if abs(gf - G) > 1e-9:
                    continue
                if abs(dpf - P) > 1e-9:
                    continue
            except Exception:
                continue

            try:
                r_val = float(row["radius_um"])
                ub_val = float(row["bubbleVelocity"])
            except Exception:
                continue

            if not np.isfinite(r_val) or not np.isfinite(ub_val):
                continue

            r.append(r_val)
            ub.append(ub_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r, dtype=float)[order]
    Ub = np.asarray(ub, dtype=float)[order]

    return (R, Ub), csv_path

def throat_radius_um_correction(throat_xy_um: float):
    if throat_xy_um == 50:
        rt_um = throat_xy_um + 1.0
    elif throat_xy_um == 25:
        rt_um = throat_xy_um + 1.0
    else:
        raise RuntimeError("Unsupported throat size")
    return rt_um

def occupied_area_fraction_from_summary(
    R_um: np.ndarray,
    summary_lookup: dict[int, dict],
    throat_xy_um: float
) -> np.ndarray:
    """
    Returns:
        phi_A = A_bub / A_throat
    """
    R_um = np.asarray(R_um, dtype=float)
    phi_A = np.full_like(R_um, np.nan, dtype=float)

    rt_um = throat_radius_um_correction(throat_xy_um)
    A_throat_um = (2 * rt_um) ** 2

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Ab = row["bubble_area_um2"]
        Lb = row["bubble_length_um"]
        Vt = A_throat_um * Lb
        Vb = (4/3)*np.pi * r**3
        phi_A[i] = (Vb / Vt) *(Lb/rt_um)

    return phi_A

def throat_water_velocity(
    P_pa: float,
    throat_xy_um: float,
    throat_z_um: float = 200.0,
    Ab_um: float = 0.0,
) -> float:
    throat_length = throat_z_um * 1e-6

    rt_m = throat_radius_um_correction(throat_xy_um) * 1e-6

    At = (2 * rt_m) ** 2
    Ab = Ab_um * (1e-6) ** 2
    Aw = At - Ab

    gij = (0.5623 * At**2) / (16 * throat_length * muw)

    uw = -(gij / At) * P_pa

    MAX_VEL_RATIO = 2.096
    return uw * MAX_VEL_RATIO

def throat_water_velocity_ransohoffRadke(
    P_pa: float,
    throat_xy_um: float,
    ra_um: float,
    throat_z_um: float = 200.0,
    theta_deg: float = 0.0,
    f: float = 0.0,
) -> float:
    beta_corner = np.pi / 4.0
    theta = np.deg2rad(theta_deg)

    throat_xy_m = throat_radius_um_correction(throat_xy_um) * 1e-6
    throat_length = throat_z_um * 1e-6
    A_throat = (2.0 * throat_xy_m) ** 2
    rC = ra_um * 1e-6

    Aw = (2 * rC) ** 2 - np.pi * rC**2

    alpha = beta_corner
    sinAlpha = np.sin(alpha)
    sinSum = np.sin(alpha + theta)
    cosSum = np.cos(alpha + theta)

    phi1 = cosSum * cosSum + cosSum * sinSum * np.tan(alpha)
    phi2 = 1.0 - theta / (np.pi / 2.0 - alpha)
    phi3 = cosSum / np.cos(alpha)
    B = (np.pi / 2.0 - alpha) * np.tan(alpha)

    crevice_beta = (
        12.0 * sinAlpha * sinAlpha * (1.0 - B) * (1.0 - B) * (phi1 - B * phi2) * (phi3 + f * B * phi2) ** 2
        / ((1.0 - sinAlpha) * (1.0 - sinAlpha) * B * B * (phi1 - B * phi2) ** 3)
    )

    g_geom = Aw * rC * rC / (throat_length * crevice_beta)
    gij = g_geom / muw

    return -(gij / A_throat) * P_pa

# ----------------------------
# Constrained logistic-like fit
# ----------------------------
def constrained_logistic(x, x0, k):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    xmin = 0.0
    return xmin + (1.0-xmin) / (1.0 + (x_safe / x0) ** k)

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_p = set()
plotted_meshes = set()

x_fit_all = []
y_fit_all = []

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
            continue

        R_um, Ub = data

        x = occupied_area_fraction_from_summary(R_um, summary_lookup, throat_xy_um)

        ra_um = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Ab_um2 = np.array([
            summary_lookup[int(round(float(r)))]["bubble_area_um2"]
            for r in R_um
        ], dtype=float)

        Uw = np.array([
            throat_water_velocity(P, throat_xy_um, THROAT_Z_UM, Ab)
            for Ab in Ab_um2
        ], dtype=float)

        # Uw = np.array([
        #     throat_water_velocity_ransohoffRadke(P, throat_xy_um, ra, THROAT_Z_UM)
        #     for ra in ra_um
        # ], dtype=float)

        y = Ub / Uw

        mask = np.isfinite(x) & np.isfinite(y)
        x_plot = x[mask]
        y_plot = y[mask]

        ax.scatter(
            x_plot,
            y_plot,
            s=40,
            marker=p_markers.get(P, "o"),
            linestyle="None",
            edgecolors="k",
            linewidths=0.6,
            alpha=0.75,
            **mesh_styles[mesh_q],
        )

        x_fit_all.append(x_plot)
        y_fit_all.append(y_plot)

        plotted_p.add(P)
        plotted_meshes.add(mesh_q)

# ----------------------------
# Shared fit over all datasets
# ----------------------------
if len(x_fit_all) == 0:
    raise RuntimeError("No valid data available for fitting.")

x_fit_all = np.concatenate(x_fit_all)
y_fit_all = np.concatenate(y_fit_all)

fit_mask = np.isfinite(x_fit_all) & np.isfinite(y_fit_all)
x_fit_all = x_fit_all[fit_mask]
y_fit_all = y_fit_all[fit_mask]

# initial guess
p0 = [0.3, 3.0]

# bounds: x0 > 0, k > 0
bounds = ([1e-6, 0.05], [10.0, 50.0])

popt, pcov = curve_fit(
    constrained_logistic,
    x_fit_all,
    y_fit_all,
    p0=p0,
    bounds=bounds,
    maxfev=20000,
)

x0_fit, k_fit = popt
y_pred = constrained_logistic(x_fit_all, x0_fit, k_fit)
rmse = np.sqrt(np.mean((y_fit_all - y_pred) ** 2))

print("\n===== Shared constrained logistic fit =====")
print("Model: y = 0.5 + 0.5 / (1 + (x/x0)^k)")
print(f"x0 = {x0_fit:.6g}")
print(f"k  = {k_fit:.6g}")
print(f"RMSE = {rmse:.6e}")

x_curve = np.linspace(0.0, max(1.05 * np.max(x_fit_all), 1.0), 500)
y_curve = constrained_logistic(x_curve, x0_fit, k_fit)

ax.plot(
    x_curve,
    y_curve,
    color="C2",
    linestyle="--",
    linewidth=2.0,
    label="Shared constrained fit",
)

ax.set_title(f"Dimensionless bubble velocity vs cross-sectional area (run {RUN}, G={G_FIXED})")
ax.set_xlabel(r"Occupied area fraction $\phi_A = A_{bub}/A_{throat}$")
ax.set_ylabel(r"Dimensionless velocity $U_b/u_{w,max}$")
ax.grid(True)
# ax.set_ylim(0.3, 1.4)
# ax.set_xlim(0, 1.0)

mesh_legend = [
    Line2D([0], [0],
           color=mesh_styles[k]["color"],
           linestyle="-",
           lw=2.0,
           label=mesh_labels.get(k, k))
    for k in MESH_LIST if k in plotted_meshes
]

p_legend = [
    Line2D([0], [0],
           color="k",
           marker=p_markers.get(p, "o"),
           linestyle="None",
           markersize=6,
           label=f"{p} Pa")
    for p in sorted(plotted_p)
]

fit_text = "\n".join([
    r"$y = 1/\left(1 + (\phi/\phi_0)^k\right)$",
    f"$\phi_0 = {x0_fit:.4g}$",
    f"$k = {k_fit:.4g}$",
    f"RMSE = {rmse:.3e}",
])

ax.text(
    0.04, 0.04,
    fit_text,
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=9,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.3", alpha=0.9),
)

leg1 = ax.legend(handles=mesh_legend, title="Mesh / model", loc="upper left")
ax.add_artist(leg1)
ax.legend(handles=p_legend, title="Pressure", loc="upper right")

plt.tight_layout()
plt.show()