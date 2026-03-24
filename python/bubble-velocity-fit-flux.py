# ============================================================
# Fit ONE shared dimensionless logistic model to ALL datasets in P_LIST, for G = 0,
#
#   y = y_min + (y_max - y_min) / (1 + exp(B * (phi - C)))
#
# where
#   y   = Q_sim / Q_a
#   phi = V_bub / V_throat
#   Q_sim is the simulated inlet water flux read from the CSV ("waterFlux")
#   Q_a is the analytical inlet water flux
#
# Then:
#   - plot each dataset individually as scatter
#   - fit one shared (y_max, y_min, B, C) using all P values in P_LIST
#   - plot one continuous dimensionless fit for phi in [0, 1]
# ============================================================

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import least_squares

# ----------------------------
# Configuration
# ----------------------------
RUN = "P12"
G_FIXED = 0
P_LIST = [-50, 50, 100]
MESH_LIST = [
    "normal50_quart", 
    "normal25_quart", 
    "pillnormal50_quart", 
    "pillnormal25_quart"
    ]

# throat dimensions in micrometers
THROAT_XY_UM = 50.0
THROAT_Z_UM = 200.0

# ----------------------------
# Styles
# ----------------------------
mesh_labels = {
    "normal50_quart": f"normal50",
    "normal25_quart": f"normal25",
    "pillnormal50_quart": f"pillnormal50",
    "pillnormal25_quart": f"pillnormal25",
}

p_markers = {
    -100: "^",
    -50: "v",
    50: "<",
    100: ">",
}

mesh_styles = {
    "normal50_quart":      dict(color="C1"),
    "normal25_quart":      dict(color="C4"),
    "pillnormal50_quart":  dict(color="C6"),
    "pillnormal25_quart":  dict(color="C7"),
}

shared_fit_style = dict(color="C2", alpha=0.95, lw=1.8, linestyle="--")

# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()

# ----------------------------
# Physical parameters
# ----------------------------
muw = 4.656e-4 # liquid viscosity [Pa/s]

# ----------------------------
# Helpers
# ----------------------------
def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "25" in mesh_quality:
        return 25.0
    elif "50" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError(f"No valid bubble_length data found in: {summary_path}")


def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def radius_to_volume_um3(R_um: np.ndarray) -> np.ndarray:
    """Quarter-bubble volume in µm^3 from radius in µm."""
    R_um = np.asarray(R_um, dtype=float)
    return (1.0 / 3.0) * np.pi * R_um**3

def load_mesh_summary(mesh_quality: str) -> dict[int, float]:
    """
    Returns:
        radius_um -> bubble_length_um
    """
    summary_path = (
        MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {summary_path}")

    bubble_lengths = {}

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                r = int(float(row["R_um"]))
            except Exception:
                continue

            L = None
            for key in ("bubble_length_um", "bubble_length"):
                if key in row and str(row[key]).strip() != "":
                    try:
                        L = float(row[key])
                        break
                    except Exception:
                        pass

            if L is None:
                continue

            bubble_lengths[r] = L

    if not bubble_lengths:
        raise RuntimeError(f"No valid bubble_length data found in: {summary_path}")

    return bubble_lengths

def throat_volume_um3_from_radius( R_um: np.ndarray, bubble_length_lookup: dict[int, float], throat_xy_um: float, ) -> np.ndarray:
    R_um = np.asarray(R_um, dtype=float)
    Vt = np.full_like(R_um, np.nan, dtype=float)

    for i, r in enumerate(R_um):
        r_key = int(round(float(r)))
        if r_key not in bubble_length_lookup:
            raise KeyError(f"No bubble_length found in mesh summary for radius {r_key} µm")
        bubble_length_um = bubble_length_lookup[r_key]
        Vt[i] = throat_xy_um * throat_xy_um * bubble_length_um

    return Vt

def relative_volume_occupied_from_R(R_um: np.ndarray, bubble_length_lookup: dict[int, float], throat_xy_um: float, ) -> np.ndarray:
    V_bub = radius_to_volume_um3(R_um)
    V_throat = throat_volume_um3_from_radius(R_um, bubble_length_lookup, throat_xy_um)
    return V_bub / V_throat

def inlet_water_flux_from_pressure(
    R_um: np.ndarray,
    P_pa: float,
    bubble_length_lookup: dict[int, float],
    throat_xy_um: float,
    throat_z_um: float = 200.0,
) -> np.ndarray:
    """
    Analytical inlet water flux for a square throat.
    Current implementation uses the same Poiseuille-based expression as before.
    """
    R_um = np.asarray(R_um, dtype=float)

    A_m2 = (throat_xy_um * 1e-6) ** 2
    Q_a = np.full_like(R_um, np.nan, dtype=float)

    for i, r in enumerate(R_um):
        r_key = int(round(float(r)))
        if r_key not in bubble_length_lookup:
            raise KeyError(f"No bubble_length found in mesh summary for radius {r_key} µm")

        Q_a[i] = -(0.5623 * A_m2**2 / (16.0 * muw * throat_z_um * 1e-6)) * P_pa

    return Q_a

def load_dataset(mesh_quality: str, G: int, P: int = 0):
    """
    Returns:
        R_um, Uw_sim
    Only loads rows with requested G and P.

    Q_sim is obtained by reading from column "waterFlux".
    """
    csv_path = (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    throat_xy_um = throat_xy_um_for_mesh(mesh_quality)
    r, Q_sim = [], []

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
            except Exception:
                continue

            try:
                Q_val = float(row["waterFlux"])
                #Q_val = float(row["waterVelocity"]) * (throat_xy_um * 1e-6)**2
            except Exception:
                try:
                    Q_val = float(row["waterVelocity"]) * (throat_xy_um * 1e-6)**2
                except Exception:
                    continue

            if not np.isfinite(r_val) or not np.isfinite(Q_val):
                continue

            r.append(r_val)
            Q_sim.append(Q_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r, dtype=float)[order]
    Qw = np.asarray(Q_sim, dtype=float)[order]

    return (R, Qw), csv_path

# ----------------------------
# Logistic model + fitting
# ----------------------------
def model_ratio_from_phi(phi, y_max, y_min, B, C):
    """
    4-parameter logistic:
        y = y_min + (y_max - y_min) / (1 + exp(B * (phi - C)))
    High plateau at small phi, low plateau at large phi.
    """
    phi = np.asarray(phi, dtype=float)
    z = B * (phi - C)
    z = np.clip(z, -700.0, 700.0)
    return y_min + (y_max - y_min) / (1.0 + np.exp(z))

def collect_dimensionless_fit_data(MESH_LIST, p_list, G_fixed=0):
    phi_all = []
    y_all = []

    for mesh_q in MESH_LIST:
        bubble_length_lookup = load_mesh_summary(mesh_q)
        throat_xy_um = throat_xy_um_for_mesh(mesh_q)

        for P in p_list:
            data, csv_path = load_dataset(mesh_q, G_fixed, P)
            if data is None:
                print(f"Missing fit dataset: {mesh_q}_{G_fixed}G_{ptag(P)}Pa -> {csv_path}")
                continue

            R, Q_sim = data
            phi = relative_volume_occupied_from_R(R, bubble_length_lookup, throat_xy_um)
            Q_a = inlet_water_flux_from_pressure(R, P, bubble_length_lookup, throat_xy_um, THROAT_Z_UM)
            y = Q_sim / Q_a

            phi_all.append(phi)
            y_all.append(y)

    if not phi_all:
        raise RuntimeError(
            f"No valid dimensionless fit data found for P_list={p_list}, G={G_fixed}."
        )

    return np.concatenate(phi_all), np.concatenate(y_all)

def fit_dimensionless_global(MESH_LIST, p_list, G_fixed=0):
    phi_all, y_all = collect_dimensionless_fit_data(MESH_LIST, p_list, G_fixed)

    def residuals(p):
        y_max, y_min, B, C = p
        return model_ratio_from_phi(phi_all, y_max, y_min, B, C) - y_all

    p0 = np.array([
        float(np.nanmax(y_all)),
        float(np.nanmin(y_all)),
        20.0,
        0.45,
    ], dtype=float)

    lb = np.array([0.0, -10.0, 0.01, 0.0], dtype=float)
    ub = np.array([50.0, 50.0, 100.0, 1.0], dtype=float)

    res = least_squares(residuals, p0, bounds=(lb, ub), method="trf")

    y_max, y_min, B, C = res.x
    rmse = float(np.sqrt(np.mean(res.fun**2)))

    print("===== Global dimensionless fit results =====")
    print(f"Fit datasets: meshes={MESH_LIST}, P={p_list}, G={G_fixed}")
    print("Model: y = y_min + (y_max - y_min)/(1 + exp(B * (phi - C)))")
    print(f"y_max = {y_max:.6f}")
    print(f"y_min = {y_min:.6f}")
    print(f"B     = {B:.6f}")
    print(f"C     = {C:.6f}")
    print(f"RMSE  = {rmse:.6e}")

    return y_max, y_min, B, C, rmse

# ----------------------------
# Text box
# ----------------------------
def add_fit_box(ax, y_max_fit, y_min_fit, B_fit, C_fit, rmse_fit, p_list):
    lines = [
        r"$y = y_{\min} + \frac{y_{\max}-y_{\min}}{1+\exp(B(\phi-C))}$",
        r"$y=\frac{U_{w,\mathrm{sim}}}{u_{w,\mathrm{avg}}},\quad \phi=\frac{V_{bub}}{V_{throat}}$",
        "",
        f"Shared fit to all meshes, P = {p_list}:",
        f"  y_max  = {y_max_fit:.4g}",
        f"  y_min  = {y_min_fit:.4g}",
        f"  B      = {B_fit:.4g}",
        f"  C      = {C_fit:.4g}",
        f"  RMSE   = {rmse_fit:.3e}",
    ]

    ax.text(
        0.10, 0.10,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="0.3",
            alpha=0.85
        ),
    )

# ----------------------------
# Shared fit using all pressure data
# ----------------------------
y_max_fit, y_min_fit, B_fit, C_fit, rmse_fit = fit_dimensionless_global(
    MESH_LIST, P_LIST, G_FIXED
)

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_p = set()
plotted_meshes = []

for mesh_q in MESH_LIST:
    bubble_length_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing plot dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
            continue

        R, Uw_sim = data
        phi = relative_volume_occupied_from_R(R, bubble_length_lookup, throat_xy_um)
        Q_a = inlet_water_flux_from_pressure(R, P, bubble_length_lookup, throat_xy_um, THROAT_Z_UM)
        y = Uw_sim / Q_a

        ax.scatter(
            phi,
            y,
            s=40,
            marker=p_markers.get(P, "o"),
            linestyle="None",
            edgecolors="k",
            linewidths=0.6,
            alpha=0.75,
            **mesh_styles[f"{mesh_q}"],
        )

        plotted_p.add(P)
        plotted_meshes.append(mesh_q)

phi_curve = np.linspace(0.0, 1.0, 500)
y_curve = model_ratio_from_phi(phi_curve, y_max_fit, y_min_fit, B_fit, C_fit)

ax.plot(
    phi_curve,
    y_curve,
    **shared_fit_style,
)

ax.set_title(
    f"Dimensionless water flux vs occupied volume fraction (run {RUN}, G=0)"
)
ax.set_xlabel(r"Relative throat volume occupied $\phi = V_{bub}/V_{throat}$")
ax.set_ylabel(r"Dimensionless water flux $Q_{\mathrm{sim}}/Q_{a}$")
ax.grid(True)

add_fit_box(ax, y_max_fit, y_min_fit, B_fit, C_fit, rmse_fit, P_LIST)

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

leg1 = ax.legend(handles=mesh_legend, title="Mesh / model", loc="upper left")
ax.add_artist(leg1)

if p_legend:
    ax.legend(handles=p_legend, title="Pressure", loc="upper right")

plt.ylim(8, 20)
plt.xlim(0, 0.7)

plt.tight_layout()
plt.show()
