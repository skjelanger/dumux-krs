# ============================================================
# Fit ONE shared dimensionless model to ALL datasets in G_LIST, for P = 0:
#
#   U_b / U_HR = (1 - V_bub / V_throat)^b
#
# Then:
#   - plot each dataset individually as scatter
#   - fit one shared b using all G values in G_LIST
#   - plot one continuous dimensionless fit for x in [0, 1]
#
# Notes:
#   - x = V_bub / V_throat
#   - V_bub = (1/3) pi R^3   for quarter bubble
#   - V_throat = Rt * Rt * bubble_length
#   - U_HR is the Hadamard–Rybczynski velocity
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
RUN = "G14"
P_FIXED = 0
G_LIST = [1, 50, 100]
MESH_LIST = [
    "normal50_quart", 
    "normal25_quart", 
    "pillnormal50_quart", 
    "pillnormal25_quart",
    "pillugly25_quart",
    "pillugly50_quart",
    "pillokay25_quart",
    "pillokay50_quart",
    ]

# ----------------------------
# Styles
# ----------------------------
mesh_labels = {
    "normal50_quart": "normal50",
    "normal25_quart": "normal25",
    "pillnormal50_quart": "pillnormal50",
    "pillnormal25_quart": "pillnormal25",
    "pillugly25_quart": "pillugly25",
    "pillugly50_quart": "pillugly50",
    "pillokay25_quart": "pillokay25",
    "pillokay50_quart": "pillokay50",
}

g_markers = {
    1: "o",
    50: "^",
    100: "<",
    200: ">",
}

mesh_styles = {
    "normal50_quart":      dict(color="C1"),
    "normal25_quart":      dict(color="C4"),
    "pillnormal50_quart":  dict(color="C6"),
    "pillnormal25_quart":  dict(color="C7"),
    "pillugly25_quart": dict(color="C8"),
    "pillugly50_quart": dict(color="C9"),
    "pillokay25_quart": dict(color="C5"),
    "pillokay50_quart": dict(color="C3"),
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
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81
sigma = 0.0662

fit = True

# ----------------------------
# Helpers
# ----------------------------
def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pillnormal25" in mesh_quality:
        return 26.0
    elif "pillnormal50" in mesh_quality:
        return 51.0
    elif "normal25" in mesh_quality:
        return 26.0
    elif "normal50" in mesh_quality:
        return 51.0
    elif "ugly25" in mesh_quality:
        return 25.0
    elif "ugly50" in mesh_quality:
        return 50.0
    elif "okay25" in mesh_quality:
        return 25.0
    elif "okay50" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError("Throat radius not found.")
    
def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def HR_velocity(Vb_um: np.ndarray, G: float = 1.0) -> np.ndarray:
    """Hadamard–Rybczynski terminal velocity [m/s] as function of R in µm."""
    Vb_um = np.asarray(Vb_um, dtype=float)
    R_um = (Vb_um * (3/4) * (1/np.pi))**(1/3)
    R_m =  R_um* 1e-6
    factor = (muw + mun) / (2.0 * muw + 3.0 * mun)
    return ((2.0 / 3.0) * R_m**2 * (g0 * G) * drho / muw) * factor

def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    """
    Returns:
        radius_um -> {
            "bubble_length_um": ...,
            "curvature_radius_um": ...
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
            r = int(round(float(row["R_um"])))
            try:
                L = float(row["bubble_length_um"])
                Rc = float(row["curvature_radius_um"])
            except Exception:
                L = int(2*r)
                Rc = float(r)

            out[r] = {
                "bubble_length_um": L,
                "curvature_radius_um": Rc,
            }

    return out

def occupied_vol_fraction_from_summary(
    R_um: np.ndarray,
    Vb: np.ndarray,
    summary_lookup: dict[int, dict],
    throat_xy_um: float
) -> np.ndarray:
    """
    Returns:
        x = 1 - V_bub / V_throat
    """
    R_um = np.asarray(R_um, dtype=float)
    phi_A = np.full_like(R_um, np.nan, dtype=float)
    A_throat_um = (2*throat_xy_um)**2

    for i, Rb in enumerate(R_um):
        row = summary_lookup[int(round(float(Rb)))]
        Lb_um = row["bubble_length_um"]
        V_bub_um = Vb[i] #(4/3) * np.pi * Rb**3

        print(f"Radius {Rb} has volume {Vb[i]}, and length {Lb_um}")
            
        V_throat_um = Lb_um * A_throat_um
        Vratio = V_bub_um / V_throat_um

        phi_A[i] = (1-Vratio) # Rb/(Rt) 

    return phi_A

def load_dataset(mesh_quality: str, G: int, P: int = 0):
    """
    Returns:
        R_um, Vb
    Only loads rows with requested G and P.
    """
    csv_path = (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r, ub, vb = [], [], []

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
                ub_val = float(row["bubbleVelocity"])
            except Exception:
                try:
                    ub_val = -float(row["wallVelocity"])
                except Exception:
                    continue

            try:
                vb_val = float(row["bubbleVolume"])
            except Exception:
                print(f"could not find bubble volume for r: {r_val}")
                vb_val = (4/3) * np.pi * (r_val**3)

            if not np.isfinite(r_val) or not np.isfinite(ub_val):
                continue

            rcode = int(row["returncode"])
            if rcode != 0:
                print(f"rcode: {rcode}, type: {type(rcode)}")
                continue

            r.append(r_val)
            ub.append(ub_val)
            vb.append(vb_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r, dtype=float)[order]
    Ub = np.asarray(ub, dtype=float)[order]
    Vb = np.asarray(vb, dtype=float)[order]

    return (R, Ub, Vb), csv_path

# ----------------------------
# Dimensionless model + fitting
# ----------------------------
def model_ratio_from_x(x, b):
    """
    Dimensionless confinement model:
        U_b / U_HR = x^b
    where x = 1 - V_bub / V_throat
    """
    x = np.asarray(x, dtype=float)
    return (x) ** (b)

def collect_dimensionless_fit_data(MESH_LIST, g_list, P=0):
    x_all = []
    y_all = []

    for mesh_q in MESH_LIST:
        bubble_length_lookup = load_mesh_summary(mesh_q)
        throat_xy_um = throat_xy_um_for_mesh(mesh_q)

        for G in g_list:
            data, csv_path = load_dataset(mesh_q, G, P)
            if data is None:
                print(f"Missing fit dataset: {mesh_q}_{G}G_{ptag(P)}Pa -> {csv_path}")
                continue

            R, Ub, Vb = data
            x = occupied_vol_fraction_from_summary(R, Vb, bubble_length_lookup, throat_xy_um)
            U_HR = HR_velocity(Vb, G)

            y = Ub / U_HR
            x_all.append(x)
            y_all.append(y)

    if not x_all:
        raise RuntimeError(f"No valid dimensionless fit data found for G_list={g_list}, P={P}.")

    return np.concatenate(x_all), np.concatenate(y_all)

def fit_dimensionless_global(MESH_LIST, g_list, P=0):
    x_all, y_all = collect_dimensionless_fit_data(MESH_LIST, g_list, P)

    mask = (
        np.isfinite(x_all) & np.isfinite(y_all) &
        (x_all > 0.0) & (y_all > 0.0)
    )
    x_all = x_all[mask]
    y_all = y_all[mask]

    def residuals(p):
        b = p[0]
        return b*np.log(x_all) - np.log(y_all)

    p0 = np.array([1.0], dtype=float)
    lb = np.array([-100.0], dtype=float)
    ub = np.array([100.0], dtype=float)

    res = least_squares(residuals, p0, bounds=(lb, ub), method="trf")

    b = float(res.x[0])

    y_fit = model_ratio_from_x(x_all, b)
    rmse_linear = float(np.sqrt(np.mean((y_fit - y_all)**2)))
    rmse_log = float(np.sqrt(np.mean((np.log(y_fit) - np.log(y_all))**2)))

    print("===== Global dimensionless fit results =====")
    print(f"b = {b:.6f}")
    print(f"linear RMSE = {rmse_linear:.6e}")
    print(f"log RMSE    = {rmse_log:.6e}")

    return b, rmse_linear

# ----------------------------
# Text box
# ----------------------------
def add_fit_box(ax, b_fit, rmse_fit, g_list):
    lines = [
        r"$y = x^b$",
        r"$y = \frac{U_b}{U_{HR}}, \quad x = 1-\frac{V_{bub}}{V_{throat}}$",
        "",
        f"  b = {b_fit:.4g}",
        f"  RMSE = {rmse_fit:.3e}",
    ]

    ax.text(
        0.3, 0.75,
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
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_g = set()
plotted_meshes = []

# plot datasets individually in dimensionless form
for mesh_q in MESH_LIST:
    bubble_length_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)

    for G in G_LIST:
        data, csv_path = load_dataset(mesh_q, G, P_FIXED)

        if data is None:
            print(f"Missing plot dataset: {mesh_q}_{G}G_{ptag(P_FIXED)}Pa -> {csv_path}")
            continue

        R, Ub, Vb = data
        x = occupied_vol_fraction_from_summary(R, Vb, bubble_length_lookup, throat_xy_um)        
        U_HR = HR_velocity(Vb, G)
        y = Ub / U_HR

        ax.scatter(
            x,
            y,
            s=34,
            marker=g_markers.get(G, "o"),
            linestyle="None",
            **mesh_styles[f"{mesh_q}"],
            alpha = 0.7
        )

        plotted_g.add(G)
        plotted_meshes.append(mesh_q)

# ----------------------------
# Shared fit using all data
# ----------------------------
if fit:
    b_fit, rmse_fit = fit_dimensionless_global(MESH_LIST, G_LIST, P_FIXED)
    x_all, y_all = collect_dimensionless_fit_data(MESH_LIST, G_LIST, P_FIXED)

    x_min = np.min(x_all)
    x_max = np.max(x_all)
    x_curve = np.logspace(np.log10(x_min), np.log10(x_max), 500)

    y_curve = model_ratio_from_x(x_curve, b_fit)

    ax.plot(
        x_curve,
        y_curve,
        **shared_fit_style,
    )
    add_fit_box(ax, b_fit, rmse_fit, G_LIST)

# ----------------------------
# Labels / layout
# ----------------------------
ax.set_title( f"Dimensionless bubble velocity vs free throat volume fraction (run {RUN}, P=0)")
ax.set_xlabel(r"Free throat volume (1-$V_{bub}/V_{throat})$")
ax.set_ylabel(r"Dimensionless velocity $U_b/U_{HR}$")
ax.grid(True)
ax.set_xscale("log")
ax.set_yscale("log")

# ----------------------------
# Legends
# ----------------------------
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
           marker=g_markers.get(g, "o"),
           linestyle="None",
           markersize=6,
           label=f"{g}G")
    for g in sorted(plotted_g)
]

leg1 = ax.legend(handles=mesh_legend, title="Mesh / model", loc="upper left")
ax.add_artist(leg1)
ax.legend(handles=g_legend, title="Gravity", loc="upper right")

plt.ylim(1e-3,1e1)
plt.xlim(0.3,1)
plt.tight_layout()
plt.show()