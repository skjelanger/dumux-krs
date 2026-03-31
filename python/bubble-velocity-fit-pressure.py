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
    # "normal50_quart",
    # "normal25_quart",
    # "pillnormal50_quart",
    # "pillnormal25_quart",
    # "pillugly25_quart",
    # "pillugly50_quart",
    "pillokay25_quart",
    "pillokay50_quart",
]

THROAT_Z_UM = 200.0
muw = 4.656e-4  # liquid viscosity [Pa s]
MAX_VEL_RATIO = 2.096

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
    "pillugly25_quart": dict(color="C8"),
    "pillugly50_quart": dict(color="C9"),
    "pillokay25_quart": dict(color="C5"),
    "pillokay50_quart": dict(color="C3"),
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
    if "pillnormal25" in mesh_quality:
        return 26.0
    elif "pillnormal50" in mesh_quality:
        return 51.0
    elif "normal25" in mesh_quality:
        return 26.0
    elif "normal50" in mesh_quality: #TODO: CHANGE TO EXCACT 50 FOR NEXT ITERATION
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

def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    """
    Returns:
        radius_um -> {
            "bubble_length_um": ...,
            "curvature_radius_um": ...,
            "cross_section_area_um2": ...,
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
    throat_xy_um = throat_xy_um_for_mesh(mesh_quality)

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

            except Exception:
                L_um = float(2 * r_key)
                Rc_um = float(r_key)

            try:
                Aw_um2 = float(row["cross_section_area_z0"]) * 4 * 1e12
            except:
                Aw_um2 = float(row["wetting_area_z0"]) * 4 * 1e12

            out[r_key] = {
                "bubble_length_um": L_um,
                "curvature_radius_um": Rc_um,
                "wetting_area_um2": Aw_um2,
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

    r, ub, vb, uw = [], [], [], []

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

            try:
                vb_val = float(row["bubbleVolume"]) * (1e+6)**3
                print(f"FOUND bubble volume for r: {r_val}")
            except Exception:
                print(f"could not find bubble volume for r: {r_val}")
                vb_val = (4/3) * np.pi * (r_val**3)


            uw_val = float(row["waterVelocity"])

            if not np.isfinite(r_val) or not np.isfinite(ub_val):
                continue

            rcode = int(row["returncode"])
            if rcode != 0:
                print(f"rcode: {rcode}, type: {type(rcode)}")
                continue

            r.append(r_val)
            ub.append(ub_val)
            vb.append(vb_val)
            uw.append(uw_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r, dtype=float)[order]
    Ub = np.asarray(ub, dtype=float)[order]
    Vb = np.asarray(vb, dtype=float)[order]
    Uw = np.asarray(uw, dtype=float)[order]

    return (R, Ub, Vb, Uw), csv_path

def occupied_fraction_from_summary(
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

    Rt = throat_xy_um
    At = (2 *Rt) ** 2

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Aw = row["wetting_area_um2"]
        Lb = row["bubble_length_um"]
        Ab = At - Aw
        phi_A[i] = (Ab / At) 

    return phi_A


# fitted from conductance data
X_CENTER = np.pi / 4.0
FIT_PARAMS = {
    25.0: {"y_min": 0.381158, "k": 22.659},
    50.0: {"y_min": 0.187064, "k": 31.2344},
}

def logistic_normalized_fixed_center(x, y_min, k):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    xc = X_CENTER

    h = x_safe**k / (x_safe**k + xc**k)
    h1 = 1.0 / (1.0 + xc**k)
    return 1.0 - (1.0 - y_min) * h / h1

def fitted_conductance_ratio_from_Aw(throat_xy_um: float, Aw_um2: float) -> float:
    At = (2.0 * throat_xy_um) ** 2
    x = (At-Aw_um2) / At  # this is the variable used in the conductance fit: Ab/At

    if throat_xy_um not in FIT_PARAMS:
        raise RuntimeError(f"No fit parameters stored for throat radius {throat_xy_um}")

    y_min = FIT_PARAMS[throat_xy_um]["y_min"]
    k = FIT_PARAMS[throat_xy_um]["k"]

    return float(logistic_normalized_fixed_center(x, y_min, k))

def throat_water_velocity(
    P_pa: float,
    throat_xy_um: float,
    throat_z_um: float = 200.0,
    Aw_um2: float = 0.0,
) -> float:
    throat_length = throat_z_um * 1e-6
    rt_m = throat_xy_um * 1e-6
    At_m2 = (2.0 * rt_m) ** 2

    # open-throat conductance
    gij_open = (0.5623 * At_m2**2) / (16.0 * throat_length * muw)

    # fitted reduction factor from conductance curve
    ratio = fitted_conductance_ratio_from_Aw(throat_xy_um, Aw_um2)

    gij_eff = gij_open * ratio

    uw = -(gij_eff / At_m2) * P_pa
    return uw * MAX_VEL_RATIO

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
    At = (2*throat_xy_um)**2

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
            continue

        R_um, Ub, Vb, Uw = data
        Uw = Uw * MAX_VEL_RATIO

        x = occupied_fraction_from_summary(R_um, summary_lookup, throat_xy_um)

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        Ra = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Aw = np.array([
            summary_lookup[int(round(float(r)))]["wetting_area_um2"]
            for r in R_um
        ], dtype=float)

        # Uw = np.array([
        #     throat_water_velocity(P, throat_xy_um, THROAT_Z_UM, aw)
        #     for aw in Aw
        # ], dtype=float)

        Rt = throat_xy_um
        # TODO DETERMINE CORRECT WATER VELOCITY TO USE
        y = (Ub / Uw ) #* (Aw / At) # equivalent to scaling with (1 - (Ab / At)

        ax.scatter(
            x,
            y,
            s=40,
            marker=p_markers.get(P, "o"),
            linestyle="None",
            edgecolors="k",
            linewidths=0.6,
            alpha=0.75,
            **mesh_styles[mesh_q],
        )

        x_fit_all.append(x)
        y_fit_all.append(y)

        plotted_p.add(P)
        plotted_meshes.add(mesh_q)
        
# ----------------------------
# Shared fit over all datasets
# ----------------------------
def hill(x, x0, k):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    xmin = 1/MAX_VEL_RATIO
    return xmin + (1.0-xmin) / (1.0 + (x_safe / x0) ** k)

def logistic(x, x0, k):
    x = np.asarray(x, dtype=float)
    ymin = 1.0 / MAX_VEL_RATIO
    ymax = 1.0
    return ymin + (ymax - ymin) / (1.0 + np.exp(k * (x - x0)))

def stretched_exp(x, x0, k):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 0.0)
    return np.exp(- (x_safe / x0)**k)

if len(x_fit_all) == 0:
    raise RuntimeError("No valid data available for fitting.")

x_fit_all = np.concatenate(x_fit_all)
y_fit_all = np.concatenate(y_fit_all)

p0 = [0.55, 1.5]
bounds = ([1e-6, 0.1], [10.0, 10.0])

popt, pcov = curve_fit(
    logistic,
    x_fit_all,
    y_fit_all,
    p0=p0,
    bounds=bounds,
    maxfev=20000,
)

x0_fit, k_fit = popt
y_pred = logistic(x_fit_all, x0_fit, k_fit)
rmse = np.sqrt(np.mean((y_fit_all - y_pred) ** 2))

print("\n===== Exponent fit =====")
#print(r"Model: y = $y_{min} + (y_{max}-y_{min}) /(1.0+(\phi/\phi_0)^k)$") 
print(r"Model: y = $y_{min} + (y_{max}-y_{min}) /(1.0+ \exp(k\cdot(\phi-\phi_0))$") 
#print("Model: y = exp(-(x/x0)^k)")
print(f"\phi_0 = {x0_fit:.6g}")
print(f"k  = {k_fit:.6g}")
print(f"RMSE = {rmse:.6e}")

x_curve = np.linspace(0.0, max(1.05 * np.max(x_fit_all), 1.0), 500)
y_curve = logistic(x_curve, x0_fit, k_fit)

fit_text = "\n".join([
    #r"Model: y = $x_{min} + \frac{x_{max}-x_{min}}{1.0+(\phi/\phi_0)^k}$",
    r"Model: y = $y_{min} + (y_{max}-y_{min}) /(1.0+ \exp(k\cdot(\phi-\phi_0))$"
    #r"$y = \exp (-(x/x_0)^k)$",
    f"$\phi_0 = {x0_fit:.4g}$",
    f"$k = {k_fit:.4g}$",
    f"RMSE = {rmse:.3e}",
])


ax.plot(
    x_curve,
    y_curve,
    color="C2",
    linestyle="--",
    linewidth=2.0,
    label="Fit",
)

ax.set_title(f"Dimensionless bubble velocity vs cross-sectional area (run {RUN}, G={G_FIXED})")
ax.set_xlabel(r"Occupied fraction $\phi = A_{bub}/A_{throat} $")
ax.set_ylabel(r"Dimensionless velocity $U_{bub}/U_{w,max} $")
ax.grid(True)
# ax.set_yscale("log")
ax.set_ylim(0.4, 1.2)
ax.set_xlim(0, 1.0)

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