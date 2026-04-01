import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

# ============================================================
# Plot simulated conductance ratio against wetting area fraction.
#
# x-axis:
#   A_w / A_t
#
# y-axis:
#   simulated conductance / analytical conductance
#
# Fit one logistic-type curve per throat radius:
#   - fixed bend location at x_c = 1 - pi/4
#   - y(1) = 1
#   - y(0) = y_min (fitted separately for each throat radius)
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

fit_styles = {
    25.0: dict(color="C2", linestyle="--", linewidth=2),
    50.0: dict(color="C0", linestyle="-.", linewidth=2),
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
        raise RuntimeError(f"Throat radius not found for mesh '{mesh_quality}'")

def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    """
    Returns:
        radius_um -> {
            "bubble_length_um": ...,
            "curvature_radius_um": ...,
            "wetting_area_um2": ...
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
            except Exception:
                L_um = float(2 * r_key)

            try:
                Rc_um = float(row["curvature_radius_um"])
            except Exception:
                Rc_um = float(r_key)

            try:
                Aw_um2 = float(row["cross_section_area_z0"]) * 4.0 * 1e12
            except Exception:
                Aw_um2 = float(row["wetting_area_z0"]) * 4.0 * 1e12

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
        R_um, simulated conductance, bubble volume
    """
    csv_path = (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r, g, v = [], [], []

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
                g_val = float(row["conductance"])
            except Exception:
                continue

            try:
                vb_val = float(row["bubbleVolume"]) * (1e+6)**3
            except Exception:
                vb_val = (4/3) * np.pi * (r_val**3)

            if not np.isfinite(r_val) or not np.isfinite(g_val):
                continue

            rcode = int(row["returncode"])
            if rcode != 0:
                print(f"rcode: {rcode}, type: {type(rcode)}")
                continue

            r.append(r_val)
            g.append(abs(g_val))
            v.append(vb_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r, dtype=float)[order]
    Gsim = np.asarray(g, dtype=float)[order]
    Vb = np.asarray(v, dtype=float)[order]

    return (R, Gsim, Vb), csv_path

def wetting_fraction_from_summary(
    R_um: np.ndarray,
    summary_lookup: dict[int, dict],
    throat_xy_um: float
) -> np.ndarray:
    """
    Returns:
        A_w / A_t
    """
    R_um = np.asarray(R_um, dtype=float)
    phi = np.full_like(R_um, np.nan, dtype=float)

    At = (2.0 * throat_xy_um) ** 2
    Rt = throat_xy_um
    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Aw = row["wetting_area_um2"]
        Lb = row["bubble_length_um"]
        phi[i] = (At-Aw) / At

    return phi

def analytical_throat_conductance(
    throat_xy_um: float,
    throat_z_um: float = 200.0,
) -> float:
    throat_length = throat_z_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6
    At_m2 = (2.0 * throat_xy_m) ** 2
    return (0.5623 * At_m2**2) / (16.0 * muw * throat_length)

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_p = set()
plotted_meshes = set()

# collect all data per throat radius for fitting
fit_groups = {}

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Gana = analytical_throat_conductance(throat_xy_um, THROAT_Z_UM)

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
            continue

        R_um, Gsim, Vb = data

        x = wetting_fraction_from_summary(R_um, summary_lookup, throat_xy_um)
        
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
        
        At = (2*throat_xy_um)**2
        Ab = At - Aw
        Rt = throat_xy_um
        c = np.pi/4
        y = (Gsim / Gana) * ((R_um) / c) #* ((R_um)/Lb) # * ((Rt*2)/Lb)  # * ((Lb/(200)) ) ##* (R_um/Ra) # * ((2*R_um)/Lb) * (((2*Rt)/200)) # *(1 -((2*R_um) / Lb))  #* (A/At)

        print(f"Mesh_q: {mesh_q}, P: {P}")
        print(f"x: {x}")
        print(f"y: {y}")
        # print(f"Ra: {Ra}")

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


        key = float(throat_xy_um)
        fit_groups.setdefault(key, {"x": [], "y": []})
        fit_groups[key]["x"].append(np.asarray(x, dtype=float))
        fit_groups[key]["y"].append(np.asarray(y, dtype=float))

        plotted_p.add(P)
        plotted_meshes.add(mesh_q)

    ax.axvline(x=c, linestyle=":", linewidth=0.8, color="k")

# ----------------------------
# Fit and plot one logistic curve per throat radius
# ----------------------------
X_CENTER = np.pi / 4.0

def hill_normalized_fixed_center(x, y_min, k):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    xc = X_CENTER

    h = x_safe**k / (x_safe**k + xc**k)
    h1 = 1.0 / (1.0 + xc**k)

    return 1.0 - (1.0 - y_min) * h / h1

# fit_text_lines = [
#     r"$y(x)=1-(1-y_{\min})(1+x_c^k)\frac{x^k}{x^k+x_c^k}$",
#     rf"$x_c = \pi/4 = {X_CENTER:.4f}$",
# ]

for throat_xy_um, group in sorted(fit_groups.items()):
    x_fit = np.concatenate(group["x"])
    y_fit = np.concatenate(group["y"])

    if len(x_fit) < 3:
        print(f"Skipping fit for throat radius {throat_xy_um} um: not enough points")
        continue

    p0 = [max(0.0, min(np.min(y_fit), 0.95)), 12.0]
    bounds = ([0.0, 0.1], [1.0, 200.0])

    try:
        popt, pcov = curve_fit(
            hill_normalized_fixed_center,
            x_fit,
            y_fit,
            p0=p0,
            bounds=bounds,
            maxfev=50000,
        )
    except RuntimeError as e:
        print(f"Fit failed for throat radius {throat_xy_um} um: {e}")
        continue

    y_min_fit, k_fit = popt
    y_pred = hill_normalized_fixed_center(x_fit, y_min_fit, k_fit)
    rmse = np.sqrt(np.mean((y_fit - y_pred) ** 2))

    print(f"\n===== Fit for throat radius {throat_xy_um:.0f} um =====")
    print(f"x_c   = {X_CENTER:.6g}")
    print(f"y_min = {y_min_fit:.6g}")
    print(f"k     = {k_fit:.6g}")
    print(f"RMSE  = {rmse:.6e}")

    x_curve = np.linspace(0.0, 1.0, 500)
    y_curve = hill_normalized_fixed_center(x_curve, y_min_fit, k_fit)

    # ax.plot(
    #     x_curve,
    #     y_curve,
    #     label=f"Fit Rt={throat_xy_um:.0f} µm",
    #     **fit_styles.get(throat_xy_um, dict(color="k", linestyle="--", linewidth=2.0)),
    # )

    # fit_text_lines.append(
    #     rf"$R_t={throat_xy_um:.0f}\,\mu m:\ y_{{min}}={y_min_fit:.3f},\ k={k_fit:.2f}$"
    # )

ax.set_title(f"Simulated conductance vs wetting fraction (run {RUN}, G={G_FIXED})")
ax.set_xlabel(r"Wetting area fraction $A_b/A_t$")
ax.set_ylabel(r"Dimensionless conductance $g_{\mathrm{sim}}/g_{\mathrm{analytic}}$")
ax.grid(True)
# ax.set_xlim(0.0, 1.0)
# ax.set_ylim(0.1, 1.2)
ax.set_yscale("log")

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

fit_legend = [
    Line2D([0], [0], **fit_styles[rt], label=f"fit {rt:.0f} µm")
    for rt in sorted(fit_groups.keys()) if rt in fit_styles
]

# fit_text = "\n".join(fit_text_lines)
# ax.text(
#     0.33, 0.03,
#     fit_text,
#     transform=ax.transAxes,
#     ha="left",
#     va="bottom",
#     fontsize=9,
#     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.3", alpha=0.9),
# )

leg1 = ax.legend(handles=mesh_legend, #+ fit_legend, 
                title="Mesh", loc="lower left")
ax.add_artist(leg1)
ax.legend(handles=p_legend, title="Pressure", loc="upper right")

plt.tight_layout()
plt.show()