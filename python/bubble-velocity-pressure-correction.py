# ============================================================
# Plot pressureCorrection vs bubble radius
#
# VALID ONLY FOR DATASETS WITH P = 0
#
# Loads datasets from:
#   bubble-velocity-data/run{RUN}_{mesh_quality}/result_{mesh_quality}_{G}G_0Pa.csv
#
# Plots:
#   pressureCorrection vs bubble radius
#
# Different colors represent mesh type.
# Different line styles represent gravity strength.
# ============================================================

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

# ----------------------------
# Configuration
# ----------------------------
RUN = "G17"
P_FIXED = 0
G_LIST = [1,50,100]
XCUT = 0.99 #1.0 - 0.01

MESH_LIST = [
    "pill2normal25_quart",
    "pill2short25_quart",
    "pill2normal40_quart",
    "pill2short40_quart",
    "pill2normal50_quart",
]

mesh_labels = {
    "pill2normal25_quart": "$R_t: 25µm,\, L_t: 200µm$",
    "pill2short25_quart": "$R_t: 25µm,\, L_t: 100µm$",
    "pill2normal40_quart": "$R_t: 40µm,\, L_t: 200µm$",
    "pill2short40_quart": "$R_t: 40µm,\, L_t: 100µm$",
    "pill2normal50_quart": "$R_t: 50µm,\, L_t: 200µm$",
}

mesh_styles = {
    "pill2normal25_quart": dict(color="C1"),
    "pill2normal40_quart": dict(color="C2"),
    "pill2normal50_quart": dict(color="C0"),
    "pill2short25_quart": dict(color="C5"),
    "pill2short40_quart": dict(color="C6"),
}

g_markers = {
    1: "^",
    50: "s",
    100: "D",
    200: "<",
}

rhow = 983.19 # water density
muw = 4.656e-4 # Pa*s
# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()

# ----------------------------
# Helper
# ----------------------------
def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pill2normal25_quart" in mesh_quality or "pill2short25_quart" in mesh_quality:
        return 25.0
    elif "pill2normal40_quart" in mesh_quality or "pill2short40_quart" in mesh_quality:
        return 40.0
    elif "pill2normal50_quart" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError(f"Throat radius not found for {mesh_quality}")


def throat_L_um_for_mesh(mesh_quality: str) -> float:
    if "normal" in mesh_quality:
        return 200.0
    elif "short" in mesh_quality:
        return 100.0
    else:
        raise RuntimeError(f"Throat radius not found for {mesh_quality}")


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

def load_pressure_dataset(mesh_quality: str, G: int):
    """
    Load radius and pressureCorrection from CSV.
    Only keeps rows where:
        returncode == 0
        drivingPressure ≈ 0
    """

    csv_path = (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_0Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r, pcorr, vb, ub = [], [], [], []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if str(row.get("returncode", "")).strip() != "0":
                continue

            try:
                dp = float(row.get("drivingPressure", 0))
                if abs(dp) > 1e-9:
                    continue
            except Exception:
                continue

            try:
                ub_val = float(row["bubbleVelocity"])
                r_val = float(row["radius_um"])
                p_val = float(row["pressureCorrection"])
            except Exception:
                continue

            try:
                vb_val = float(row["bubbleVolume"]) * (1e+6)**3
            except Exception:
                vb_val = (4/3) * np.pi * (r_val**3)

            if not np.isfinite(r_val) or not np.isfinite(p_val):
                continue

            rcode = int(row["returncode"])
            if rcode != 0:
                print(f"rcode: {rcode}, type: {type(rcode)}")
                continue

            r.append(r_val)
            ub.append(ub_val)
            pcorr.append(p_val)
            vb.append(vb_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r)[order]
    Ub = np.asarray(ub)[order]
    Pcorr = np.asarray(pcorr)[order]
    Vb = np.asarray(vb)[order]

    return (R, Pcorr, Vb, Ub), csv_path

def occupied_area(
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
        Vb = (4/3) * np.pi * r**3
        Vt = At * Lb
        phi[i] = 0.5*Lb/Rt  #(Vb/Vt)

    return phi

# helper functions for fitting
def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = np.isfinite(y_true) & np.isfinite(y_pred)

    if np.count_nonzero(mask) == 0:
        return np.inf

    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask])**2)))

def log_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & (y_true > 0)
        & (y_pred > 0)
    )

    if np.count_nonzero(mask) == 0:
        return np.inf

    return float(np.sqrt(np.mean((np.log(y_true[mask]) - np.log(y_pred[mask]))**2)))

def fit_linear(x, a, b):
    return a + b*x

def fit_quadratic(x, a, b, c):
    return a + b*x + c*x**2

def fit_cubic(x, a, b, c, d):
    return a + b*x + c*x**2 + d*x**3

def fit_exponential(x, a, b):
    return a * np.exp(b * x)

def fit_exp_linear(x, a, b):
    return np.exp(a + b*x)

def fit_exp_quadratic(x, a, b, c):
    return np.exp(a + b*x + c*x**2)

def fit_exp_cubic(x, a, b, c, d):
    return np.exp(a + b*x + c*x**2 + d*x**3)

def fmt_coeff(v):
    av = abs(v)

    if av >= 1000:
        return f"{v:.0f}"

    elif av >= 100:
        return f"{v:.1f}"

    elif av >= 10:
        return f"{v:.2f}"

    elif av >= 1:
        return f"{v:.3f}"

    elif av >= 0.1:
        return f"{v:.3f}"

    elif av >= 0.01:
        return f"{v:.4f}"

    else:
        return f"{v:.2e}"

def signed_term(v, term):
    if v >= 0:
        return rf"+{fmt_coeff(v)}{term}"
    else:
        return rf"-{fmt_coeff(abs(v))}{term}"

def format_fit_equation(name, popt):
    if name == "exponential":
        a, b = popt
        return rf"$f(x)={a:.3g}e^{{{b:.3g}x}}$"

    if name == "linear":
        a, b = popt
        return rf"$f(x)={fmt_coeff(a)}{signed_term(b, 'x')}$"

    if name == "quadratic":
        a, b, c = popt
        return rf"$f(x)={fmt_coeff(a)}{signed_term(b, 'x')}{signed_term(c, 'x^2')}$"

    if name == "cubic":
        a, b, c, d = popt
        return rf"$f(x)={fmt_coeff(a)}{signed_term(b, 'x')}{signed_term(c, 'x^2')}{signed_term(d, 'x^3')}$"

    if name == "exp-linear":
        a, b = popt
        return rf"$f(x)=e^{{{fmt_coeff(a)}{signed_term(b, 'x')}}}$"

    if name == "exp-quadratic":
        a, b, c = popt
        return rf"$f(x)=e^{{{fmt_coeff(a)}{signed_term(b, 'x')}{signed_term(c, 'x^2')}}}$"

    if name == "exp-cubic":
        a, b, c, d = popt
        return rf"$f(x)=e^{{{fmt_coeff(a)}{signed_term(b, 'x')}{signed_term(c, 'x^2')}{signed_term(d, 'x^3')}}}$"

    return f"{name}: {popt}"

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_gravities = set()
plotted_meshes = set()
export_rows = []
all_x = []
all_y = []

for mesh_quality in MESH_LIST:
    base_style = mesh_styles.get(mesh_quality, dict(color="C0"))
    summary_lookup = load_mesh_summary(mesh_quality)
    throat_xy_um = throat_xy_um_for_mesh(mesh_quality)
    Lt = throat_L_um_for_mesh(mesh_quality)
    Rt = throat_xy_um
    Rt_m = Rt * 1e-6
    Lt_m = Lt * 1e-6

    for G in G_LIST:
        data, csv_path = load_pressure_dataset(mesh_quality, G)

        if data is None:
            print(f"No valid P=0 data: mesh={mesh_quality}, G={G} -> {csv_path}")
            continue

        R, Pcorr, Vb, Ub = data

        # Fix Pcorr
        # const auto waterMass = meshVolume_ * liquidDensity_;
        # hydrostaticPressure_ = (waterMass * 9.81 * gForce_ / (domainSize_[0] * domainSize_[1])); //OR liquidDensity_ * domainSize_[2] * 9.81 * gForce_;
        # Vb_m = Vb * (1e-6)**3
        # meshVol_m = Rt_m * Rt_m * Lt_m
        # waterMass = (meshVol_m - Vb_m) * rhow
        # oldHP = (waterMass * 9.81 * G)/ (Rt_m*Rt_m)
        # pressureGradient = Pcorr + oldHP

        # actualHP = rhow * Lt_m * 9.81 * G
        # Pcorr = pressureGradient - actualHP

        x = occupied_area(R, summary_lookup, throat_xy_um)

        Aw = np.array([
            summary_lookup[int(round(float(r)))]["wetting_area_um2"]
            for r in R
        ], dtype=float)

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R
        ], dtype=float)

        for r, p in zip(R, Pcorr):
            export_rows.append({
                "mesh_quality": mesh_quality,
                "gravity": G,
                "radius_um": float(r),
                "pressureCorrection": float(p),
            })


        At = (2*throat_xy_um)**2
        Vt = At * Lb

        y = abs((Pcorr) / (rhow*Lt_m*9.81*G)) * (Lt/Rt)
        #y = abs(Pcorr) / (muw * Ub / Rt_m) # Units: Pa / (Pa *s * m/s / m)

        ax.scatter(
            x,
            y,
            s=60,
            marker=g_markers.get(G),
            facecolors="none",
            edgecolors=mesh_styles[mesh_quality]["color"],
            linewidths=2.0,
        )

        plotted_gravities.add(G)
        plotted_meshes.add(mesh_quality)
        all_x.extend(x.tolist())
        all_y.extend(y.tolist())


# ----------------------------
# Find best fits: below and above XCUT
# ----------------------------
fit_specs = [
    {"name": "linear", "func": fit_linear, "p0": (0.0, 1.0)},
    {"name": "quadratic", "func": fit_quadratic, "p0": (0.0, 1.0, 1.0)},
    {"name": "cubic", "func": fit_cubic, "p0": (0.0, 1.0, 1.0, 1.0)},
    {"name": "exponential", "func": fit_exponential, "p0": (0.0, 1.0)},
    {"name": "exp-linear", "func": fit_exp_linear, "p0": (0.0, 1.0)},
    {"name": "exp-quadratic", "func": fit_exp_quadratic, "p0": (0.0, 1.0, 0.0)},
    {"name": "exp-cubic", "func": fit_exp_cubic, "p0": (0.0, 1.0, 0.0, 0.0)},
]

def fit_best_curve(x_data, y_data, region_name):
    results = []

    print(f"\nFit results: {region_name}")
    print("=" * 80)

    for spec in fit_specs:
        n_params = len(spec["p0"])

        if len(x_data) < n_params:
            print(f"{spec['name']:12s} SKIPPED: need at least {n_params} points")
            continue

        try:
            popt, pcov = curve_fit(
                spec["func"],
                x_data,
                y_data,
                p0=spec["p0"],
                maxfev=50000,
            )

            y_pred = spec["func"](x_data, *popt)
            err = log_rmse(y_data, y_pred)
            results.append({
                "name": spec["name"],
                "func": spec["func"],
                "popt": popt,
                "rmse": err,
            })

            print(f"{spec['name']:12s} RMSE = {err:.6g}    params = {popt}")

        except Exception as e:
            print(f"{spec['name']:12s} FAILED: {e}")

    if not results:
        raise RuntimeError(f"All fits failed for region: {region_name}")

    results = sorted(results, key=lambda d: d["rmse"])
    best = results[0]

    print("=" * 80)
    print(f"Best fit for {region_name}: {best['name']}    RMSE = {best['rmse']:.6g}")
    print(f"Params: {best['popt']}")

    return best

all_x = np.asarray(all_x, dtype=float)
all_y = np.asarray(all_y, dtype=float)

low_mask = all_x < XCUT
high_mask = all_x > XCUT

best_low = fit_best_curve(
    all_x[low_mask],
    all_y[low_mask],
    f"x < {XCUT:.2f}",
)

best_high = fit_best_curve(
    all_x[high_mask],
    all_y[high_mask],
    f"x > {XCUT:.2f}",
)

xfit_low = np.linspace(np.nanmin(all_x[low_mask]), np.nanmax(all_x[low_mask]), 400)
yfit_low = best_low["func"](xfit_low, *best_low["popt"])

xfit_high = np.linspace(np.nanmin(all_x[high_mask]), np.nanmax(all_x[high_mask]), 400)
yfit_high = best_high["func"](xfit_high, *best_high["popt"])

# ax.plot(
#     xfit_low,
#     yfit_low,
#     color="C3",
#     linestyle="--",
#     linewidth=2.2,
#     label=f"Best fit: x < {XCUT:.2f}",
# )

# ax.plot(
#     xfit_high,
#     yfit_high,
#     color="C3",
#     linestyle="--",
#     linewidth=2.2,
#     label=f"Best fit: x > {XCUT:.2f}",
# )

ax.axvline(
    XCUT,
    color="k",
    linestyle=":",
    linewidth=1.6,
)

# ----------------------------
# Export combined dataset
# ----------------------------
export_path = DATA_DIR / f"pressure_correction_summary_run{RUN}.csv"

with open(export_path, "w", newline="") as f:
    fieldnames = ["mesh_quality", "gravity", "radius_um", "pressureCorrection"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(export_rows)

print(f"\nExported combined dataset to:\n{export_path}")

# ----------------------------
# Labels / layout
# ----------------------------
mesh_label_str = ", ".join(MESH_LIST)
ax.set_title(f"Pressure correction")
ax.set_xlabel(r"Relative length $0.5L_b/R_t$ [-]")
ax.set_ylabel(r"Pressure correction $P \cdot \left(R_t/ (\mu_w U_b)\right) $ [-]")
ax.set_ylabel(r"Pressure correction $\left(P/ (\rho_w G L_t)\right)\left(L_t/R_t\right) $ [-]")

# ax.set_xlim(0, 2.8)
# ax.set_ylim(1, 2e4)
ax.grid(True)
# ax.set_yscale("log")

# ----------------------------
# Legend
# ----------------------------
def unique_by_label(handles):
    out = {}
    for h in handles:
        label = h.get_label()
        if label not in out:
            out[label] = h
    return list(out.values())


mesh_handles = [
    Line2D(
        [0], [0],
        color=mesh_styles[k]["color"],
        linestyle="None",
        marker="o",
        markersize=7,
        label=mesh_labels.get(k, k),
    )
    for k in MESH_LIST
    if k in plotted_meshes
]

g_handles = [
    Line2D(
        [0], [0],
        color="k",
        linestyle="None",
        marker=g_markers.get(g, "o"),
        markersize=7,
        markeredgecolor="k",
        label=f"{g}G",
    )
    for g in G_LIST
    if g in plotted_gravities
]

# gravity and throat handles
mesh_bbox = (0.02, 0.98)
g_bbox = (0.02, 0.67)

mesh_legend = ax.legend(
    handles=mesh_handles,
    title="Throat geometry",
    loc="upper left",
    bbox_to_anchor=mesh_bbox,
    borderaxespad=0.0,
    fontsize=8,
    title_fontsize=9,
)

mesh_legend._legend_box.align = "left"
ax.add_artist(mesh_legend)

g_legend = ax.legend(
    handles=g_handles,
    title="Gravity strength",
    loc="upper left",
    bbox_to_anchor=g_bbox,
    borderaxespad=0.0,
    fontsize=8,
    title_fontsize=9,
)

g_legend._legend_box.align = "left"
ax.add_artist(g_legend)

# Fit handles
fit_handles = [
    Line2D(
        [0], [0],
        color="k",
        linestyle=":",
        linewidth=1.6,
        label=rf"$x_c=(\pi/6) (1-0.01)^3$",
    ),
    Line2D(
        [0], [0],
        color="C3",
        linestyle="--",
        linewidth=2.2,
        label=f"Model fit",
        alpha=0.9
    ),
]

lines_legend = ax.legend(
    handles= fit_handles,
    #title="Model fits",
    loc="upper center",
    fontsize=8
)

ax.add_artist(lines_legend)

# textboxes
run_text = (f"run {RUN}")

ax.text(
    0.96,
    0.01,
    run_text,
    transform=ax.transAxes,
    fontsize=8.0,
    verticalalignment="bottom",
    horizontalalignment="right",
)

fit_text = (
    rf"$x < {XCUT:.3g}$: {best_low['name']}"
    "\n"
    + format_fit_equation(best_low["name"], best_low["popt"])
    + f"\nRMSE = {best_low['rmse']:.3g}"
    "\n\n"
    rf"$x > {XCUT:.3g}$: {best_high['name']}"
    "\n"
    + format_fit_equation(best_high["name"], best_high["popt"])
    + f"\nRMSE = {best_high['rmse']:.3g}"
)

# ax.text(
#     0.96,
#     0.06,
#     fit_text,
#     transform=ax.transAxes,
#     fontsize=8.0,
#     verticalalignment="bottom",
#     horizontalalignment="right",
#     bbox=dict(
#         boxstyle="round",
#         facecolor="white",
#         edgecolor="black",
#         alpha=0.9,
#     ),
# )

plt.tight_layout()
plt.savefig('/mnt/c/Users/Kristoffer/Pictures/paper2/pressure_correction.png')
plt.show()