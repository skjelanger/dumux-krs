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
RUN = "G16"
P_FIXED = 0
G_LIST = [1,50,100]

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

    r, pcorr, vb = [], [], []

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
            pcorr.append(p_val)
            vb.append(vb_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r)[order]
    Pcorr = np.asarray(pcorr)[order]
    Vb = np.asarray(vb)[order]

    return (R, Pcorr, Vb), csv_path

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
        phi[i] = (Vb/Vt)

    return phi

# helper functions for fitting
def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = np.isfinite(y_true) & np.isfinite(y_pred)

    if np.count_nonzero(mask) == 0:
        return np.inf

    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask])**2)))

def fit_linear(x, a, b):
    return a + b*x

def fit_quadratic(x, a, b, c):
    return a + b*x + c*x**2

def fit_cubic(x, a, b, c, d):
    return a + b*x + c*x**2 + d*x**3

def fit_quartic(x, a, b, c, d, e):
    return a + b*x + c*x**2 + d*x**3 + e*x**4

def format_fit_equation(name, popt):
    if name == "linear":
        a, b = popt
        return rf"$f(x)={a:.3g}+{b:.3g}x$"

    if name == "quadratic":
        a, b, c = popt
        return rf"$f(x)={a:.3g}+{b:.3g}x+{c:.3g}x^2$"

    if name == "cubic":
        a, b, c, d = popt
        return rf"$f(x)={a:.3g}+{b:.3g}x+{c:.3g}x^2+{d:.3g}x^3$"

    if name == "quartic":
        a, b, c, d, e = popt
        return rf"$f(x)={a:.3g}+{b:.3g}x+{c:.3g}x^2+{d:.3g}x^3+{e:.3g}x^4$"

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

    for G in G_LIST:
        data, csv_path = load_pressure_dataset(mesh_quality, G)

        if data is None:
            print(f"No valid P=0 data: mesh={mesh_quality}, G={G} -> {csv_path}")
            continue

        R, Pcorr, Vb = data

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

        rho = 1.156 #kg/m^3
        g = -9.81*G

        y = ((Pcorr) / (rho*Lt*g)) * (Lt/Rt)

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
# Find best fit
# ----------------------------
all_x = np.asarray(all_x, dtype=float)
all_y = np.asarray(all_y, dtype=float)

fit_mask = (
    np.isfinite(all_x)
    & np.isfinite(all_y)
)

x_data = all_x[fit_mask]
y_data = all_y[fit_mask]

if len(x_data) < 4:
    raise RuntimeError("Not enough valid data points for fitting.")

fit_specs = [
    {
        "name": "linear",
        "func": fit_linear,
        "p0": (0.0, 1.0),
    },
    {
        "name": "quadratic",
        "func": fit_quadratic,
        "p0": (0.0, 1.0, 1.0),
    },
    {
        "name": "cubic",
        "func": fit_cubic,
        "p0": (0.0, 1.0, 1.0, 1.0),
    },
    {
        "name": "quartic",
        "func": fit_quartic,
        "p0": (0.0, 1.0, 1.0, 1.0, 1.0),
    },
]

results = []

print("\nFit results")
print("=" * 80)

for spec in fit_specs:
    try:
        popt, pcov = curve_fit(
            spec["func"],
            x_data,
            y_data,
            p0=spec["p0"],
            maxfev=50000,
        )

        y_pred = spec["func"](x_data, *popt)
        err = rmse(y_data, y_pred)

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
    raise RuntimeError("All fits failed.")

results = sorted(results, key=lambda d: d["rmse"])
best = results[0]

print("=" * 80)
print(f"Best fit: {best['name']}    RMSE = {best['rmse']:.6g}")
print(f"Params: {best['popt']}")

xfit = np.linspace(np.nanmin(x_data), np.nanmax(x_data), 800)
yfit = best["func"](xfit, *best["popt"])

ax.plot(
    xfit,
    yfit,
    color="C3",
    linestyle="--",
    linewidth=2.2,
    label=f"Best fit: {best['name']}",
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
ax.set_xlabel(r"Relative volume $V_b/V_t$ [-]")
ax.set_ylabel(r"Pressure correction $\left(P / \rho g L\right) \cdot \left(R_t/L_t \right)$ [-]")
ax.set_xlim(0, 0.8)
ax.set_ylim(0, 0.0005)
ax.grid(True)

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

# textboxes
run_text = (f"run {RUN}, P={P_FIXED}")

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
    f"Best fit: {best['name']}\n"
    + format_fit_equation(best["name"], best["popt"])
    + f"\nRMSE = {best['rmse']:.3g}"
)

ax.text(
    0.14,
    0.04,
    fit_text,
    transform=ax.transAxes,
    fontsize=8.0,
    verticalalignment="bottom",
    horizontalalignment="left",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        edgecolor="black",
        alpha=0.9,
    ),
)

plt.tight_layout()
plt.savefig('/mnt/c/Users/Kristoffer/Pictures/paper2/pressure_correction.png')
plt.show()