#!/usr/bin/env python3
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

# ============================================================
# Conductance fit comparison
# Fits and RMSE are done in log(y)-space.
# All candidate functions are fitted and printed.
# Only the best fit is plotted.
# ============================================================

RUN = "P18"
G_FIXED = 0
P_LIST = [-25, 25, -50, 50]

MESH_LIST = [
    "pill2normal25_quart",
    "pill2short25_quart",
    "pill2normal40_quart",
    "pill2short40_quart",
    "pill2normal50_quart",
]

mesh_labels = {
    "pill2normal25_quart": "$25µm,\, 200µm$",
    "pill2short25_quart": "$25µm,\, 100µm$",
    "pill2normal40_quart": "$40µm,\, 200µm$",
    "pill2short40_quart": "$40µm,\, 100µm$",
    "pill2normal50_quart": "$50µm,\, 200µm$",
}

mesh_styles = {
    "pill2normal25_quart": dict(color="C1"),
    "pill2normal40_quart": dict(color="C2"),
    "pill2normal50_quart": dict(color="C0"),
    "pill2short25_quart": dict(color="C5"),
    "pill2short40_quart": dict(color="C6"),
}

p_markers = {
    0:    "o",
    -50:  "s",
    -25:  "^",
    25:   "v",
    50:   "D",
}

MODEL_COLOR = "C3"
MODEL_ALPHA = 0.8
MODEL_LW = 2.0

N_FIT = 1
XCUT = 0.96
muw = 4.656e-4

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()


def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"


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
    summary_path = (
        MESH_BASE_DIR / mesh_quality / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {summary_path}")

    out = {}

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                r_key = int(round(float(row["R_um"])))
                L_um = float(row["bubble_length_um"])
                Rc_um = float(row["curvature_radius_um"])
                #print(f"loaded curvature radius {Rc_um} for bubble {r_key}")
            except Exception:
                continue

            try:
                Aw_um2 = float(row["cross_section_area_z0"]) * 4.0 * 1e12
            except Exception:
                try:
                    Aw_um2 = float(row["wetting_area_z0"]) * 4.0 * 1e12
                except Exception:
                    Aw_um2 = float(row["wetting_area_zmid"]) * 1e12

            out[r_key] = {
                "bubble_length_um": L_um,
                "curvature_radius_um": Rc_um,
                "wetting_area_um2": Aw_um2,
            }

    if not out:
        raise RuntimeError(f"No valid mesh summary data found in: {summary_path}")

    return out


def load_dataset(mesh_quality: str, G: int, P: int = 0):
    csv_path = (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r, ub, vb, qw, c = [], [], [], [], []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue

            try:
                gf = float(row.get("gForce", G))
                dpf = float(row.get("drivingPressure", P))
                if abs(gf - G) > 1e-9 or abs(dpf - P) > 1e-9:
                    continue
            except Exception:
                continue

            try:
                r_val = float(row["radius_um"])
                ub_val = float(row["bubbleVelocity"])
                c_val = float(row["conductance"])
                qw_val = float(row["waterFlux"])
            except Exception:
                continue

            try:
                vb_val = float(row["bubbleVolume"]) * (1e6) ** 3
            except Exception:
                vb_val = (4.0 / 3.0) * np.pi * r_val**3

            if not np.isfinite(r_val) or not np.isfinite(ub_val) or not np.isfinite(c_val):
                continue

            r.append(r_val)
            ub.append(ub_val)
            vb.append(vb_val)
            qw.append(qw_val)
            c.append(c_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)

    return (
        np.asarray(r, dtype=float)[order],
        np.asarray(ub, dtype=float)[order],
        np.asarray(vb, dtype=float)[order],
        np.asarray(qw, dtype=float)[order],
        np.asarray(c, dtype=float)[order],
    ), csv_path


def occupied_fraction_from_summary(R_um, summary_lookup, throat_xy_um):
    R_um = np.asarray(R_um, dtype=float)
    x = np.full_like(R_um, np.nan, dtype=float)

    Rt = throat_xy_um

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Lb = row["bubble_length_um"]
        x[i] = 0.5 * Lb / Rt

    return x


def throat_conductance(P_pa, Aw_um, throat_xy_um, throat_length_um):
    throat_length = throat_length_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6
    delta_m = throat_xy_m * 0.01
    At = (2.0 * throat_xy_m) ** 2 #- (2 * throat_xy_m * delta_m - delta_m**2)

    gij = (0.5623 * At**2) / (16.0 * throat_length * muw)
    return gij


def rmse_log(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
        & (y_true > 0.0)
        & (y_pred > 0.0)
    )

    if np.count_nonzero(mask) == 0:
        return np.inf

    return float(np.sqrt(np.mean((np.log(y_true[mask]) - np.log(y_pred[mask])) ** 2)))


# ============================================================
# Fit functions
# ============================================================

def fit_stretched_exp_tail(x, xc, lam, n):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x - xc, 0.0)
    return np.exp(-((z / lam) ** n))

def fit_curved_power_tail(x, xc, n, q):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    z = np.maximum(x_safe / xc - 1.0, 0.0)
    return np.exp(-n * np.log1p(z) ** q)

def fit_rational_tail(x, xc, A, n):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / xc - 1.0, 0.0)
    return 1.0 / (1.0 + A * z) ** n

def fit_linear(x, A, B):
    return A + B * np.asarray(x, dtype=float)

def fit_quadratic(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B*x + C*x**2

def fit_power_law(x, A, n):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return A * x**n

def fit_exponential(x, A, B):
    x = np.asarray(x, dtype=float)
    return A * np.exp(B*x)

def fit_exp_offset(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B * np.exp(C*x)

def fit_inverse(x, A, B):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return A + B/x

def fit_inverse_power(x, A, B, n):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return A + B/(x**n)

def fit_logarithm(x, A, B):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return A + B*np.log(x)

def fit_hyperbola_shifted(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B/(x + C)

def fit_u_shape(x, ymin, A, xc, n):
    x = np.asarray(x, dtype=float)
    return ymin + A*np.abs(x - xc)**n

def fit_exp_tail_amp(x, y0, A, xc, lam, n):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x - xc, 0.0)
    lam = np.maximum(lam, 1e-12)
    return y0 + A * np.exp(-((z / lam) ** n))

def fit_rational_tail_offset(x, y0, xc, A, n):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / xc - 1.0, 0.0)
    return y0 + 1.0 / (1.0 + A * z) ** n

def fit_logistic_decay(x, ymin, ymax, xc, w):
    x = np.asarray(x, dtype=float)
    w = np.maximum(w, 1e-12)
    return ymin + (ymax - ymin) / (1.0 + np.exp((x - xc) / w))

def fit_broken_power_offset(x, y0, xc, A, n):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / xc - 1.0, 0.0)
    return y0 + A * (1.0 + z) ** (-n)

def fit_smooth_broken_power(x, A, xc, p, q, s):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    s = np.maximum(s, 1e-12)
    return A * x**p * (1.0 + (x / xc)**s)**((q - p) / s)

def fit_smooth_3_to_half(x, A, xc, s):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    p = 3.0
    q = 0.5
    return A * x**p * (1.0 + (x / xc)**s)**((q - p) / s)

def make_log_fit_func(func):
    def wrapped(x, *params):
        y = func(x, *params)
        y_safe = np.maximum(y, 1e-300)
        return np.log(y_safe)
    return wrapped

def format_fit_equation(name, popt):
    if name == "linear":
        A, B = popt
        return rf"$f(x)={A:.2g}+{B:.2g}x$"

    if name == "quadratic":
        A, B, C = popt
        return rf"$f(x)={A:.2g}+{B:.2g}x+{C:.2g}x^2$"

    if name == "power law":
        A, n = popt
        return rf"$f(x)={A:.2g}x^{{{n:.2g}}}$"

    if name == "exponential":
        A, B = popt
        return rf"$f(x)={A:.2g}\exp({B:.2g}x)$"

    if name == "exponential offset":
        A, B, C = popt
        return rf"$f(x)={A:.2g}+{B:.2g}\exp({C:.2g}x)$"

    if name == "inverse":
        A, B = popt
        return rf"$f(x)={A:.2g}+{B:.2g}/x$"

    if name == "inverse power":
        A, B, n = popt
        return rf"$f(x)={A:.2g}+{B:.2g}/x^{{{n:.2g}}}$"

    if name == "logarithm":
        A, B = popt
        return rf"$f(x)={A:.2g}+{B:.2g}\log(x)$"

    if name == "hyperbola shifted":
        A, B, C = popt
        return rf"$f(x)={A:.2g}+{B:.2g}/(x+{C:.2g})$"

    if name == "u-shape":
        ymin, A, xc, n = popt
        return rf"$f(x)={ymin:.2g}+{A:.2g}|x-{xc:.2g}|^{{{n:.2g}}}$"

    if name == "stretched exponential":
        xc, lam, n = popt
        return (
            r"$f(x)=\exp[-((x-x_c)/\lambda)^n]$"
            "\n"
            rf"$x_c={xc:.2g}$, $\lambda={lam:.2g}$, $n={n:.2g}$"
        )

    if name == "curved power":
        xc, n, q = popt
        return (
            r"$f(x)=\exp[-n\log(1+(x/x_c-1))^q]$"
            "\n"
            rf"$x_c={xc:.2g}$, $n={n:.2g}$, $q={q:.2g}$"
        )

    if name == "rational tail":
        xc, A, n = popt
        return (
            r"$f(x)=[1+A(x/x_c-1)]^{-n}$"
            "\n"
            rf"$x_c={xc:.2g}$, $A={A:.2g}$, $n={n:.2g}$"
        )

    if name == "rational tail offset":
        y0, xc, A, n = popt
        return (
            r"$f(x)=y_0+[1+A(x/x_c-1)]^{-n}$"
            "\n"
            rf"$y_0={y0:.2g}$, $x_c={xc:.2g}$, "
            rf"$A={A:.2g}$, $n={n:.2g}$"
        )

    if name == "logistic decay":
        ymin, ymax, xc, w = popt
        return (
            r"$f(x)=y_{\min}+\frac{y_{\max}-y_{\min}}{1+\exp((x-x_c)/w)}$"
            "\n"
            rf"$y_{{\min}}={ymin:.2g}$, $y_{{\max}}={ymax:.2g}$"
            "\n"
            rf"$x_c={xc:.2g}$, $w={w:.2g}$"
        )

    if name == "smooth broken power":
        A, xc, p, q, s = popt
        return (
            r"$f(x)=Ax^p(1+(x/x_c)^s)^{(q-p)/s}$"
            "\n"
            rf"$A={A:.4g}$, $x_c={xc:.4g}$"
            "\n"
            rf"$p={p:.4g}$, $q={q:.4g}$, $s={s:.4g}$"
        )

    if name == "broken power offset":
        y0, xc, A, n = popt
        return (
            r"$f(x)=y_0+A(1+(x/x_c-1))^{-n}$"
            "\n"
            rf"$y_0={y0:.2g}$, $x_c={xc:.2g}$, "
            rf"$A={A:.2g}$, $n={n:.2g}$"
        )
        

    return f"{name}\nparams = {np.array2string(popt, precision=4)}"


# ============================================================
# Load and plot data
# ============================================================

fig, ax = plt.subplots(figsize=(6, 5))

plotted_meshes = set()
plotted_pressures = set()
all_x = []
all_y = []
export_rows = []

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Lt = throat_L_um_for_mesh(mesh_q)
    Rt = throat_xy_um

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
            continue

        R_um, Ub, Vb, Qw, C = data

        x = occupied_fraction_from_summary(R_um, summary_lookup, throat_xy_um)

        Aw = np.array([
            summary_lookup[int(round(float(r)))]["wetting_area_um2"]
            for r in R_um
        ], dtype=float)

        Ra = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        Ca = np.array([
            throat_conductance(P, aw, throat_xy_um=throat_xy_um, throat_length_um=Lt)
            for aw in Aw
        ], dtype=float)
        print("Ca: ", Ca)

        #y = np.abs(C / Ca) * (Ra / (0.5 * Lb))**(3) 

        d = Rt * 0.01
        At = (2.0 * Rt)**2
        Uw = Qw / At  # superficial water velocity
        y = np.abs(C / Ca) * (Ra / (0.5 * Lb))**(1) * (Rt/Lt)**(1/3)

        #y = np.abs(C / Ca) * (Ra / (0.5*Lb))**3 * (d / Ra)**(1/3)   # FARILY GOOD

        all_x.extend(x.tolist())
        all_y.extend(y.tolist())

        ax.scatter(
            x,
            y,
            s=60,
            marker=p_markers.get(P),
            linestyle="None",
            facecolors="none",
            edgecolors=mesh_styles[mesh_q]["color"],
            linewidths=2.0,
            **mesh_styles[mesh_q],
        )

        plotted_meshes.add(mesh_q)
        plotted_pressures.add(P)

        for i in range(len(R_um)):
            export_rows.append({
                "mesh_quality": mesh_q,
                "throat_radius_um": Rt,
                "throat_area_um2": At,
                "throat_length_um": Lt,
                "bubble_radius_um": R_um[i],
                "bubble_velocity": Ub[i],
                "bubbe_volume_um3": Vb[i],
                "wetting_flux_m3s": Qw[i],
                "throat_conductance": C[i],
                "water_velocity_avg_ms": Uw[i],
                "film_thickness_um": d,
                "xvalues": x[i],
                "yvalues": y[i],
                "throat_conductance_analytical": Ca[i],
                "bubble_length_um": Lb[i],
                "curvature_radius_um": Ra[i],
                "wetting_area_um2": Aw[i],
            })

all_x = np.asarray(all_x, dtype=float)
all_y = np.asarray(all_y, dtype=float)

fit_mask = (
    np.isfinite(all_x)
    & np.isfinite(all_y)
    & (all_x > XCUT)
    & (all_y > 0.0)
)

x_data = all_x[fit_mask]
y_data = all_y[fit_mask]
log_y_data = np.log(y_data)

if len(x_data) < 4:
    raise RuntimeError("Not enough valid data points for fitting.")

# ============================================================
# Fit all functions in log-space
# ============================================================

fit_specs = [
    {
        "name": "linear",
        "func": fit_linear,
        "p0": (1.0, -1.0),
        "bounds": ([-1e6, -1e6], [1e6, 1e6]),
    },
    {
        "name": "quadratic",
        "func": fit_quadratic,
        "p0": (1.0, -1.0, 0.0),
        "bounds": ([-1e6, -1e6, -1e6], [1e6, 1e6, 1e6]),
    },
    {
        "name": "power law",
        "func": fit_power_law,
        "p0": (1.0, -1.0),
        "bounds": ([1e-12, -20.0], [1e6, 20.0]),
    },
    {
        "name": "exponential",
        "func": fit_exponential,
        "p0": (1.0, -1.0),
        "bounds": ([1e-12, -50.0], [1e6, 50.0]),
    },
    {
        "name": "exponential offset",
        "func": fit_exp_offset,
        "p0": (0.0, 1.0, -1.0),
        "bounds": ([-1e6, -1e6, -50.0], [1e6, 1e6, 50.0]),
    },
    {
        "name": "inverse",
        "func": fit_inverse,
        "p0": (0.0, 1.0),
        "bounds": ([-1e6, -1e6], [1e6, 1e6]),
    },
    {
        "name": "inverse power",
        "func": fit_inverse_power,
        "p0": (0.0, 1.0, 1.0),
        "bounds": ([-1e6, -1e6, 0.1], [1e6, 1e6, 20.0]),
    },
    {
        "name": "logarithm",
        "func": fit_logarithm,
        "p0": (1.0, -1.0),
        "bounds": ([-1e6, -1e6], [1e6, 1e6]),
    },
    {
        "name": "hyperbola shifted",
        "func": fit_hyperbola_shifted,
        "p0": (0.0, 1.0, 1.0),
        "bounds": ([-1e6, -1e6, -0.8], [1e6, 1e6, 20.0]),
    },
    {
        "name": "u-shape",
        "func": fit_u_shape,
        "p0": (0.1, 1.0, 1.3, 2.0),
        "bounds": ([1e-12, 0.0, 0.0, 0.2], [1e6, 1e6, 10.0, 10.0]),
    },
    {
        "name": "stretched exponential",
        "func": fit_stretched_exp_tail,
        "p0": (0.9, 0.5, 2.0),
        "bounds": ([0.2, 0.02, 0.2], [2.0, 10.0, 10.0]),
    },
    {
        "name": "curved power",
        "func": fit_curved_power_tail,
        "p0": (0.9, 3.0, 0.8),
        "bounds": ([0.2, 0.2, 0.2], [2.0, 30.0, 5.0]),
    },
    {
        "name": "rational tail",
        "func": fit_rational_tail,
        "p0": (0.9, 2.0, 2.0),
        "bounds": ([0.2, 0.0, 0.2], [2.0, 50.0, 30.0]),
    },
    {
        "name": "rational tail offset",
        "func": fit_rational_tail_offset,
        "p0": (0.01, 1.0, 2.0, 2.0),
        "bounds": ([1e-12, 0.2, 0.0, 0.2], [1e6, 3.0, 100.0, 50.0]),
    },
    {
        "name": "logistic decay",
        "func": fit_logistic_decay,
        "p0": (0.01, 1.0, 1.2, 0.2),
        "bounds": ([1e-12, 1e-12, 0.2, 1e-3], [1e6, 1e6, 3.0, 5.0]),
    },
    {
        "name": "broken power offset",
        "func": fit_broken_power_offset,
        "p0": (0.01, 1.0, 1.0, 2.0),
        "bounds": ([1e-12, 0.2, 1e-12, 0.1], [1e6, 3.0, 1e6, 50.0]),
    },
    {
        "name": "smooth broken power",
        "func": fit_smooth_broken_power,
        "p0": (10.0, 1.0, 3.0, 0.5, 4.0),
        "bounds": ([1e-12, 0.2, 1.0, -2.0, 0.2],
                [1e8,   3.0, 6.0, 2.0, 50.0]),
    },
    {
        "name": "smooth 3->1/2",
        "func": fit_smooth_3_to_half,
        "p0": (10.0, 1.0, 4.0),
        "bounds": ([1e-12, 0.2, 0.2],
                [1e8,   3.0, 50.0]),
    },
]

results = []

#print("\nLog-space fit results")
#print("=" * 110)

for spec in fit_specs:
    try:
        log_func = make_log_fit_func(spec["func"])

        popt, pcov = curve_fit(
            log_func,
            x_data,
            log_y_data,
            p0=spec["p0"],
            bounds=spec["bounds"],
            maxfev=50000,
        )

        y_pred = spec["func"](x_data, *popt)
        err_log = rmse_log(y_data, y_pred)

        results.append({
            "name": spec["name"],
            "func": spec["func"],
            "popt": popt,
            "rmse_log": err_log,
        })

        print(f"{spec['name']:24s} log-RMSE = {err_log:.6g}    params = {popt}")

    except Exception as e:
        print(f"{spec['name']:24s} FAILED: {e}")

if not results:
    raise RuntimeError("All fits failed.")

results = sorted(results, key=lambda d: d["rmse_log"])
best = results[0]

print("=====================")
print(f"Best fit: {best['name']}    log-RMSE = {best['rmse_log']:.6g}, params: {best['popt']}")

# ============================================================
# Plot only the best fit
# ============================================================

xfit = np.linspace(np.min(all_x[all_x > 0.0]), np.max(all_x), 800)
yfit = best["func"](xfit, *best["popt"])
ymodel = np.where(xfit < XCUT, np.nan, yfit)

ax.plot(
    xfit,
    ymodel,
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    label=f"Fit {best['name']}",
    alpha=MODEL_ALPHA
)

ax.axvline(
    XCUT,
    color="k",
    linestyle=":",
    linewidth=1.5,
    label=rf"$x_c={XCUT:.3f}$",
)
# ============================================================
# Formatting
# ============================================================

ax.set_title(f"Relative throat conductance")
ax.set_xlabel(r"Relative bubble length $0.5\,L_b/R_t$ [-]")
if N_FIT == 3:
    ax.set_ylabel( r"Relative conductance $\left(C/C_a\right)\left(R_c / (0.5\, L_b)^3\right) \left((R_t/L_t)^{1/3} \right)$ [-]" )
elif N_FIT == 1:
    ax.set_ylabel( r"Relative conductance $\left(C/C_a\right) \left(R_c / 0.5\, L_b\right) \left((R_t/L_t)^{1/3} \right)$ [-]" )
ax.grid(True)
ax.set_yscale("log")
ax.set_ylim(5e-3, 1)
ax.set_xlim(0, 2.5)
# ax.set_xscale("log")


def unique_by_label(handles):
    out = {}
    for h in handles:
        label = h.get_label()
        if label not in out:
            out[label] = h
    return list(out.values())

# pressure and throat handles
mesh_handles = []
for k in MESH_LIST:
    if k not in plotted_meshes:
        continue

    Lt = throat_L_um_for_mesh(k)
    Rt = throat_xy_um_for_mesh(k)

    mesh_handles.append(
        Line2D(
            [0], [0],
            color=mesh_styles[k]["color"],
            linestyle="None",
            marker="o",
            markersize=7,
            label=rf"${Lt:.0f}\qquad {Rt:.0f}$",
        )
    )

p_handles = [
    Line2D(
        [0], [0],
        color="k",
        linestyle="None",
        marker=p_markers.get(p, "o"),
        markersize=7,
        label=f"{p}Pa",
    )
    for p in P_LIST
    if p in plotted_pressures
]

# pressure and throat handles
mesh_bbox = (0.98, 0.98)
p_bbox = (0.98, 0.60)
l_bbox = (0.52, 0.98)

mesh_legend = ax.legend(
    handles=mesh_handles,
    title=(
        #"Throat geometry\n"
        r"$\quad L_t\,[\mu\mathrm{m}]\quad R_t\,[\mu\mathrm{m}]$"
    ),
    loc="upper right",
    bbox_to_anchor=mesh_bbox,
    borderaxespad=0.0,
    fontsize=10,
    title_fontsize=10,
)

mesh_legend._legend_box.align = "left"
ax.add_artist(mesh_legend)

p_legend = ax.legend(
    handles=p_handles,
    title="Pressure",
    loc="upper right",
    bbox_to_anchor=p_bbox,
    borderaxespad=0.0,
    fontsize=10,
    title_fontsize=10,
)

p_legend._legend_box.align = "left"
ax.add_artist(p_legend)

# fit legends
fit_handles = [
    Line2D(
        [0], [0],
        color="k",
        linestyle=":",
        linewidth=1.5,
        label=rf"$x_c={XCUT}$",
    ),
    Line2D(
        [0], [0],
        color=MODEL_COLOR,
        linestyle="--",
        linewidth=MODEL_LW,
        label=f"Model fit",
        alpha=MODEL_ALPHA
    ),
]

lines_legend = ax.legend(
    handles= fit_handles,
    #title="Model fits",
    loc="upper center",
    bbox_to_anchor=l_bbox,
    borderaxespad=0.0,
    fontsize=10
)

ax.add_artist(lines_legend)

# textboxes
fit_text = (
    f"High branch, $x > x_c$\n" +
    format_fit_equation(best["name"], best["popt"]) +
    f"\nlog-RMSE = {best['rmse_log']:.2g}"
)

ax.text(
    0.03,
    0.03,
    fit_text,
    transform=ax.transAxes,
    fontsize=10.0,
    verticalalignment="bottom",
    horizontalalignment="left",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        edgecolor="black",
        alpha=0.9,
    ),
)

ca_text = (
    r"$C_a=\frac{0.5623 A_t^2}{16\mu_w L_t}$"
)

ax.text(
    0.03,
    0.34,
    ca_text,
    transform=ax.transAxes,
    fontsize=10.0,
    verticalalignment="top",
    horizontalalignment="left",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        edgecolor="black",
        alpha=0.9,
    ),
)

run_text = (f"run {RUN}")

ax.text(
    0.96,
    0.01,
    run_text,
    transform=ax.transAxes,
    fontsize=10.0,
    verticalalignment="bottom",
    horizontalalignment="right",
)

out_path = SCRIPT_DIR / "export.csv"

with open(out_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
                "mesh_quality",
                "throat_radius_um",
                "throat_area_um2",
                "throat_length_um",
                "bubble_radius_um",
                "bubble_velocity",
                "bubbe_volume_um3",
                "wetting_flux_m3s",
                "throat_conductance",
                "water_velocity_avg_ms",
                "film_thickness_um",
                "xvalues",
                "yvalues",
                "throat_conductance_analytical",
                "bubble_length_um",
                "curvature_radius_um",
                "wetting_area_um2",
        ]
    )
    writer.writeheader()
    writer.writerows(export_rows)

print(f"Exported data to: {out_path}")

plt.tight_layout()
plt.savefig('/mnt/c/Users/Kristoffer/Pictures/paper2/model_conductance_logfit.png', dpi=300)
plt.show()