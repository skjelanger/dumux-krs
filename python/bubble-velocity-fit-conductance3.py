#!/usr/bin/env python3
import csv
from pathlib import Path
from itertools import product
from fractions import Fraction

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit


RUN = "P16"
G_FIXED = 0
P_LIST = [50]

MESH_LIST = [
    "pill2normal25_quart",
    "pill2normal40_quart",
    "pill2normal50_quart",
]

THROAT_Z_UM = 200.0
muw = 4.656e-4

X_MIN_FIT = 0.0
MAXFEV = 50000

# ============================================================
# Search powers
#
# y_scaled = |C/Ca| * (Ra/(0.5Lb))^n * (Rt/200)^m
# ============================================================

N_POWERS = [
    Fraction(-3, 1), Fraction(-2, 1), Fraction(-1, 1),
    Fraction(0, 1),
    Fraction(1, 3), Fraction(1, 2), Fraction(2, 3),
    Fraction(1, 1), Fraction(2, 1), Fraction(3, 1),
]

M_POWERS = [
    Fraction(-3, 1), Fraction(-2, 1), Fraction(-1, 1),
    Fraction(0, 1),
    Fraction(1, 3), Fraction(1, 2), Fraction(2, 3),
    Fraction(1, 1), Fraction(2, 1), Fraction(3, 1),
]

mesh_labels = {
    "pill2normal25_quart": "25µm",
    "pill2normal40_quart": "40µm",
    "pill2normal50_quart": "50µm",
}

mesh_q_markers = {
    "pill2normal25_quart": "o",
    "pill2normal40_quart": "o",
    "pill2normal50_quart": "o",
}

mesh_styles = {
    "pill2normal25_quart": dict(color="C1"),
    "pill2normal40_quart": dict(color="C2"),
    "pill2normal50_quart": dict(color="C0"),
}

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()


def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pill2normal25_quart" in mesh_quality:
        return 25.0
    elif "pill2normal40_quart" in mesh_quality:
        return 40.0
    elif "pill2normal50_quart" in mesh_quality:
        return 50.0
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

                if abs(gf - G) > 1e-9:
                    continue
                if abs(dpf - P) > 1e-9:
                    continue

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
    At = (2.0 * throat_xy_m) ** 2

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

def fit_asinh_turnon(x, y0, A, B):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x - 1.0, 0.0)
    return y0 + A * np.arcsinh(B * z)

def fit_smooth_3_to_half(x, A, xc, s):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    p = 3.0
    q = 0.5
    return A * x**p * (1.0 + (x / xc)**s)**((q - p) / s)

def fit_smooth_broken_power(x, A, xc, p, q, s):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    s = np.maximum(s, 1e-12)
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
        return rf"$f(x)={A:.4g}+{B:.4g}x$"

    if name == "quadratic":
        A, B, C = popt
        return rf"$f(x)={A:.4g}+{B:.4g}x+{C:.4g}x^2$"

    if name == "power law":
        A, n = popt
        return rf"$f(x)={A:.4g}x^{{{n:.4g}}}$"

    if name == "exponential":
        A, B = popt
        return rf"$f(x)={A:.4g}\exp({B:.4g}x)$"

    if name == "exponential offset":
        A, B, C = popt
        return rf"$f(x)={A:.4g}+{B:.4g}\exp({C:.4g}x)$"

    if name == "inverse":
        A, B = popt
        return rf"$f(x)={A:.4g}+{B:.4g}/x$"

    if name == "inverse power":
        A, B, n = popt
        return rf"$f(x)={A:.4g}+{B:.4g}/x^{{{n:.4g}}}$"

    if name == "logarithm":
        A, B = popt
        return rf"$f(x)={A:.4g}+{B:.4g}\log(x)$"

    if name == "hyperbola shifted":
        A, B, C = popt
        return rf"$f(x)={A:.4g}+{B:.4g}/(x+{C:.4g})$"

    if name == "u-shape":
        ymin, A, xc, n = popt
        return rf"$f(x)={ymin:.4g}+{A:.4g}|x-{xc:.4g}|^{{{n:.4g}}}$"

    if name == "asinh turnon":
        y0, A, B = popt
        return (
            r"$f(x)=y_0+A\sinh^{-1}(B(x-1)_+)$"
            "\n"
            rf"$y_0={y0:.4g}$, $A={A:.4g}$, $B={B:.4g}$"
        )
        
    if name == "stretched exponential":
        xc, lam, n = popt
        return (
            r"$f(x)=\exp[-((x-x_c)_+/\lambda)^n]$"
            "\n"
            rf"$x_c={xc:.4g}$, $\lambda={lam:.4g}$, $n={n:.4g}$"
        )

    if name == "curved power":
        xc, n, q = popt
        return (
            r"$f(x)=\exp[-n\log(1+(x/x_c-1)_+)^q]$"
            "\n"
            rf"$x_c={xc:.4g}$, $n={n:.4g}$, $q={q:.4g}$"
        )

    if name == "rational tail":
        xc, A, n = popt
        return (
            r"$f(x)=[1+A(x/x_c-1)_+]^{-n}$"
            "\n"
            rf"$x_c={xc:.4g}$, $A={A:.4g}$, $n={n:.4g}$"
        )

    if name == "rational tail offset":
        y0, xc, A, n = popt
        return (
            r"$f(x)=y_0+[1+A(x/x_c-1)_+]^{-n}$"
            "\n"
            rf"$y_0={y0:.4g}$, $x_c={xc:.4g}$, "
            rf"$A={A:.4g}$, $n={n:.4g}$"
        )

    if name == "logistic decay":
        ymin, ymax, xc, w = popt
        return (
            r"$f(x)=y_{\min}+\frac{y_{\max}-y_{\min}}{1+\exp((x-x_c)/w)}$"
            "\n"
            rf"$y_{{\min}}={ymin:.4g}$, $y_{{\max}}={ymax:.4g}$"
            "\n"
            rf"$x_c={xc:.4g}$, $w={w:.4g}$"
        )

    if name == "broken power offset":
        y0, xc, A, n = popt
        return (
            r"$f(x)=y_0+A(1+(x/x_c-1)_+)^{-n}$"
            "\n"
            rf"$y_0={y0:.4g}$, $x_c={xc:.4g}$, "
            rf"$A={A:.4g}$, $n={n:.4g}$"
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
        
    return f"{name}\nparams = {np.array2string(popt, precision=4)}"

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
        "name": "asinh turnon",
        "func": fit_asinh_turnon,
        "p0": (1.0, 1000.0, 10.0),
        "bounds": ([1e-12, 1e-12, 1e-12], [1e6, 1e6, 1e6]),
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


def fit_best_function(x_data, y_data):
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)

    mask = (
        np.isfinite(x_data)
        & np.isfinite(y_data)
        & (x_data > X_MIN_FIT)
        & (y_data > 0.0)
    )

    x_data = x_data[mask]
    y_data = y_data[mask]

    if len(x_data) < 4:
        return None

    log_y_data = np.log(y_data)
    results = []

    for spec in fit_specs:
        try:
            log_func = make_log_fit_func(spec["func"])

            popt, _ = curve_fit(
                log_func,
                x_data,
                log_y_data,
                p0=spec["p0"],
                bounds=spec["bounds"],
                maxfev=MAXFEV,
            )

            y_pred = spec["func"](x_data, *popt)
            err_log = rmse_log(y_data, y_pred)

            results.append({
                "name": spec["name"],
                "func": spec["func"],
                "popt": popt,
                "rmse_log": err_log,
            })

        except Exception:
            pass

    if not results:
        return None

    return sorted(results, key=lambda d: d["rmse_log"])[0]


# ============================================================
# Load all raw data once
# ============================================================

rows = []
plotted_meshes = set()

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Rt = throat_xy_um
    At = (2*Rt)**2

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
        Ab = At - Aw

        Ra = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        Ca = np.array([
            throat_conductance(
                P,
                aw,
                throat_xy_um=throat_xy_um,
                throat_length_um=THROAT_Z_UM,
            )
            for aw in Aw
        ], dtype=float)

        half_Lb = 0.5 * Lb
        base_y = np.abs(C / Ca)

        rows.append({
            "mesh_q": mesh_q,
            "P": P,
            "x": x,
            "base_y": base_y,
            "R": R_um,
            "Ra": Ra,
            "Lb": Lb,
            "half_Lb": half_Lb,
            "Rt": np.full_like(R_um, Rt, dtype=float),
            "Aw": Aw,
            "Ab": Ab,
            "At": At,
            "Ca": Ca,
            "C": C,
        })

        plotted_meshes.add(mesh_q)

if not rows:
    raise RuntimeError("No data loaded.")


# ============================================================
# Scaling search
# ============================================================

def frac_str(v):
    if isinstance(v, Fraction):
        return str(v)
    return f"{v:g}"


def scaling_label(n_frac, m_frac):
    n = frac_str(n_frac)
    m = frac_str(m_frac)
    return rf"$|C/C_a|(R_a/(0.5L_b))^{{{n}}}(R_t/200)^{{{m}}}$"


def compute_scaled_y_for_rows(rows, n_frac, m_frac):
    n = float(n_frac)
    m = float(m_frac)

    all_x = []
    all_y = []
    per_row_plot = []

    for row in rows:
        x = np.asarray(row["x"], dtype=float)
        base_y = np.asarray(row["base_y"], dtype=float)

        Ra_over_halfLb = row["Ra"] / row["half_Lb"]
        Rt_over_Lt = row["Rt"] / THROAT_Z_UM
    
        y = base_y * (Ra_over_halfLb ** n) * (Rt_over_Lt ** m)

        mask = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x > X_MIN_FIT)
            & (y > 0.0)
        )

        all_x.extend(x[mask].tolist())
        all_y.extend(y[mask].tolist())

        per_row_plot.append({
            "mesh_q": row["mesh_q"],
            "P": row["P"],
            "x": x,
            "y": y,
        })

    return np.asarray(all_x), np.asarray(all_y), per_row_plot


search_results = []

total = len(N_POWERS) * len(M_POWERS)
count = 0

print(f"Testing {total} scalings...")
print(
    "Form: y_scaled = |C/Ca| * (Ra/(0.5Lb))^n * (Rt/200)^m"
)

for n_frac, m_frac in product(N_POWERS, M_POWERS):
    count += 1

    x_data, y_data, per_row_plot = compute_scaled_y_for_rows(rows, n_frac, m_frac)

    if len(x_data) < 4:
        continue

    best_fit = fit_best_function(x_data, y_data)

    if best_fit is None:
        continue

    search_results.append({
        "rmse_log": best_fit["rmse_log"],
        "n_frac": n_frac,
        "m_frac": m_frac,
        "n": float(n_frac),
        "m": float(m_frac),
        "label": scaling_label(n_frac, m_frac),
        "fit": best_fit,
        "x_data": x_data,
        "y_data": y_data,
        "per_row_plot": per_row_plot,
    })

    print(
        f"[{count:4d}/{total}] "
        f"n={str(n_frac):>5s}, m={str(m_frac):>5s}  "
        f"best={best_fit['name']:22s}  "
        f"log-RMSE={best_fit['rmse_log']:.6g}"
    )

search_results = sorted(search_results, key=lambda d: d["rmse_log"])

if not search_results:
    raise RuntimeError("No valid scaling candidates found.")

print("\nTop 30 scalings")
print("=" * 140)

for i, r in enumerate(search_results[:30], start=1):
    print(
        f"{i:2d}. RMSE={r['rmse_log']:.6g} | "
        f"n={str(r['n_frac']):>5s} | "
        f"m={str(r['m_frac']):>5s} | "
        f"fit={r['fit']['name']:22s} | "
        f"{r['label']}"
    )

best_case = search_results[0]
best = best_case["fit"]

print("\nBest overall")
print("=" * 140)
print(f"RMSE     : {best_case['rmse_log']:.6g}")
print(f"Fit      : {best['name']}")
print(f"n        : {best_case['n_frac']} = {best_case['n']:.8g}")
print(f"m        : {best_case['m_frac']} = {best_case['m']:.8g}")
print(f"Scaling  : {best_case['label']}")
print(f"Fit pars : {best['popt']}")


# ============================================================
# Plot best case
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5.5))

for drow in best_case["per_row_plot"]:
    mesh_q = drow["mesh_q"]
    x = np.asarray(drow["x"], dtype=float)
    y = np.asarray(drow["y"], dtype=float)

    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)

    ax.scatter(
        x[mask],
        y[mask],
        s=60,
        marker=mesh_q_markers.get(mesh_q, "o"),
        linestyle="None",
        edgecolors="k",
        linewidths=0.6,
        alpha=0.75,
        **mesh_styles[mesh_q],
    )

xfit = np.linspace(
    np.min(best_case["x_data"][best_case["x_data"] > 0.0]),
    np.max(best_case["x_data"]),
    1000,
)

yfit = best["func"](xfit, *best["popt"])
valid = np.isfinite(yfit) & (yfit > 0.0)

ax.plot(
    xfit[valid],
    yfit[valid],
    color="k",
    linestyle="--",
    linewidth=2.2,
    label=f"Fit {best['name']}",
)

ax.set_title(f"Best scaled conductance fit, run {RUN}, G={G_FIXED}")
ax.set_xlabel(r"Relative bubble half-length $x = 0.5L_b/R_t$ [-]")
ax.set_ylabel(r"Scaled conductance - $|C/C_a|(R_c/(0.5 L_b))^{best_case['n_frac']}(R_t/200)^{best_case['m_frac']}$ [-]")
ax.grid(True)
ax.set_yscale("log")
# ax.set_xscale("log")


def unique_by_label(handles):
    out = {}
    for h in handles:
        label = h.get_label()
        if label not in out:
            out[label] = h
    return list(out.values())


mesh_legend_raw = [
    Line2D(
        [0], [0],
        color=mesh_styles[k]["color"],
        linestyle="None",
        marker=mesh_q_markers.get(k, "o"),
        markersize=7,
        markeredgecolor="k",
        label=mesh_labels.get(k, k),
    )
    for k in MESH_LIST
    if k in plotted_meshes
]

fit_handle = Line2D(
    [0], [0],
    color="k",
    linestyle="--",
    linewidth=2.2,
    label=f"Fit: {best['name']}",
)

ax.legend(
    handles=unique_by_label(mesh_legend_raw) + [fit_handle],
    loc="best",
)

fit_text = (
    f"Scaling:\n"
    rf"$|C/C_a|(R_a/(0.5L_b))^n(R_t/200)^m$" "\n"
    rf"$n={best_case['n_frac']}$, $m={best_case['m_frac']}$"
    "\n\n"
    f"{best['name']} fit\n"
    f"log-RMSE = {best_case['rmse_log']:.4g}\n"
    + format_fit_equation(best["name"], best["popt"])
)

ax.text(
    0.04,
    0.5,
    fit_text,
    transform=ax.transAxes,
    fontsize=9.0,
    verticalalignment="top",
    horizontalalignment="left",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        edgecolor="black",
        alpha=0.9,
    ),
)

ca_text = (
    r"$C_a=\frac{0.5623 A_t^2}{16\mu_w L_t}$" "\n"
    r"$\delta=0.01R_t,\quad L_t=200\,\mu$m"
)

ax.text(
    0.04,
    0.18,
    ca_text,
    transform=ax.transAxes,
    fontsize=9.0,
    verticalalignment="top",
    horizontalalignment="left",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        edgecolor="black",
        alpha=0.85,
    ),
)

plt.tight_layout()
plt.show()