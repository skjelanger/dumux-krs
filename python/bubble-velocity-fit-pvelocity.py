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


# ============================================================
# Search velocity scalings:
#
#   y_scaled = |Ub / Uw| * (Ra/(0.5Lb))^n * (Rt/Lt)^m
#
# where
#   Uw = Qw / A_inlet
#   A_inlet = full throat area
#
# Fits are done in log-space.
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

muw = 4.656e-4
MAXFEV = 50000

N_SHAPE = 1
M_RT = 1/3
XCUT = 0.99 #(np.pi / 6.0) * (1-0.01)**3

if N_SHAPE ==1:
    YC = 0.03962326  
    XC = 0.90548011 
    AC = 19.86058567  
    NC = 0.91623542
elif N_SHAPE==2:
    YC = 4.70585180e-03 
    XC = 9.09830278e-01 
    AC = 8.48786504e+00 
    NC = 1.62155082e+00
elif N_SHAPE ==3:
    YC = 6.76057957e-04 
    XC = 9.26874250e-01 
    AC = 6.70110461e+00 
    NC = 2.35967299e+00


# ============================================================
# Fitted curvature-radius power law:
# Ra/Rt = Rinf + A_R / x^n_R
# ============================================================
RINF_RA = 0.4997
A_RA = 0.4716
N_RA = 3.5159

# ============================================================
# Fitted bubble-length
# 0.5 Lb/Rt = A_BL * (R/Rt)^N_BL + B_BL
# ============================================================
A_BL = 0.5289
N_BL = 3.0853
B_BL = 0.4676

# ============================================================
# Search powers
# ============================================================

N_POWERS = [
    # Fraction(-3, 1), Fraction(-2, 1), Fraction(-1, 1),
    # Fraction(-2, 3), Fraction(-1, 2), Fraction(-1, 3),
    Fraction(0, 1),
    # Fraction(1, 3), Fraction(1, 2), Fraction(2, 3),
    # Fraction(1, 1), Fraction(2, 1), Fraction(3, 1),
]

M_POWERS = [
    # Fraction(-3, 1), Fraction(-2, 1), Fraction(-1, 1),
    # Fraction(-2, 3), Fraction(-1, 2), Fraction(-1, 3),
    Fraction(0, 1),
    # Fraction(1, 3), Fraction(1, 2), Fraction(2, 3),
    # Fraction(1, 1), Fraction(2, 1), Fraction(3, 1),
]

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()


# ============================================================
# IO helpers
# ============================================================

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
                qw_val = float(row["waterFlux"])
                c_val = float(row["conductance"])

            except Exception:
                continue

            try:
                vb_val = float(row["bubbleVolume"]) * (1e6) ** 3
            except Exception:
                vb_val = (4.0 / 3.0) * np.pi * r_val**3

            if (
                not np.isfinite(r_val)
                or not np.isfinite(ub_val)
                or not np.isfinite(qw_val)
            ):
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
    At = (2 *Rt) ** 2

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Ra = row["curvature_radius_um"]
        Aw = row["wetting_area_um2"]
        Lb = row["bubble_length_um"]
        Ab = At - Aw
        Vb = (4/3) * np.pi * r**3
        Vt = At * Lb
        x[i] = 0.5*Lb/Rt # (Vb/Vt)

    return x

def throat_conductance(P_pa, throat_xy_um, throat_length_um):
    throat_length = throat_length_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6
    At = (2.0 * throat_xy_m) ** 2
    gij = (0.5623 * At**2) / (16.0 * throat_length * muw)
    return gij

def rational_tail_offset(x, xc=XC, A=AC, n=NC, y0=YC):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / xc - 1.0, 0.0)
    return y0 + 1.0 / (1.0 + A * z) ** n

def ra_over_rt_power_law(x):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    return RINF_RA + A_RA / x_safe**N_RA

def throat_conductance_model(x_len, throat_xy_um, Lt):
    """
    Effective conductance model.

    If x_len = 0.5Lb/Rt <= XC:
        use analytical clean-throat conductance Ca.

    If x_len > XC:
        use fitted conductance reduction:
            C/Ca = fitted model
        so:
            C_model = Ca * (C/Ca)_model
    """
    x_len = np.asarray(x_len, dtype=float)

    Ca = throat_conductance(
        P_pa=0.0,
        throat_xy_um=throat_xy_um,
        throat_length_um=Lt,
    )

    f_scaled = rational_tail_offset(x_len)

    ra_rt = ra_over_rt_power_law(x_len)
    shape_factor = (ra_rt / np.maximum(x_len, 1e-12)) ** N_SHAPE
    throat_factor = (throat_xy_um / Lt) ** M_RT

    conductance_ratio_fit = f_scaled / (shape_factor * throat_factor)

    conductance_ratio = np.where(
        x_len > XC,
        conductance_ratio_fit,
        1.0,
    )

    return Ca * conductance_ratio

# ============================================================
# Fit helpers
# ============================================================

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


def make_log_fit_func(func):
    def wrapped(x, *params):
        y = func(x, *params)
        y_safe = np.maximum(y, 1e-300)
        return np.log(y_safe)
    return wrapped


# ============================================================
# Simple fit functions, max 3 fitted parameters
# ============================================================

def fit_constant(x, A):
    return A + 0.0 * np.asarray(x, dtype=float)


def fit_linear(x, A, B):
    x = np.asarray(x, dtype=float)
    return A + B * x


def fit_quadratic(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B * x + C * x**2

def fit_low_free_y0_quadratic(x, y0, A, p):
    x = np.asarray(x, dtype=float)
    s = np.clip(x / XCUT, 0.0, 1.0)

    return y0 - A * s**p

def fit_power_law(x, A, n):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return A * x**n


def fit_exponential_offset(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B * np.exp(C * x)


def fit_exponential_decay(x, y0, A, lam):
    x = np.asarray(x, dtype=float)
    lam = max(float(lam), 1e-12)
    return y0 + A * np.exp(-x / lam)


def fit_logarithm(x, A, B):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return A + B * np.log(x)


def fit_inverse(x, A, B):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return A + B / x


def fit_inverse_power(x, y0, A, n):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return y0 + A / x**n


def fit_stretched_exp_tail(x, xc, lam, n):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x - xc, 0.0)
    return np.exp(-((z / lam) ** n))

def fit_rational_tail(x, xc, A, n):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / xc - 1.0, 0.0)
    return 1.0 / (1.0 + A * z) ** n


fit_specs = [
    {
        "name": "constant",
        "func": fit_constant,
        "p0": (1.0,),
        "bounds": ([1e-12], [1e12]),
    },
    {
        "name": "linear",
        "func": fit_linear,
        "p0": (1.0, -1.0),
        "bounds": ([-1e12, -1e12], [1e12, 1e12]),
    },
    {
        "name": "quadratic",
        "func": fit_quadratic,
        "p0": (1.0, -1.0, 0.0),
        "bounds": ([-1e12, -1e12, -1e12], [1e12, 1e12, 1e12]),
    },
    {
        "name": "low free-y0 quadratic",
        "func": fit_low_free_y0_quadratic,
        "p0": (2.1, 0.7, 2.0),
        "bounds": ([1.8, 0.0, 1.2], [2.4, 2.0, 4.0]),
    },
    {
        "name": "power law",
        "func": fit_power_law,
        "p0": (1.0, -1.0),
        "bounds": ([1e-12, -50.0], [1e12, 50.0]),
    },
    {
        "name": "exponential offset",
        "func": fit_exponential_offset,
        "p0": (1.0, 1.0, -1.0),
        "bounds": ([-1e12, -1e12, -100.0], [1e12, 1e12, 100.0]),
    },
    {
        "name": "exponential decay",
        "func": fit_exponential_decay,
        "p0": (1.0, 1.0, 1.0),
        "bounds": ([0.0, -1e12, 1e-6], [1e12, 1e12, 100.0]),
    },
    {
        "name": "logarithm",
        "func": fit_logarithm,
        "p0": (1.0, -1.0),
        "bounds": ([-1e12, -1e12], [1e12, 1e12]),
    },
    {
        "name": "inverse",
        "func": fit_inverse,
        "p0": (1.0, 1.0),
        "bounds": ([-1e12, -1e12], [1e12, 1e12]),
    },
    {
        "name": "inverse power",
        "func": fit_inverse_power,
        "p0": (1.0, 1.0, 2.0),
        "bounds": ([0.0, -1e12, 0.1], [1e12, 1e12, 50.0]),
    },
    {
        "name": "stretched exponential",
        "func": fit_stretched_exp_tail,
        "p0": (0.95, 0.5, 1.0),
        "bounds": ([0.2, 0.02, 0.1], [2.0, 10.0, 10.0]),
    },
    {
        "name": "rational tail",
        "func": fit_rational_tail,
        "p0": (0.95, 5.0, 2.0),
        "bounds": ([0.2, 0.0, 0.1], [2.0, 100.0, 50.0]),
    },
]


def format_fit_equation(name, popt):
    if name == "constant":
        A, = popt
        return rf"$f(x)={A:.2g}$"

    if name == "linear":
        A, B = popt
        return rf"$f(x)={A:.2g}+{B:.2g}x$"

    if name == "quadratic":
        A, B, C = popt
        return rf"$f(x)={A:.2g}+{B:.2g}x+{C:.2g}x^2$"

    if name == "low free-y0 quadratic":
        y0, A, p = popt
        return (
            rf"$f(x)=y_0-A(x/{XCUT:.2g})^p$"
            "\n"
            rf"$y_0={y0:.2g}$, $A={A:.2g}$, $p={p:.2g}$"
        )

    if name == "power law":
        A, n = popt
        return rf"$f(x)={A:.2g}x^{{{n:.2g}}}$"

    if name == "exponential offset":
        A, B, C = popt
        return rf"$f(x)={A:.2g}+{B:.2g}\exp({C:.2g}x)$"

    if name == "exponential decay":
        y0, A, lam = popt
        return rf"$f(x)={y0:.2g}+{A:.2g}\exp(-x/{lam:.2g})$"

    if name == "logarithm":
        A, B = popt
        return rf"$f(x)={A:.2g}+{B:.2g}\log(x)$"

    if name == "inverse":
        A, B = popt
        return rf"$f(x)={A:.2g}+{B:.2g}/x$"

    if name == "inverse power":
        y0, A, n = popt
        return rf"$f(x)={y0:.2g}+{A:.2g}\,x^{{{-n:.2g}}}$"

    if name == "stretched exponential":
        xc, lam, n = popt
        return (
            r"$f(x)=\exp[-((x-x_c)_+/\lambda)^n]$"
            "\n"
            rf"$x_c={xc:.2g}$, $\lambda={lam:.2g}$, $n={n:.2g}$"
        )

    if name == "curved power":
        xc, n, q = popt
        return (
            r"$f(x)=\exp[-n\log(1+(x/x_c-1)_+)^q]$"
            "\n"
            rf"$x_c={xc:.2g}$, $n={n:.2g}$, $q={q:.2g}$"
        )

    if name == "rational tail":
        xc, A, n = popt
        return (
            r"$f(x)=[1+A(x/x_c-1)_+]^{-n}$"
            "\n"
            rf"$x_c={xc:.2g}$, $A={A:.2g}$, $n={n:.2g}$"
        )

    return f"{name}\nparams = {np.array2string(popt, precision=4)}"


def fit_best_function(x_data, y_data, branch_name=""):
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)

    mask = (
        np.isfinite(x_data)
        & np.isfinite(y_data)
        & (x_data > 0.0)
        & (y_data > 0.0)
    )

    x_data = x_data[mask]
    y_data = y_data[mask]

    if len(x_data) < 4:
        print(f"\n{branch_name}: not enough valid points for fitting.")
        return None

    log_y_data = np.log(y_data)
    results = []

    print("\n" + "=" * 100)
    print(f"Fit quality for {branch_name}")
    print(f"Number of points: {len(x_data)}")
    print("=" * 100)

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

            print(
                f"{spec['name']:24s} "
                f"log-RMSE = {err_log:.8g}    "
                f"params = {np.array2string(popt, precision=8)}"
            )

        except Exception as e:
            print(f"{spec['name']:24s} FAILED: {e}")

    if not results:
        return None

    best = sorted(results, key=lambda d: d["rmse_log"])[0]

    print("-" * 100)
    print(
        f"BEST {branch_name}: {best['name']}    "
        f"log-RMSE = {best['rmse_log']:.8g}    "
        f"params = {np.array2string(best['popt'], precision=8)}"
    )

    return best


# ============================================================
# Load data
# ============================================================

rows = []
plotted_meshes = set()
plotted_pressures = set()

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Lt = throat_L_um_for_mesh(mesh_q)
    Rt_um = throat_xy_um
    Rt_m = Rt_um * 1e-6
    At_m2 = (2.0 * Rt_m) ** 2

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
            continue

        R_um, Ub, Vb, Qw_actual, C = data

        x = occupied_fraction_from_summary(R_um, summary_lookup, throat_xy_um)

        Ra = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        Uw_actual = Qw_actual / At_m2
        half_Lb = 0.5 * Lb
        x_len = half_Lb / Rt_um

        # analytical throat conductance
        gij = throat_conductance_model(x_len, throat_xy_um, Lt)
        Qw_analytical = gij * P / At_m2
        Uw_analytical = Qw_analytical / At_m2

        Uw = Uw_actual # choose either analytical or actual water velocity
        Qw = Qw_actual
        base_y = np.abs(Ub / Uw)

        rows.append({
            "mesh_q": mesh_q,
            "P": P,
            "x": x,
            "base_y": base_y,
            "R": R_um,
            "Ra": Ra,
            "Lb": Lb,
            "half_Lb": half_Lb,
            "Rt": np.full_like(R_um, Rt_um, dtype=float),
            "Lt": Lt,
            "Ub": Ub,
            "Qw": Qw,
            "Uw": Uw,
        })

        plotted_meshes.add(mesh_q)
        plotted_pressures.add(P)

if not rows:
    raise RuntimeError("No data loaded.")

# ============================================================
# Scaling search, split into:
#   lower branch: x < 1 - pi/6
#   upper branch: x > 1 - pi/6
# ============================================================

def frac_str(v):
    if isinstance(v, Fraction):
        return str(v)
    return f"{v:g}"


def scaling_label(n_frac, m_frac):
    n = frac_str(n_frac)
    m = frac_str(m_frac)
    return rf"$|U_b/\bar{{u}}_w|(R_c/(0.5L_b))^{{{n}}}(R_t/L_t)^{{{m}}}$"


def compute_scaled_y_for_rows(rows, n_frac, m_frac):
    n = float(n_frac)
    m = float(m_frac)

    all_x_low = []
    all_y_low = []
    all_x_high = []
    all_y_high = []
    per_row_plot = []

    for row in rows:
        x = np.asarray(row["x"], dtype=float)
        base_y = np.asarray(row["base_y"], dtype=float)

        Ra_over_halfLb = row["Ra"] / row["half_Lb"]
        Rt_over_Lt = row["Rt"] / row["Lt"]

        y = base_y * (Ra_over_halfLb ** n) * (Rt_over_Lt ** m)

        base_mask = (
            np.isfinite(x)
            & np.isfinite(y)
            & (y > 0.0)
        )

        low_mask = base_mask & (x < XCUT)
        high_mask = base_mask & (x > XCUT)

        all_x_low.extend(x[low_mask].tolist())
        all_y_low.extend(y[low_mask].tolist())

        all_x_high.extend(x[high_mask].tolist())
        all_y_high.extend(y[high_mask].tolist())

        per_row_plot.append({
            "mesh_q": row["mesh_q"],
            "P": row["P"],
            "x": x,
            "y": y,
        })

    return (
        np.asarray(all_x_low),
        np.asarray(all_y_low),
        np.asarray(all_x_high),
        np.asarray(all_y_high),
        per_row_plot,
    )


search_results = []

total = len(N_POWERS) * len(M_POWERS)
count = 0

print(f"Testing {total} velocity scalings...")
print("Form: y_scaled = $|U_b/U_w| * (R_c/(0.5L_b))^n * (R_t/L_t)^m$")
print(f"Split point: XCUT = pi/6 = {XCUT:.8f}")

for n_frac, m_frac in product(N_POWERS, M_POWERS):
    count += 1

    x_low, y_low, x_high, y_high, per_row_plot = compute_scaled_y_for_rows(
        rows,
        n_frac,
        m_frac,
    )

    best_low = fit_best_function(
        x_low,
        y_low,
        branch_name=f"LOW branch, n={n_frac}, m={m_frac}",
    ) if len(x_low) >= 4 else None

    best_high = fit_best_function(
        x_high,
        y_high,
        branch_name=f"HIGH branch, n={n_frac}, m={m_frac}",
    ) if len(x_high) >= 4 else None

    if best_low is None or best_high is None:
        continue

    combined_rmse = 0.5 * (best_low["rmse_log"] + best_high["rmse_log"])

    search_results.append({
        "combined_rmse": combined_rmse,
        "rmse_low": best_low["rmse_log"],
        "rmse_high": best_high["rmse_log"],
        "n_frac": n_frac,
        "m_frac": m_frac,
        "n": float(n_frac),
        "m": float(m_frac),
        "label": scaling_label(n_frac, m_frac),
        "fit_low": best_low,
        "fit_high": best_high,
        "x_low": x_low,
        "y_low": y_low,
        "x_high": x_high,
        "y_high": y_high,
        "per_row_plot": per_row_plot,
    })

    print(
        f"[{count:4d}/{total}] "
        f"n={str(n_frac):>5s}, m={str(m_frac):>5s}  "
        f"low={best_low['name']:22s} RMSE={best_low['rmse_log']:.6g}  "
        f"high={best_high['name']:22s} RMSE={best_high['rmse_log']:.6g}  "
        f"mean={combined_rmse:.6g}"
    )

search_results = sorted(search_results, key=lambda d: d["combined_rmse"])

if not search_results:
    raise RuntimeError("No valid split scaling candidates found.")

print("\nTop 30 split velocity scalings")
print("=" * 160)

for i, r in enumerate(search_results[:30], start=1):
    print(
        f"{i:2d}. meanRMSE={r['combined_rmse']:.6g} | "
        f"lowRMSE={r['rmse_low']:.6g} | "
        f"highRMSE={r['rmse_high']:.6g} | "
        f"n={str(r['n_frac']):>5s} | "
        f"m={str(r['m_frac']):>5s} | "
        f"lowfit={r['fit_low']['name']:22s} | "
        f"highfit={r['fit_high']['name']:22s} | "
        f"{r['label']}"
    )

best_case = search_results[0]
best_low = best_case["fit_low"]
best_high = best_case["fit_high"]

print("\nBest overall split fit")
print("=" * 160)
print(f"Mean RMSE : {best_case['combined_rmse']:.6g}")
print(f"Low fit   : {best_low['name']}    RMSE={best_case['rmse_low']:.6g}")
print(f"High fit  : {best_high['name']}   RMSE={best_case['rmse_high']:.6g}")
print(f"n         : {best_case['n_frac']} = {best_case['n']:.8g}")
print(f"m         : {best_case['m_frac']} = {best_case['m']:.8g}")
print(f"Scaling   : {best_case['label']}")
print(f"Low pars  : {best_low['popt']}")
print(f"High pars : {best_high['popt']}")


# ============================================================
# Plot best split case
# ============================================================

fig, ax = plt.subplots(figsize=(6, 5))

for drow in best_case["per_row_plot"]:
    mesh_q = drow["mesh_q"]
    P = drow["P"]
    x = np.asarray(drow["x"], dtype=float)
    y = np.asarray(drow["y"], dtype=float)

    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)

    ax.scatter(
        x[mask],
        y[mask],
        s=60,
        marker=p_markers.get(P, "o"),
        facecolors="none",
        edgecolors=mesh_styles[mesh_q]["color"],
        linewidths=2.0,
    )

# vertical split marker
ax.axvline(
    XCUT,
    color="k",
    linestyle=":",
    linewidth=1.5,
    label=rf"$x_c=\pi/6 (1-0.01)^3={XCUT:.2f}$",
)

# low fit
xfit_low = np.linspace(
    np.min(best_case["x_low"][best_case["x_low"] > 0.0]),
    min(np.max(best_case["x_low"]), XCUT),
    800,
)

yfit_low = best_low["func"](xfit_low, *best_low["popt"])
valid_low = np.isfinite(yfit_low) & (yfit_low > 0.0)

ax.plot(
    xfit_low[valid_low],
    yfit_low[valid_low],
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    label=f"Low fit: {best_low['name']}",
    alpha=MODEL_ALPHA
)

# high fit
xfit_high = np.linspace(
    max(np.min(best_case["x_high"]), XCUT),
    3.0,
    800,
)

yfit_high = best_high["func"](xfit_high, *best_high["popt"])
valid_high = np.isfinite(yfit_high) & (yfit_high > 0.0)

ax.plot(
    xfit_high[valid_high],
    yfit_high[valid_high],
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    label=f"High fit: {best_high['name']}",
    alpha=MODEL_ALPHA
)

ax.set_title(f"Bubble advection velocity")
ax.set_xlabel(r"Relative bubble length $0.5\,L_b/R_t$ [-]")
ax.set_ylabel(r"Relative velocity $U_b/U_w$ [-]")
ax.grid(True)
ax.set_xlim(0.0,2.5)
ax.set_ylim(0.0,2.15)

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
p_bbox = (0.98, 0.4)
l_bbox = (0.50, 0.98)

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

# Fit handles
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
    f"Low branch, $x < x_c$\n"
    + format_fit_equation(best_low["name"], best_low["popt"]) +
    f"\nRMSE={best_case['rmse_low']:.2g}"
    + "\n\n"
    f"High branch, $x > x_c$\n"
    + format_fit_equation(best_high["name"], best_high["popt"]) +
    f"\nRMSE={best_case['rmse_high']:.2g}"
)

ax.text(
    0.02,
    0.02,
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

uw_text = (r"$U_w=Q_w/A_t$")

ax.text(
    0.02,
    0.50,
    uw_text,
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

plt.tight_layout()
plt.savefig('/mnt/c/Users/Kristoffer/Pictures/paper2/model_pvelocity.png', dpi=300)
plt.show()