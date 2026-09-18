#!/usr/bin/env python3
# ============================================================
# Plot and fit pressureCorrection scaling
#
# VALID ONLY FOR DATASETS WITH P = 0
#
# Loads datasets from:
#   bubble-velocity-data/run{RUN}_{mesh_quality}/
#   result_{mesh_quality}_{G}G_0Pa.csv
#
# Sequential continuous fit:
#   1. Fit each low-branch candidate to x < XCUT.
#   2. Evaluate the low branch at XCUT:
#          y_cut = f_low(XCUT)
#   3. Fit every high-branch candidate to x > XCUT while
#      fixing f_high(XCUT) = y_cut.
#   4. Rank all low/high combinations by total log-RMSE.
#
# Thus, every accepted fit satisfies:
#   f_low(XCUT) = f_high(XCUT)
#
# All candidate combinations are printed.
# Only the best combination is plotted.
#
# The original plotting style is preserved.
# ============================================================

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit


# ============================================================
# Configuration
# ============================================================

RUN = "G21"
P_FIXED = 0
G_LIST = [1, 50, 100]
XCUT = 1.0

MESH_LIST = [
    "pill2normal25_quart",
    "pill2short25_quart",
    "pill2normal40_quart",
    "pill2short40_quart",
    "pill2normal50_quart",
    "pill2normalnormal25_quart",
    "pill2shortnormal25_quart",
    "pill2longnormal25_quart",
    "pill2normalnormal40_quart",
    "pill2shortnormal40_quart",
]

mesh_styles = {
    "pill2normal25_quart": dict(color="C1"),
    "pill2normal40_quart": dict(color="C2"),
    "pill2normal50_quart": dict(color="C0"),
    "pill2short25_quart": dict(color="C5"),
    "pill2short40_quart": dict(color="C6"),

    "pill2normalnormal25_quart": dict(color="C0"),
    "pill2shortnormal25_quart": dict(color="C1"),
    "pill2longnormal25_quart": dict(color="C2"),
    "pill2normalnormal40_quart": dict(color="C4"),
    "pill2shortnormal40_quart": dict(color="C5"),
}


g_markers = {
    1: "^",
    50: "^",
    100: "D",
}

rhow = 983.19
muw = 4.656e-4

film_thickness_factor = 0.99

MAXFEV = 200000
MIN_EXTRA_POINTS = 2

MODEL_COLOR = "k"
MODEL_ALPHA = 0.8
MODEL_LW = 1.5

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (
    SCRIPT_DIR / "../appl/bubble-velocity/mesh"
).resolve()
RAW_EXPORT_CSV = (SCRIPT_DIR / f"gravity-data-{RUN}.csv").resolve()
PRESSURE_CORRECTION_SUMMARY_CSV = (
    DATA_DIR / f"pressure_correction_summary_run{RUN}.csv"
).resolve()


# ============================================================
# Data helpers
# ============================================================

def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "normal25" in mesh_quality or "pill2short25_quart" in mesh_quality:
        return 25.0
    if "normal40" in mesh_quality or "pill2short40_quart" in mesh_quality:
        return 40.0
    if "normal50" in mesh_quality:
        return 50.0
    raise RuntimeError(f"Throat radius not found for {mesh_quality}")


def throat_L_um_for_mesh(mesh_quality: str) -> float:
    if "normalnormal" in mesh_quality or "pill2normal25" in mesh_quality or "pill2normal40" in mesh_quality or "pill2normal50" in mesh_quality:
        return 200.0
    if "short" in mesh_quality:
        return 100.0
    if "long" in mesh_quality:
        return 300.0
    raise RuntimeError(f"Throat length not found for {mesh_quality}")


def load_mesh_summary(
    mesh_quality: str,
) -> dict[int, dict]:
    """
    Returns:
        radius_um -> {"bubble_length_um": ..., "curvature_radius_um": ..., "wetting_area_um2": ...}
    """
    summary_path = (MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv").resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {summary_path}"
        )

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
                L_um = float(2*r_key)

            try:
                Rc_um = float(row["curvature_radius_um"])
            except Exception:
                Rc_um = float(r_key)

            try:
                Aw_um2 = (        float(row["cross_section_area_z0"])
                    * 4.0
                    * 1e12
                )
            except Exception:
                Aw_um2 = (        float(row["wetting_area_z0"])
                    * 4.0
                    * 1e12
                )

            out[r_key] = {    "bubble_length_um": L_um,     "curvature_radius_um": Rc_um,     "wetting_area_um2": Aw_um2, }

    if not out:
        raise RuntimeError(f"No valid mesh summary data found in: "
            f"{summary_path}"
        )

    return out


def write_raw_fit_data_csv(rows, out_path, x_split):
    if not rows:
        print("No raw rows to export.")
        return

    enriched_rows = []

    for row in rows:
        x_val = row.get("xvalues", np.nan)

        if np.isfinite(x_val):
            branch = "low" if x_val <= x_split else "high"
        else:
            branch = "invalid"

        out_row = dict(row)
        out_row["fit_branch"] = branch
        enriched_rows.append(out_row)

    fieldnames = list(enriched_rows[0].keys())

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(enriched_rows)

    print(f"Saved raw fit data CSV: {out_path}")


def write_pressure_correction_summary_csv(rows, out_path, owned_meshes):
    """Update the shared correction table without removing other mesh families."""
    owned_meshes = set(owned_meshes)
    summary_by_key = {}

    if out_path.exists():
        with open(out_path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    mesh_quality = row["mesh_quality"]
                    gravity = int(round(float(row["gravity"])))
                    radius_um = float(row["radius_um"])
                    pressure_correction = float(row["pressureCorrection"])
                except (KeyError, TypeError, ValueError):
                    continue

                if mesh_quality in owned_meshes:
                    continue

                key = (mesh_quality, gravity, radius_um)
                summary_by_key[key] = {
                    "mesh_quality": mesh_quality,
                    "gravity": gravity,
                    "radius_um": radius_um,
                    "pressureCorrection": pressure_correction,
                }

    for row in rows:
        key = (
            row["mesh_quality"],
            int(row["gravity"]),
            float(row["bubble_radius_um"]),
        )
        summary_by_key[key] = {
            "mesh_quality": key[0],
            "gravity": key[1],
            "radius_um": key[2],
            "pressureCorrection": float(row["pressure_correction"]),
        }

    if not summary_by_key:
        print("No pressure corrections to export.")
        return

    fieldnames = [
        "mesh_quality",
        "gravity",
        "radius_um",
        "pressureCorrection",
    ]
    summary_rows = [
        summary_by_key[key]
        for key in sorted(summary_by_key)
    ]

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Saved pressure correction summary: {out_path}")

def load_pressure_dataset(
    mesh_quality: str,
    G: int,
):
    """
    Load radius and pressureCorrection from CSV.

    Only keeps rows where:
        returncode == 0
        drivingPressure approximately equals 0
    """
    csv_path = (DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_0Pa.csv").resolve()

    if not csv_path.exists():
        return None, csv_path

    r = []
    pcorr = []
    vb = []
    ub = []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if str(    row.get("returncode", "")
            ).strip() != "0":
                continue

            try:
                dp = float(        row.get("drivingPressure", 0)
                )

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
                vb_val = (        float(row["bubbleVolume"])
                    * (1e6)**3
                )
            except Exception:
                vb_val = (        (4.0/3.0)
                    * np.pi
                    * r_val**3
                )

            if (    not np.isfinite(r_val)
                or not np.isfinite(p_val)
                or not np.isfinite(ub_val)
            ):
                continue

            r.append(r_val)
            ub.append(ub_val)
            pcorr.append(p_val)
            vb.append(vb_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)

    return (np.asarray(r, dtype=float)[order],
        np.asarray(pcorr, dtype=float)[order],
        np.asarray(vb, dtype=float)[order],
        np.asarray(ub, dtype=float)[order]), csv_path


def occupied_area(
    R_um: np.ndarray,
    summary_lookup: dict[int, dict],
    throat_xy_um: float,
) -> np.ndarray:
    """
    Returns the relative bubble length:

        x = 0.5 L_b / r_{ij}
    """
    R_um = np.asarray(R_um, dtype=float)
    x = np.full_like(R_um, np.nan, dtype=float)

    Rt = throat_xy_um

    for i, r in enumerate(R_um):
        row = summary_lookup[
            int(round(float(r)))
        ]

        Lb = row["bubble_length_um"]
        x[i] = 0.5*Lb/(Rt*film_thickness_factor)

    return x


# ============================================================
# General fit helpers
# ============================================================

def log_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = (np.isfinite(y_true)
        & np.isfinite(y_pred)
        & (y_true > 0.0)
        & (y_pred > 0.0))

    if np.count_nonzero(mask) == 0:
        return np.inf

    residual = (np.log(y_true[mask])
        - np.log(y_pred[mask]))

    return float(np.sqrt(np.mean(residual**2)))


def make_log_fit_func(func):
    def wrapped(x, *params):
        values = func(x, *params)

        return np.log(np.maximum(values, 1e-300)
        )

    return wrapped


def safe_exp(exponent):
    exponent = np.asarray(exponent, dtype=float)

    return np.exp(np.clip(exponent, -700.0, 700.0))


def valid_fit_data(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (np.isfinite(x)
        & np.isfinite(y)
        & (x > 0.0)
        & (y > 0.0))

    return x[mask], y[mask]


def low_coordinate(x):
    return np.asarray(x, dtype=float)/XCUT


def high_coordinate(x):
    return np.maximum(np.asarray(x, dtype=float)/XCUT - 1.0,
        0.0)


def clip_p0(p0, lower, upper):
    p0 = np.asarray(p0, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    margin = 1e-10*np.maximum(1.0,
        np.abs(upper - lower))

    return tuple(np.minimum(np.maximum(p0, lower + margin), upper - margin))


def estimate_low_guesses(x_low, y_low):
    order = np.argsort(x_low)
    count = min(12, len(x_low))

    y_left = float(np.median(y_low[order[:count]]))
    y_cut = float(np.median(y_low[order[-count:]]))

    y_left = np.clip(y_left, 1e-12, 1e12)
    y_cut = np.clip(y_cut, 1e-12, 1e12)

    s = np.maximum(x_low/XCUT, 1e-12)

    try:
        power_slope = float(np.polyfit(np.log(s), np.log(y_low), 1,)[0])
    except Exception:
        power_slope = 1.0

    return {
        "y_left": y_left,
        "y_cut": y_cut,
        "power_slope": np.clip(power_slope, -50.0, 50.0),
    }


def estimate_high_guesses(
    x_high,
    y_high,
    y_cut,
):
    order = np.argsort(x_high)
    count = min(12, len(x_high))

    z = high_coordinate(x_high)
    z_max = max(float(np.max(z)), 1e-8)

    y_far = float(np.median(y_high[order[-count:]]))
    y_far = max(y_far, 1e-12)

    ratio = np.clip(y_far/y_cut,
        1e-12,
        1e12)

    return {
        "z_max": z_max,
        "y_far": y_far,
        "ratio": ratio,
        "log_rate": np.clip(np.log(ratio)/z_max, -1000.0, 1000.0),
        "linear_rate": np.clip((y_far - y_cut)/z_max, -1e10, 1e10),
    }


def is_positive_over_interval(
    func,
    params,
    x_min,
    x_max,
    y_cut=None,
):
    x_check = np.linspace(x_min,
        x_max,
        1200)

    if y_cut is None:
        y_check = func(x_check, *params)
    else:
        y_check = func(x_check, y_cut, *params)

    return (np.all(np.isfinite(y_check))
        and np.all(y_check > 0.0))


# ============================================================
# Low-branch candidate functions
#
# All are parameterized so that their first fitted parameter
# is the value at x = XCUT.
# ============================================================

def low_constant(x, y_cut):
    x = np.asarray(x, dtype=float)

    return np.full_like(x,
        y_cut,
        dtype=float)


def low_anchored_linear(x, y_cut, a):
    u = low_coordinate(x) - 1.0

    return y_cut + a*u


def low_anchored_quadratic(x, y_cut, a, b):
    u = low_coordinate(x) - 1.0

    return y_cut + a*u + b*u**2


def low_anchored_exponential(x, y_cut, a):
    u = low_coordinate(x) - 1.0

    return y_cut*safe_exp(a*u)


def low_anchored_exp_quadratic(x, y_cut, a, b):
    u = low_coordinate(x) - 1.0

    return y_cut*safe_exp(a*u + b*u**2)


def low_anchored_power_law(x, y_cut, p):
    s = np.maximum(low_coordinate(x),
        1e-12)

    return y_cut*s**p


def low_anchored_power_decay(
    x,
    y_cut,
    delta_y,
    p,
):
    s = np.clip(low_coordinate(x),
        0.0,
        1.0)

    return (y_cut
        + delta_y*(1.0 - s**p))


def low_anchored_exp_power(
    x,
    y_cut,
    A,
    p,
):
    s = np.maximum(low_coordinate(x),
        0.0)

    return y_cut*safe_exp(A*(s**p - 1.0))


def p0_low_constant(g):
    return (g["y_cut"],)


def p0_low_linear(g):
    return (g["y_cut"],
        g["y_cut"] - g["y_left"])


def p0_low_quadratic(g):
    return (g["y_cut"],
        g["y_cut"] - g["y_left"],
        0.0)

def p0_low_exponential(g):
    return (g["y_cut"],
        np.log(g["y_cut"]/g["y_left"]))


def p0_low_exp_quadratic(g):
    return (g["y_cut"],
        np.log(g["y_cut"]/g["y_left"]),
        0.0)


def p0_low_power_law(g):
    return (g["y_cut"],
        g["power_slope"])


def p0_low_power_decay(g):
    return (g["y_cut"],
        g["y_left"] - g["y_cut"],
        3.0)


def p0_low_exp_power(g):
    return (g["y_cut"],
        np.log(g["y_cut"]/g["y_left"]),
        3.0)


LOW_MODEL_SPECS = [
    {
        "name": "constant",
        "func": low_constant,
        "param_names": ("y_cut",),
        "p0_builder": p0_low_constant,
        "lower": (1e-12,),
        "upper": (1e12,),
    },
    {
        "name": "anchored linear",
        "func": low_anchored_linear,
        "param_names": ("y_cut", "a"),
        "p0_builder": p0_low_linear,
        "lower": (1e-12, -1e10),
        "upper": (1e12, 1e10),
    },
    {
        "name": "anchored quadratic",
        "func": low_anchored_quadratic,
        "param_names": ("y_cut", "a", "b"),
        "p0_builder": p0_low_quadratic,
        "lower": (1e-12, -1e10, -1e10),
        "upper": (1e12, 1e10, 1e10),
    },
    {
        "name": "anchored exponential",
        "func": low_anchored_exponential,
        "param_names": ("y_cut", "a"),
        "p0_builder": p0_low_exponential,
        "lower": (1e-12, -1000.0),
        "upper": (1e12, 1000.0),
    },
    # {
    #     "name": "anchored exp-quadratic",
    #     "func": low_anchored_exp_quadratic,
    #     "param_names": ("y_cut", "a", "b"),
    #     "p0_builder": p0_low_exp_quadratic,
    #     "lower": (
    #         1e-12,
    #         -1000.0,
    #         -1000.0,
    #     ),
    #     "upper": (
    #         1e12,
    #         1000.0,
    #         1000.0,
    #     ),
    # },
    {
        "name": "anchored power law",
        "func": low_anchored_power_law,
        "param_names": ("y_cut", "p"),
        "p0_builder": p0_low_power_law,
        "lower": (1e-12, -50.0),
        "upper": (1e12, 50.0),
    },
    {
        "name": "anchored power decay",
        "func": low_anchored_power_decay,
        "param_names": ("y_cut", "delta_y", "p"),
        "p0_builder": p0_low_power_decay,
        "lower": (1e-12, -1e10, 0.05),
        "upper": (1e12, 1e10, 50.0),
    },
    # {
    #     "name": "anchored exp-power",
    #     "func": low_anchored_exp_power,
    #     "param_names": ("y_cut", "A", "p"),
    #     "p0_builder": p0_low_exp_power,
    #     "lower": (
    #         1e-12,
    #         -1000.0,
    #         0.05,
    #     ),
    #     "upper": (
    #         1e12,
    #         1000.0,
    #         50.0,
    #     ),
    # },
]


# ============================================================
# High-branch candidate functions
#
# Every high candidate uses z = x/XCUT - 1 and therefore
# satisfies f_high(XCUT) = y_cut exactly.
# ============================================================

def high_anchored_power_law(
    x,
    y_cut,
    n,
):
    x = np.maximum(np.asarray(x, dtype=float),
        1e-12)

    return y_cut*(x/XCUT)**n

def high_anchored_linear(x, y_cut, a):
    z = high_coordinate(x)

    return y_cut + a*z


def high_anchored_quadratic(x, y_cut, a, b):
    z = high_coordinate(x)

    return y_cut + a*z + b*z**2

def high_anchored_exponential(x, y_cut, k):
    z = high_coordinate(x)

    return y_cut*safe_exp(k*z)

def high_anchored_exp_quadratic(x, y_cut, a, b):
    z = high_coordinate(x)

    return y_cut*safe_exp(a*z + b*z**2)

def high_anchored_shifted_power(x, y_cut, B, n,):
    z = high_coordinate(x)
    return y_cut*(1.0 + B*z)**n

def high_anchored_offset_power(x, y_cut, A, p,):
    z = high_coordinate(x)

    return y_cut + A*z**p

def high_anchored_logarithm( x, y_cut, A, B,):
    z = high_coordinate(x)

    return y_cut + A*np.log1p(B*z)


def p0_high_linear(x, y, y_cut):
    g = estimate_high_guesses(x, y, y_cut)

    return (g["linear_rate"],)


def p0_high_quadratic(x, y, y_cut):
    g = estimate_high_guesses(x, y, y_cut)

    return (g["linear_rate"],
        0.0)

def p0_high_exponential(x, y, y_cut):
    g = estimate_high_guesses(x, y, y_cut)

    return (g["log_rate"],)


def p0_high_exp_quadratic(x, y, y_cut):
    g = estimate_high_guesses(x, y, y_cut)

    return (g["log_rate"],
        0.0)

def p0_high_stretched_exp(x, y, y_cut):
    g = estimate_high_guesses(x, y, y_cut)

    return (np.log(g["ratio"]),
        1.0)


def p0_high_shifted_power(x, y, y_cut):
    g = estimate_high_guesses(x, y, y_cut)

    B = 1.0
    denominator = np.log1p(B*g["z_max"])

    if abs(denominator) < 1e-12:
        n = 1.0
    else:
        n = np.log(g["ratio"])/denominator

    return (B, np.clip(n, -50.0, 50.0))


def p0_high_offset_power(x, y, y_cut):
    g = estimate_high_guesses(x, y, y_cut)

    return (g["linear_rate"], 1.0)


def p0_high_logarithm(x, y, y_cut):
    g = estimate_high_guesses(x, y, y_cut)

    return (g["linear_rate"], 1.0)

def p0_high_power_law(x_high, y_high, y_cut,):
    x_high = np.asarray(x_high, dtype=float)
    y_high = np.asarray(y_high, dtype=float)

    mask = (np.isfinite(x_high)
        & np.isfinite(y_high)
        & (x_high > XCUT)
        & (y_high > 0.0))

    log_x_ratio = np.log(x_high[mask]/XCUT)
    log_y_ratio = np.log(y_high[mask]/y_cut)
    denominator = np.dot(log_x_ratio,log_x_ratio)

    if denominator <= 1e-14:
        n_guess = 1.0
    else:
        # Intercept is fixed at log(y_cut).
        n_guess = (np.dot(    log_x_ratio,     log_y_ratio, )/ denominator)

    return (np.clip(n_guess, -50.0, 50.0))


HIGH_MODEL_SPECS = [
    {
        "name": "anchored power law",
        "func": high_anchored_power_law,
        "param_names": ("n",),
        "p0_builder": p0_high_power_law,
        "lower": (-50.0,),
        "upper": (50.0,),
    },
    {
        "name": "anchored linear",
        "func": high_anchored_linear,
        "param_names": ("a",),
        "p0_builder": p0_high_linear,
        "lower": (-1e10,),
        "upper": (1e10,),
    },
    {
        "name": "anchored quadratic",
        "func": high_anchored_quadratic,
        "param_names": ("a", "b"),
        "p0_builder": p0_high_quadratic,
        "lower": (-1e10, -1e10),
        "upper": (1e10, 1e10),
    },
    {
        "name": "anchored exponential",
        "func": high_anchored_exponential,
        "param_names": ("k",),
        "p0_builder": p0_high_exponential,
        "lower": (-1000.0,),
        "upper": (1000.0,),
    },
    {
        "name": "anchored exp-quadratic",
        "func": high_anchored_exp_quadratic,
        "param_names": ("a", "b"),
        "p0_builder": p0_high_exp_quadratic,
        "lower": (-1000.0, -1000.0),
        "upper": (1000.0, 1000.0),
    },
    {
        "name": "anchored shifted power",
        "func": high_anchored_shifted_power,
        "param_names": ("B", "n"),
        "p0_builder": p0_high_shifted_power,
        "lower": (1e-8, -50.0),
        "upper": (1e4, 50.0),
    },
    {
        "name": "anchored offset power",
        "func": high_anchored_offset_power,
        "param_names": ("A", "p"),
        "p0_builder": p0_high_offset_power,
        "lower": (-1e10, 0.05),
        "upper": (1e10, 20.0),
    },
    {
        "name": "anchored logarithm",
        "func": high_anchored_logarithm,
        "param_names": ("A", "B"),
        "p0_builder": p0_high_logarithm,
        "lower": (-1e10, 1e-8),
        "upper": (1e10, 1e4),
    },
]

# ============================================================
# Sequential fit functions
# ============================================================

def fit_low_candidate(
    spec,
    x_low,
    y_low,
):
    x_low, y_low = valid_fit_data(x_low,
        y_low)

    n_params = len(spec["param_names"])

    if len(x_low) < n_params + MIN_EXTRA_POINTS:
        return {"failed": True, "name": spec["name"], "error": (f"need at least "
                f"{n_params + MIN_EXTRA_POINTS} points")}

    guesses = estimate_low_guesses(x_low, y_low)
    p0 = clip_p0(spec["p0_builder"](guesses), spec["lower"], spec["upper"])

    try:
        popt, pcov = curve_fit(make_log_fit_func(spec["func"]), x_low, np.log(y_low), p0=p0, bounds=(    spec["lower"],     spec["upper"], ), maxfev=MAXFEV)
    except Exception as error:
        return {"failed": True, "name": spec["name"], "error": str(error)}

    if not is_positive_over_interval(spec["func"],
        popt,
        float(np.min(x_low)),
        XCUT,):
        return {"failed": True, "name": spec["name"], "error": (    "fitted low branch is non-positive "
                "or non-finite")}

    y_cut = float(spec["func"](np.array([XCUT]), *popt)[0])

    y_pred = spec["func"](x_low,
        *popt)

    return {
        "failed": False,
        "name": spec["name"],
        "spec": spec,
        "popt": np.asarray(popt, dtype=float),
        "pcov": pcov,
        "x": x_low,
        "y": y_low,
        "y_pred": y_pred,
        "y_cut": y_cut,
        "rmse": log_rmse(y_low, y_pred),
    }


def fit_high_candidate(
    spec,
    x_high,
    y_high,
    y_cut,
):
    x_high, y_high = valid_fit_data(x_high,
        y_high)

    n_params = len(spec["param_names"])

    if len(x_high) < n_params + MIN_EXTRA_POINTS:
        return {"failed": True, "name": spec["name"], "error": (    f"need at least "
                f"{n_params + MIN_EXTRA_POINTS} points")}

    def anchored_func(x, *params):
        return spec["func"](x, y_cut, *params)

    p0 = clip_p0(spec["p0_builder"](x_high, y_high, y_cut), spec["lower"], spec["upper"])

    try:
        popt, pcov = curve_fit(make_log_fit_func(anchored_func), x_high, np.log(y_high), p0=p0, bounds=(    spec["lower"],     spec["upper"], ), maxfev=MAXFEV)
    except Exception as error:
        return {"failed": True, "name": spec["name"], "error": str(error),}

    if not is_positive_over_interval(spec["func"],
        popt,
        XCUT,
        float(np.max(x_high)),
        y_cut=y_cut,):
        return {"failed": True, "name": spec["name"], "error": (    "fitted high branch is non-positive "
                "or non-finite")}

    y_pred = anchored_func(x_high,
        *popt)

    continuity_value = float(anchored_func(np.array([XCUT]), *popt)[0])

    return {
        "failed": False,
        "name": spec["name"],
        "spec": spec,
        "popt": np.asarray(popt, dtype=float),
        "pcov": pcov,
        "x": x_high,
        "y": y_high,
        "y_pred": y_pred,
        "rmse": log_rmse(y_high, y_pred),
        "continuity_value": continuity_value,
    }


def fit_all_combinations(
    x_low,
    y_low,
    x_high,
    y_high,
):
    print()
    print("="*180)
    print("Sequential continuous pressure-correction fits")
    print(f"Low points      : {len(x_low)}")
    print(f"High points     : {len(x_high)}")
    print(f"Low candidates  : {len(LOW_MODEL_SPECS)}")
    print(f"High candidates : {len(HIGH_MODEL_SPECS)}")
    print("Combinations    : "
        f"{len(LOW_MODEL_SPECS)*len(HIGH_MODEL_SPECS)}")
    print("="*180)

    results = []

    for low_spec in LOW_MODEL_SPECS:
        low_result = fit_low_candidate(low_spec, x_low, y_low)

        if low_result["failed"]:
            print(    f"LOW {low_spec['name']:30s} FAILED: "
                f"{low_result['error']}"
            )
            continue

        print()
        print(f"LOW {low_result['name']:30s} "
            f"RMSE={low_result['rmse']:.8g}  "
            f"f(xc)={low_result['y_cut']:.8g}  "
            f"params="
            f"{np.array2string(low_result['popt'], precision=8)}"
        )

        for high_spec in HIGH_MODEL_SPECS:
            high_result = fit_high_candidate(    high_spec,     x_high,     y_high,     low_result["y_cut"], )

            if high_result["failed"]:
                print(        f"    HIGH {high_spec['name']:32s} FAILED: "
                    f"{high_result['error']}"
                )
                continue

            y_true_all = np.concatenate([
                low_result["y"],     high_result["y"], ])

            y_pred_all = np.concatenate([
                low_result["y_pred"],     high_result["y_pred"], ])

            total_rmse = log_rmse(    y_true_all,     y_pred_all, )

            mean_rmse = 0.5*(    low_result["rmse"]
                + high_result["rmse"]
            )

            continuity_error = (    high_result["continuity_value"]
                - low_result["y_cut"]
            )

            n_parameters = (    len(low_result["popt"])
                + len(high_result["popt"])
            )

            result = {    "low": low_result,     "high": high_result,     "low_name": low_result["name"],     "high_name": high_result["name"],     "y_cut": low_result["y_cut"],     "rmse_low": low_result["rmse"],     "rmse_high": high_result["rmse"],     "rmse_all": total_rmse,     "mean_rmse": mean_rmse,     "continuity_error": continuity_error,     "n_parameters": n_parameters, }

            results.append(result)

            print(    f"    HIGH {high_result['name']:32s} "
                f"total={total_rmse:.8g}  "
                f"low={low_result['rmse']:.8g}  "
                f"high={high_result['rmse']:.8g}  "
                f"mean={mean_rmse:.8g}  "
                f"k={n_parameters}  "
                f"continuity_error={continuity_error:.3e}  "
                f"params="
                f"{np.array2string(high_result['popt'], precision=8)}"
            )

    results.sort(key=lambda item: item["rmse_all"])

    if results:
        best = results[0]

        print("-"*180)
        print("BEST: "
            f"low={best['low_name']}, "
            f"high={best['high_name']}  "
            f"total={best['rmse_all']:.8g}  "
            f"low={best['rmse_low']:.8g}  "
            f"high={best['rmse_high']:.8g}"
        )

    return results


# ============================================================
# Equation formatting
# ============================================================

def fmt_coeff(v):
    v = float(v)
    av = abs(v)

    if av >= 1000.0:
        return f"{v:.0f}"
    if av >= 100.0:
        return f"{v:.1f}"
    if av >= 10.0:
        return f"{v:.2f}"
    if av >= 1.0:
        return f"{v:.2f}"
    if av >= 0.1:
        return f"{v:.2f}"
    if av >= 0.01:
        return f"{v:.4f}"

    return f"{v:.2e}"


def format_low_equation(result):
    name = result["name"]
    p = result["popt"]

    if name == "constant":
        y_cut, = p
        return rf"$f_L(x)={fmt_coeff(y_cut)}$"

    if name == "anchored linear":
        y_cut, a = p
        return (r"$f_L=y_c+a u$, $u=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$a={fmt_coeff(a)}$"
        )

    if name == "anchored quadratic":
        y_cut, a, b = p
        return (r"$f_L=y_c+a u+b u^2$, $u=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$a={fmt_coeff(a)}$, "
            rf"$b={fmt_coeff(b)}$"
        )

    if name == "anchored exponential":
        y_cut, a = p
        return (r"$f_L=y_c\exp(a u)$, $u=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$a={fmt_coeff(a)}$"
        )

    if name == "anchored exp-quadratic":
        y_cut, a, b = p
        return (r"$f_L=y_c\exp(a u+b u^2)$"
            "\n"
            r"$u=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$a={fmt_coeff(a)}$, "
            rf"$b={fmt_coeff(b)}$"
        )

    if name == "anchored power law":
        y_cut, exponent = p
        return (r"$f_L=y_c(x/x_c)^p$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$p={fmt_coeff(exponent)}$"
        )

    if name == "anchored power decay":
        y_cut, delta_y, exponent = p
        return (r"$f_L=y_c+\Delta y[1-(x/x_c)^p]$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$\Delta y={fmt_coeff(delta_y)}$, "
            rf"$p={fmt_coeff(exponent)}$"
        )

    if name == "anchored exp-power":
        y_cut, A, exponent = p
        return (r"$f_L=y_c\exp\{A[(x/x_c)^p-1]\}$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$A={fmt_coeff(A)}$, "
            rf"$p={fmt_coeff(exponent)}$"
        )

    return (result["name"]
        + "\n"
        + np.array2string(p, precision=4))


def format_high_equation(result, y_cut):
    name = result["name"]
    p = result["popt"]

    if name == "anchored linear":
        a, = p
        return (r"$f_H=y_c+a z$, $z=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$a={fmt_coeff(a)}$"
        )

    if name == "anchored quadratic":
        a, b = p
        return (r"$f_H=y_c+a z+b z^2$, $z=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$a={fmt_coeff(a)}$, "
            rf"$b={fmt_coeff(b)}$"
        )

    if name == "anchored exponential":
        k, = p
        return (r"$f_H=y_c\exp(kz)$, $z=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$k={fmt_coeff(k)}$"
        )

    if name == "anchored exp-quadratic":
        a, b = p
        return (r"$f_H=y_c\exp(a z+b z^2)$"
            "\n"
            r"$z=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$a={fmt_coeff(a)}$, "
            rf"$b={fmt_coeff(b)}$"
        )

    if name == "anchored power law":
        n, = p

        return (r"$f_H=y_c(x/x_c)^n$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$n={fmt_coeff(n)}$"
        )

    if name == "anchored shifted power":
        B, exponent = p
        return (r"$f_H=y_c(1+Bz)^n$, $z=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$B={fmt_coeff(B)}$, "
            rf"$n={fmt_coeff(exponent)}$"
        )

    if name == "anchored offset power":
        A, exponent = p
        return (r"$f_H=y_c+A z^p$, $z=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$A={fmt_coeff(A)}$, "
            rf"$p={fmt_coeff(exponent)}$"
        )

    if name == "anchored logarithm":
        A, B = p
        return (r"$f_H=y_c+A\log(1+Bz)$"
            "\n"
            r"$z=x/x_c-1$"
            "\n"
            rf"$y_c={fmt_coeff(y_cut)}$, "
            rf"$A={fmt_coeff(A)}$, "
            rf"$B={fmt_coeff(B)}$"
        )

    return (result["name"]
        + "\n"
        + np.array2string(p, precision=4))


# ============================================================
# Plot and collect data
# ============================================================

fig, (ax, ax_error) = plt.subplots(
    2,
    1,
    figsize=(6, 6),
    height_ratios=[2.5, 1.0],
    sharex=True,
)

plotted_gravities = set()
plotted_meshes = set()
export_rows = []
all_x = []
all_y = []
all_meshes = []
all_gravities = []

for mesh_quality in MESH_LIST:
    base_style = mesh_styles.get(mesh_quality,
        dict(color="C0"))

    summary_lookup = load_mesh_summary(mesh_quality)

    throat_xy_um = throat_xy_um_for_mesh(mesh_quality)

    Lt = throat_L_um_for_mesh(mesh_quality)

    Rt = throat_xy_um
    Rt_m = Rt*1e-6
    Lt_m = Lt*1e-6

    for G in G_LIST:
        data, csv_path = load_pressure_dataset(mesh_quality, G)

        if data is None:
            print(    f"No valid P=0 data: "
                f"mesh={mesh_quality}, G={G} "
                f"-> {csv_path}"
            )
            continue

        R, Pcorr, Vb, Ub = data

        x = occupied_area(R, summary_lookup, throat_xy_um)

        Aw = np.array([
            summary_lookup[
                int(round(float(r)))
            ]["wetting_area_um2"]
            for r in R
        ], dtype=float)

        Lb = np.array([
            summary_lookup[
                int(round(float(r)))
            ]["bubble_length_um"]
            for r in R
        ], dtype=float)

        Rc = np.array([
            summary_lookup[
                int(round(float(r)))
            ]["curvature_radius_um"]
            for r in R
        ], dtype=float)

        At = (2.0*throat_xy_um)**2
        Vt = At*Lb
        Rc_m = Rc*1e-6
        Lb_m = Lb*1e-6

        sigma = 0.0662  # N/m
        Ca = (muw*np.abs(Ub))/(sigma)

        y = np.abs(Pcorr)  / (muw * Ub * Lb_m / Rc_m**2 )

        for i in range(len(R)):
            export_rows.append({
                "mesh_quality": mesh_quality,
                "gravity": G,
                "throat_radius_um": Rt,
                "throat_area_um2": float(At),
                "throat_length_um": Lt,
                "bubble_radius_um": float(R[i]),
                "bubble_velocity": float(Ub[i]),
                "bubble_volume_um3": float(Vb[i]),
                "pressure_correction": float(Pcorr[i]),
                "xvalues": float(x[i]),
                "yvalues": float(y[i]),
                "bubble_length_um": float(Lb[i]),
                "curvature_radius_um": float(Rc[i]),
                "wetting_area_um2": float(Aw[i]),
            })

        ax.scatter(x, y, 
            s=80, 
            marker=g_markers.get(G), 
            color=mesh_styles[mesh_quality]["color"], 
            edgecolor="white",
            linewidths=0.6,
            )

        plotted_gravities.add(G)
        plotted_meshes.add(mesh_quality)

        all_x.extend(x.tolist())
        all_y.extend(y.tolist())
        all_meshes.extend([mesh_quality] * len(x))
        all_gravities.extend([G] * len(x))

write_raw_fit_data_csv(
    export_rows,
    RAW_EXPORT_CSV,
    XCUT,
)
write_pressure_correction_summary_csv(
    export_rows,
    PRESSURE_CORRECTION_SUMMARY_CSV,
    MESH_LIST,
)

# ============================================================
# Split, fit, and rank
# ============================================================

all_x = np.asarray(all_x, dtype=float)
all_y = np.asarray(all_y, dtype=float)

base_mask = (
    np.isfinite(all_x)
    & np.isfinite(all_y)
    & (all_x > 0.0)
    & (all_y > 0.0)
)

low_mask = (
    base_mask
    & (all_x < XCUT)
)

high_mask = (
    base_mask
    & (all_x > XCUT)
)

x_low = all_x[low_mask]
y_low = all_y[low_mask]

x_high = all_x[high_mask]
y_high = all_y[high_mask]

if len(x_low) < 4:
    raise RuntimeError(f"Not enough low-x points: {len(x_low)}")

if len(x_high) < 4:
    raise RuntimeError(f"Not enough high-x points: {len(x_high)}")

print()
print(
    f"Low branch: {len(x_low)} points over "
    f"{np.min(x_low):.6g} <= x < {XCUT}"
)

print(
    f"High branch: {len(x_high)} points over "
    f"{XCUT} < x <= {np.max(x_high):.6g}"
)

fit_results = fit_all_combinations(
    x_low,
    y_low,
    x_high,
    y_high,
)

if not fit_results:
    raise RuntimeError("All continuous pressure-correction fits failed.")

best_pair = fit_results[0]
best_low = best_pair["low"]
best_high = best_pair["high"]

print()
print("Best overall continuous pressure-correction fit")
print("="*180)
print(f"Selected low model : {best_pair['low_name']}")
print(f"Selected high model: {best_pair['high_name']}")
print(f"Total log-RMSE     : {best_pair['rmse_all']:.8g}")
print(f"Mean log-RMSE      : {best_pair['mean_rmse']:.8g}")
print(f"Low log-RMSE       : {best_pair['rmse_low']:.8g}")
print(f"High log-RMSE      : {best_pair['rmse_high']:.8g}")
print(f"Number parameters  : {best_pair['n_parameters']}")
print(f"f_low(XCUT)        : {best_pair['y_cut']:.8g}")
print(
    f"f_high(XCUT)       : "
    f"{best_high['continuity_value']:.8g}"
)
print(
    f"Continuity error   : "
    f"{best_pair['continuity_error']:.3e}"
)
print(
    "Low parameters     : "
    + ", ".join(f"{name}={value:.8g}"
        for name, value in zip(best_low["spec"]["param_names"], best_low["popt"]))
)
print(
    "High parameters    : "
    + ", ".join(f"{name}={value:.8g}"
        for name, value in zip(best_high["spec"]["param_names"], best_high["popt"]))
)

print()
print("Top 10 continuous combinations")
print("="*180)

for index, result in enumerate(
    fit_results[:10],
    start=1,
):
    print(f"{index:2d}. "
        f"total={result['rmse_all']:.8g}  "
        f"mean={result['mean_rmse']:.8g}  "
        f"low={result['rmse_low']:.8g}  "
        f"high={result['rmse_high']:.8g}  "
        f"k={result['n_parameters']}  "
        f"lowModel={result['low_name']:30s}  "
        f"highModel={result['high_name']:32s}  "
        f"f(XCUT)={result['y_cut']:.8g}")


# ============================================================
# Plot the best continuous pair
# ============================================================

xfit_low = np.linspace(
    np.nanmin(x_low),
    XCUT,
    400,
)

xfit_high = np.linspace(
    XCUT,
    np.nanmax(x_high),
    400,
)

yfit_low = best_low["spec"]["func"](
    xfit_low,
    *best_low["popt"],
)

yfit_high = best_high["spec"]["func"](
    xfit_high,
    best_pair["y_cut"],
    *best_high["popt"],
)

fit_mask = low_mask | high_mask
x_fit = all_x[fit_mask]
y_fit = all_y[fit_mask]
fit_meshes = np.asarray(all_meshes, dtype=object)[fit_mask]
fit_gravities = np.asarray(all_gravities, dtype=int)[fit_mask]
y_fit_model = np.empty_like(y_fit)
low_fit_mask = x_fit < XCUT
y_fit_model[low_fit_mask] = best_low["spec"]["func"](
    x_fit[low_fit_mask],
    *best_low["popt"],
)
y_fit_model[~low_fit_mask] = best_high["spec"]["func"](
    x_fit[~low_fit_mask],
    best_pair["y_cut"],
    *best_high["popt"],
)
relative_error = 100.0 * (y_fit / y_fit_model - 1.0)

ax.plot(
    xfit_low,
    yfit_low,
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    alpha=MODEL_ALPHA,
    label=f"Best fit: x < {XCUT:.2f}",
)

ax.plot(
    xfit_high,
    yfit_high,
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    alpha=MODEL_ALPHA,
    label=f"Best fit: x > {XCUT:.2f}",
)

# ax.axvline(
#     XCUT,
#     color="k",
#     linestyle=":",
#     linewidth=1.6,
# )

# ============================================================
# Labels and layout
# ============================================================

mesh_label_str = ", ".join(MESH_LIST)

# ax.set_title("Viscous pressure drop", fontsize=12)

ax.set_ylabel(r"Viscous pressure $f_{p,ij}$ [-]", fontsize=14)

ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)

ax.set_xlim(0, 2.8)
ax.set_ylim(10e-2, 6e3)
ax.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")
ax.set_xscale("linear")
ax.set_yscale("log")

ax_error.axhline(0.0, color="0.6", linewidth=1.0, zorder=1)

for mesh_quality in MESH_LIST:
    for G in G_LIST:
        mask = (fit_meshes == mesh_quality) & (fit_gravities == G)
        if not np.any(mask):
            continue

        ax_error.scatter(
            x_fit[mask],
            relative_error[mask],
            s=80,
            marker=g_markers.get(G), 
            color=mesh_styles[mesh_quality]["color"], 
            edgecolor="white",
            linewidths=0.6,
            zorder=2,
        )

error_limit = max(5.0, 5.0 * np.ceil(np.max(np.abs(relative_error)) / 5.0))
ax_error.set_xlabel(r"Relative bubble length $l_{b,ij}^*$ [-]", fontsize=14)
ax_error.set_ylabel("Fiterror [%]", fontsize=14)
ax_error.tick_params(axis="both", which="major", labelsize=12)
ax_error.tick_params(axis="both", which="minor", labelsize=12)
ax_error.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")
ax_error.set_xlim(0, 2.8)
ax_error.set_ylim(-error_limit, error_limit)


# ============================================================
# Legends
# ============================================================

def unique_by_label(handles):
    out = {}

    for handle in handles:
        label = handle.get_label()

        if label not in out:
            out[label] = handle

    return list(out.values())


mesh_handles = []

for mesh_quality in MESH_LIST:
    if mesh_quality not in plotted_meshes:
        continue

    Lt = throat_L_um_for_mesh(mesh_quality)
    Rt = throat_xy_um_for_mesh(mesh_quality)

    mesh_handles.append(Line2D([0], [0], 
            color=mesh_styles[mesh_quality]["color"], 
            linestyle="None", 
            marker="^", 
            markerfacecolor=mesh_styles[mesh_quality]["color"],
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=9,
            label=rf"${Lt:.0f}\qquad {Rt:.0f}$")
            )

g_handles = [
    Line2D([0],
        [0],
        color="k",
        linestyle="None",
        marker=g_markers.get(g, "o"),
        markersize=7,
        markeredgecolor="k",
        label=f"{g}G")
    for g in G_LIST
    if g in plotted_gravities
]

mesh_bbox = (0.98, 0.02)
g_bbox = (0.98, 0.02)
l_bbox = (0.52, 0.98)

mesh_legend = ax.legend(
    handles=mesh_handles,
    title=(r"$\quad l_{ij}\,[\mu\mathrm{m}]"
        r"\quad r_{ij}\,[\mu\mathrm{m}]$"),
    loc="lower right",
    bbox_to_anchor=mesh_bbox,
    borderaxespad=0.0,
    fontsize=12,
    title_fontsize=12,
)

mesh_legend._legend_box.align = "left"
ax.add_artist(mesh_legend)

# g_legend = ax.legend(
#     handles=g_handles,
#     title="Gravity",
#     loc="lower right",
#     bbox_to_anchor=g_bbox,
#     borderaxespad=0.0,
#     fontsize=12,
#     title_fontsize=12,
# )

# g_legend._legend_box.align = "left"
# ax.add_artist(g_legend)

fit_handles = [
    Line2D([0],
        [0],
        color="k",
        linestyle="--",
        linewidth=1.5,
        label="Model fit",
        ),
]

lines_legend = ax.legend(
    handles=fit_handles,
    loc="upper center",
    bbox_to_anchor=l_bbox,
    borderaxespad=0.0,
    fontsize=12,
)

ax.add_artist(lines_legend)


plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/model_viscouspressure.png", dpi=300)
plt.show()
