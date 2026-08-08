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
#   y_scaled = |Ub / Uscale|
#              * (Rc/(0.5Lb))^n
#              * (Rt/Lt)^m
#
# Uscale is either the Stokes or Hadamard-Rybczynski velocity.
#
# Several monotonic low-branch functions are tested, including
# explicit linear-only and cubic-only logarithmic decays. For every
# candidate, the complete low-plus-high model is fitted jointly.
# The fitted low branch determines the common value at XCUT, and
# that value is used as the amplitude of the high rational tail.
#
# Every candidate therefore satisfies:
#
#   f(0) is fitted
#   f_low(XCUT) = f_high(XCUT) exactly
#   f(x) decreases monotonically on both branches
#   f(x) -> 0 as x -> infinity
# ============================================================

RUN = "G18"
P_FIXED = 0
G_LIST = [1, 50, 100]
STOKES = True

MESH_LIST = [
    "pill2normal25_quart",
    "pill2short25_quart",
    "pill2normal40_quart",
    "pill2short40_quart",
    "pill2normal50_quart",
]

mesh_labels = {
    "pill2normal25_quart": r"$25µm,\, 200µm$",
    "pill2short25_quart": r"$25µm,\, 100µm$",
    "pill2normal40_quart": r"$40µm,\, 200µm$",
    "pill2short40_quart": r"$40µm,\, 100µm$",
    "pill2normal50_quart": r"$50µm,\, 200µm$",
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
}

MODEL_COLOR = "C3"
MODEL_ALPHA = 0.8
MODEL_LW = 2.0

muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81
sigma = 0.0662

film_thickness_factor = 0.99

X_MIN_FIT = 0.0
MAXFEV = 200000
XCUT = 1.0


# ============================================================
# Search powers
# ============================================================

N_POWERS = [
    Fraction(0, 1),
    # Fraction(-4, 1), Fraction(-3, 1), Fraction(-2, 1), Fraction(-1, 1),
    # Fraction(-3, 4), Fraction(-2, 3), Fraction(-1, 2),
    # Fraction(-1, 3), Fraction(-1, 4),
    # Fraction(1, 4), Fraction(1, 3), Fraction(1, 2),
    # Fraction(2, 3), Fraction(3, 4),
    # Fraction(1, 1), Fraction(2, 1), Fraction(3, 1), Fraction(4, 1),
]

M_POWERS = [
    Fraction(0, 1),
    # Fraction(-4, 1), Fraction(-3, 1), Fraction(-2, 1), Fraction(-1, 1),
    # Fraction(-3, 4), Fraction(-2, 3), Fraction(-1, 2),
    # Fraction(-1, 3), Fraction(-1, 4),
    # Fraction(1, 4), Fraction(1, 3), Fraction(1, 2),
    # Fraction(2, 3), Fraction(3, 4),
    # Fraction(1, 1), Fraction(2, 1), Fraction(3, 1), Fraction(4, 1),
]

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()


# ============================================================
# IO helpers
# ============================================================

def gtag(G: int) -> str:
    return f"n{abs(G)}" if G < 0 else f"{G}"


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pill2normal25_quart" in mesh_quality or "pill2short25_quart" in mesh_quality:
        return 25.0
    if "pill2normal40_quart" in mesh_quality or "pill2short40_quart" in mesh_quality:
        return 40.0
    if "pill2normal50_quart" in mesh_quality:
        return 50.0

    raise RuntimeError(f"Throat radius not found for {mesh_quality}")


def throat_L_um_for_mesh(mesh_quality: str) -> float:
    if "normal" in mesh_quality:
        return 200.0
    if "short" in mesh_quality:
        return 100.0

    raise RuntimeError(f"Throat length not found for {mesh_quality}")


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
        / f"result_{mesh_quality}_{gtag(G)}G_{P_FIXED}Pa.csv"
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
                # Keep the same full-volume conversion used in your script.
                vb_val = 4.0 * float(row["bubbleVolume"]) * (1e6)**3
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

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Lb = row["bubble_length_um"]
        x[i] = 0.5 * Lb / (Rt*film_thickness_factor)

    return x


# ============================================================
# Velocity scales
# ============================================================

def HR_velocity(Vb_um3: np.ndarray, G: float = 1.0) -> np.ndarray:
    """Hadamard-Rybczynski terminal velocity [m/s]."""
    Vb_um3 = np.asarray(Vb_um3, dtype=float)

    if np.any(Vb_um3 < 0.0):
        raise ValueError("Bubble volume must be non-negative.")

    R_um = ((3.0 * Vb_um3) / (4.0 * np.pi))**(1.0 / 3.0)
    R_m = R_um * 1e-6

    viscosity_factor = (muw + mun) / (2.0 * muw + 3.0 * mun)

    return (
        (2.0 / 3.0)
        * R_m**2
        * (g0 * G)
        * drho
        / muw
        * viscosity_factor
    )


def stokes_velocity(Vb_um3: np.ndarray, G: float = 1.0) -> np.ndarray:
    """Stokes terminal velocity [m/s] for a no-slip sphere."""
    Vb_um3 = np.asarray(Vb_um3, dtype=float)

    if np.any(Vb_um3 < 0.0):
        raise ValueError("Bubble volume must be non-negative.")

    R_um = ((3.0 * Vb_um3) / (4.0 * np.pi))**(1.0 / 3.0)
    R_m = R_um * 1e-6

    return (
        (2.0 / 9.0)
        * R_m**2
        * (g0 * G)
        * drho
        / muw
    )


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

    return float(
        np.sqrt(
            np.mean(
                (
                    np.log(y_true[mask])
                    - np.log(y_pred[mask])
                )**2
            )
        )
    )


def make_log_fit_func(func):
    def wrapped(x, *params):
        y = func(x, *params)
        return np.log(np.maximum(y, 1e-300))

    return wrapped



# ============================================================
# Continuous candidate models
# ============================================================

def scaled_coordinate(x):
    """Return the low-branch coordinate s = x/XCUT clipped to [0, 1]."""
    x = np.asarray(x, dtype=float)
    return np.clip(x / XCUT, 0.0, 1.0)


def low_log_linear(x, y0, A):
    """
    f_L(x) = y0 exp[-A (x/XCUT)]

    This is the linear-only logarithmic decay model. It has a
    nonzero initial slope when A > 0 and is positive and monotonic.
    """
    s = scaled_coordinate(x)
    return y0 * np.exp(-A * s)


def low_log_cubic(x, y0, D):
    """
    f_L(x) = y0 exp[-D (x/XCUT)^3]

    This is the cubic-only logarithmic decay model. It has zero
    slope at x = 0 and becomes progressively steeper near XCUT.
    """
    s = scaled_coordinate(x)
    return y0 * np.exp(-D * s**3)


def low_stretched_exponential(x, y0, A, p):
    """
    f_L(x) = y0 exp[-A (x/XCUT)^p]

    Positive and monotonically decreasing for y0, A, p > 0.
    The lower bound p > 1 gives zero slope as x -> 0.
    """
    s = scaled_coordinate(x)
    return y0 * np.exp(-A * s**p)


def low_anchored_power(x, y_cut, delta_y, p):
    """
    f_L(x) = y_cut + delta_y [1 - (x/XCUT)^p]

    f_L(0) = y_cut + delta_y
    f_L(XCUT) = y_cut
    """
    s = scaled_coordinate(x)
    return y_cut + delta_y * (1.0 - s**p)


def low_rational_power(x, y0, A, p, q):
    """
    f_L(x) = y0 / [1 + A (x/XCUT)^p]^q

    Positive and monotonically decreasing for positive parameters.
    """
    s = scaled_coordinate(x)
    return y0 / (1.0 + A * s**p)**q


def low_two_term_log_decay(x, y0, A, D):
    """
    f_L(x) = y0 exp[-A s - D s^3], where s = x/XCUT.

    For y0 > 0 and A, D >= 0:
      - f_L is positive,
      - f_L is monotonically decreasing,
      - f_L(0) = y0,
      - f_L(XCUT) = y0 exp(-A - D).
    """
    s = scaled_coordinate(x)
    return y0 * np.exp(-A*s - D*s**3)


def log_linear_p0(y0_guess, y_cut_guess):
    A_guess = max(np.log(y0_guess / y_cut_guess), 1e-3)
    return (y0_guess, A_guess)


def log_cubic_p0(y0_guess, y_cut_guess):
    D_guess = max(np.log(y0_guess / y_cut_guess), 1e-3)
    return (y0_guess, D_guess)


def stretched_exponential_p0(y0_guess, y_cut_guess):
    A_guess = max(np.log(y0_guess / y_cut_guess), 1e-3)
    return (y0_guess, A_guess, 2.0)


def anchored_power_p0(y0_guess, y_cut_guess):
    return (
        y_cut_guess,
        max(y0_guess - y_cut_guess, 1e-4),
        2.0,
    )


def rational_power_p0(y0_guess, y_cut_guess):
    A_guess = max(y0_guess / y_cut_guess - 1.0, 1e-3)
    return (y0_guess, A_guess, 2.0, 1.0)


def two_term_log_decay_p0(y0_guess, y_cut_guess):
    total_decay = max(
        np.log(y0_guess / y_cut_guess),
        1e-3,
    )

    return (
        y0_guess,
        0.75*total_decay,
        0.25*total_decay,
    )


LOW_MODEL_SPECS = [
    {
        "name": "linear-only log decay",
        "func": low_log_linear,
        "param_names": ("y0", "A"),
        "p0_builder": log_linear_p0,
        "lower": (1e-8, 1e-8),
        "upper": (10.0, 50.0),
        "value_at_zero": lambda pars: pars[0],
        "value_at_cut": lambda pars: pars[0] * np.exp(-pars[1]),
    },
    {
        "name": "cubic-only log decay",
        "func": low_log_cubic,
        "param_names": ("y0", "D"),
        "p0_builder": log_cubic_p0,
        "lower": (1e-8, 1e-8),
        "upper": (10.0, 50.0),
        "value_at_zero": lambda pars: pars[0],
        "value_at_cut": lambda pars: pars[0] * np.exp(-pars[1]),
    },
    {
        "name": "stretched exponential",
        "func": low_stretched_exponential,
        "param_names": ("y0", "A", "p"),
        "p0_builder": stretched_exponential_p0,
        "lower": (1e-8, 1e-8, 1.01),
        "upper": (10.0, 50.0, 20.0),
        "value_at_zero": lambda pars: pars[0],
        "value_at_cut": lambda pars: pars[0] * np.exp(-pars[1]),
    },
    {
        "name": "anchored power decay",
        "func": low_anchored_power,
        "param_names": ("y_cut", "delta_y", "p"),
        "p0_builder": anchored_power_p0,
        "lower": (1e-10, 0.0, 1.01),
        "upper": (10.0, 10.0, 20.0),
        "value_at_zero": lambda pars: pars[0] + pars[1],
        "value_at_cut": lambda pars: pars[0],
    },
    {
        "name": "rational power decay",
        "func": low_rational_power,
        "param_names": ("y0", "A", "p", "q"),
        "p0_builder": rational_power_p0,
        "lower": (1e-8, 1e-8, 1.01, 0.05),
        "upper": (10.0, 1e4, 20.0, 20.0),
        "value_at_zero": lambda pars: pars[0],
        "value_at_cut": lambda pars: pars[0] / (1.0 + pars[1])**pars[3],
    },
    {
        "name": "two-term log decay",
        "func": low_two_term_log_decay,
        "param_names": ("y0", "A", "D"),
        "p0_builder": two_term_log_decay_p0,
        "lower": (1e-8, 0.0, 0.0),
        "upper": (10.0, 50.0, 50.0),
        "value_at_zero": lambda pars: pars[0],
        "value_at_cut": lambda pars: (pars[0] * np.exp(-pars[1] - pars[2])),
    },
]


def fit_high_branch(x, y_cut, B_high, n_high):
    """
    Rational high-x tail anchored at the value from the low branch:

        f_H(x) = y_cut / [1 + B_high(x/XCUT - 1)]^n_high

    Thus f_H(XCUT) = y_cut exactly and f_H -> 0 for large x.
    """
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / XCUT - 1.0, 0.0)
    return y_cut / (1.0 + B_high * z)**n_high


def make_joint_piecewise_function(spec):
    """Create a complete continuous model for one low-branch candidate."""
    n_low_parameters = len(spec["param_names"])

    def joint_model(x, *parameters):
        low_parameters = parameters[:n_low_parameters]
        B_high, n_high = parameters[n_low_parameters:]

        y_low = spec["func"](x, *low_parameters)
        y_cut = float(spec["value_at_cut"](low_parameters))
        y_high = fit_high_branch(x, y_cut, B_high, n_high)

        x_array = np.asarray(x, dtype=float)
        return np.where(x_array <= XCUT, y_low, y_high)

    return joint_model


def valid_branch_data(x, y, high_branch=False):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & (y > 0.0)
    )

    if high_branch:
        mask &= x > XCUT
    else:
        mask &= x > X_MIN_FIT
        mask &= x <= XCUT

    return x[mask], y[mask]


def estimate_endpoint_values(x_low, y_low, x_high, y_high):
    """Data-driven initial estimates of f(0) and f(XCUT)."""
    low_order = np.argsort(x_low)
    low_count = min(12, len(x_low))
    y0_guess = float(np.median(y_low[low_order[:low_count]]))
    y0_guess = np.clip(y0_guess, 1e-6, 10.0)

    x_data = np.concatenate([x_low, x_high])
    y_data = np.concatenate([y_low, y_high])
    nearest_indices = np.argsort(np.abs(x_data - XCUT))[:12]
    y_cut_guess = float(np.median(y_data[nearest_indices]))
    y_cut_guess = np.clip(y_cut_guess, 1e-12, 0.999999 * y0_guess)

    return y0_guess, y_cut_guess


def fit_joint_candidate(spec, x_low, y_low, x_high, y_high):
    """Fit one complete low-plus-high continuous candidate in log space."""
    x_low, y_low = valid_branch_data(x_low, y_low, high_branch=False)
    x_high, y_high = valid_branch_data(x_high, y_high, high_branch=True)

    if len(x_low) < 4 or len(x_high) < 4:
        return None

    x_data = np.concatenate([x_low, x_high])
    y_data = np.concatenate([y_low, y_high])

    y0_guess, y_cut_guess = estimate_endpoint_values(
        x_low,
        y_low,
        x_high,
        y_high,
    )

    low_p0 = tuple(spec["p0_builder"](y0_guess, y_cut_guess))
    p0 = low_p0 + (5.0, 1.5)
    lower_bounds = tuple(spec["lower"]) + (1e-8, 0.05)
    upper_bounds = tuple(spec["upper"]) + (1e4, 50.0)

    joint_func = make_joint_piecewise_function(spec)

    try:
        popt, pcov = curve_fit(
            make_log_fit_func(joint_func),
            x_data,
            np.log(y_data),
            p0=p0,
            bounds=(lower_bounds, upper_bounds),
            maxfev=MAXFEV,
        )
    except Exception as error:
        return {
            "name": spec["name"],
            "failed": True,
            "error": str(error),
        }

    n_low_parameters = len(spec["param_names"])
    low_parameters = np.asarray(popt[:n_low_parameters], dtype=float)
    B_high, n_high = popt[n_low_parameters:]

    y_zero = float(spec["value_at_zero"](low_parameters))
    y_cut = float(spec["value_at_cut"](low_parameters))

    y_pred_low = spec["func"](x_low, *low_parameters)
    y_pred_high = fit_high_branch(x_high, y_cut, B_high, n_high)
    y_pred_all = joint_func(x_data, *popt)

    rmse_low = rmse_log(y_low, y_pred_low)
    rmse_high = rmse_log(y_high, y_pred_high)
    rmse_all = rmse_log(y_data, y_pred_all)
    mean_rmse = 0.5 * (rmse_low + rmse_high)

    if (
        not np.isfinite(y_zero)
        or not np.isfinite(y_cut)
        or y_zero <= 0.0
        or y_cut <= 0.0
    ):
        return {
            "name": spec["name"],
            "failed": True,
            "error": "non-positive endpoint produced by fitted parameters",
        }

    return {
        "name": spec["name"],
        "spec": spec,
        "joint_func": joint_func,
        "popt": popt,
        "pcov": pcov,
        "low_parameters": low_parameters,
        "B_high": float(B_high),
        "n_high": float(n_high),
        "y_zero": y_zero,
        "y_cut": y_cut,
        "rmse_low": rmse_low,
        "rmse_high": rmse_high,
        "rmse_all": rmse_all,
        "mean_rmse": mean_rmse,
        "n_parameters": len(popt),
        "failed": False,
    }


def fit_all_joint_models(x_low, y_low, x_high, y_high, branch_name=""):
    """Fit, print, rank, and return all continuous candidate combinations."""
    x_low_valid, _ = valid_branch_data(x_low, y_low, high_branch=False)
    x_high_valid, _ = valid_branch_data(x_high, y_high, high_branch=True)

    print("\n" + "=" * 140)
    print(f"Continuous candidate fits for {branch_name}")
    print(f"Low points : {len(x_low_valid)}")
    print(f"High points: {len(x_high_valid)}")
    print("=" * 140)

    results = []

    for spec in LOW_MODEL_SPECS:
        result = fit_joint_candidate(
            spec,
            x_low,
            y_low,
            x_high,
            y_high,
        )

        if result is None:
            print(f"{spec['name']:28s} FAILED: not enough valid data")
            continue

        if result["failed"]:
            print(f"{spec['name']:28s} FAILED: {result['error']}")
            continue

        results.append(result)

        print(
            f"{result['name']:28s} "
            f"total={result['rmse_all']:.8g}  "
            f"low={result['rmse_low']:.8g}  "
            f"high={result['rmse_high']:.8g}  "
            f"mean={result['mean_rmse']:.8g}  "
            f"f(0)={result['y_zero']:.8g}  "
            f"f(xc)={result['y_cut']:.8g}  "
            f"params={np.array2string(result['popt'], precision=8)}"
        )

    results.sort(key=lambda item: item["rmse_all"])

    if not results:
        return []

    print("-" * 140)
    print(
        f"BEST {branch_name}: {results[0]['name']}  "
        f"total={results[0]['rmse_all']:.8g}  "
        f"low={results[0]['rmse_low']:.8g}  "
        f"high={results[0]['rmse_high']:.8g}"
    )

    return results


def format_low_equation(fit_result):
    """Format the selected low model for the existing plot text box."""
    name = fit_result["name"]
    pars = fit_result["low_parameters"]

    if name == "linear-only log decay":
        y0, A = pars
        return (
            r"$f_L(x)=y_0\exp[-A(x/x_c)]$"
            "\n"
            rf"$y_0={y0:.3g}$, $A={A:.3g}$"
        )

    if name == "cubic-only log decay":
        y0, D = pars
        return (
            r"$f_L(x)=y_0\exp[-D(x/x_c)^3]$"
            "\n"
            rf"$y_0={y0:.3g}$, $D={D:.3g}$"
        )

    if name == "stretched exponential":
        y0, A, p = pars
        return (
            r"$f_L(x)=y_0\exp[-A(x/x_c)^p]$"
            "\n"
            rf"$y_0={y0:.3g}$, $A={A:.3g}$, $p={p:.3g}$"
        )

    if name == "anchored power decay":
        y_cut, delta_y, p = pars
        return (
            r"$f_L(x)=y_c+\Delta y[1-(x/x_c)^p]$"
            "\n"
            rf"$y_c={y_cut:.3g}$, $\Delta y={delta_y:.3g}$, "
            rf"$p={p:.3g}$"
        )

    if name == "rational power decay":
        y0, A, p, q = pars
        return (
            r"$f_L(x)=\frac{y_0}{[1+A(x/x_c)^p]^q}$"
            "\n"
            rf"$y_0={y0:.3g}$, $A={A:.3g}$, "
            rf"$p={p:.3g}$, $q={q:.3g}$"
        )

    if name == "two-term log decay":
        y0, A, D = pars

        return (
            r"$f_L(x)=y_0\exp[-A(x/x_c)-D(x/x_c)^3]$"
            "\n"
            rf"$y_0={y0:.3g}$, $A={A:.3g}$, $D={D:.3g}$"
        )

    return (
        fit_result["name"]
        + "\n"
        + np.array2string(pars, precision=4)
    )

# ============================================================
# Load data
# ============================================================


rows = []
plotted_meshes = set()
plotted_gravities = set()

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Lt = throat_L_um_for_mesh(mesh_q)
    Rt_um = throat_xy_um

    for G in G_LIST:
        data, csv_path = load_dataset(mesh_q, G, P_FIXED)

        if data is None:
            print(
                f"Missing dataset: {mesh_q}_{gtag(G)}G_{P_FIXED}Pa "
                f"-> {csv_path}"
            )
            continue

        R_um, Ub, Vb, Qw, C = data

        x = occupied_fraction_from_summary(
            R_um,
            summary_lookup,
            throat_xy_um,
        )

        Ra = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        half_Lb = 0.5 * Lb

        # Average inlet water velocity. Qw is assumed to be in m^3/s.
        Rt_m = Rt_um * 1e-6
        A_inlet_m2 = (2.0 * Rt_m)**2
        Uw = Qw / A_inlet_m2

        if STOKES:
            Uscale = stokes_velocity(Vb, G)
        else:
            Uscale = HR_velocity(Vb, G)

        base_y = np.abs(Ub / Uscale)

        rows.append({
            "mesh_q": mesh_q,
            "G": G,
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
        plotted_gravities.add(G)

if not rows:
    raise RuntimeError("No data loaded.")


# ============================================================
# Scaling search
# ============================================================

def frac_str(value):
    if isinstance(value, Fraction):
        return str(value)
    return f"{value:g}"


def scaling_label(n_frac, m_frac):
    n = frac_str(n_frac)
    m = frac_str(m_frac)

    if STOKES:
        return (
            rf"$|u_b/y_{{S}}|"
            rf"(r_c/(0.5l_b))^{{{n}}}"
            rf"(r_{'ij'}/l_{'ij'})^{{{m}}}$"
        )

    return (
        rf"$|U_b/U_{{HR}}|"
        rf"(r_c/(0.5l_b))^{{{n}}}"
        rf"(r_{'ij'}/l_{'ij'})^{{{m}}}$"
    )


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

        y = (
            base_y
            * Ra_over_halfLb**n
            * Rt_over_Lt**m
        )

        base_mask = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x > X_MIN_FIT)
            & (y > 0.0)
        )

        low_mask = base_mask & (x <= XCUT)
        high_mask = base_mask & (x > XCUT)

        all_x_low.extend(x[low_mask].tolist())
        all_y_low.extend(y[low_mask].tolist())

        all_x_high.extend(x[high_mask].tolist())
        all_y_high.extend(y[high_mask].tolist())

        per_row_plot.append({
            "mesh_q": row["mesh_q"],
            "G": row["G"],
            "Rt": float(row["Rt"][0]),
            "x": x,
            "y": y,
        })

    return (
        np.asarray(all_x_low, dtype=float),
        np.asarray(all_y_low, dtype=float),
        np.asarray(all_x_high, dtype=float),
        np.asarray(all_y_high, dtype=float),
        per_row_plot,
    )



search_results = []

total = len(N_POWERS) * len(M_POWERS)
count = 0

print(f"Testing {total} velocity scalings...")
print(
    "Form: y_scaled = |Ub/Uscale| "
    "* (Rc/(0.5Lb))^n * (Rt/Lt)^m"
)
print(f"Split point: XCUT = {XCUT:.8f}")
print(f"Low-model candidates: {len(LOW_MODEL_SPECS)}")

for n_frac, m_frac in product(N_POWERS, M_POWERS):
    count += 1

    x_low, y_low, x_high, y_high, per_row_plot = (
        compute_scaled_y_for_rows(
            rows,
            n_frac,
            m_frac,
        )
    )

    candidate_results = fit_all_joint_models(
        x_low,
        y_low,
        x_high,
        y_high,
        branch_name=f"n={n_frac}, m={m_frac}",
    )

    if not candidate_results:
        continue

    best_for_scaling = candidate_results[0]

    search_results.append({
        "selection_rmse": best_for_scaling["rmse_all"],
        "combined_rmse": best_for_scaling["mean_rmse"],
        "rmse_all": best_for_scaling["rmse_all"],
        "rmse_low": best_for_scaling["rmse_low"],
        "rmse_high": best_for_scaling["rmse_high"],
        "n_frac": n_frac,
        "m_frac": m_frac,
        "n": float(n_frac),
        "m": float(m_frac),
        "label": scaling_label(n_frac, m_frac),
        "fit": best_for_scaling,
        "candidate_results": candidate_results,
        "x_low": x_low,
        "y_low": y_low,
        "x_high": x_high,
        "y_high": y_high,
        "per_row_plot": per_row_plot,
    })

    print(
        f"[{count:4d}/{total}] "
        f"n={str(n_frac):>5s}, m={str(m_frac):>5s}  "
        f"best={best_for_scaling['name']:24s}  "
        f"total={best_for_scaling['rmse_all']:.6g}  "
        f"low={best_for_scaling['rmse_low']:.6g}  "
        f"high={best_for_scaling['rmse_high']:.6g}"
    )

search_results.sort(key=lambda item: item["selection_rmse"])

if not search_results:
    raise RuntimeError("No valid continuous split candidates found.")

print("\nTop 30 split velocity scalings")
print("=" * 180)

for i, result in enumerate(search_results[:30], start=1):
    print(
        f"{i:2d}. totalRMSE={result['rmse_all']:.6g} | "
        f"meanRMSE={result['combined_rmse']:.6g} | "
        f"lowRMSE={result['rmse_low']:.6g} | "
        f"highRMSE={result['rmse_high']:.6g} | "
        f"lowModel={result['fit']['name']:24s} | "
        f"n={str(result['n_frac']):>5s} | "
        f"m={str(result['m_frac']):>5s} | "
        f"{result['label']}"
    )

best_case = search_results[0]
best_fit = best_case["fit"]
best_spec = best_fit["spec"]
low_parameters_fit = best_fit["low_parameters"]
B_high_fit = best_fit["B_high"]
n_high_fit = best_fit["n_high"]
y_zero_fit = best_fit["y_zero"]
y_cut_fit = best_fit["y_cut"]

print("\nBest overall continuous split fit")
print("=" * 180)
print(f"Selected low model: {best_fit['name']}")
print(f"Total RMSE       : {best_case['rmse_all']:.8g}")
print(f"Mean RMSE        : {best_case['combined_rmse']:.8g}")
print(f"Low RMSE         : {best_case['rmse_low']:.8g}")
print(f"High RMSE        : {best_case['rmse_high']:.8g}")
print(f"n scaling        : {best_case['n_frac']} = {best_case['n']:.8g}")
print(f"m scaling        : {best_case['m_frac']} = {best_case['m']:.8g}")
print(f"Scaling          : {best_case['label']}")
print(f"f(0)             : {y_zero_fit:.8g}")
print(f"f(XCUT)          : {y_cut_fit:.8g}")
print("f(infinity)      : 0")
print(
    "Low parameters  : "
    + ", ".join(
        f"{name}={value:.8g}"
        for name, value in zip(
            best_spec["param_names"],
            low_parameters_fit,
        )
    )
)
print(f"High parameters : B={B_high_fit:.8g}, n={n_high_fit:.8g}")
print(f"All parameters  : {best_fit['popt']}")

print("\nCandidate ranking for the selected scaling")
print("=" * 180)
for i, result in enumerate(best_case["candidate_results"], start=1):
    print(
        f"{i:2d}. {result['name']:28s} "
        f"total={result['rmse_all']:.8g}  "
        f"low={result['rmse_low']:.8g}  "
        f"high={result['rmse_high']:.8g}  "
        f"f(0)={result['y_zero']:.8g}  "
        f"f(XCUT)={result['y_cut']:.8g}"
    )


# ============================================================
# Plot best split case
# ============================================================

fig, ax = plt.subplots(figsize=(6, 5))

for drow in best_case["per_row_plot"]:
    mesh_q = drow["mesh_q"]
    G = drow["G"]
    x = np.asarray(drow["x"], dtype=float)
    y = np.asarray(drow["y"], dtype=float)

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > 0.0)
        & (y > 0.0)
    )

    ax.scatter(
        x[mask],
        y[mask],
        s=60,
        marker=g_markers.get(G, "o"),
        facecolors="none",
        edgecolors=mesh_styles[mesh_q]["color"],
        linewidths=2.0,
    )

# Vertical split marker
# ax.axvline(
#     XCUT,
#     color="k",
#     linestyle=":",
#     linewidth=1.5,
#     label=rf"$x_c={XCUT:.2f}$",
# )

# Selected low fit, including x = 0.
xfit_low = np.linspace(
    0.0,
    XCUT,
    800,
)

yfit_low = best_spec["func"](
    xfit_low,
    *low_parameters_fit,
)

valid_low = np.isfinite(yfit_low) & (yfit_low > 0.0)

ax.plot(
    xfit_low[valid_low],
    yfit_low[valid_low],
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    label=f"Low fit: {best_fit['name']}",
    alpha=MODEL_ALPHA,
)

# High fit starts exactly at XCUT with the low fit's cutoff value.
xfit_high = np.linspace(
    XCUT,
    max(3.0, float(np.max(best_case["x_high"]))),
    800,
)

yfit_high = fit_high_branch(
    xfit_high,
    y_cut_fit,
    B_high_fit,
    n_high_fit,
)

valid_high = np.isfinite(yfit_high) & (yfit_high > 0.0)

ax.plot(
    xfit_high[valid_high],
    yfit_high[valid_high],
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    label="High fit: continuous rational tail",
    alpha=MODEL_ALPHA,
)


# ax.set_title("Bubble buoyancy velocity", fontsize=12,)
ax.set_xlabel(r"Relative bubble length $l_{b,ij}^*$ [-]", fontsize=14)

if STOKES:
    ax.set_ylabel(r"Relative velocity $u_b/u_{S}$ [-]", fontsize=12)
    ax.set_ylabel(r"Relative buoyancy velocity $f_{buoy,ij}$ [-]", fontsize=14)
else:
    # ax.set_ylabel(r"Relative velocity $u_b/u_{HR}$ [-]", fontsize=12,)
    ax.set_ylabel(r"Relative buoyancy velocity $f_{buoy,ij}$ [-]", fontsize=14)

ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)

ax.grid(True)
ax.set_yscale("log")
ax.set_ylim(1.0e-4, 1.0)
ax.set_xlim(0.0, 2.8)


def unique_by_label(handles):
    out = {}

    for handle in handles:
        label = handle.get_label()
        if label not in out:
            out[label] = handle

    return list(out.values())


# Throat-geometry handles
mesh_handles = []

for mesh_q in MESH_LIST:
    if mesh_q not in plotted_meshes:
        continue

    Lt = throat_L_um_for_mesh(mesh_q)
    Rt = throat_xy_um_for_mesh(mesh_q)

    mesh_handles.append(
        Line2D(
            [0],
            [0],
            color=mesh_styles[mesh_q]["color"],
            linestyle="None",
            marker="o",
            markersize=7,
            label=rf"${Lt:.0f}\qquad {Rt:.0f}$",
        )
    )


g_handles = [
    Line2D(
        [0],
        [0],
        color="k",
        linestyle="None",
        marker=g_markers.get(G, "o"),
        markersize=7,
        markeredgecolor="k",
        label=f"{G}G",
    )
    for G in G_LIST
    if G in plotted_gravities
]

mesh_bbox = (0.98, 0.98)
g_bbox = (0.02, 0.02)
l_bbox = (0.50, 0.98)

mesh_legend = ax.legend(
    handles=mesh_handles,
    title=(
        "$\quad l_{ij}\,[\mu\mathrm{m}]"
        "\quad r_{ij}\,[\mu\mathrm{m}]$"
    ),
    loc="upper right",
    bbox_to_anchor=mesh_bbox,
    borderaxespad=0.0,
    fontsize=12,
    title_fontsize=12,
)

mesh_legend._legend_box.align = "left"
ax.add_artist(mesh_legend)

g_legend = ax.legend(
    handles=g_handles,
    title="Gravity",
    loc="lower left",
    bbox_to_anchor=g_bbox,
    borderaxespad=0.0,
    fontsize=12,
    title_fontsize=12,
)

g_legend._legend_box.align = "left"
ax.add_artist(g_legend)

# Fit handles
fit_handles = [
    # Line2D(
    #     [0],
    #     [0],
    #     color="k",
    #     linestyle=":",
    #     linewidth=1.5,
    #     label=rf"$x_c={XCUT}$",
    # ),
    Line2D(
        [0],
        [0],
        color=MODEL_COLOR,
        linestyle="--",
        linewidth=MODEL_LW,
        label="Model fit",
        alpha=MODEL_ALPHA,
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

# Text boxes
fit_text = (
    rf"Low branch, $x\leq {XCUT:.2f}$:"
    + "\n"
    + format_low_equation(best_fit)
    + "\n"
    + rf"$f_L(0)={y_zero_fit:.3g}$, "
    + rf"$f_L(x_c)={y_cut_fit:.3g}$"
    + "\n"
    + rf"RMSE={best_case['rmse_low']:.2g}"
    + "\n\n"
    + rf"High branch, $x>{XCUT:.2f}$:"
    + "\n"
    + r"$f_H(x)=\frac{f_L(x_c)}"
    + r"{[1+B(x/x_c-1)]^n}$"
    + "\n"
    + rf"$B={B_high_fit:.3g}$, "
    + rf"$n={n_high_fit:.3g}$"
    + "\n"
    + rf"RMSE={best_case['rmse_high']:.2g}"
)

# ax.text(
#     0.02,
#     0.02,
#     fit_text,
#     transform=ax.transAxes,
#     fontsize=12,
#     verticalalignment="bottom",
#     horizontalalignment="left",
#     bbox=dict(
#         boxstyle="round",
#         facecolor="white",
#         edgecolor="black",
#         alpha=0.9,
#     ),
# )

uscale_text = (
    r"${u}_{HR}="
    r"\frac{2}{3}"
    r"\frac{r_b^2\vec{g}(\rho_n-\rho_w)}{\mu_w}"
    r"\frac{\mu_w+\mu_n}{2\mu_w+3\mu_n}$"
)

if STOKES:
    uscale_text = (
        r"${u}_{S}="
        r"\frac{2}{9}"
        r"\frac{r_b^2\vec{g}(\rho_w-\rho_n)}{\mu_w}$"
    )

# ax.text(
#     0.03,
#     0.03,
#     uscale_text,
#     transform=ax.transAxes,
#     fontsize=12,
#     verticalalignment="bottom",
#     horizontalalignment="left",
#     bbox=dict(
#         boxstyle="round",
#         facecolor="white",
#         edgecolor="black",
#         alpha=0.9,
#     ),
# )

run_text = f"run {RUN}"

# ax.text(
#     0.96,
#     0.01,
#     run_text,
#     transform=ax.transAxes,
#     fontsize=12,
#     verticalalignment="bottom",
#     horizontalalignment="right",
# )

plt.tight_layout()
plt.savefig(
    "/mnt/c/Users/Kristoffer/Pictures/paper2/model_gvelocity.png",
    dpi=300,
)
plt.show()