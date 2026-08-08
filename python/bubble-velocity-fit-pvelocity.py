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
# Sequential continuous pressure-velocity fit
#
# For every low candidate:
#   1. Fit the low branch for x < XCUT.
#   2. Compute y_cut = f_low(XCUT).
#   3. Fit every high candidate with amplitude fixed to y_cut.
#   4. Rank all low/high combinations by total log-RMSE.
#
# Hence every accepted pair satisfies
#       f_low(XCUT) = f_high(XCUT)
# exactly, apart from floating-point roundoff.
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

mesh_styles = {
    "pill2normal25_quart": dict(color="C1"),
    "pill2normal40_quart": dict(color="C2"),
    "pill2normal50_quart": dict(color="C0"),
    "pill2short25_quart": dict(color="C5"),
    "pill2short40_quart": dict(color="C6"),
}

p_markers = {
    0: "o",
    -50: "s",
    -25: "^",
    25: "v",
    50: "D",
}

MODEL_COLOR = "C3"
MODEL_ALPHA = 0.8
MODEL_LW = 2.0

muw = 4.656e-4
MAXFEV = 200000
XCUT = 1.0

film_thickness_factor = 0.99

N_SHAPE = 1
M_RT = 1 / 3

if N_SHAPE == 1:
    YC, XC, AC, NC = 0.03962326, 0.90548011, 19.86058567, 0.91623542
elif N_SHAPE == 2:
    YC, XC, AC, NC = 4.70585180e-03, 9.09830278e-01, 8.48786504, 1.62155082
elif N_SHAPE == 3:
    YC, XC, AC, NC = 6.76057957e-04, 9.26874250e-01, 6.70110461, 2.35967299
else:
    raise ValueError(f"Unsupported N_SHAPE={N_SHAPE}")

RINF_RA = 0.4997
A_RA = 0.4716
N_RA = 3.5159

N_POWERS = [
    Fraction(0, 1),
]

M_POWERS = [
    Fraction(0, 1),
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

    if not r:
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

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        x[i] = 0.5 * row["bubble_length_um"] / (throat_xy_um*film_thickness_factor)

    return x


# ============================================================
# Conductance helpers retained from the original script
# ============================================================

def throat_conductance(P_pa, throat_xy_um, throat_length_um):
    throat_length = throat_length_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6
    At = (2.0 * throat_xy_m) ** 2
    return (0.5623 * At**2) / (16.0 * throat_length * muw)


def rational_tail_offset(x, xc=XC, A=AC, n=NC, y0=YC):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / xc - 1.0, 0.0)
    return y0 + 1.0 / (1.0 + A * z) ** n


def ra_over_rt_power_law(x):
    x = np.asarray(x, dtype=float)
    return RINF_RA + A_RA / np.maximum(x, 1e-12) ** N_RA


def throat_conductance_model(x_len, throat_xy_um, Lt):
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
# Generic fit helpers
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

    if not np.any(mask):
        return np.inf

    residual = np.log(y_true[mask]) - np.log(y_pred[mask])
    return float(np.sqrt(np.mean(residual**2)))


def make_log_fit_func(func):
    def wrapped(x, *params):
        return np.log(np.maximum(func(x, *params), 1e-300))
    return wrapped


def valid_fit_data(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > 0.0)
        & (y > 0.0)
    )

    return x[mask], y[mask]


def s_low(x):
    return np.clip(np.asarray(x, dtype=float) / XCUT, 0.0, 1.0)


def z_high(x):
    return np.maximum(np.asarray(x, dtype=float) / XCUT - 1.0, 0.0)


# ============================================================
# Low-branch candidate functions
# ============================================================

def low_constant(x, C):
    return C + 0.0 * np.asarray(x, dtype=float)


def low_linear(x, A, B):
    x = np.asarray(x, dtype=float)
    return A + B * x


def low_quadratic(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B * x + C * x**2


def low_anchored_linear(x, y_cut, delta_y):
    return y_cut + delta_y * (1.0 - s_low(x))


def low_anchored_cubic(x, y_cut, delta_y):
    return y_cut + delta_y * (1.0 - s_low(x) ** 3)


def low_anchored_power(x, y_cut, delta_y, p):
    return y_cut + delta_y * (1.0 - s_low(x) ** p)


def low_stretched_exponential(x, y0, A, p):
    return y0 * np.exp(-A * s_low(x) ** p)


def low_rational_power(x, y0, A, p, q):
    return y0 / (1.0 + A * s_low(x) ** p) ** q


def low_two_term_log_decay(x, y0, A, D):
    s = s_low(x)
    return y0 * np.exp(-A * s - D * s**3)


def endpoint_guesses(x_low, y_low):
    order = np.argsort(x_low)
    count = min(12, len(x_low))

    y0 = float(np.median(y_low[order[:count]]))
    yc = float(np.median(y_low[order[-count:]]))

    return np.clip(y0, 1e-6, 100.0), np.clip(yc, 1e-8, 100.0)


def p0_constant(y0, yc):
    return (0.5 * (y0 + yc),)


def p0_linear(y0, yc):
    return (y0, (yc - y0) / XCUT)


def p0_quadratic(y0, yc):
    return (y0, (yc - y0) / XCUT, 0.0)


def p0_anchored(y0, yc):
    return (yc, max(y0 - yc, 1e-4))


def p0_anchored_power(y0, yc):
    return (yc, max(y0 - yc, 1e-4), 2.0)


def p0_stretched(y0, yc):
    return (y0, max(np.log(y0 / yc), 1e-3), 2.0)


def p0_rational(y0, yc):
    return (y0, max(y0 / yc - 1.0, 1e-3), 2.0, 1.0)


def p0_two_term(y0, yc):
    decay = max(np.log(y0 / yc), 1e-3)
    return (y0, 0.5 * decay, 0.5 * decay)


LOW_MODEL_SPECS = [
    {
        "name": "constant",
        "func": low_constant,
        "param_names": ("C",),
        "p0_builder": p0_constant,
        "lower": (1e-10,),
        "upper": (100.0,),
    },
    {
        "name": "linear",
        "func": low_linear,
        "param_names": ("A", "B"),
        "p0_builder": p0_linear,
        "lower": (-100.0, -100.0),
        "upper": (100.0, 100.0),
    },
    {
        "name": "quadratic",
        "func": low_quadratic,
        "param_names": ("A", "B", "C"),
        "p0_builder": p0_quadratic,
        "lower": (-100.0, -100.0, -100.0),
        "upper": (100.0, 100.0, 100.0),
    },
    {
        "name": "anchored linear decay",
        "func": low_anchored_linear,
        "param_names": ("y_cut", "delta_y"),
        "p0_builder": p0_anchored,
        "lower": (1e-10, 0.0),
        "upper": (100.0, 100.0),
    },
    {
        "name": "anchored cubic decay",
        "func": low_anchored_cubic,
        "param_names": ("y_cut", "delta_y"),
        "p0_builder": p0_anchored,
        "lower": (1e-10, 0.0),
        "upper": (100.0, 100.0),
    },
    {
        "name": "anchored power decay",
        "func": low_anchored_power,
        "param_names": ("y_cut", "delta_y", "p"),
        "p0_builder": p0_anchored_power,
        "lower": (1e-10, 0.0, 0.1),
        "upper": (100.0, 100.0, 20.0),
    },
    {
        "name": "stretched exponential",
        "func": low_stretched_exponential,
        "param_names": ("y0", "A", "p"),
        "p0_builder": p0_stretched,
        "lower": (1e-10, 0.0, 0.1),
        "upper": (100.0, 100.0, 20.0),
    },
    {
        "name": "rational power decay",
        "func": low_rational_power,
        "param_names": ("y0", "A", "p", "q"),
        "p0_builder": p0_rational,
        "lower": (1e-10, 0.0, 0.1, 0.05),
        "upper": (100.0, 1e4, 20.0, 20.0),
    },
    {
        "name": "two-term log decay",
        "func": low_two_term_log_decay,
        "param_names": ("y0", "A", "D"),
        "p0_builder": p0_two_term,
        "lower": (1e-10, 0.0, 0.0),
        "upper": (100.0, 100.0, 100.0),
    },
]


# ============================================================
# High-branch candidates with a fitted nonzero plateau
#
# alpha = f(infinity) / f(XCUT)
#
# For 0 <= alpha <= 1, all models:
#   - equal y_cut exactly at XCUT,
#   - decrease monotonically,
#   - approach alpha*y_cut as x -> infinity.
# ============================================================

def high_plateau_rational(x, y_cut, alpha, B, n):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / XCUT - 1.0, 0.0)

    return y_cut * (
        alpha
        + (1.0 - alpha) / (1.0 + B*z)**n
    )


def high_plateau_stretched_exponential(
    x,
    y_cut,
    alpha,
    lam,
    n,
):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / XCUT - 1.0, 0.0)

    return y_cut * (
        alpha
        + (1.0 - alpha)
        * np.exp(-((z / lam)**n))
    )


def high_plateau_exponential(x, y_cut, alpha, k):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / XCUT - 1.0, 0.0)

    return y_cut * (
        alpha
        + (1.0 - alpha)*np.exp(-k*z)
    )

HIGH_MODEL_SPECS = [
    {
        "name": "plateau rational tail",
        "func": high_plateau_rational,
        "param_names": ("alpha", "B", "n"),
        "p0": (
            0.95,  # plateau is initially 95% of cutoff value
            10.0,
            1.0,
        ),
        "lower": (
            0.0,
            1e-8,
            0.05,
        ),
        "upper": (
            1.0,
            1e4,
            50.0,
        ),
    },
    {
        "name": "plateau stretched exponential",
        "func": high_plateau_stretched_exponential,
        "param_names": ("alpha", "lambda", "n"),
        "p0": (
            0.95,
            0.10,  # transition scale near x=1.1
            1.0,
        ),
        "lower": (
            0.0,
            1e-4,
            0.05,
        ),
        "upper": (
            1.0,
            10.0,
            20.0,
        ),
    },
    {
        "name": "plateau exponential tail",
        "func": high_plateau_exponential,
        "param_names": ("alpha", "k"),
        "p0": (
            0.95,
            10.0,
        ),
        "lower": (
            0.0,
            1e-8,
        ),
        "upper": (
            1.0,
            1e3,
        ),
    },
]

# ============================================================
# Sequential fitting
# ============================================================

def fit_low_candidate(spec, x_low, y_low):
    x_low, y_low = valid_fit_data(x_low, y_low)

    y0_guess, yc_guess = endpoint_guesses(x_low, y_low)
    p0 = spec["p0_builder"](y0_guess, yc_guess)

    try:
        popt, pcov = curve_fit(
            make_log_fit_func(spec["func"]),
            x_low,
            np.log(y_low),
            p0=p0,
            bounds=(spec["lower"], spec["upper"]),
            maxfev=MAXFEV,
        )
    except Exception as error:
        return {"failed": True, "name": spec["name"], "error": str(error)}

    x_check = np.linspace(0.0, XCUT, 1000)
    y_check = spec["func"](x_check, *popt)

    if np.any(~np.isfinite(y_check)) or np.any(y_check <= 0.0):
        return {
            "failed": True,
            "name": spec["name"],
            "error": "non-positive fitted low branch on [0, XCUT]",
        }

    y_pred = spec["func"](x_low, *popt)
    y_cut = float(spec["func"](np.array([XCUT]), *popt)[0])
    y_zero = float(spec["func"](np.array([0.0]), *popt)[0])

    return {
        "failed": False,
        "name": spec["name"],
        "spec": spec,
        "popt": np.asarray(popt),
        "pcov": pcov,
        "x": x_low,
        "y": y_low,
        "y_pred": y_pred,
        "y_cut": y_cut,
        "y_zero": y_zero,
        "rmse": rmse_log(y_low, y_pred),
    }


def fit_high_candidate(spec, x_high, y_high, y_cut):
    x_high, y_high = valid_fit_data(x_high, y_high)

    def anchored(x, *params):
        return spec["func"](x, y_cut, *params)

    try:
        popt, pcov = curve_fit(
            make_log_fit_func(anchored),
            x_high,
            np.log(y_high),
            p0=spec["p0"],
            bounds=(spec["lower"], spec["upper"]),
            maxfev=MAXFEV,
        )
    except Exception as error:
        return {"failed": True, "name": spec["name"], "error": str(error)}

    y_pred = anchored(x_high, *popt)
    y_at_cut = float(anchored(np.array([XCUT]), *popt)[0])

    return {
        "failed": False,
        "name": spec["name"],
        "spec": spec,
        "popt": np.asarray(popt),
        "pcov": pcov,
        "x": x_high,
        "y": y_high,
        "y_pred": y_pred,
        "y_at_cut": y_at_cut,
        "rmse": rmse_log(y_high, y_pred),
    }


def fit_all_sequential_pairs(x_low, y_low, x_high, y_high, label):
    x_low, y_low = valid_fit_data(x_low, y_low)
    x_high, y_high = valid_fit_data(x_high, y_high)

    print("\n" + "=" * 175)
    print(f"Sequential continuous candidate fits for {label}")
    print(f"Low points      : {len(x_low)}")
    print(f"High points     : {len(x_high)}")
    print(f"Low candidates  : {len(LOW_MODEL_SPECS)}")
    print(f"High candidates : {len(HIGH_MODEL_SPECS)}")
    print(f"Combinations    : {len(LOW_MODEL_SPECS) * len(HIGH_MODEL_SPECS)}")
    print("=" * 175)

    results = []

    for low_spec in LOW_MODEL_SPECS:
        low = fit_low_candidate(low_spec, x_low, y_low)

        if low["failed"]:
            print(f"LOW {low_spec['name']:28s} FAILED: {low['error']}")
            continue

        print(
            f"\nLOW {low['name']:28s} "
            f"RMSE={low['rmse']:.8g}  "
            f"f(0)={low['y_zero']:.8g}  "
            f"f(xc)={low['y_cut']:.8g}  "
            f"params={np.array2string(low['popt'], precision=8)}"
        )

        for high_spec in HIGH_MODEL_SPECS:
            high = fit_high_candidate(
                high_spec,
                x_high,
                y_high,
                low["y_cut"],
            )

            if high["failed"]:
                print(f"    HIGH {high_spec['name']:28s} FAILED: {high['error']}")
                continue

            y_true_all = np.concatenate([low["y"], high["y"]])
            y_pred_all = np.concatenate([low["y_pred"], high["y_pred"]])

            total_rmse = rmse_log(y_true_all, y_pred_all)
            mean_rmse = 0.5 * (low["rmse"] + high["rmse"])
            continuity_error = high["y_at_cut"] - low["y_cut"]

            pair = {
                "low": low,
                "high": high,
                "low_name": low["name"],
                "high_name": high["name"],
                "y_zero": low["y_zero"],
                "y_cut": low["y_cut"],
                "rmse_low": low["rmse"],
                "rmse_high": high["rmse"],
                "rmse_all": total_rmse,
                "mean_rmse": mean_rmse,
                "continuity_error": continuity_error,
            }
            results.append(pair)

            print(
                f"    HIGH {high['name']:28s} "
                f"total={total_rmse:.8g}  "
                f"low={low['rmse']:.8g}  "
                f"high={high['rmse']:.8g}  "
                f"mean={mean_rmse:.8g}  "
                f"continuity_error={continuity_error:.3e}  "
                f"params={np.array2string(high['popt'], precision=8)}"
            )

    results.sort(key=lambda item: item["rmse_all"])

    if results:
        best = results[0]
        print("-" * 175)
        print(
            f"BEST {label}: "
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

def format_low_equation(low):
    name = low["name"]
    p = low["popt"]

    if name == "constant":
        return rf"$f_L(x)={p[0]:.2g}$"

    if name == "linear":
        return rf"$f_L(x)={p[0]:.2g}+{p[1]:.2g}x$"

    if name == "quadratic":
        return rf"$f_L(x)={p[0]:.2g}+{p[1]:.2g}x+{p[2]:.2g}x^2$"

    if name == "anchored linear decay":
        return (
            r"$f_L(x)=y_c+\Delta y(1-x/x_c)$"
            "\n"
            rf"$y_c={p[0]:.2g}$, $\Delta y={p[1]:.2g}$"
        )

    if name == "anchored cubic decay":
        return (
            r"$f_L(x)=y_c+\Delta y[1-(x/x_c)^3]$"
            "\n"
            rf"$y_c={p[0]:.2g}$, $\Delta y={p[1]:.2g}$"
        )

    if name == "anchored power decay":
        return (
            r"$f_L(x)=y_c+\Delta y[1-(x/x_c)^p]$"
            "\n"
            rf"$y_c={p[0]:.2g}$, $\Delta y={p[1]:.2g}$, $p={p[2]:.2g}$"
        )

    if name == "stretched exponential":
        return (
            r"$f_L(x)=y_0\exp[-A(x/x_c)^p]$"
            "\n"
            rf"$y_0={p[0]:.2g}$, $A={p[1]:.2g}$, $p={p[2]:.2g}$"
        )

    if name == "rational power decay":
        return (
            r"$f_L(x)=y_0[1+A(x/x_c)^p]^{-q}$"
            "\n"
            rf"$y_0={p[0]:.2g}$, $A={p[1]:.2g}$, "
            rf"$p={p[2]:.2g}$, $q={p[3]:.2g}$"
        )

    if name == "two-term log decay":
        return (
            r"$f_L(x)=y_0\exp[-As-Ds^3]$"
            "\n"
            rf"$s=x/x_c$, $y_0={p[0]:.2g}$, "
            rf"$A={p[1]:.2g}$, $D={p[2]:.2g}$"
        )

    return name


def format_high_equation(high, y_cut):
    name = high["name"]
    pars = high["popt"]

    if name == "plateau rational tail":
        alpha, B, n = pars
        y_inf = alpha*y_cut

        return (
            r"$f_H(x)=f_L(x_c)\left[\alpha+"
            r"\frac{1-\alpha}{[1+B(x/x_c-1)]^n}\right]$"
            "\n"
            rf"$\alpha={alpha:.3g}$, $B={B:.3g}$, "
            rf"$n={n:.3g}$"
        )

    if name == "plateau stretched exponential":
        alpha, lam, n = pars
        y_inf = alpha*y_cut

        return (
            r"$f_H(x)=f_L(x_c)\{\alpha+(1-\alpha)"
            r"\exp[-((x/x_c-1)/\lambda)^n]\}$"
            "\n"
            rf"$\alpha={alpha:.3g}$, "
            rf"$\lambda={lam:.3g}$, $n={n:.3g}$"
        )

    if name == "plateau exponential tail":
        alpha, k = pars
        y_inf = alpha*y_cut

        return (
            r"$f_H(x)=f_L(x_c)\{\alpha+(1-\alpha)"
            r"\exp[-k(x/x_c-1)]\}$"
            "\n"
            rf"$\alpha={alpha:.3g}$, $k={k:.3g}$"
        )
        

    return name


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
            print(
                f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa "
                f"-> {csv_path}"
            )
            continue

        R_um, Ub, Vb, Qw_actual, C = data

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

        Uw_actual = Qw_actual / At_m2
        half_Lb = 0.5 * Lb
        x_len = half_Lb / Rt_um

        # Retained from the original script for easy switching.
        gij = throat_conductance_model(x_len, throat_xy_um, Lt)
        Qw_analytical = gij * P / At_m2
        Uw_analytical = Qw_analytical / At_m2

        Uw = Uw_actual  # Change to Uw_analytical if desired.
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
# Scaling search
# ============================================================

def frac_str(value):
    return str(value) if isinstance(value, Fraction) else f"{value:g}"


def scaling_label(n_frac, m_frac):
    n = frac_str(n_frac)
    m = frac_str(m_frac)

    return (
        rf"$|u_b/\bar{{u}}_w|"
        rf"(r_c/(0.5l_b))^{{{n}}}"
        rf"(r_{'ij'}/l_{'ij'})^{{{m}}}$"
    )


def compute_scaled_y_for_rows(rows, n_frac, m_frac):
    n = float(n_frac)
    m = float(m_frac)

    x_low_all, y_low_all = [], []
    x_high_all, y_high_all = [], []
    per_row_plot = []

    for row in rows:
        x = np.asarray(row["x"], dtype=float)
        base_y = np.asarray(row["base_y"], dtype=float)

        y = (
            base_y
            * (row["Ra"] / row["half_Lb"]) ** n
            * (row["Rt"] / row["Lt"]) ** m
        )

        base_mask = (
            np.isfinite(x)
            & np.isfinite(y)
            & (y > 0.0)
        )

        low_mask = base_mask & (x < XCUT)
        high_mask = base_mask & (x > XCUT)

        x_low_all.extend(x[low_mask])
        y_low_all.extend(y[low_mask])
        x_high_all.extend(x[high_mask])
        y_high_all.extend(y[high_mask])

        per_row_plot.append({
            "mesh_q": row["mesh_q"],
            "P": row["P"],
            "x": x,
            "y": y,
        })

    return (
        np.asarray(x_low_all, dtype=float),
        np.asarray(y_low_all, dtype=float),
        np.asarray(x_high_all, dtype=float),
        np.asarray(y_high_all, dtype=float),
        per_row_plot,
    )


search_results = []
total = len(N_POWERS) * len(M_POWERS)
count = 0

print(f"Testing {total} velocity scalings...")
print(
    "Form: y_scaled = |Ub/Uw| "
    "* (Rc/(0.5Lb))^n * (Rt/Lt)^m"
)
print(f"Split point: XCUT = {XCUT:.8f}")
print(f"Low candidates : {len(LOW_MODEL_SPECS)}")
print(f"High candidates: {len(HIGH_MODEL_SPECS)}")

for n_frac, m_frac in product(N_POWERS, M_POWERS):
    count += 1

    x_low, y_low, x_high, y_high, per_row_plot = (
        compute_scaled_y_for_rows(rows, n_frac, m_frac)
    )

    pairs = fit_all_sequential_pairs(
        x_low,
        y_low,
        x_high,
        y_high,
        label=f"n={n_frac}, m={m_frac}",
    )

    if not pairs:
        continue

    best = pairs[0]

    search_results.append({
        "selection_rmse": best["rmse_all"],
        "combined_rmse": best["mean_rmse"],
        "rmse_all": best["rmse_all"],
        "rmse_low": best["rmse_low"],
        "rmse_high": best["rmse_high"],
        "n_frac": n_frac,
        "m_frac": m_frac,
        "n": float(n_frac),
        "m": float(m_frac),
        "label": scaling_label(n_frac, m_frac),
        "fit": best,
        "pairs": pairs,
        "x_low": x_low,
        "y_low": y_low,
        "x_high": x_high,
        "y_high": y_high,
        "per_row_plot": per_row_plot,
    })

    print(
        f"[{count:4d}/{total}] "
        f"n={str(n_frac):>5s}, m={str(m_frac):>5s}  "
        f"low={best['low_name']:24s}  "
        f"high={best['high_name']:28s}  "
        f"total={best['rmse_all']:.6g}  "
        f"lowRMSE={best['rmse_low']:.6g}  "
        f"highRMSE={best['rmse_high']:.6g}"
    )

search_results.sort(key=lambda item: item["selection_rmse"])

if not search_results:
    raise RuntimeError("No valid sequential continuous candidates found.")

print("\nTop 30 split velocity scalings")
print("=" * 200)

for i, result in enumerate(search_results[:30], start=1):
    print(
        f"{i:2d}. totalRMSE={result['rmse_all']:.6g} | "
        f"meanRMSE={result['combined_rmse']:.6g} | "
        f"lowRMSE={result['rmse_low']:.6g} | "
        f"highRMSE={result['rmse_high']:.6g} | "
        f"lowModel={result['fit']['low_name']:24s} | "
        f"highModel={result['fit']['high_name']:28s} | "
        f"n={str(result['n_frac']):>5s} | "
        f"m={str(result['m_frac']):>5s} | "
        f"{result['label']}"
    )

best_case = search_results[0]
best_pair = best_case["fit"]
best_low = best_pair["low"]
best_high = best_pair["high"]
y_cut_fit = best_pair["y_cut"]

print("\nBest overall sequential continuous split fit")
print("=" * 200)
print(f"Selected low model : {best_pair['low_name']}")
print(f"Selected high model: {best_pair['high_name']}")
print(f"Total RMSE         : {best_pair['rmse_all']:.8g}")
print(f"Mean RMSE          : {best_pair['mean_rmse']:.8g}")
print(f"Low RMSE           : {best_pair['rmse_low']:.8g}")
print(f"High RMSE          : {best_pair['rmse_high']:.8g}")
print(f"n scaling          : {best_case['n_frac']} = {best_case['n']:.8g}")
print(f"m scaling          : {best_case['m_frac']} = {best_case['m']:.8g}")
print(f"Scaling            : {best_case['label']}")
print(f"f_low(0)           : {best_pair['y_zero']:.8g}")
print(f"f_low(XCUT)        : {y_cut_fit:.8g}")
print(f"f_high(XCUT)       : {best_high['y_at_cut']:.8g}")
print(f"Continuity error   : {best_pair['continuity_error']:.3e}")

print(
    "Low parameters    : "
    + ", ".join(
        f"{name}={value:.8g}"
        for name, value in zip(
            best_low["spec"]["param_names"],
            best_low["popt"],
        )
    )
)

print(
    "High parameters   : "
    + ", ".join(
        f"{name}={value:.8g}"
        for name, value in zip(
            best_high["spec"]["param_names"],
            best_high["popt"],
        )
    )
)

print("\nTop 30 low/high combinations for the selected scaling")
print("=" * 200)

for i, result in enumerate(best_case["pairs"][:30], start=1):
    print(
        f"{i:2d}. total={result['rmse_all']:.8g}  "
        f"low={result['rmse_low']:.8g}  "
        f"high={result['rmse_high']:.8g}  "
        f"mean={result['mean_rmse']:.8g}  "
        f"lowModel={result['low_name']:24s}  "
        f"highModel={result['high_name']:28s}  "
        f"f(XCUT)={result['y_cut']:.8g}"
    )


# ============================================================
# Plot best split case
# Plot layout and styling retained from the original script.
# ============================================================

fig, ax = plt.subplots(figsize=(6, 5))

for drow in best_case["per_row_plot"]:
    mesh_q = drow["mesh_q"]
    P = drow["P"]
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
        marker=p_markers.get(P, "o"),
        facecolors="none",
        edgecolors=mesh_styles[mesh_q]["color"],
        linewidths=2.0,
    )

# ax.axvline(
#     XCUT,
#     color="k",
#     linestyle=":",
#     linewidth=1.5,
#     label=rf"$x_c={XCUT:.2f}$",
# )

xfit_low = np.linspace(
    np.min(best_case["x_low"][best_case["x_low"] > 0.0]),
    XCUT,
    800,
)

yfit_low = best_low["spec"]["func"](
    xfit_low,
    *best_low["popt"],
)

valid_low = np.isfinite(yfit_low) & (yfit_low > 0.0)

ax.plot(
    xfit_low[valid_low],
    yfit_low[valid_low],
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    label=f"Low fit: {best_pair['low_name']}",
    alpha=MODEL_ALPHA,
)

xfit_high = np.linspace(
    XCUT,
    3.0,
    800,
)

yfit_high = best_high["spec"]["func"](
    xfit_high,
    y_cut_fit,
    *best_high["popt"],
)

valid_high = np.isfinite(yfit_high) & (yfit_high > 0.0)

ax.plot(
    xfit_high[valid_high],
    yfit_high[valid_high],
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    label=f"High fit: {best_pair['high_name']}",
    alpha=MODEL_ALPHA,
)

# ax.set_title("Bubble advection velocity", fontsize=12)
ax.set_xlabel(r"Relative bubble length $l_{b,ij}^*$ [-]", fontsize=14)
# ax.set_ylabel(r"Relative velocity $u_b/u_{w,ij}$ [-]", fontsize=12)
ax.set_ylabel(r"Relative advection velocity $f_{adv,ij}$ [-]", fontsize=14)


ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)

ax.grid(True)
ax.set_xlim(0.0, 2.8)
ax.set_ylim(1.0, 2.1)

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

p_handles = [
    Line2D(
        [0],
        [0],
        color="k",
        linestyle="None",
        marker=p_markers.get(P, "o"),
        markersize=7,
        label=f"{P}Pa",
    )
    for P in P_LIST
    if P in plotted_pressures
]

mesh_bbox = (0.98, 0.98)
p_bbox = (0.02, 0.02)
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

p_legend = ax.legend(
    handles=p_handles,
    title="Pressure",
    loc="lower left",
    bbox_to_anchor=p_bbox,
    borderaxespad=0.0,
    fontsize=12,
    title_fontsize=12,
)

p_legend._legend_box.align = "left"
ax.add_artist(p_legend)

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

fit_text = (
    r"Low branch, $x<x_c$"
    + "\n"
    + format_low_equation(best_low)
    + "\n"
    + rf"$f_L(x_c)={y_cut_fit:.3g}$"
    + "\n"
    + rf"RMSE={best_pair['rmse_low']:.2g}"
    + "\n\n"
    + r"High branch, $x>x_c$"
    + "\n"
    + format_high_equation(best_high, y_cut_fit)
    + "\n"
    + rf"RMSE={best_pair['rmse_high']:.2g}"
)

# ax.text(
#     0.02,
#     0.02,
#     fit_text,
#     transform=ax.transAxes,
#     fontsize=12.0,
#     verticalalignment="bottom",
#     horizontalalignment="left",
#     bbox=dict(
#         boxstyle="round",
#         facecolor="white",
#         edgecolor="black",
#         alpha=0.9,
#     ),
# )

uw_text = r"$u_{w,ij}=Q_{w,ij}/A_{ij}$"

# ax.text(
#     0.03,
#     0.03,
#     uw_text,
#     transform=ax.transAxes,
#     fontsize=12.0,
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
#     0.07,
#     run_text,
#     transform=ax.transAxes,
#     fontsize=12.0,
#     verticalalignment="bottom",
#     horizontalalignment="right",
# )

plt.tight_layout()
plt.savefig(
    "/mnt/c/Users/Kristoffer/Pictures/paper2/model_pvelocity.png",
    dpi=300,
)
plt.show()