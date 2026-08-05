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
#
# Fits and RMSE are evaluated in log(y)-space.
#
# Sequential continuous fitting:
#   1. Fit each candidate low branch to x <= X_SPLIT.
#   2. Evaluate the fitted low branch at X_SPLIT:
#          y_cut = f_low(X_SPLIT)
#   3. Fit every high-branch candidate to x > X_SPLIT,
#      using y_cut as its fixed amplitude.
#   4. Rank all low/high combinations by total log-RMSE.
#
# Every accepted combination therefore satisfies:
#   f_low(X_SPLIT) = f_high(X_SPLIT) exactly.
#
# Only the best combination is plotted.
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

XCUT = 0.99
X_SPLIT = XCUT
MUW = 4.656e-4
MAXFEV = 200000

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()


# ============================================================
# IO helpers
# ============================================================

def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if (
        "pill2normal25_quart" in mesh_quality
        or "pill2short25_quart" in mesh_quality
    ):
        return 25.0
    elif (
        "pill2normal40_quart" in mesh_quality
        or "pill2short40_quart" in mesh_quality
    ):
        return 40.0
    elif "pill2normal50_quart" in mesh_quality:
        return 50.0

    raise RuntimeError(f"Throat radius not found for {mesh_quality}")


def throat_L_um_for_mesh(mesh_quality: str) -> float:
    if "normal" in mesh_quality:
        return 200.0
    elif "short" in mesh_quality:
        return 100.0

    raise RuntimeError(f"Throat length not found for {mesh_quality}")


def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    summary_path = (
        MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Mesh summary not found: {summary_path}"
        )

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
                Aw_um2 = (
                    float(row["cross_section_area_z0"])
                    * 4.0
                    * 1e12
                )
            except Exception:
                try:
                    Aw_um2 = (
                        float(row["wetting_area_z0"])
                        * 4.0
                        * 1e12
                    )
                except Exception:
                    Aw_um2 = (
                        float(row["wetting_area_zmid"])
                        * 1e12
                    )

            out[r_key] = {
                "bubble_length_um": L_um,
                "curvature_radius_um": Rc_um,
                "wetting_area_um2": Aw_um2,
            }

    if not out:
        raise RuntimeError(
            f"No valid mesh summary data found in: {summary_path}"
        )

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
                vb_val = (
                    float(row["bubbleVolume"])
                    * (1e6)**3
                )
            except Exception:
                vb_val = (
                    (4.0 / 3.0)
                    * np.pi
                    * r_val**3
                )

            if (
                not np.isfinite(r_val)
                or not np.isfinite(ub_val)
                or not np.isfinite(c_val)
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


def occupied_fraction_from_summary(
    R_um,
    summary_lookup,
    throat_xy_um,
):
    R_um = np.asarray(R_um, dtype=float)
    x = np.full_like(R_um, np.nan, dtype=float)

    Rt = throat_xy_um

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Lb = row["bubble_length_um"]
        x[i] = 0.5*Lb/Rt

    return x


def throat_conductance(
    P_pa,
    Aw_um,
    throat_xy_um,
    throat_length_um,
):
    throat_length = throat_length_um*1e-6
    throat_xy_m = throat_xy_um*1e-6
    At = (2.0*throat_xy_m)**2

    gij = (
        0.5623
        * At**2
        / (16.0*throat_length*MUW)
    )

    return gij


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


def low_scaled_coordinate(x):
    x = np.asarray(x, dtype=float)
    return np.clip(x/X_SPLIT, 0.0, 1.0)


def high_scaled_coordinate(x):
    x = np.asarray(x, dtype=float)
    return np.maximum(x/X_SPLIT - 1.0, 0.0)


def estimate_low_endpoint_guesses(x_low, y_low):
    order = np.argsort(x_low)
    count = min(12, len(x_low))

    y_zero_guess = float(
        np.median(y_low[order[:count]])
    )
    y_cut_guess = float(
        np.median(y_low[order[-count:]])
    )

    y_zero_guess = np.clip(
        y_zero_guess,
        1e-8,
        10.0,
    )
    y_cut_guess = np.clip(
        y_cut_guess,
        1e-10,
        10.0,
    )

    return y_zero_guess, y_cut_guess


def estimate_high_decay_ratio(
    x_high,
    y_high,
    y_cut,
):
    order = np.argsort(x_high)
    count = min(12, len(x_high))

    y_far = float(
        np.median(y_high[order[-count:]])
    )

    ratio = np.clip(
        y_far/y_cut,
        1e-6,
        0.999999,
    )

    z_max = max(
        float(np.max(x_high)/X_SPLIT - 1.0),
        1e-6,
    )

    return ratio, z_max


# ============================================================
# Low-branch candidate functions
#
# All candidate functions are positive and monotonic decreasing
# for parameters inside their specified bounds.
# ============================================================

def low_anchored_linear(
    x,
    y_cut,
    delta_y,
):
    s = low_scaled_coordinate(x)

    return (
        y_cut
        + delta_y*(1.0 - s)
    )


def low_anchored_quadratic(
    x,
    y_cut,
    delta_y,
):
    s = low_scaled_coordinate(x)

    return (
        y_cut
        + delta_y*(1.0 - s**2)
    )


def low_anchored_quartic(
    x,
    y_cut,
    delta_y,
):
    s = low_scaled_coordinate(x)

    return (
        y_cut
        + delta_y*(1.0 - s**4)
    )


def low_anchored_power(
    x,
    y_cut,
    delta_y,
    p,
):
    s = low_scaled_coordinate(x)

    return (
        y_cut
        + delta_y*(1.0 - s**p)
    )


def low_stretched_exponential(
    x,
    y0,
    A,
    p,
):
    s = low_scaled_coordinate(x)

    return y0*np.exp(-A*s**p)


def low_rational_power(
    x,
    y0,
    A,
    p,
    q,
):
    s = low_scaled_coordinate(x)

    return (
        y0
        / (1.0 + A*s**p)**q
    )


def low_two_term_log_decay(
    x,
    y0,
    A,
    D,
):
    """
    Fixed exponents 2 and 4 give zero slope at x = 0:

        f_L = y0 exp(-A s^2 - D s^4)
    """
    s = low_scaled_coordinate(x)

    return y0*np.exp(
        -A*s**2
        -D*s**4
    )


def p0_anchored_linear(
    y_zero_guess,
    y_cut_guess,
):
    return (
        y_cut_guess,
        max(
            y_zero_guess - y_cut_guess,
            1e-5,
        ),
    )


def p0_anchored_quadratic(
    y_zero_guess,
    y_cut_guess,
):
    return (
        y_cut_guess,
        max(
            y_zero_guess - y_cut_guess,
            1e-5,
        ),
    )


def p0_anchored_quartic(
    y_zero_guess,
    y_cut_guess,
):
    return (
        y_cut_guess,
        max(
            y_zero_guess - y_cut_guess,
            1e-5,
        ),
    )


def p0_anchored_power(
    y_zero_guess,
    y_cut_guess,
):
    return (
        y_cut_guess,
        max(
            y_zero_guess - y_cut_guess,
            1e-5,
        ),
        3.0,
    )


def p0_stretched_exponential(
    y_zero_guess,
    y_cut_guess,
):
    A_guess = max(
        np.log(
            y_zero_guess/y_cut_guess
        ),
        1e-4,
    )

    return (
        y_zero_guess,
        A_guess,
        3.0,
    )


def p0_rational_power(
    y_zero_guess,
    y_cut_guess,
):
    A_guess = max(
        y_zero_guess/y_cut_guess - 1.0,
        1e-4,
    )

    return (
        y_zero_guess,
        A_guess,
        3.0,
        1.0,
    )


def p0_two_term_log(
    y_zero_guess,
    y_cut_guess,
):
    total_decay = max(
        np.log(
            y_zero_guess/y_cut_guess
        ),
        1e-4,
    )

    return (
        y_zero_guess,
        0.5*total_decay,
        0.5*total_decay,
    )


LOW_MODEL_SPECS = [
    {
        "name": "anchored linear decay",
        "func": low_anchored_linear,
        "param_names": (
            "y_cut",
            "delta_y",
        ),
        "p0_builder": p0_anchored_linear,
        "lower": (
            1e-10,
            0.0,
        ),
        "upper": (
            10.0,
            10.0,
        ),
    },
    {
        "name": "anchored quadratic decay",
        "func": low_anchored_quadratic,
        "param_names": (
            "y_cut",
            "delta_y",
        ),
        "p0_builder": p0_anchored_quadratic,
        "lower": (
            1e-10,
            0.0,
        ),
        "upper": (
            10.0,
            10.0,
        ),
    },
    {
        "name": "anchored quartic decay",
        "func": low_anchored_quartic,
        "param_names": (
            "y_cut",
            "delta_y",
        ),
        "p0_builder": p0_anchored_quartic,
        "lower": (
            1e-10,
            0.0,
        ),
        "upper": (
            10.0,
            10.0,
        ),
    },
    {
        "name": "anchored power decay",
        "func": low_anchored_power,
        "param_names": (
            "y_cut",
            "delta_y",
            "p",
        ),
        "p0_builder": p0_anchored_power,
        "lower": (
            1e-10,
            0.0,
            1.01,
        ),
        "upper": (
            10.0,
            10.0,
            50.0,
        ),
    },
    {
        "name": "stretched exponential",
        "func": low_stretched_exponential,
        "param_names": (
            "y0",
            "A",
            "p",
        ),
        "p0_builder": p0_stretched_exponential,
        "lower": (
            1e-10,
            0.0,
            1.01,
        ),
        "upper": (
            10.0,
            100.0,
            30.0,
        ),
    },
    # {
    #     "name": "rational power decay",
    #     "func": low_rational_power,
    #     "param_names": (
    #         "y0",
    #         "A",
    #         "p",
    #         "q",
    #     ),
    #     "p0_builder": p0_rational_power,
    #     "lower": (
    #         1e-10,
    #         0.0,
    #         1.01,
    #         0.05,
    #     ),
    #     "upper": (
    #         10.0,
    #         1e4,
    #         30.0,
    #         40.0,
    #     ),
    # },
    {
        "name": "two-term log decay",
        "func": low_two_term_log_decay,
        "param_names": (
            "y0",
            "A",
            "D",
        ),
        "p0_builder": p0_two_term_log,
        "lower": (
            1e-10,
            0.0,
            0.0,
        ),
        "upper": (
            10.0,
            100.0,
            100.0,
        ),
    },
]


# ============================================================
# High-branch candidate functions
#
# All candidates:
#   f_H(X_SPLIT) = y_cut exactly
#   f_H(infinity) = 0
# ============================================================

def high_rational_tail(
    x,
    y_cut,
    B,
    n,
):
    z = high_scaled_coordinate(x)

    return (
        y_cut
        / (1.0 + B*z)**n
    )


def high_rational_tail_n1(
    x,
    y_cut,
    B,
):
    z = high_scaled_coordinate(x)

    return y_cut/(1.0 + B*z)


def high_stretched_exponential(
    x,
    y_cut,
    lam,
    n,
):
    z = high_scaled_coordinate(x)

    return (
        y_cut
        * np.exp(
            -(z/lam)**n
        )
    )


def high_exponential_tail(
    x,
    y_cut,
    k,
):
    z = high_scaled_coordinate(x)

    return y_cut*np.exp(-k*z)


def high_power_tail(
    x,
    y_cut,
    n,
):
    z = high_scaled_coordinate(x)

    return (
        y_cut
        / (1.0 + z)**n
    )


def p0_high_rational(
    x_high,
    y_high,
    y_cut,
):
    ratio, z_max = estimate_high_decay_ratio(
        x_high,
        y_high,
        y_cut,
    )

    B_guess = max(
        (ratio**(-1.0) - 1.0)/z_max,
        1e-4,
    )

    return (
        B_guess,
        1.0,
    )


def p0_high_rational_n1(
    x_high,
    y_high,
    y_cut,
):
    ratio, z_max = estimate_high_decay_ratio(
        x_high,
        y_high,
        y_cut,
    )

    B_guess = max(
        (ratio**(-1.0) - 1.0)/z_max,
        1e-4,
    )

    return (B_guess,)


def p0_high_stretched(
    x_high,
    y_high,
    y_cut,
):
    ratio, z_max = estimate_high_decay_ratio(
        x_high,
        y_high,
        y_cut,
    )

    lam_guess = max(
        z_max/(-np.log(ratio)),
        1e-4,
    )

    return (
        lam_guess,
        1.0,
    )


def p0_high_exponential(
    x_high,
    y_high,
    y_cut,
):
    ratio, z_max = estimate_high_decay_ratio(
        x_high,
        y_high,
        y_cut,
    )

    k_guess = max(
        -np.log(ratio)/z_max,
        1e-4,
    )

    return (k_guess,)


def p0_high_power(
    x_high,
    y_high,
    y_cut,
):
    ratio, z_max = estimate_high_decay_ratio(
        x_high,
        y_high,
        y_cut,
    )

    n_guess = max(
        -np.log(ratio)
        / np.log1p(z_max),
        0.05,
    )

    return (n_guess,)


HIGH_MODEL_SPECS = [
    {
        "name": "rational power tail",
        "func": high_rational_tail,
        "param_names": (
            "B",
            "n",
        ),
        "p0_builder": p0_high_rational,
        "lower": (
            1e-8,
            0.05,
        ),
        "upper": (
            1e4,
            50.0,
        ),
    },
    {
        "name": "rational tail n=1",
        "func": high_rational_tail_n1,
        "param_names": (
            "B",
        ),
        "p0_builder": p0_high_rational_n1,
        "lower": (
            1e-8,
        ),
        "upper": (
            1e4,
        ),
    },
    {
        "name": "stretched exponential tail",
        "func": high_stretched_exponential,
        "param_names": (
            "lambda",
            "n",
        ),
        "p0_builder": p0_high_stretched,
        "lower": (
            1e-5,
            0.05,
        ),
        "upper": (
            100.0,
            40.0,
        ),
    },
    {
        "name": "exponential tail",
        "func": high_exponential_tail,
        "param_names": (
            "k",
        ),
        "p0_builder": p0_high_exponential,
        "lower": (
            1e-8,
        ),
        "upper": (
            1e3,
        ),
    },
    {
        "name": "power tail",
        "func": high_power_tail,
        "param_names": (
            "n",
        ),
        "p0_builder": p0_high_power,
        "lower": (
            0.05,
        ),
        "upper": (
            50.0,
        ),
    },
]


# ============================================================
# Sequential fitting
# ============================================================

def fit_low_candidate(
    spec,
    x_low,
    y_low,
):
    x_low, y_low = valid_fit_data(
        x_low,
        y_low,
    )

    if len(x_low) < 4:
        return {
            "failed": True,
            "name": spec["name"],
            "error": "not enough valid low-branch data",
        }

    (
        y_zero_guess,
        y_cut_guess,
    ) = estimate_low_endpoint_guesses(
        x_low,
        y_low,
    )

    p0 = tuple(
        spec["p0_builder"](
            y_zero_guess,
            y_cut_guess,
        )
    )

    try:
        popt, pcov = curve_fit(
            make_log_fit_func(spec["func"]),
            x_low,
            np.log(y_low),
            p0=p0,
            bounds=(
                spec["lower"],
                spec["upper"],
            ),
            maxfev=MAXFEV,
        )
    except Exception as error:
        return {
            "failed": True,
            "name": spec["name"],
            "error": str(error),
        }

    x_check = np.linspace(
        0.0,
        X_SPLIT,
        1000,
    )

    y_check = spec["func"](
        x_check,
        *popt,
    )

    if (
        np.any(~np.isfinite(y_check))
        or np.any(y_check <= 0.0)
    ):
        return {
            "failed": True,
            "name": spec["name"],
            "error": (
                "fitted low branch is non-positive "
                "on [0, X_SPLIT]"
            ),
        }

    y_cut = float(
        spec["func"](
            np.array([X_SPLIT]),
            *popt,
        )[0]
    )

    y_zero = float(
        spec["func"](
            np.array([0.0]),
            *popt,
        )[0]
    )

    y_pred_low = spec["func"](
        x_low,
        *popt,
    )

    rmse_low = rmse_log(
        y_low,
        y_pred_low,
    )

    return {
        "failed": False,
        "name": spec["name"],
        "spec": spec,
        "popt": np.asarray(
            popt,
            dtype=float,
        ),
        "pcov": pcov,
        "y_cut": y_cut,
        "y_zero": y_zero,
        "x_low": x_low,
        "y_low": y_low,
        "y_pred_low": y_pred_low,
        "rmse_low": rmse_low,
    }


def fit_high_candidate(
    spec,
    x_high,
    y_high,
    y_cut,
):
    x_high, y_high = valid_fit_data(
        x_high,
        y_high,
    )

    if len(x_high) < 4:
        return {
            "failed": True,
            "name": spec["name"],
            "error": "not enough valid high-branch data",
        }

    def anchored_high(x, *params):
        return spec["func"](
            x,
            y_cut,
            *params,
        )

    p0 = tuple(
        spec["p0_builder"](
            x_high,
            y_high,
            y_cut,
        )
    )

    try:
        popt, pcov = curve_fit(
            make_log_fit_func(anchored_high),
            x_high,
            np.log(y_high),
            p0=p0,
            bounds=(
                spec["lower"],
                spec["upper"],
            ),
            maxfev=MAXFEV,
        )
    except Exception as error:
        return {
            "failed": True,
            "name": spec["name"],
            "error": str(error),
        }

    y_pred_high = anchored_high(
        x_high,
        *popt,
    )

    rmse_high = rmse_log(
        y_high,
        y_pred_high,
    )

    continuity_value = float(
        anchored_high(
            np.array([X_SPLIT]),
            *popt,
        )[0]
    )

    return {
        "failed": False,
        "name": spec["name"],
        "spec": spec,
        "popt": np.asarray(
            popt,
            dtype=float,
        ),
        "pcov": pcov,
        "x_high": x_high,
        "y_high": y_high,
        "y_pred_high": y_pred_high,
        "rmse_high": rmse_high,
        "continuity_value": continuity_value,
    }


def fit_all_sequential_combinations(
    x_low,
    y_low,
    x_high,
    y_high,
):
    x_low_valid, y_low_valid = valid_fit_data(
        x_low,
        y_low,
    )
    x_high_valid, y_high_valid = valid_fit_data(
        x_high,
        y_high,
    )

    print()
    print("=" * 175)
    print("Sequential continuous conductance fits")
    print(f"Low points      : {len(x_low_valid)}")
    print(f"High points     : {len(x_high_valid)}")
    print(f"Low candidates  : {len(LOW_MODEL_SPECS)}")
    print(f"High candidates : {len(HIGH_MODEL_SPECS)}")
    print(
        "Combinations    : "
        f"{len(LOW_MODEL_SPECS) * len(HIGH_MODEL_SPECS)}"
    )
    print("=" * 175)

    pair_results = []

    for low_spec in LOW_MODEL_SPECS:
        low_result = fit_low_candidate(
            low_spec,
            x_low_valid,
            y_low_valid,
        )

        if low_result["failed"]:
            print(
                f"LOW {low_spec['name']:28s} FAILED: "
                f"{low_result['error']}"
            )
            continue

        print()
        print(
            f"LOW {low_result['name']:28s} "
            f"RMSE={low_result['rmse_low']:.8g}  "
            f"f(0)={low_result['y_zero']:.8g}  "
            f"f(xc)={low_result['y_cut']:.8g}  "
            f"params="
            f"{np.array2string(low_result['popt'], precision=8)}"
        )

        for high_spec in HIGH_MODEL_SPECS:
            high_result = fit_high_candidate(
                high_spec,
                x_high_valid,
                y_high_valid,
                low_result["y_cut"],
            )

            if high_result["failed"]:
                print(
                    f"    HIGH {high_spec['name']:30s} FAILED: "
                    f"{high_result['error']}"
                )
                continue

            y_true_all = np.concatenate([
                low_result["y_low"],
                high_result["y_high"],
            ])

            y_pred_all = np.concatenate([
                low_result["y_pred_low"],
                high_result["y_pred_high"],
            ])

            rmse_all = rmse_log(
                y_true_all,
                y_pred_all,
            )

            mean_rmse = 0.5*(
                low_result["rmse_low"]
                + high_result["rmse_high"]
            )

            continuity_error = (
                high_result["continuity_value"]
                - low_result["y_cut"]
            )

            pair_result = {
                "low": low_result,
                "high": high_result,
                "low_name": low_result["name"],
                "high_name": high_result["name"],
                "y_zero": low_result["y_zero"],
                "y_cut": low_result["y_cut"],
                "rmse_low": low_result["rmse_low"],
                "rmse_high": high_result["rmse_high"],
                "rmse_all": rmse_all,
                "mean_rmse": mean_rmse,
                "continuity_error": continuity_error,
                "n_parameters": (
                    len(low_result["popt"])
                    + len(high_result["popt"])
                ),
            }

            pair_results.append(pair_result)

            print(
                f"    HIGH {high_result['name']:30s} "
                f"total={rmse_all:.8g}  "
                f"low={low_result['rmse_low']:.8g}  "
                f"high={high_result['rmse_high']:.8g}  "
                f"mean={mean_rmse:.8g}  "
                f"k={pair_result['n_parameters']}  "
                f"continuity_error={continuity_error:.3e}  "
                f"params="
                f"{np.array2string(high_result['popt'], precision=8)}"
            )

    pair_results.sort(
        key=lambda item: item["rmse_all"]
    )

    if pair_results:
        best = pair_results[0]

        print("-" * 175)
        print(
            "BEST: "
            f"low={best['low_name']}, "
            f"high={best['high_name']}  "
            f"total={best['rmse_all']:.8g}  "
            f"low={best['rmse_low']:.8g}  "
            f"high={best['rmse_high']:.8g}"
        )

    return pair_results


# ============================================================
# Equation formatting
# ============================================================

def format_low_equation(low_result):
    name = low_result["name"]
    pars = low_result["popt"]

    if name == "anchored linear decay":
        y_cut, delta_y = pars

        return (
            r"$f_L(x)=y_c+\Delta y[1-x/x_c]$"
            "\n"
            rf"$y_c={y_cut:.3g}$, "
            rf"$\Delta y={delta_y:.3g}$"
        )

    if name == "anchored quadratic decay":
        y_cut, delta_y = pars

        return (
            r"$f_L(x)=y_c+\Delta y[1-(x/x_c)^2]$"
            "\n"
            rf"$y_c={y_cut:.3g}$, "
            rf"$\Delta y={delta_y:.3g}$"
        )

    if name == "anchored quartic decay":
        y_cut, delta_y = pars

        return (
            r"$f_L(x)=y_c+\Delta y[1-(x/x_c)^4]$"
            "\n"
            rf"$y_c={y_cut:.3g}$, "
            rf"$\Delta y={delta_y:.3g}$"
        )

    if name == "anchored power decay":
        y_cut, delta_y, p = pars

        return (
            r"$f_L(x)=y_c+\Delta y[1-(x/x_c)^p]$"
            "\n"
            rf"$y_c={y_cut:.3g}$, "
            rf"$\Delta y={delta_y:.3g}$, "
            rf"$p={p:.3g}$"
        )

    if name == "stretched exponential":
        y0, A, p = pars

        return (
            r"$f_L(x)=y_0\exp[-A(x/x_c)^p]$"
            "\n"
            rf"$y_0={y0:.3g}$, "
            rf"$A={A:.3g}$, "
            rf"$p={p:.3g}$"
        )

    if name == "rational power decay":
        y0, A, p, q = pars

        return (
            r"$f_L(x)=y_0[1+A(x/x_c)^p]^{-q}$"
            "\n"
            rf"$y_0={y0:.3g}$, "
            rf"$A={A:.3g}$, "
            rf"$p={p:.3g}$, "
            rf"$q={q:.3g}$"
        )

    if name == "two-term log decay":
        y0, A, D = pars

        return (
            r"$f_L(x)=y_0\exp[-A(x/x_c)^2-D(x/x_c)^4]$"
            "\n"
            rf"$y_0={y0:.3g}$, "
            rf"$A={A:.3g}$, "
            rf"$D={D:.3g}$"
        )

    return (
        low_result["name"]
        + "\n"
        + np.array2string(
            pars,
            precision=4,
        )
    )


def format_high_equation(
    high_result,
    y_cut,
):
    name = high_result["name"]
    pars = high_result["popt"]

    if name == "rational power tail":
        B, n = pars

        return (
            r"$f_H(x)=\frac{f_L(x_c)}"
            r"{[1+B(x/x_c-1)]^n}$"
            "\n"
            rf"$f_L(x_c)={y_cut:.3g}$, "
            rf"$B={B:.3g}$, "
            rf"$n={n:.3g}$"
        )

    if name == "rational tail n=1":
        B, = pars

        return (
            r"$f_H(x)=\frac{f_L(x_c)}"
            r"{1+B(x/x_c-1)}$"
            "\n"
            rf"$f_L(x_c)={y_cut:.3g}$, "
            rf"$B={B:.3g}$"
        )

    if name == "stretched exponential tail":
        lam, n = pars

        return (
            r"$f_H(x)=f_L(x_c)"
            r"\exp[-((x/x_c-1)/\lambda)^n]$"
            "\n"
            rf"$f_L(x_c)={y_cut:.3g}$, "
            rf"$\lambda={lam:.3g}$, "
            rf"$n={n:.3g}$"
        )

    if name == "exponential tail":
        k, = pars

        return (
            r"$f_H(x)=f_L(x_c)"
            r"\exp[-k(x/x_c-1)]$"
            "\n"
            rf"$f_L(x_c)={y_cut:.3g}$, "
            rf"$k={k:.3g}$"
        )

    if name == "power tail":
        n, = pars

        return (
            r"$f_H(x)=f_L(x_c)(x/x_c)^{-n}$"
            "\n"
            rf"$f_L(x_c)={y_cut:.3g}$, "
            rf"$n={n:.3g}$"
        )

    return (
        high_result["name"]
        + "\n"
        + np.array2string(
            pars,
            precision=4,
        )
    )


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
        data, csv_path = load_dataset(
            mesh_q,
            G_FIXED,
            P,
        )

        if data is None:
            print(
                f"Missing dataset: "
                f"{mesh_q}_{G_FIXED}G_{ptag(P)}Pa "
                f"-> {csv_path}"
            )
            continue

        R_um, Ub, Vb, Qw, C = data

        x = occupied_fraction_from_summary(
            R_um,
            summary_lookup,
            throat_xy_um,
        )

        Aw = np.array([
            summary_lookup[
                int(round(float(r)))
            ]["wetting_area_um2"]
            for r in R_um
        ], dtype=float)

        Ra = np.array([
            summary_lookup[
                int(round(float(r)))
            ]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Lb = np.array([
            summary_lookup[
                int(round(float(r)))
            ]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        Ca = np.array([
            throat_conductance(
                P,
                aw,
                throat_xy_um=throat_xy_um,
                throat_length_um=Lt,
            )
            for aw in Aw
        ], dtype=float)

        d = Rt*0.01
        At = (2.0*Rt)**2
        Uw = Qw/At

        y = (
            np.abs(C/Ca)
            #* (Ra/(0.5*Lb))**1
            * (Rt/Lt)**(1/3)
        )

        if "P17" in RUN:
            y*= (Ra/(0.5*Lb))**1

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

all_x = np.asarray(
    all_x,
    dtype=float,
)
all_y = np.asarray(
    all_y,
    dtype=float,
)


# ============================================================
# Split into low-x and high-x branches
# ============================================================

base_mask = (
    np.isfinite(all_x)
    & np.isfinite(all_y)
    & (all_x > 0.0)
    & (all_y > 0.0)
)

low_mask = (
    base_mask
    & (all_x <= X_SPLIT)
)
high_mask = (
    base_mask
    & (all_x > X_SPLIT)
)

x_low = all_x[low_mask]
y_low = all_y[low_mask]

x_high = all_x[high_mask]
y_high = all_y[high_mask]

if len(x_low) < 4:
    raise RuntimeError(
        f"Not enough low-x data points: {len(x_low)}"
    )

if len(x_high) < 4:
    raise RuntimeError(
        f"Not enough high-x data points: {len(x_high)}"
    )

print()
print(
    f"Low-x branch: {len(x_low)} points over "
    f"{np.min(x_low):.4g} <= x <= "
    f"{np.max(x_low):.4g}"
)

print(
    f"High-x branch: {len(x_high)} points over "
    f"{np.min(x_high):.4g} < x <= "
    f"{np.max(x_high):.4g}"
)


# ============================================================
# Fit and rank every continuous low/high combination
# ============================================================

pair_results = fit_all_sequential_combinations(
    x_low,
    y_low,
    x_high,
    y_high,
)

if not pair_results:
    raise RuntimeError(
        "No valid continuous conductance combinations found."
    )

best_pair = pair_results[0]
best_low = best_pair["low"]
best_high = best_pair["high"]

y_cut_fit = best_pair["y_cut"]
y_zero_fit = best_pair["y_zero"]

print()
print("Best overall sequential continuous conductance fit")
print("=" * 175)
print(f"Selected low model : {best_pair['low_name']}")
print(f"Selected high model: {best_pair['high_name']}")
print(f"Total log-RMSE     : {best_pair['rmse_all']:.8g}")
print(f"Mean log-RMSE      : {best_pair['mean_rmse']:.8g}")
print(f"Low-x log-RMSE     : {best_pair['rmse_low']:.8g}")
print(f"High-x log-RMSE    : {best_pair['rmse_high']:.8g}")
print(f"Number parameters  : {best_pair['n_parameters']}")
print(f"f(0)               : {y_zero_fit:.8g}")
print(f"f(X_SPLIT)         : {y_cut_fit:.8g}")
print(
    f"f_high(X_SPLIT)    : "
    f"{best_high['continuity_value']:.8g}"
)
print(
    f"Continuity error   : "
    f"{best_pair['continuity_error']:.3e}"
)
print("f(infinity)        : 0")
print(
    "Low parameters     : "
    + ", ".join(
        f"{name}={value:.8g}"
        for name, value in zip(
            best_low["spec"]["param_names"],
            best_low["popt"],
        )
    )
)
print(
    "High parameters    : "
    + ", ".join(
        f"{name}={value:.8g}"
        for name, value in zip(
            best_high["spec"]["param_names"],
            best_high["popt"],
        )
    )
)

print()
print("Top 30 continuous low/high combinations")
print("=" * 175)

for i, result in enumerate(
    pair_results[:30],
    start=1,
):
    print(
        f"{i:2d}. "
        f"total={result['rmse_all']:.8g}  "
        f"mean={result['mean_rmse']:.8g}  "
        f"low={result['rmse_low']:.8g}  "
        f"high={result['rmse_high']:.8g}  "
        f"k={result['n_parameters']}  "
        f"lowModel={result['low_name']:28s}  "
        f"highModel={result['high_name']:30s}  "
        f"f(XCUT)={result['y_cut']:.8g}"
    )


# ============================================================
# Plot best continuous combination
# ============================================================

xfit_low = np.linspace(
    0.0,
    X_SPLIT,
    500,
)

xfit_high = np.linspace(
    X_SPLIT,
    np.max(x_high),
    700,
)

yfit_low = best_low["spec"]["func"](
    xfit_low,
    *best_low["popt"],
)

yfit_high = best_high["spec"]["func"](
    xfit_high,
    y_cut_fit,
    *best_high["popt"],
)

ax.plot(
    xfit_low,
    yfit_low,
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    alpha=MODEL_ALPHA,
)

ax.plot(
    xfit_high,
    yfit_high,
    color=MODEL_COLOR,
    linestyle="--",
    linewidth=MODEL_LW,
    alpha=MODEL_ALPHA,
)

ax.axvline(
    X_SPLIT,
    color="k",
    linestyle=":",
    linewidth=1.5,
)


# ============================================================
# Formatting
# ============================================================

# ax.set_title("Relative throat conductance", fontsize=12,)
ax.set_xlabel(r"Relative bubble length $0.5\,l_b/r_{ij}$ [-]", fontsize=14)

if "P17" in RUN:
    ax.set_ylabel(
        r"Relative conductance "
        r"$\left(c_b/c_a\right)"
        r"\left(r_c/(0.5\,l_b)\right)"
        r"\left(r_{ij}/l_{ij}\right)^{1/3}$ [-]", fontsize=14
        )
elif "P18" in RUN:
    # ax.set_ylabel(
    #     r"Relative conductance "
    #     r"$\left(c_b/c_a\right)"
    #     #r"\left(R_c/(0.5\,L_b)\right)"
    #     r"\left(r_{ij}/l_{ij}\right)^{1/3}$ [-]", fontsize=12
    #     )

    ax.set_ylabel(
        r"Relative conductance "
        r"$f_{c,ij}(x)$ [-]", fontsize=14
        )
else:
    ValueError(f"Unknown run: {RUN}")

ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)

ax.grid(True)
ax.set_yscale("log")
ax.set_ylim(3e-2, 1)
ax.set_xlim(0, 2.5)


def unique_by_label(handles):
    out = {}

    for handle in handles:
        label = handle.get_label()

        if label not in out:
            out[label] = handle

    return list(out.values())


# Pressure and throat handles.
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
        r"$\quad l_{ij}\,[\mu\mathrm{m}]"
        r"\quad r_{ij}\,[\mu\mathrm{m}]$"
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

# Fit legends.
fit_handles = [
    Line2D(
        [0],
        [0],
        color="k",
        linestyle=":",
        linewidth=1.5,
        label=rf"$x_c={XCUT}$",
    ),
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

# Text boxes.
low_fit_text = (
    rf"Low branch, $x\leq {X_SPLIT:.2f}$"
    "\n"
    + format_low_equation(best_low)
    + "\n"
    + rf"log-RMSE = {best_pair['rmse_low']:.3g}"
)

high_fit_text = (
    rf"High branch, $x>{X_SPLIT:.2f}$"
    "\n"
    + format_high_equation(
        best_high,
        y_cut_fit,
    )
    + "\n"
    + rf"log-RMSE = {best_pair['rmse_high']:.3g}"
)

# ax.text(
#     0.03,
#     0.03,
#     low_fit_text,
#     transform=ax.transAxes,
#     fontsize=9.0,
#     verticalalignment="bottom",
#     horizontalalignment="left",
#     bbox=dict(
#         boxstyle="round",
#         facecolor="white",
#         alpha=0.9,
#     ),
# )

# ax.text(
#     0.03,
#     0.26,
#     high_fit_text,
#     transform=ax.transAxes,
#     fontsize=9.0,
#     verticalalignment="bottom",
#     horizontalalignment="left",
#     bbox=dict(
#         boxstyle="round",
#         facecolor="white",
#         alpha=0.9,
#     ),
# )

ca_text = (
    r"$c_a=\frac{0.5623 A_t^2}"
    r"{16\mu_w l_{ij}}$"
)

# ax.text(
#     0.03,
#     0.03,
#     ca_text,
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
#     0.01,
#     run_text,
#     transform=ax.transAxes,
#     fontsize=12.0,
#     verticalalignment="bottom",
#     horizontalalignment="right",
# )

plt.tight_layout()
plt.savefig(
    "/mnt/c/Users/Kristoffer/Pictures/paper2/"
    "model_conductance_logfit.png",
    dpi=300,
)
plt.show()