import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from itertools import product, combinations
from fractions import Fraction
import sys
from scipy.optimize import curve_fit

# ============================================================
# Configuration
# ============================================================

RUN = "P18"
G_FIXED = 0
P_LIST = [-50, -25, 25, 50]

MESH_LIST = [
    "pill2normal25_quart",
    "pill2normal40_quart",
    "pill2normal50_quart",
]

THROAT_Z_UM = 200.0
muw = 4.656e-4
drho = 983.13 - 1.147
sigma = 0.0662
EPS = 1e-30

# ============================================================
# Styles
# ============================================================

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
    "pill2normal50_quart": dict(color="C3"),
}

# ============================================================
# Paths
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()

# ============================================================
# Helpers
# ============================================================

def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pill2normal25_quart" in mesh_quality:
        return 25.0
    elif "pill2normal40_quart" in mesh_quality:
        return 40.0
    elif "pill2normal50_quart" in mesh_quality:
        return 50.0
    elif "pillnormal25" in mesh_quality:
        return 26.0
    elif "pillnormal50" in mesh_quality:
        return 51.0
    elif "pill2okay10" in mesh_quality:
        return 10.0 * 1.01
    elif "pill2okay25" in mesh_quality:
        return 25.0 * 1.01
    elif "pill2okay50" in mesh_quality:
        return 50.0 * 1.01
    elif "pill3okay10" in mesh_quality:
        return 10.0 * 1.001
    elif "pill3okay25" in mesh_quality:
        return 25.0 * 1.001
    elif "pill3okay50" in mesh_quality:
        return 50.0 * 1.001
    elif "10" in mesh_quality:
        return 10.0
    elif "25" in mesh_quality:
        return 25.0
    elif "50" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError("Throat radius not found.")


def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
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
                Rc_um = float(row["curvature_radius_um"])
            except Exception:
                L_um = float(2 * r_key)
                Rc_um = float(r_key)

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

    R = np.asarray(r, dtype=float)[order]
    Ub = np.asarray(ub, dtype=float)[order]
    Vb = np.asarray(vb, dtype=float)[order]
    Qw = np.asarray(qw, dtype=float)[order]
    Cw = np.asarray(c, dtype=float)[order]

    return (R, Ub, Vb, Qw, Cw), csv_path


def occupied_fraction_from_summary(
    R_um: np.ndarray,
    summary_lookup: dict[int, dict],
    throat_xy_um: float,
) -> np.ndarray:
    R_um = np.asarray(R_um, dtype=float)
    x = np.full_like(R_um, np.nan, dtype=float)

    Rt = throat_xy_um

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Lb = row["bubble_length_um"]
        x[i] = 0.5 * Lb / Rt

    return x


def throat_conductance(
    P_pa: float,
    throat_xy_um: float,
    throat_length_um: float,
) -> float:
    throat_length = throat_length_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6
    At_m = (2.0 * throat_xy_m) ** 2
    gij = (0.5623 * At_m**2) / (16.0 * throat_length * muw)
    return gij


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


def fit_plain_exponential(x, A, B):
    x = np.asarray(x, dtype=float)
    return A * np.exp(B * x)


def fit_power_law(x, A, n):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return A * x**n


def fit_logarithm(x, A, B):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return A + B * np.log(x)


def fit_linear(x, A, B):
    x = np.asarray(x, dtype=float)
    return A + B * x


def fit_inverse(x, A, B):
    x = np.maximum(np.asarray(x, dtype=float), 1e-12)
    return A + B / x


def fit_inverse_shifted(x, A, B, xc):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x - xc, 1e-12)
    return A + B / z


def fit_inverse_power_shifted(x, A, B, xc, n):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x - xc, 1e-12)
    return A + B / (z**n)


def fit_exp_offset(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B * np.exp(C * x)


def fit_exp_decay_offset(x, A, B, lam):
    x = np.asarray(x, dtype=float)
    lam = np.maximum(lam, 1e-12)
    return A + B * np.exp(-x / lam)


def fit_quadratic(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B * x + C * x**2


def fit_cubic(x, A, B, C, D):
    x = np.asarray(x, dtype=float)
    return A + B * x + C * x**2 + D * x**3


def make_log_fit_func(func):
    def wrapped(x, *params):
        y = func(x, *params)
        y_safe = np.maximum(y, 1e-300)
        return np.log(y_safe)
    return wrapped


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


fit_specs = [
    {
        "name": "plain exponential",
        "func": fit_plain_exponential,
        "p0": (1.0, -1.0),
        "bounds": ([1e-12, -100.0], [1e12, 100.0]),
    },
    {
        "name": "power law",
        "func": fit_power_law,
        "p0": (1.0, -1.0),
        "bounds": ([1e-12, -100.0], [1e12, 100.0]),
    },
    {
        "name": "logarithm",
        "func": fit_logarithm,
        "p0": (1.0, -1.0),
        "bounds": ([-1e12, -100.0], [1e12, 100.0]),
    },
    {
        "name": "linear",
        "func": fit_linear,
        "p0": (1.0, -1.0),
        "bounds": ([-1e12, -1e12], [1e12, 1e12]),
    },
    {
        "name": "stretched exponential",
        "func": fit_stretched_exp_tail,
        "p0": (0.9, 0.5, 2.0),
        "bounds": ([0.2, 0.02, 0.2], [3.0, 20.0, 20.0]),
    },
    {
        "name": "curved power",
        "func": fit_curved_power_tail,
        "p0": (0.9, 3.0, 0.8),
        "bounds": ([0.2, 0.2, 0.2], [3.0, 50.0, 10.0]),
    },
    {
        "name": "rational tail",
        "func": fit_rational_tail,
        "p0": (0.9, 2.0, 2.0),
        "bounds": ([0.2, 0.0, 0.2], [3.0, 100.0, 50.0]),
    },
    {
        "name": "inverse",
        "func": fit_inverse,
        "p0": (0.0, 1.0),
        "bounds": ([-1e12, -1e12], [1e12, 1e12]),
    },
    {
        "name": "inverse shifted",
        "func": fit_inverse_shifted,
        "p0": (0.0, 1.0, 0.5),
        "bounds": ([-1e12, -1e12, -10.0], [1e12, 1e12, 10.0]),
    },
    {
        "name": "inverse power shifted",
        "func": fit_inverse_power_shifted,
        "p0": (0.0, 1.0, 0.5, 1.0),
        "bounds": ([-1e12, -1e12, -10.0, 0.1], [1e12, 1e12, 10.0, 10.0]),
    },
    {
        "name": "exponential offset",
        "func": fit_exp_offset,
        "p0": (0.0, 1.0, -1.0),
        "bounds": ([-1e12, -1e12, -100.0], [1e12, 1e12, 100.0]),
    },
    {
        "name": "exponential decay offset",
        "func": fit_exp_decay_offset,
        "p0": (0.0, 1.0, 1.0),
        "bounds": ([-1e12, -1e12, 1e-6], [1e12, 1e12, 100.0]),
    },
    {
        "name": "quadratic",
        "func": fit_quadratic,
        "p0": (1.0, -1.0, 0.0),
        "bounds": ([-1e12, -1e12, -1e12], [1e12, 1e12, 1e12]),
    },
    {
        "name": "cubic",
        "func": fit_cubic,
        "p0": (1.0, -1.0, 0.0, 0.0),
        "bounds": ([-1e12, -1e12, -1e12, -1e12], [1e12, 1e12, 1e12, 1e12]),
    },
]


def fit_score(
    scatter_data,
    x_min=0.0,
    x_max=2.0,
    max_rmse_log=0.06,
    min_points=5,
):
    x_all = []
    y_all = []

    for dset in scatter_data:
        x = np.asarray(dset["x"], dtype=float)
        y = np.asarray(dset["y"], dtype=float)

        mask = np.isfinite(x) & np.isfinite(y) & (y > 0.0)

        if x_min is not None:
            mask &= x >= x_min
        if x_max is not None:
            mask &= x <= x_max

        if np.any(mask):
            x_all.append(x[mask])
            y_all.append(y[mask])

    if not x_all:
        return False, np.inf, None

    x_data = np.concatenate(x_all)
    y_data = np.concatenate(y_all)

    mask = (
        np.isfinite(x_data)
        & np.isfinite(y_data)
        & (x_data >= 0.0)
        & (y_data > 0.0)
    )

    x_data = x_data[mask]
    y_data = y_data[mask]

    if len(x_data) < min_points:
        return False, np.inf, None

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
                maxfev=5000,
            )

            y_pred = spec["func"](x_data, *popt)
            err = rmse_log(y_data, y_pred)

            results.append({
                "name": spec["name"],
                "func": spec["func"],
                "popt": popt,
                "rmse_log": err,
                "x_data": x_data,
                "y_data": y_data,
            })

        except Exception:
            continue

    if not results:
        return False, np.inf, None

    best = sorted(results, key=lambda r: r["rmse_log"])[0]
    ok = best["rmse_log"] <= max_rmse_log

    return ok, best["rmse_log"], best


last_status_len = 0

def update_status(msg, keep=False):
    global last_status_len
    padded = msg.ljust(last_status_len)
    sys.stdout.write("\r" + padded)
    sys.stdout.flush()
    last_status_len = len(msg)

    if keep:
        sys.stdout.write("\n")
        sys.stdout.flush()
        last_status_len = 0


# ============================================================
# Exponent search
# ============================================================
#
# Variable order:
#
#   0  Lb
#   1  Ra
#   2  Rt
#   6  d
#   8  Lt = 200
#
# The weights enforce dimensional consistency only for dimensional variables.
# Dimensionless variables get weight 0.
# ============================================================

powers = [
    Fraction(-3, 1), Fraction(-2, 1), Fraction(-1, 1), Fraction(-4, 1),
    Fraction(0, 1),
    Fraction(1, 1), Fraction(2, 1), Fraction(3, 1), Fraction(4, 1),
    Fraction(-3, 4), Fraction(-1, 4),
    Fraction(1, 4), Fraction(3, 4),
    Fraction(-2, 3), Fraction(-1, 3),
    Fraction(2, 3), Fraction(1, 3),
    Fraction(-1, 2), Fraction(1, 2),
]

nonzero = [p for p in powers if p != 0]

# Dimensional weights in length units.
# Length variables: weight 1
# Area variables: weight 2
# Conductance-like K variables have already been nondimensionalized by Rt^4.
# Dimensionless groups: weight 0.
weights = [
    1,  # Lb
    1,  # Ra
    1,  # Rt
    1,  # d
    1,  # Lt = 200
]

NVAR = len(weights)

filtered_combos = []
filtered_combos.append((Fraction(0, 1),) * NVAR)

# Start with k=(1,2,3). Add 4 only if needed.
for k in (1, 2, 3, 4):
    for idxs in combinations(range(NVAR), k):
        w = [weights[i] for i in idxs]

        for vals in product(nonzero, repeat=k):
            if sum(wi * vi for wi, vi in zip(w, vals)) == 0:
                combo = [Fraction(0, 1)] * NVAR
                for ii, v in zip(idxs, vals):
                    combo[ii] = v
                filtered_combos.append(tuple(combo))

total_combos = len(filtered_combos)
print(f"Total exponent combinations: {total_combos}")

# ============================================================
# Preload all mesh/result data ONCE
# ============================================================

preloaded = []
plotted_p_all = set()
plotted_meshes_all = set()

print("Preloading data...")

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Rt = throat_xy_um
    d = Rt * 0.01
    At = (2.0 * Rt) ** 2

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {csv_path}")
            continue

        R_um, Ub, Vb, Qw, C = data

        Ra = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        Ca = throat_conductance(P, throat_xy_um=throat_xy_um, throat_length_um=THROAT_Z_UM )
        x = occupied_fraction_from_summary(R_um, summary_lookup, throat_xy_um)

        preloaded.append(dict(
            mesh_q=mesh_q,
            P=P,
            x=x,
            C=C,
            Ca=Ca,

            Lb=Lb,
            Ra=Ra,
            Rt=float(Rt),
            d=float(d),
            Lt=float(THROAT_Z_UM),
        ))

        plotted_p_all.add(P)
        plotted_meshes_all.add(mesh_q)

print(f"Preloaded {len(preloaded)} datasets.")

if not preloaded:
    raise RuntimeError("No datasets were loaded.")


# ============================================================
# Brute-force exponent search
# ============================================================

for i, exponents in enumerate(filtered_combos, start=1):
    cf = list(map(float, exponents))

    n_zero = sum(c == 0 for c in exponents)

    pct = 100.0 * i / total_combos

    combo_str = (
        f"[{i}/{total_combos}] {pct:8.4f}%  "
        f"n0={n_zero}  "
        f"Lb^{exponents[0]} Ra^{exponents[1]} Rt^{exponents[2]} "
        f"d^{exponents[3]} Lt^{exponents[4]} "
    )

    update_status(combo_str)

    scatter_data = []

    for item in preloaded:
        y = np.abs(item["C"] / item["Ca"])

        factors = [
            item["Lb"],
            item["Ra"],
            item["Rt"],
            item["d"],
            item["Lt"],
        ]

        for fac, expf in zip(factors, cf):
            if expf != 0.0:
                y = y * np.asarray(fac, dtype=float) ** expf

        scatter_data.append({
            "mesh_q": item["mesh_q"],
            "P": item["P"],
            "x": item["x"],
            "y": y,
        })

    ok, score, fit_info = fit_score(
        scatter_data,
        x_min=0.0,
        x_max=2.2,
        max_rmse_log=0.02,
        min_points=5,
    )

    if not ok:
        update_status(f"{combo_str}    reject: log-RMSE = {score:.4f}")
        continue

    update_status(
        f"{combo_str}  KEEP: log-RMSE = {score:.4f}, "
        f"fit={fit_info['name']}, zeroes={n_zero}",
        keep=True,
    )

    #continue
    fig, ax = plt.subplots(figsize=(8, 5.5))

    ax.set_xlabel(r"Relative bubble length $\phi_L = (0.5 L_b)/R_t$")
    ax.set_ylabel(r"Scaled relative throat conductance")
    ax.grid(True)
    ax.set_yscale("log")

    ax.set_title(combo_str, fontsize=8)

    for dset in scatter_data:
        x = np.asarray(dset["x"], dtype=float)
        y = np.asarray(dset["y"], dtype=float)

        mask = np.isfinite(x) & np.isfinite(y) & (y > 0.0) & (x >= 0.0)

        if not np.any(mask):
            continue

        ax.scatter(
            x[mask],
            y[mask],
            s=60,
            marker=mesh_q_markers.get(dset["mesh_q"], "o"),
            linestyle="None",
            edgecolors="k",
            linewidths=0.6,
            alpha=0.75,
            **mesh_styles[dset["mesh_q"]],
        )

    if fit_info is not None:
        xfit = np.linspace(
            np.min(fit_info["x_data"][fit_info["x_data"] > 0.0]),
            np.max(fit_info["x_data"]),
            800,
        )

        yfit = fit_info["func"](xfit, *fit_info["popt"])
        valid = np.isfinite(yfit) & (yfit > 0.0)

        ax.plot(
            xfit[valid],
            yfit[valid],
            color="k",
            linestyle="--",
            linewidth=2.0,
            label=f"{fit_info['name']}, RMSE={score:.4f}",
        )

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
            linestyle="-",
            lw=2.0,
            label=mesh_labels.get(k, k),
        )
        for k in MESH_LIST
        if k in plotted_meshes_all
    ]

    mesh_legend = unique_by_label(mesh_legend_raw)

    leg1 = ax.legend(
        handles=mesh_legend,
        title="Throat radius",
        loc="center left",
    )
    ax.add_artist(leg1)

    plt.tight_layout()
    plt.show()
    plt.close(fig)