#!/usr/bin/env python3
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ============================================================
# Validate split bubble-velocity fit on original data.
#
# Fit was done on:
#
#   y_scaled = |Ub/Uref| * (Ra/(0.5Lb))^n * (Rt/200)^m
#
# where:
#   x = 1 - Vb/Vt
#   Vt = At * Lb
#   At = (2Rt)^2
#
# This script plots original:
#
#   |Ub/Uref|
#
# and back-transforms:
#
#   |Ub/Uref| = f(x) / [(Ra/(0.5Lb))^n * (Rt/200)^m]
#
# Uref can be either:
#   "Uw"  : average inlet water velocity, Uw = Qw / At
#   "UHR" : Hadamard-Rybczynski velocity
# ============================================================

RUN = "P16"
G_FIXED = 0
P_LIST = [50]

MESH_LIST = [
    "pill2normal25_quart",
    "pill2normal40_quart",
    "pill2normal50_quart",
]

THROAT_Z_UM = 200.0
EPS = 1e-30
X_CUT = (np.pi / 6.0)

# Parameters for Hadamard-Rybczynski velocity
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81


# ============================================================
# Fitted parameters
# ============================================================

LOW_FIT_TYPE = "quadratic"
HIGH_FIT_TYPE = "exponential_decay"

LOW_QUAD_A = 2.0822749
LOW_QUAD_B = 0.01840208
LOW_QUAD_C = -3.0660655

# exponential decay:
# f(x) = y0 + A exp(-x/lam)
HIGH_EXPDEC_Y0 = 1.06900209
HIGH_EXPDEC_A = 11.83092998
HIGH_EXPDEC_LAM = 0.12571382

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
# Fitted conductance model
# ============================================================¨
N_SHAPE = 1
M_RT = 1/3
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

                if abs(gf - G) > 1e-9 or abs(dpf - P) > 1e-9:
                    continue

                r_val = float(row["radius_um"])
                ub_val = float(row["bubbleVelocity"])
                qw_val = float(row["waterFlux"])
                c_val = float(row["conductance"])

                try:
                    vb_val = float(row["bubbleVolume"]) * (1e6) ** 3
                except Exception:
                    vb_val = (4.0 / 3.0) * np.pi * r_val**3

            except Exception:
                continue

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


def x_occupied_fraction(R_um, Vb_um3, Lb_um, throat_xy_um):
    Rt = throat_xy_um
    At_um2 = (2.0 * Rt) ** 2
    Vt_um3 = At_um2 * Lb_um
    return (Vb_um3 / Vt_um3)

def HR_velocity(R_um: np.ndarray, G: float) -> np.ndarray:
    """
    Hadamard-Rybczynski terminal velocity [m/s],
    using equivalent spherical radius from bubble volume in µm^3.
    """
    R_um = np.asarray(R_um, dtype=float)
    R_m = R_um * 1e-6
    factor = (muw + mun) / (2.0 * muw + 3.0 * mun)
    return ((2.0 / 3.0) * R_m**2 * (g0 * G) * drho / muw) * factor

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

def throat_conductance_model(x_len, throat_xy_um):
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
        throat_length_um=THROAT_Z_UM,
    )

    f_scaled = rational_tail_offset(x_len)

    ra_rt = ra_over_rt_power_law(x_len)
    shape_factor = (ra_rt / x_len) ** N_SHAPE
    throat_factor = (throat_xy_um / THROAT_Z_UM) ** M_RT

    conductance_ratio_fit = f_scaled / (shape_factor * throat_factor)

    conductance_ratio = np.where(x_len > XC, conductance_ratio_fit, 1.0)

    return Ca * conductance_ratio

def bubble_length_model(Rb, Rt):
    Rb = np.asarray(Rb, dtype=float)
    Rt = np.asarray(Rt, dtype=float)
    return (A_BL * (Rb / Rt)**N_BL + B_BL) * Rt

# ============================================================
# Fitted functions
# ============================================================

def quadratic_eval(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B * x + C * x**2


def exponential_decay_eval(x, y0, A, lam):
    x = np.asarray(x, dtype=float)
    lam = max(float(lam), 1e-12)
    return y0 + A * np.exp(-x / lam)


def eval_branch_model(x, branch_type, branch):
    if branch == "low":
        if branch_type == "quadratic":
            return quadratic_eval(x, LOW_QUAD_A, LOW_QUAD_B, LOW_QUAD_C)
        raise RuntimeError(f"Unsupported LOW_FIT_TYPE={branch_type!r}")

    if branch == "high":
        if branch_type == "exponential_decay":
            return exponential_decay_eval(
                x,
                HIGH_EXPDEC_Y0,
                HIGH_EXPDEC_A,
                HIGH_EXPDEC_LAM,
            )
        if branch_type == "quadratic":
            return quadratic_eval(x, HIGH_QUAD_A, HIGH_QUAD_B, HIGH_QUAD_C)
        raise RuntimeError(f"Unsupported HIGH_FIT_TYPE={branch_type!r}")

    raise RuntimeError(f"Unknown branch={branch!r}")


def model_velocity(x):
    x = np.asarray(x, dtype=float)

    f_low = eval_branch_model(x, LOW_FIT_TYPE, "low")
    f_high = eval_branch_model(x, HIGH_FIT_TYPE, "high")

    return np.where(x < X_CUT, f_low, f_high)

# ============================================================
# Plot
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5.5))

plotted_meshes = set()

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Rt_um = throat_xy_um

    Rt_m = Rt_um * 1e-6
    At_m2 = (2.0 * Rt_m) ** 2

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
            continue

        R_um, Ub, Vb_um3, Qw, C = data

        Lb_um = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        Ra_um = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        # normal plotting
        Uw = Qw / At_m2

        Vb_spherical_um3 = (4.0 / 3.0) * np.pi * R_um**3
        x = x_occupied_fraction(R_um, Vb_spherical_um3, Lb_um, Rt_um)

        y_raw = np.abs(Ub / Uw)

        # model plotting
        Rb_model = np.linspace(np.min(R_um), np.max(R_um), 1000)
        Lb_model = bubble_length_model(Rb_model, Rt_um)
        Vb_model = (4.0 / 3.0) * np.pi * Rb_model**3
        x_model = x_occupied_fraction(Rb_model, Vb_model, Lb_model, Rt_um)

        y_model = model_velocity(x_model)

        ax.scatter(
            x,
            y_raw,
            s=60,
            marker=mesh_q_markers.get(mesh_q, "o"),
            linestyle="None",
            edgecolors="k",
            linewidths=0.6,
            alpha=0.75,
            **mesh_styles[mesh_q],
        )


        ax.plot(
            x_model,
            y_model,
            linestyle="--",
            linewidth=2.2,
            color=mesh_styles[mesh_q]["color"],
        )

        plotted_meshes.add(mesh_q)


# ============================================================
# Formatting
# ============================================================

ax.axvline(
    X_CUT,
    color="k",
    linestyle=":",
    linewidth=1.5,
    label=rf"$x_c=1-\pi/6={X_CUT:.3f}$",
)

ax.set_title(
    f"Original bubble velocity with back-transformed split fit "
    f"(run {RUN}, G={G_FIXED})"
)

ax.set_xlabel(r"$x = V_b/V_t$ [-]")
ax.set_ylabel(r"Original velocity ratio $|U_b/U_w|$ [-]")
ax.set_xlim(0.0,0.8)
ax.set_ylim(1.0,2.4)
ax.grid(True)
# ax.set_yscale("log")

legend_handles = [
    Line2D(
        [0], [0],
        color=mesh_styles[k]["color"],
        marker=mesh_q_markers.get(k, "o"),
        linestyle="None",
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
    label="Back-transformed fitted model",
)

cut_handle = Line2D(
    [0], [0],
    color="k",
    linestyle=":",
    linewidth=1.5,
    label=rf"$x_c=\pi/6={X_CUT:.3f}$",
)

ax.legend(
    handles=legend_handles + [fit_handle, cut_handle],
    loc="best",
)

fit_text = (
    rf"$f(x)=|U_b/U_{{ref}}|$" "\n"
    rf"$x_c=\pi/6={X_CUT:.4g}$"
    "\n\n"
    rf"Low branch: {LOW_FIT_TYPE}" "\n"
    rf"$f_l={LOW_QUAD_A:.4g}+{LOW_QUAD_B:.4g}x+{LOW_QUAD_C:.4g}x^2$"
    "\n\n"
    rf"High branch: {HIGH_FIT_TYPE}" "\n"
    rf"$f_h={HIGH_EXPDEC_Y0:.4g}+{HIGH_EXPDEC_A:.4g}\exp(-x/{HIGH_EXPDEC_LAM:.4g})$"
)

ax.text(
    0.99,
    0.65,
    fit_text,
    transform=ax.transAxes,
    fontsize=9.0,
    verticalalignment="top",
    horizontalalignment="right",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        edgecolor="black",
        alpha=0.9,
    ),
)

ref_text = (
    r"$\bar{u}_w=Q_w/A_t$" "\n"
    r"$A_t=(2R_t)^2$" "\n"
    r"$V_t=A_tL_b$"
)

ax.text(
    0.04,
    0.22,
    ref_text,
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