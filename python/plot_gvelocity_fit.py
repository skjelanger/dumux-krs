#!/usr/bin/env python3
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ============================================================
# Validate G-run bubble velocity model.
#
# Fit was done on:
#
#   y = |Ub / UHR|
#
# with:
#   x  = Vb / Vt
#   Vt = At * Lb
#   At = (2Rt)^2
#
# Split:
#   x_c = pi/6
#
# Low branch:
#   exponential offset
#
# High branch:
#   exponential offset
#
# No fitting is done here. This script only plots the fitted
# model on top of the original scatter data.
# ============================================================

RUN = "G16"
P_FIXED = 0
G_LIST = [1, 50, 100]

MESH_LIST = [
    "pill2normal25_quart",
    "pill2normal40_quart",
    "pill2normal50_quart",
]

THROAT_Z_UM = 200.0
EPS = 1e-30
X_CUT = np.pi / 6.0

# Fluid / HR parameters
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81


# ============================================================
# Fitted G-run model parameters
# ============================================================

LOW_FIT_TYPE = "exponential_offset"
HIGH_FIT_TYPE = "exponential_offset"

# exponential offset:
# f(x) = A + B exp(C x)

LOW_EXP_A = -0.01998625
LOW_EXP_B = 0.98784035
LOW_EXP_C = -6.61521274

HIGH_EXP_A = 7.25478542e-05
HIGH_EXP_B = 1.42086324e01
HIGH_EXP_C = -1.34976685e01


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
    "pill2normal50_quart": dict(color="C0"),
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

def gtag(G: int) -> str:
    return f"n{abs(G)}" if G < 0 else f"{G}"


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pill2normal25_quart" in mesh_quality:
        return 25.0
    if "pill2normal40_quart" in mesh_quality:
        return 40.0
    if "pill2normal50_quart" in mesh_quality:
        return 50.0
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
        / f"result_{mesh_quality}_{gtag(G)}G_{P}Pa.csv"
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

                # Your simulations are quarter-domain, so convert loaded
                # bubbleVolume to full bubble volume in µm^3.
                try:
                    vb_val = 4.0 * float(row["bubbleVolume"]) * (1e6) ** 3
                except Exception:
                    vb_val = (4.0 / 3.0) * np.pi * r_val**3

            except Exception:
                continue

            if (
                not np.isfinite(r_val)
                or not np.isfinite(ub_val)
                or not np.isfinite(vb_val)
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


def occupied_volume_fraction(Vb_um3, Lb_um, throat_xy_um):
    Rt = throat_xy_um
    At_um2 = (2.0 * Rt) ** 2
    Vt_um3 = At_um2 * Lb_um
    return Vb_um3 / Vt_um3


def HR_velocity_from_volume(Vb_um3: np.ndarray, G: float) -> np.ndarray:
    """
    Hadamard-Rybczynski terminal velocity [m/s],
    using equivalent spherical radius from full bubble volume in µm^3.
    """
    Vb_um3 = np.asarray(Vb_um3, dtype=float)
    R_um = ((3.0 * Vb_um3) / (4.0 * np.pi)) ** (1.0 / 3.0)
    R_m = R_um * 1e-6

    factor = (muw + mun) / (2.0 * muw + 3.0 * mun)

    return ((2.0 / 3.0) * R_m**2 * (g0 * G) * drho / muw) * factor


def exponential_offset_eval(x, A, B, C):
    x = np.asarray(x, dtype=float)
    return A + B * np.exp(C * x)


def eval_branch_model(x, branch_type: str, branch: str):
    if branch == "low":
        if branch_type == "exponential_offset":
            return exponential_offset_eval(x, LOW_EXP_A, LOW_EXP_B, LOW_EXP_C)
        raise RuntimeError(f"Unsupported LOW_FIT_TYPE={branch_type!r}")

    if branch == "high":
        if branch_type == "exponential_offset":
            return exponential_offset_eval(x, HIGH_EXP_A, HIGH_EXP_B, HIGH_EXP_C)
        raise RuntimeError(f"Unsupported HIGH_FIT_TYPE={branch_type!r}")

    raise RuntimeError(f"Unknown branch={branch!r}")


def model_velocity_ratio(x):
    x = np.asarray(x, dtype=float)

    f_low = eval_branch_model(x, LOW_FIT_TYPE, "low")
    f_high = eval_branch_model(x, HIGH_FIT_TYPE, "high")

    return np.where(x < X_CUT, f_low, f_high)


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
        np.sqrt(np.mean((np.log(y_true[mask]) - np.log(y_pred[mask])) ** 2))
    )


# ============================================================
# Plot
# ============================================================

fig, ax = plt.subplots(figsize=(7, 5))

plotted_meshes = set()
all_y_data = []
all_y_model_at_data = []

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Rt_um = throat_xy_um

    for G in G_LIST:
        data, csv_path = load_dataset(mesh_q, G, P_FIXED)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{gtag(G)}G_{P_FIXED}Pa -> {csv_path}")
            continue

        R_um, Ub, Vb_um3, Qw, C = data

        Lb_um = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        x = occupied_volume_fraction(Vb_um3, Lb_um, Rt_um)

        UHR = HR_velocity_from_volume(Vb_um3, G)
        y_raw = np.abs(Ub / UHR)

        y_model_at_data = model_velocity_ratio(x)

        all_y_data.extend(y_raw.tolist())
        all_y_model_at_data.extend(y_model_at_data.tolist())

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

        # Smooth model curve over the same x-range as the data for this mesh.
        x_model = np.linspace(
            max(np.nanmin(x), 1e-12),
            np.nanmax(x),
            1000,
        )

        y_model = model_velocity_ratio(x_model)

        valid_model = (
            np.isfinite(x_model)
            & np.isfinite(y_model)
            & (x_model > 0.0)
            & (y_model > 0.0)
        )

        ax.plot(
            x_model[valid_model],
            y_model[valid_model],
            linestyle="--",
            linewidth=2.2,
            color=mesh_styles[mesh_q]["color"],
        )

        plotted_meshes.add(mesh_q)


all_y_data = np.asarray(all_y_data, dtype=float)
all_y_model_at_data = np.asarray(all_y_model_at_data, dtype=float)
overall_rmse = rmse_log(all_y_data, all_y_model_at_data)


# ============================================================
# Formatting
# ============================================================

ax.axvline(
    X_CUT,
    color="k",
    linestyle=":",
    linewidth=1.5,
    label=rf"$x_c=\pi/6={X_CUT:.3f}$",
)

ax.set_title(
    f"G-run bubble velocity validation, run {RUN}, P={P_FIXED}"
)

ax.set_xlabel(r"$x = V_b/V_t$ [-]")
ax.set_ylabel(r"Velocity ratio $|U_b/U_{HR}|$ [-]")
ax.grid(True)
ax.set_yscale("log")
ax.set_ylim(8e-4, 1.0)
ax.set_xlim(0.0, 0.8)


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
    label="Fitted model",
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
    loc="upper right",
)

fit_text = (
    r"Model: $|U_b/U_{HR}| = f(x)$" "\n"
    rf"$x=V_b/V_t$, $x_c=\pi/6={X_CUT:.4g}$"
    "\n\n"
    rf"Low branch, $x<x_c$: {LOW_FIT_TYPE}" "\n"
    rf"$f_l={LOW_EXP_A:.4g}+{LOW_EXP_B:.4g}\exp({LOW_EXP_C:.4g}x)$"
    "\n\n"
    rf"High branch, $x\geq x_c$: {HIGH_FIT_TYPE}" "\n"
    rf"$f_h={HIGH_EXP_A:.4g}+{HIGH_EXP_B:.4g}\exp({HIGH_EXP_C:.4g}x)$"
)

ax.text(
    0.04,
    0.42,
    fit_text,
    transform=ax.transAxes,
    fontsize=8.5,
    verticalalignment="top",
    horizontalalignment="left",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        edgecolor="black",
        alpha=0.9,
    ),
)


plt.tight_layout()
plt.show()