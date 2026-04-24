#!/usr/bin/env python3
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ============================================================
# Plot original conductance data Cw/Ca
# and compare with transformed fitted function.
#
# Uses:
#   scaled conductance fit:
#       f(x) = [1 + A max(x/xc - 1, 0)]^(-n)
#
#   curvature-radius fit:
#       Ra/Rt = Rinf + AR / x^nR
#
#   back-transform:
#       Cw/Ca = f(x) * (x / (Ra/Rt))^3
#
# where:
#       x = 0.5 Lb / Rt
# ============================================================

RUN = "P16"
G_FIXED = 0
P_LIST = [50]

MESH_LIST = [
    "pill2normal25_quart",
    "pill2normal50_quart",
]

THROAT_Z_UM = 200.0
muw = 4.656e-4

# Fitted rational-tail parameters from scaled conductance fit
XC_FIT = 0.96862941
A_FIT = 7.59908803
N_FIT = 1.99407631

# Fitted curvature-radius power law:
# Ra/Rt = RINF_RA + A_RA / x^N_RA
RINF_RA = 0.500117 #0.505168
A_RA = 0.471059 #0.492938
N_RA = 3.51753 #3.51735

mesh_labels = {
    "pill2normal25_quart": "25µm",
    "pill2normal50_quart": "50µm",
}

mesh_q_markers = {
    "pill2normal25_quart": "o",
    "pill2normal50_quart": "o",
}

mesh_styles = {
    "pill2normal25_quart": dict(color="C1"),
    "pill2normal50_quart": dict(color="C2"),
}

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()


def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pill2normal25_quart" in mesh_quality:
        return 25.0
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


def throat_conductance(P_pa, Aw_um, throat_xy_um, throat_length_um):
    throat_length = throat_length_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6
    At = (2.0 * throat_xy_m) ** 2

    gij = (0.5623 * At**2) / (16.0 * throat_length * muw)
    return gij


def rational_tail(x, xc=XC_FIT, A=A_FIT, n=N_FIT):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / xc - 1.0, 0.0)
    return 1.0 / (1.0 + A * z) ** n


def ra_over_rt_power_law(x):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    return RINF_RA + A_RA / x_safe**N_RA


# ============================================================
# Plot
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5.5))

plotted_meshes = set()

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Rt = throat_xy_um

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
            continue

        R_um, Ub, Vb, Qw, C = data

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        Ra = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Aw = np.array([
            summary_lookup[int(round(float(r)))]["wetting_area_um2"]
            for r in R_um
        ], dtype=float)

        Ca = np.array([
            throat_conductance(P, aw, throat_xy_um=throat_xy_um, throat_length_um=200)
            for aw in Aw
        ], dtype=float)

        x = 0.5 * Lb / Rt

        # Original conductance
        y_raw = np.abs(C / Ca) #* (Ra/(0.5*Lb))**3

        # Model conductance from fitted rational tail and curvature fit
        xrange = np.linspace(XC_FIT, 2.2, 200)
        Ra_from_fit = ra_over_rt_power_law(xrange) * Rt
        Lb_from_model = 2.0 * xrange * Rt
        CCa_from_fit = rational_tail(xrange) / ((Ra_from_fit/(0.5*Lb_from_model)) ** 3)

        y_model_raw = CCa_from_fit
        
        ax.scatter(
            x,
            y_raw,
            s=60,
            marker=mesh_q_markers.get(mesh_q, "o"),
            linestyle="None",
            linewidths=0.6,
            alpha=0.75,
            **mesh_styles[mesh_q],
        )

        ax.plot(
            xrange,
            y_model_raw,
            linestyle="--",
            linewidth=2.0,
            color=mesh_styles[mesh_q]["color"],
        )

        plotted_meshes.add(mesh_q)

# ============================================================
# Formatting
# ============================================================

ax.set_title(f"Original conductance with transformed fitted model (run {RUN}, G={G_FIXED})")
ax.set_xlabel(r"Relative bubble half-length $x = 0.5L_b/R_t$ [-]")
ax.set_ylabel(r"Original relative conductance $\left|C_w/C_a\right|$ [-]")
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
    linewidth=2.0,
    label="Transformed fitted model",
)

ax.legend(
    handles=legend_handles + [fit_handle],
    loc="best",
)

fit_text = (
    r"Scaled conductance fit:" "\n"
    r"$f(x)=\left[1+A\max(x/x_c-1,0)\right]^{-n}$" "\n"
    rf"$x_c={XC_FIT:.4f}$, $A={A_FIT:.4f}$, $n={N_FIT:.4f}$" "\n"
    r"" "\n"
    r"Curvature fit:" "\n"
    r"$R_a/R_t=R_\infty+A_Rx^{-n_R}$" "\n"
    rf"$R_\infty={RINF_RA:.4f}$, $A_R={A_RA:.4f}$, $n_R={N_RA:.4f}$" "\n"
    r"" "\n"
    r"Back-transform:" "\n"
    r"$C_w/C_a=f(x)\left(\frac{x}{R_a/R_t}\right)^3$"
)

ax.text(
    0.04,
    0.96,
    fit_text,
    transform=ax.transAxes,
    fontsize=9.2,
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
    r"$A_t=(2R_t)^2,\quad L_t=200\,\mu$m"
)

ax.text(
    0.04,
    0.23,
    ca_text,
    transform=ax.transAxes,
    fontsize=9.2,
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