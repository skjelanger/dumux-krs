#!/usr/bin/env python3
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ============================================================
# Plot original conductance data |Cw/Cr|
# and compare with fitted scaled function transformed back to
# original y-axis.
#
# Fitted scaled variable:
#
#   f(x) = |C/Ca| * (Ra / ell) * (Rt / Lt)^(1/3)
#
# where:
#
#   x   = ell / Rt = 0.5 Lb / Rt
#   ell = 0.5 Lb
#
# Therefore the original conductance is recovered as:
#
#   |C/Ca| = f(x) / [ (Ra/ell) * (Rt/Lt)^(1/3) ]
#
# ============================================================

RUN = "P17"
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
MODEL_ALPHA = 0.7
MODEL_LW = 1.6

SUPERPOSITION_COLOR = "C4"
SUPERPOSITION_ALPHA = 0.8

muw = 4.656e-4
XCUT = 0.96
N_SHAPE = 1
M_RT = 1/3

# ============================================================
# Rational tail offset fit parameters
#
# f(x) = y0 + [1 + A * max(x/xc - 1, 0)]^(-n)
#
# These parameters define the scaled conductance fit.
# ============================================================
       
if N_SHAPE ==1:
    YC = 0.039465
    XC = 0.91185579
    AC = 22.87515041
    NC = 0.87862069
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


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()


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

def viscous_pressure_model(Rt_um, Lb_um, Rc_um, Ub):
    x = 0.5 * np.asarray(Lb_um, dtype=float) / Rt_um

    fx_low = np.exp(-3.23 + 11.289*x - 9.713*x**2 + 6.939*x**3)
    fx_high = -137.816 + 307.882*x

    fx = np.where(x < 0.99, fx_low, fx_high)

    Lb_m = np.asarray(Lb_um, dtype=float) * 1e-6
    Rc_m = np.asarray(Rc_um, dtype=float) * 1e-6
    Ub = np.asarray(Ub, dtype=float)

    pcorr = fx/(Rc_m**2 / (Lb_m * muw * Ub))
    return pcorr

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
                c_val = float(row["conductance"])
                qw_val = float(row["waterFlux"])

                try:
                    vb_val = float(row["bubbleVolume"]) * (1e6) ** 3
                except Exception:
                    vb_val = (4.0 / 3.0) * np.pi * r_val**3

            except Exception:
                continue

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

def rational_tail_offset(x, xc=XC, A=AC, n=NC, y0=YC):
    x = np.asarray(x, dtype=float)
    z = np.maximum(x / xc - 1.0, 0.0)
    return y0 + 1.0 / (1.0 + A * z) ** n

def ra_over_rt_power_law(x):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    return 0.49909267 + 0.4718388* x_safe**(-3.48675645)

def bubble_length_from_radius(R_um, R_THROAT_UM):
    """
    Empirical fitted relation:
    """
    Rb = np.asarray(R_um, dtype=float)
    Rt = R_THROAT_UM
    RbRt = (Rb/Rt)
    return (2*(1.72997102 -2.9692941 * RbRt + 2.24028309 * RbRt**2)*Rt)

def raw_conductance_model_from_scaled_fit(x, Rt_um, Lt_um):
    """
    Back-transform fitted scaled function to original |C/Ca|.

    scaled fit:
        f(x) = |C/Ca| * (Ra/ell)^3 * (Rt/Lt)^(1/3)

    hence:
        |C/Ca| = f(x) / [ (Ra/ell)^2 * (Rt/Lt)^(1/3) ]

    with:
        Ra/ell = (Ra/Rt) / x
    """
    x = np.asarray(x, dtype=float)

    f_scaled = rational_tail_offset(x)
    ra_rt = ra_over_rt_power_law(x)

    shape_factor = (ra_rt / x) ** N_SHAPE
    throat_factor = (Rt_um / Lt_um) ** M_RT

    y_raw = f_scaled / (shape_factor * throat_factor)

    ymodel = np.where(x < XCUT, 1.0, y_raw)

    return ymodel


# ============================================================
# Plot
# ============================================================

fig, ax = plt.subplots(figsize=(6, 5))

plotted_meshes = set()
plotted_pressures = set()

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Lt = throat_L_um_for_mesh(mesh_q)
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
            throat_conductance(P, aw, throat_xy_um=throat_xy_um, throat_length_um=Lt)
            for aw in Aw
        ], dtype=float)

        x = 0.5 * Lb / Rt
        y = np.abs(C / Ca)

        ax.scatter(
            x,
            y,
            s=60,
            marker=p_markers.get(P),
            linestyle="None",
            facecolors="None",
            edgecolors=mesh_styles[mesh_q]["color"],
            linewidths=2.0,
            **mesh_styles[mesh_q],
        )

        plotted_meshes.add(mesh_q)
        plotted_pressures.add(P)

    # Plot model (ONCE per mesh) transformed back to original conductance scale.
    x_model = np.linspace(1e-10, float(np.max(x)),1500)
    y_model_raw = raw_conductance_model_from_scaled_fit(x_model, Rt, Lt)

    ax.plot(
        x_model,
        y_model_raw,
        linestyle="--",
        linewidth=2.2,
        color=mesh_styles[mesh_q]["color"],
    )

    ax.axvline(
        XCUT,
        color="k",
        linestyle=":",
        linewidth=1.5,
        label=rf"$x_c={XCUT:.3f}$",
    )

# ============================================================
# Formatting
# ============================================================
ax.set_xlim(0,2.5)
ax.set_ylim(0.2, 1.1)
ax.set_title(f"Relative throat conductance")
ax.set_xlabel(r"Relative bubble length $0.5\,L_b/R_t$ [-]")
ax.set_ylabel(r"Relative conductance $\left|C/C_a\right|$ [-]")
ax.grid(True)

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
p_bbox = (0.98, 0.34)
l_bbox = (0.52, 0.98)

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

# fit legends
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
    r"$f(x)=y_0+\left[1+A\max(x/x_c-1,0)\right]^{-n}$" "\n"
    rf"$y_0={YC:.2g}$, $x_c={XC:.2g}$, $A={AC:.2g}$, $n={NC:.2g}$" "\n"
    rf"$f(x)=|C/C_a|\left(R_a/(0.5L_b)\right)^{{{N_SHAPE:g}}} \, \left(R_t/L_t\right)^{{{M_RT:.2g}}}$"
)
ax.text(
    0.03,
    0.03,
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

ca_text = (
    r"$C_a=\frac{0.5623 A_t^2}{16\mu_w L_t}$"
)

ax.text(
    0.03,
    0.30,
    ca_text,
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
plt.savefig('/mnt/c/Users/Kristoffer/Pictures/paper2/model_conductance_lin.png', dpi=300)
plt.show()