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
# Conductance fit using excess-length model
#
# The model is fitted in log(excess)-space, where
#
#     y = c_b / c_a
#     aspect = a_ij / l_ij
#     excess = (1/y - 1) / aspect
#
# and
#
#     y_model = 1 / (1 + aspect * E_hat(x))
#
# Here a_ij is the throat half-width for square throats.
# ============================================================

RUN = "P20"
G_FIXED = 0
P_LIST = [-25, 25, -50, 50]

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

p_markers = {
    0: "o",
    -50: "s",
    -25: "^",
    25: "o",
    50: "o",
}

MUW = 4.656e-4
MAXFEV = 600000

film_thickness_factor = 0.99

# x is plotted and fitted as: x = 0.5*Lb/(a_ij*film_thickness_factor)
# Therefore the transition occurs at x = 1.0 in the plotted coordinate.
XC = 1.0

MODEL_USE_MESH_COLORS = True

MODEL_COLOR = "k"
MODEL_ALPHA = 0.8
MODEL_LW = 1.5

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()
RAW_EXPORT_CSV = (SCRIPT_DIR / f"pressure-data-{RUN}.csv").resolve()

OUTPUT_FIGURE = ("/mnt/c/Users/Kristoffer/Pictures//paper2/model_conductance.png")


# ============================================================
# IO helpers
# ============================================================

def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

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
                Lb_um = float(row["bubble_length_um"])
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
                "bubble_length_um": Lb_um,
                "curvature_radius_um": Rc_um,
                "wetting_area_um2": Aw_um2,
            }

    if not out:
        raise RuntimeError(f"No valid mesh summary data found in: {summary_path}")

    return out


def find_result_csv(mesh_quality: str, G: int, P: int) -> Path:
    pattern = (
        f"run{RUN}*{mesh_quality}*/"
        f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv"
    )

    matches = sorted(DATA_DIR.glob(pattern))

    if matches:
        return matches[0].resolve()

    return (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv"
    ).resolve()


def load_dataset(mesh_quality: str, G: int, P: int = 0):
    csv_path = find_result_csv(mesh_quality, G, P)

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
                vb_val = float(row["bubbleVolume"]) * (1e6)**3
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


def occupied_fraction_from_summary(R_um, summary_lookup, throat_half_width_um):
    R_um = np.asarray(R_um, dtype=float)
    x = np.full_like(R_um, np.nan, dtype=float)

    rij = throat_half_width_um

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Lb = row["bubble_length_um"]
        x[i] = 0.5 * Lb / (rij*film_thickness_factor)

    return x


def throat_conductance(throat_half_width_um, throat_length_um):
    throat_length_m = throat_length_um * 1e-6
    throat_half_width_m = throat_half_width_um * 1e-6
    At = (2.0 * throat_half_width_m)**2

    return 0.5623 * At**2 / (16.0 * throat_length_m * MUW)


# ============================================================
# New excess-length conductance model
# ============================================================

def scaled_to_geometric_x(x):
    return film_thickness_factor * np.asarray(x, dtype=float)


def excess_sphere_geom(x_geom, C1, C2):
    x_geom = np.asarray(x_geom, dtype=float)
    one_minus_x = np.maximum(1.0 - x_geom, 1e-12)

    return (
        C1
        * (np.pi / 3.0)
        * x_geom**3
        * (1.0 + C2 * x_geom / one_minus_x)
    )


def excess_sphere_effective(x, C1, C2):
    x_geom = scaled_to_geometric_x(x)

    return (
        excess_sphere_geom(x_geom, C1, C2)
        / film_thickness_factor
    )


def cap_fraction(x, l_inf, lam):
    x = np.asarray(x, dtype=float)

    exponent = -np.clip((x - XC) / lam, -50.0, 50.0)
    l_cap = l_inf + (XC - l_inf) * np.exp(exponent)

    return np.clip(l_cap / np.maximum(x, 1e-12), 0.0, 1.0)


def excess_length(x, C1, C2, C3, l_inf, lam):
    x = np.asarray(x, dtype=float)

    E_c = excess_sphere_effective(XC, C1, C2)
    kappa_c = 1.0 / (1.0 + E_c / (2.0 * XC))

    w = cap_fraction(x, l_inf, lam)

    low_branch = excess_sphere_effective(
        np.minimum(x, XC),
        C1,
        C2,
    )

    high_branch = 2.0 * x * (
        w / kappa_c
        + (1.0 - w) / C3
        - 1.0
    )

    return np.where(x <= XC, low_branch, high_branch)


def conductance_ratio(x, aspect, C1, C2, C3, l_inf, lam):
    return 1.0 / (1.0 + aspect * excess_length(x, C1, C2, C3, l_inf, lam))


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

    return float(np.sqrt(np.mean((np.log(y_true[mask]) - np.log(y_pred[mask]))**2)))


def valid_fit_data(x, aspect, y):
    x = np.asarray(x, dtype=float)
    aspect = np.asarray(aspect, dtype=float)
    y = np.asarray(y, dtype=float)

    excess = (1.0 / y - 1.0) / aspect

    mask = (
        np.isfinite(x)
        & np.isfinite(aspect)
        & np.isfinite(y)
        & np.isfinite(excess)
        & (x > 0.0)
        & (aspect > 0.0)
        & (y > 0.0)
        & (y < 1.0)
        & (excess > 0.0)
    )

    return x[mask], aspect[mask], y[mask], excess[mask], mask


def fit_excess_model(x, y, excess):
    def log_model(x_values, C1, C2, C3, l_inf, lam):
        E = excess_length(x_values, C1, C2, C3, l_inf, lam)
        return np.log(np.maximum(E, 1e-300))

    p0 = [1.0, 0.1, 0.05, 0.2, 0.14]

    lower = [0.1, 0.0, 0.005, 0.02, 0.005]
    upper = [10.0, 50.0, 0.3, 1.5, 2.0]

    sigma = 1.0 / np.sqrt(np.clip(1.0 - y, 1e-10, None))

    popt, pcov = curve_fit(
        log_model,
        x,
        np.log(excess),
        p0=p0,
        bounds=(lower, upper),
        sigma=sigma,
        maxfev=MAXFEV,
    )

    return popt, pcov


def write_raw_fit_data_csv(rows, out_path):
    if not rows:
        print("No raw rows to export.")
        return

    fieldnames = list(rows[0].keys())

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved raw fit data CSV: {out_path}")


# ============================================================
# Load and plot data
# ============================================================

fig, (ax, ax_error) = plt.subplots(
    2,
    1,
    figsize=(6, 6),
    height_ratios=[2.5, 1.0],
    sharex=True,
)

plotted_meshes = set()
plotted_pressures = set()

all_x = []
all_y = []
all_aspect = []
all_meshes = []
all_pressures = []

export_rows = []

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)

    rij = throat_xy_um_for_mesh(mesh_q)
    rij_star = film_thickness_factor * rij
    lij = throat_L_um_for_mesh(mesh_q)

    At_um2 = (2.0 * rij)**2
    aspect = rij_star / lij

    # Keep this using the full throat radius, because g_ij is the clean
    # single-phase conductance of the actual throat geometry.
    Ca = throat_conductance(rij, lij)

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(
                f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa "
                f"-> {csv_path}"
            )
            continue

        R_um, Ub, Vb, Qw, C = data

        x = occupied_fraction_from_summary(R_um, summary_lookup, rij)

        Aw = np.array([
            summary_lookup[int(round(float(r)))]["wetting_area_um2"]
            for r in R_um
        ], dtype=float)

        Ra = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        y = np.abs(C / Ca)

        all_x.extend(x.tolist())
        all_y.extend(y.tolist())
        all_aspect.extend(np.full_like(x, aspect, dtype=float).tolist())
        all_meshes.extend([mesh_q] * len(x))
        all_pressures.extend([P] * len(x))

        ax.scatter(
            x,
            y,
            s=80,
            marker=p_markers.get(P, "o"),
            color=mesh_styles[mesh_q]["color"],
            edgecolor="white",
            linewidths=0.8,
        )

        plotted_meshes.add(mesh_q)
        plotted_pressures.add(P)

        for i in range(len(R_um)):
            y_i = float(y[i])
            aspect_i = float(aspect)

            if np.isfinite(y_i) and 0.0 < y_i < 1.0:
                excess_i = (1.0 / y_i - 1.0) / aspect_i
            else:
                excess_i = np.nan

            export_rows.append({
                "mesh_quality": mesh_q,
                "pressure_pa": P,
                "throat_half_width_um": rij,
                "throat_area_um2": At_um2,
                "throat_length_um": lij,
                "throat_half_width_um": rij,
                "effective_throat_radius_um": rij_star,
                "aspect_rstar_over_l": aspect_i,
                "bubble_radius_um": R_um[i],
                "bubble_velocity": Ub[i],
                "bubble_volume_um3": Vb[i],
                "wetting_flux_m3s": Qw[i],
                "throat_conductance": C[i],
                "throat_conductance_analytical": Ca,
                "xvalues": x[i],
                "yvalues": y_i,
                "excess_length_over_rstar": excess_i,
                "bubble_length_um": Lb[i],
                "curvature_radius_um": Ra[i],
                "wetting_area_um2": Aw[i],
            })

all_x = np.asarray(all_x, dtype=float)
all_y = np.asarray(all_y, dtype=float)
all_aspect = np.asarray(all_aspect, dtype=float)

write_raw_fit_data_csv(export_rows, RAW_EXPORT_CSV)

x_fit, aspect_fit, y_fit, excess_fit, fit_mask = valid_fit_data(
    all_x,
    all_aspect,
    all_y,
)

print()
print("=" * 100)
print("Excess-length conductance fit")
print(f"Total data points     : {len(all_x)}")
print(f"Valid fit data points : {len(x_fit)}")
print(f"Excluded data points  : {len(all_x) - len(x_fit)}")
print(f"x range               : {np.min(x_fit):.6g} to {np.max(x_fit):.6g}")
print(f"y range               : {np.min(y_fit):.6g} to {np.max(y_fit):.6g}")
print(f"excess range          : {np.min(excess_fit):.6g} to {np.max(excess_fit):.6g}")
print("=" * 100)

if len(x_fit) < 5:
    raise RuntimeError(f"Not enough valid fit data points: {len(x_fit)}")

popt, pcov = fit_excess_model(x_fit, y_fit, excess_fit)

C1, C2, C3, l_inf, lam = popt

excess_pred = excess_length(x_fit, *popt)
y_pred = conductance_ratio(x_fit, aspect_fit, *popt)

rmse_excess = rmse_log(excess_fit, excess_pred)
rmse_y = rmse_log(y_fit, y_pred)

print()
print("Best-fit parameters")
print("=" * 100)
print(f"C1      = {C1:.8g}")
print(f"C2      = {C2:.8g}")
print(f"C3      = {C3:.8g}")
print(f"l_inf   = {l_inf:.8g}")
print(f"lambda  = {lam:.8g}")
print(f"log-RMSE excess       = {rmse_excess:.8g}")
print(f"log-RMSE conductance  = {rmse_y:.8g}")
print("=" * 100)

relative_error = 100.0 * (y_fit / y_pred - 1.0)
fit_meshes = np.asarray(all_meshes, dtype=object)[fit_mask]
fit_pressures = np.asarray(all_pressures, dtype=int)[fit_mask]


# ============================================================
# Plot model curves
# ============================================================

x_model_max = max(2.8, float(np.nanmax(all_x)) * 1.02)
x_model = np.linspace(0.0, x_model_max, 2000)

for mesh_q in MESH_LIST:
    if mesh_q not in plotted_meshes:
        continue

    rij = throat_xy_um_for_mesh(mesh_q)
    rij_star = film_thickness_factor * rij
    lij = throat_L_um_for_mesh(mesh_q)
    aspect = rij_star / lij

    model_color = (
        mesh_styles[mesh_q]["color"]
        if MODEL_USE_MESH_COLORS
        else MODEL_COLOR
    )

    ax.plot(
        x_model,
        conductance_ratio(x_model, aspect, *popt),
        color=model_color,
        linestyle="--",
        linewidth=MODEL_LW,
        alpha=MODEL_ALPHA,
    )


# ============================================================
# Formatting
# ============================================================

ax.set_ylabel(r"Throat conductance $c_{b,ij}$ [-]", fontsize=14)

ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)

ax.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")
ax.set_yscale("log")
ax.set_ylim(4e-2, 1.2)
ax.set_xlim(0, 2.8)

ax_error.axhline(0.0, color="0.6", linewidth=1.0, zorder=1)

for mesh_q in MESH_LIST:
    for P in P_LIST:
        mask = (fit_meshes == mesh_q) & (fit_pressures == P)
        if not np.any(mask):
            continue

        ax_error.scatter(
            x_fit[mask],
            relative_error[mask],
            s=80,
            marker=p_markers.get(P, "o"),
            color=mesh_styles[mesh_q]["color"],
            edgecolor="white",
            linewidths=0.8,
            zorder=2,
        )

error_limit = max(5.0, 5.0 * np.ceil(np.max(np.abs(relative_error)) / 5.0))
ax_error.set_xlabel(
    r"Relative bubble length $l_{b,ij}^*$ [-]",
    fontsize=14,
)
ax_error.set_ylabel("Fit error [%]", fontsize=14)
ax_error.tick_params(axis="both", which="major", labelsize=12)
ax_error.tick_params(axis="both", which="minor", labelsize=12)
ax_error.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")
ax_error.set_xlim(0, 2.8)
ax_error.set_ylim(-error_limit, error_limit)
ax_error.set_ylim(-12, 12)


# ============================================================
# Legends
# ============================================================

mesh_handles = []

for mesh_q in MESH_LIST:
    if mesh_q not in plotted_meshes:
        continue

    lij = throat_L_um_for_mesh(mesh_q)
    rij = throat_xy_um_for_mesh(mesh_q)

    mesh_handles.append(
        Line2D(
            [0],
            [0],
            color=mesh_styles[mesh_q]["color"],
            linestyle="None",
            marker="o",
            markerfacecolor=mesh_styles[mesh_q]["color"],
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=9,
            label=rf"${lij:.0f}\qquad {rij:.0f}$",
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
        label=f"{P} Pa",
    )
    for P in P_LIST
    if P in plotted_pressures
]

fit_handles = [
    Line2D(
        [0],
        [0],
        color=MODEL_COLOR if MODEL_USE_MESH_COLORS else "C3",
        linestyle="--",
        linewidth=MODEL_LW,
        alpha=MODEL_ALPHA,        
        label="Model fit",
    ),
]

mesh_legend = ax.legend(
    handles=mesh_handles,
    title=(
        r"$\quad l_{ij}\,[\mu\mathrm{m}]"
        r"\quad a_{ij}\,[\mu\mathrm{m}]$"
    ),
    loc="upper right",
    bbox_to_anchor=(0.98, 0.98),
    borderaxespad=0.0,
    fontsize=12,
    title_fontsize=12,
)

mesh_legend._legend_box.align = "left"
ax.add_artist(mesh_legend)

# p_legend = ax.legend(
#     handles=p_handles,
#     title="Pressure",
#     loc="lower left",
#     bbox_to_anchor=(0.02, 0.02),
#     borderaxespad=0.0,
#     fontsize=12,
#     title_fontsize=12,
# )

# p_legend._legend_box.align = "left"
# ax.add_artist(p_legend)

fit_legend = ax.legend(
    handles=fit_handles,
    loc="upper center",
    bbox_to_anchor=(0.50, 0.98),
    borderaxespad=0.0,
    fontsize=12,
)

ax.add_artist(fit_legend)


plt.tight_layout()

plt.savefig(OUTPUT_FIGURE, dpi=300)
print()
print(f"Saved figure: {OUTPUT_FIGURE}")

plt.show()