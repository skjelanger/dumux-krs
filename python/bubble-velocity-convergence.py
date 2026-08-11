#!/usr/bin/env python3

import csv
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter

# ============================================================
# Mesh-convergence plot for bubble advection velocity
#
# Color:
#     mesh refinement / h-size
#
# Marker:
#     pressure difference
#
# Quantity plotted:
#
#     f_adv = |u_b / u_w|
#
# against
#
#     x = 0.5 L_b / (0.99 R_t)
#
# The h = 0.01 case is used as the reference solution for
# printing convergence errors.
# ============================================================


# ============================================================
# Configuration
# ============================================================

G_FIXED = 0

P_LIST = [
    -25,
    25,
    -50,
    50,
]

FILM_THICKNESS_FACTOR = 0.99


RUN_CASES = [
    {
        "name": "coarsest",
        "run_dir": "runP19_pill2normalcoarsest25_quart",
        "mesh_quality": "pill2normalcoarsest25_quart",
        "h": 0.06 * 0.4 * 100,
        "color": "C5",
    },
    {
        "name": "coarser",
        "run_dir": "runP19_pill2normalcoarser25_quart",
        "mesh_quality": "pill2normalcoarser25_quart",
        "h": 0.05 * 0.4 * 100,
        "color": "C4",
    },
    {
        "name": "coarse",
        "run_dir": "runP19_pill2normalcoarse25_quart",
        "mesh_quality": "pill2normalcoarse25_quart",
        "h": 0.04 * 0.4 * 100,
        "color": "C3",
    },
    {
        "name": "normalokay",
        "run_dir": "runP19_pill2normalokay25_quart",
        "mesh_quality": "pill2normalokay25_quart",
        "h": 0.035 * 0.4 * 100,
        "color": "C1",
    },
    {
        "name": "normal",
        "run_dir": "runP19_pill2normalnormal25_quart",
        "mesh_quality": "pill2normalnormal25_quart",
        "h": 0.03 * 0.4 * 100,
        "color": "C0",
    },
    # {
    #     "name": "fine",
    #     "run_dir": "runP19_pill2normalfine25_quart",
    #     "mesh_quality": "pill2normalfine25_quart",
    #     "h": 0.02,
    #     "color": "C1",
    # },
    # {
    #     "name": "finer",
    #     "run_dir": "runP19_pill2normalfiner25_quart",
    #     "mesh_quality": "pill2normalfiner25_quart",
    #     "h": 0.01,
    #     "color": "C0",
    # },
]


P_MARKERS = {
    -50: "s",
    -25: "^",
    25: "o",
    50: "o",
}


# Finest mesh used as convergence reference.
REFERENCE_H = 0.03 * 0.4 * 100


# Plot settings.
SCATTER_SIZE = 60
MARKER_LINEWIDTH = 1.8
CONNECT_POINTS = True
LINE_WIDTH = 1.0
LINE_ALPHA = 0.25

# Geometry.
THROAT_RADIUS_UM = 25.0
THROAT_LENGTH_UM = 200.0


# ============================================================
# Paths
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    SCRIPT_DIR
    / "bubble-velocity-data"
).resolve()

MESH_BASE_DIR = (
    SCRIPT_DIR
    / "../appl/bubble-velocity/mesh"
).resolve()


OUTPUT_PATH = Path(
    "/mnt/c/Users/Kristoffer/Pictures/paper2/"
    "model_pvelocity_convergence.png"
)


CONVERGENCE_OUTPUT_PATH = Path(
    "/mnt/c/Users/Kristoffer/Pictures/paper2/"
    "model_pvelocity_convergence_error.png"
)


CONVERGENCE_CSV = (
    SCRIPT_DIR
    / "P19_advection_mesh_convergence.csv"
)


# ============================================================
# IO helpers
# ============================================================

def ptag(P: int) -> str:
    """Convert pressure to filename tag."""
    return f"n{abs(P)}" if P < 0 else f"{P}"


def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    """
    Load geometry information corresponding to a mesh.

    Returned dictionary is indexed by rounded initial bubble
    radius R_um.
    """

    summary_path = (MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv").resolve()

    if not summary_path.exists():
        raise FileNotFoundError(    f"Mesh summary not found:\n"
            f"{summary_path}")

    out = {}

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                r_key = int(    round(float(row["R_um"]))
                )

                L_um = float(    row["bubble_length_um"]
                )

                Rc_um = float(    row["curvature_radius_um"]
                )

            except Exception:
                continue

            # Wetting area retained in case it is useful later.
            try:
                Aw_um2 = (    float(row["cross_section_area_z0"])
                    * 4.0
                    * 1e12
                )

            except Exception:
                try:
                    Aw_um2 = (        float(row["wetting_area_z0"])
                        * 4.0
                        * 1e12
                    )

                except Exception:
                    try:
                        Aw_um2 = (            float(row["wetting_area_zmid"])
                            * 1e12
                        )

                    except Exception:
                        Aw_um2 = np.nan

            out[r_key] = {
                "bubble_length_um": L_um,
                "curvature_radius_um": Rc_um,
                "wetting_area_um2": Aw_um2,
            }

    if not out:
        raise RuntimeError(    f"No valid mesh summary data found in:\n"
            f"{summary_path}")

    return out


def load_dataset(
    run_dir: str,
    mesh_quality: str,
    G: int,
):
    """
    Load all available P19 simulation results for one mesh and gravity.

    The CSV filename is treated only as a storage location; each row's
    drivingPressure value controls marker grouping.
    """

    run_path = (DATA_DIR / run_dir).resolve()
    csv_paths = sorted(run_path.glob(f"result_{mesh_quality}_{G}G_*Pa.csv"))

    if not csv_paths:
        return None, run_path

    r = []
    ub = []
    vb = []
    qw = []
    conductance = []
    pressure = []

    for csv_path in csv_paths:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)

            for row in reader:

                # Ignore failed simulations.
                if row.get("returncode") not in ("0",
                    0,
                    None,
                    "",):
                    continue

                try:
                    gf = float(    row.get(        "gForce",
                            G,
                        )
                    )

                    dpf = float(row["drivingPressure"])

                    if abs(gf - G) > 1e-9:
                        continue

                except Exception:
                    continue

                try:
                    r_val = float(    row["radius_um"]
                    )

                    ub_val = float(    row["bubbleVelocity"]
                    )

                    qw_val = float(    row["waterFlux"]
                    )

                except Exception:
                    continue

                try:
                    c_val = float(    row["conductance"]
                    )

                except Exception:
                    c_val = np.nan

                try:
                    vb_val = (    float(row["bubbleVolume"])
                        * 1e18
                    )

                except Exception:
                    vb_val = (    (4.0 / 3.0)
                        * np.pi
                        * r_val**3
                    )

                if not np.isfinite(r_val):
                    continue

                if not np.isfinite(ub_val):
                    continue

                if not np.isfinite(qw_val):
                    continue

                r.append(r_val)
                ub.append(ub_val)
                vb.append(vb_val)
                qw.append(qw_val)
                conductance.append(c_val)
                pressure.append(dpf)

    if len(r) == 0:
        return None, run_path

    r = np.asarray(r,
        dtype=float,)

    order = np.argsort(r)

    return (r[order],
        np.asarray(    ub,
            dtype=float,)[order],
        np.asarray(    vb,
            dtype=float,)[order],
        np.asarray(    qw,
            dtype=float,)[order],
        np.asarray(    conductance,
            dtype=float,)[order],
        np.asarray(pressure, dtype=float)[order],), csv_paths


# ============================================================
# Geometry helpers
# ============================================================

def occupied_fraction_from_summary(
    R_um,
    summary_lookup,
):
    """
    Relative bubble length

        x = 0.5 L_b / (film_thickness_factor R_t)
    """

    R_um = np.asarray(R_um,
        dtype=float,)

    x = np.full_like(R_um,
        np.nan,
        dtype=float,)

    for i, r in enumerate(R_um):

        key = int(    round(float(r)))

        if key not in summary_lookup:
            continue

        Lb = summary_lookup[
            key
        ]["bubble_length_um"]

        x[i] = (    0.5 * Lb
            / (THROAT_RADIUS_UM
                * FILM_THICKNESS_FACTOR))

    return x


# ============================================================
# Load all runs
# ============================================================

rows = []

loaded_runs = set()
loaded_pressures = set()
missing_datasets = []


Rt_m = (
    THROAT_RADIUS_UM
    * 1e-6
)

At_m2 = (
    2.0 * Rt_m
)**2


print()
print("=" * 90)
print("Loading P19 mesh-convergence datasets")
print("=" * 90)


for case in RUN_CASES:

    run_name = case["name"]
    run_dir = case["run_dir"]
    mesh_quality = case["mesh_quality"]
    h = case["h"]

    print()
    print(f"{run_name:8s}: h={h:.1f} {run_dir}")

    summary_lookup = load_mesh_summary(mesh_quality)

    data, csv_paths = load_dataset(
        run_dir=run_dir,
        mesh_quality=mesh_quality,
        G=G_FIXED,
    )

    if data is None:
        print(f"  No valid rows found in:\n    {csv_paths}")
        missing_datasets.append({
            "run_name": run_name,
            "h": h,
            "pressure": 0,
            "path": csv_paths,
        })
        continue

    R_um, Ub, Vb, Qw, conductance, pressures = data
    x = occupied_fraction_from_summary(R_um, summary_lookup)
    Lb = np.array([
        summary_lookup[int(round(float(r)))]["bubble_length_um"]
        for r in R_um
    ], dtype=float)
    Rc = np.array([
        summary_lookup[int(round(float(r)))]["curvature_radius_um"]
        for r in R_um
    ], dtype=float)
    Uw = Qw / At_m2

    with np.errstate(divide="ignore", invalid="ignore"):
        f_adv = np.abs(Ub / Uw)

    for P in sorted(np.unique(pressures)):
        pressure_mask = np.isclose(pressures, P)
        rows.append({
            "run_name": run_name,
            "run_dir": run_dir,
            "mesh_quality": mesh_quality,
            "h": h,
            "color": case["color"],
            "P": P,
            "R": R_um[pressure_mask],
            "Ub": Ub[pressure_mask],
            "Qw": Qw[pressure_mask],
            "Uw": Uw[pressure_mask],
            "x": x[pressure_mask],
            "f_adv": f_adv[pressure_mask],
            "Lb": Lb[pressure_mask],
            "Rc": Rc[pressure_mask],
            "Vb": Vb[pressure_mask],
            "conductance": conductance[pressure_mask],
        })

        valid = np.isfinite(x[pressure_mask]) & np.isfinite(f_adv[pressure_mask])
        print(f"  P={P:+4.0f} Pa: {np.count_nonzero(valid)} points")
        loaded_pressures.add(P)

    loaded_runs.add(run_name)


if not rows:
    raise RuntimeError("No valid datasets were loaded.")

if missing_datasets:
    print()
    print("Unavailable convergence datasets:")
    for dataset in missing_datasets:
        print(
            f"  {dataset['run_name']:8s} "
            f"(h={dataset['h']:.1f}, P={dataset['pressure']:+d} Pa): "
            f"{dataset['path']}"
        )


# ============================================================
# Numerical convergence against finest run
# ============================================================

reference_case = min(
    RUN_CASES,
    key=lambda c: abs(c["h"] - REFERENCE_H),
)

reference_name = reference_case["name"]

reference_available_pressures = {
    row["P"]
    for row in rows
    if row["run_name"] == reference_name
}

if not reference_available_pressures:
    print()
    print(
        "Convergence statistics are unavailable because the configured "
        f"reference dataset ({reference_name}, h={reference_case['h']:.1f}) "
        "has no valid simulation rows."
    )
    runtimeError("Reference dataset is unavailable.")


def values_for_run(run_name):
    """Combine all pressure results for one mesh-convergence run."""

    matching_rows = [row for row in rows if row["run_name"] == run_name]

    if not matching_rows:
        return np.array([]), np.array([])

    return (
        np.concatenate([row["x"] for row in matching_rows]),
        np.concatenate([row["f_adv"] for row in matching_rows]),
    )


def direct_reference_values_at_x(x_reference, y_reference, x_query):
    """Return reference values only at matching mesh coordinates."""

    x_reference = np.asarray(x_reference, dtype=float)
    y_reference = np.asarray(y_reference, dtype=float)
    x_query = np.asarray(x_query, dtype=float)

    reference_mask = (
        np.isfinite(x_reference)
        & np.isfinite(y_reference)
        & (x_reference > 0.0)
        & (y_reference > 0.0)
    )
    x_reference = x_reference[reference_mask]
    y_reference = y_reference[reference_mask]

    matched_values = np.full_like(x_query, np.nan, dtype=float)
    matching_errors = np.full_like(x_query, np.nan, dtype=float)

    for index, x_value in enumerate(x_query):
        matches = np.isclose(x_reference, x_value, rtol=0.0, atol=1e-12)
        if not np.any(matches):
            continue

        matched_values[index] = np.mean(y_reference[matches])
        matching_errors[index] = np.max(np.abs(x_reference[matches] - x_value))

    return matched_values, matching_errors


convergence_rows = []


print()
print("=" * 110)
print("Convergence relative to finest mesh ({reference_name}, h={reference_case['h']:.1f})")
print("=" * 110)


reference_x, reference_y = values_for_run(reference_name)

for case in RUN_CASES:

    if case["name"] == reference_name:
        continue

    print()
    print(f"{case['name']} (h={case['h']:.1f})")

    xc, yc = values_for_run(case["name"])
    yr, x_errors = direct_reference_values_at_x(reference_x, reference_y, xc)

    valid = (
        np.isfinite(yc)
        & np.isfinite(yr)
        & (np.abs(yr) >= 1e-15)
    )

    if not np.any(valid):
        continue

    abs_errors = np.abs(yc[valid] - yr[valid])
    rel_errors = abs_errors / np.abs(yr[valid])
    x_errors = x_errors[valid]

    mean_rel = float(np.mean(rel_errors))
    max_rel = float(np.max(rel_errors))
    rms_rel = float(np.sqrt(np.mean(rel_errors**2)))
    mean_abs = float(np.mean(abs_errors))
    max_x_error = float(np.max(x_errors))

    print(f"  N={len(rel_errors):3d}  "
        f"mean rel={100.0*mean_rel:8.4f}%  "
        f"RMS rel={100.0*rms_rel:8.4f}%  "
        f"max rel={100.0*max_rel:8.4f}%")

    convergence_rows.append({
        "run": case["run_dir"],
        "mesh_name": case["name"],
        "h": case["h"],
        "reference_run": reference_case["run_dir"],
        "reference_h": reference_case["h"],
        "number_matching_points": len(rel_errors),
        "mean_relative_error": mean_rel,
        "rms_relative_error": rms_rel,
        "max_relative_error": max_rel,
        "mean_absolute_error": mean_abs,
        "max_x_matching_error": max_x_error,
    })


# ============================================================
# Save convergence statistics
# ============================================================

if convergence_rows:

    with open(CONVERGENCE_CSV, "w", newline="",) as f:
        fieldnames = list(    convergence_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames,)
        writer.writeheader()
        writer.writerows(    convergence_rows)

    print()
    print("Convergence statistics written to:")
    print(f"  {CONVERGENCE_CSV}")


# ============================================================
# Plot
#
# Top:
#     bubble-advection data
#
# Bottom:
#     RMS relative error against the finest h = 0.01 mesh
#
# Styling:
#     color  -> mesh refinement
#     marker -> pressure
# ============================================================

fig, ax = plt.subplots(figsize=(6, 5))
fig_conv, ax_conv = plt.subplots(figsize=(6, 5))


# ============================================================
# (a) Bubble-advection velocity
# ============================================================

for row in rows:
    x = np.asarray(row["x"],
        dtype=float,)

    y = np.asarray(row["f_adv"],
        dtype=float,)

    mask = (np.isfinite(x)
        & np.isfinite(y)
        & (x > 0.0)
        & (y > 0.0))

    if not np.any(mask):
        continue

    ax.scatter(x[mask],
        y[mask],
        s=60,
        marker=P_MARKERS.get(row["P"],"o",),
        linestyle="None",
        color=row["color"],
        linewidths=2.0,)


# ============================================================
# Top-panel axes
# ============================================================

ax.set_xlabel(
    r"Relative bubble length $l_{b,ij}^{*}$ [-]",
    fontsize=14,
)

ax.set_ylabel(
    r"Advection velocity $f_{\mathrm{adv},ij}$ [-]",
    fontsize=14,
)

ax.tick_params(
    axis="both",
    which="major",
    labelsize=12,
)

ax.tick_params(
    axis="both",
    which="minor",
    labelsize=12,
)

ax.grid(True)
ax.set_xlim(0.0, 2.8)
ax.set_ylim(1.0,2.1)

ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)


# ============================================================
# Mesh-resolution legend
# ============================================================

mesh_handles = []

for case in RUN_CASES:
    if case["name"] not in loaded_runs:
        continue

    mesh_handles.append(Line2D(    [0],
            [0],
            color=case["color"],
            linestyle="None",
            marker="o",
            markeredgecolor=case["color"],
            markeredgewidth=2.0,
            markersize=7,
            label=rf"$h={case['h']:.1f}$",))


mesh_bbox = (
    0.98,
    0.98,
)

p_bbox = (
    0.98,
    0.5,
)


mesh_legend = ax.legend(
    handles=mesh_handles,
    title="Mesh size",
    loc="upper right",
    bbox_to_anchor=mesh_bbox,
    borderaxespad=0.0,
    fontsize=12,
    title_fontsize=12,
)

mesh_legend._legend_box.align = "left"
ax.add_artist(mesh_legend)

# ============================================================
# Pressure legend
# ============================================================

p_handles = [
    Line2D(
        [0],
        [0],
        color="k",
        linestyle="None",
        marker=P_MARKERS.get(P, "o"),
        markersize=7,
        label=f"{P}Pa",
    )
    for P in P_LIST
    if P in loaded_pressures
]


# p_legend = ax.legend(
#     handles=p_handles,
#     title="Pressure",
#     loc="upper right",
#     bbox_to_anchor=p_bbox,
#     borderaxespad=0.0,
#     fontsize=12,
#     title_fontsize=12,
# )

# p_legend._legend_box.align = "left"
#ax.add_artist(p_legend)


# ============================================================
# (b) Mesh-convergence error
#
# RMS relative deviation from the h = 0.01 reference solution.
#
# The reference mesh itself is NOT plotted as E = 0 because
# that zero is imposed by definition rather than independently
# demonstrating numerical convergence.
# ============================================================

valid_convergence_rows = [
    item
    for item in convergence_rows
    if (
        np.isfinite(item["h"])
        and np.isfinite(item["rms_relative_error"])
        and item["rms_relative_error"] > 0.0
    )
]
valid_convergence_rows.sort(key=lambda item: item["h"])

if valid_convergence_rows:
    h_values = np.asarray([
        item["h"]
        for item in valid_convergence_rows
    ], dtype=float)
    error_values = 100.0 * np.asarray([
        item["rms_relative_error"]
        for item in valid_convergence_rows
    ], dtype=float)

    # All pressure cases follow the same relative scaling, so this line
    # represents the common mesh-refinement trend.
    ax_conv.plot(
        h_values,
        error_values,
        color="0.35",
        linestyle="-",
        linewidth=1.0,
        alpha=0.6,
        zorder=1,
    )

    # Retain pressure markers and mesh colors for each individual result.
    for item, h_value, error_value in zip(
        valid_convergence_rows,
        h_values,
        error_values,
    ):
        case = min(RUN_CASES, key=lambda c: abs(c["h"] - h_value))
        ax_conv.scatter(
            h_value,
            error_value,
            s=60,
            marker="o",
            color=case["color"],
            linewidths=2.0,
            zorder=2,
        )


# ============================================================
# Bottom-panel axes
# ============================================================

mesh_bbox2 = (
    0.98,
    0.02,
)

p_bbox2 = (
    0.98,
    0.7,
)

ax_conv.set_xlabel(
    r"Cell size $h$ [$\mu m$]",
    fontsize=14,
)

ax_conv.set_ylabel(r"$E_{\mathrm{RMS}}$ [%]", fontsize=14,)

ax_conv.tick_params(
    axis="both",
    which="major",
    labelsize=12,
)

# ============================================================
# Convergence-axis formatting
# ============================================================

# Keep log-log axes for convergence visualization.
ax_conv.set_xscale("log")
ax_conv.set_yscale("log")


# ------------------------------------------------------------
# X axis: CGAL cell size
#
# Current tested values:
#     1.2, 1.4, 1.6, 2.0, 2.4 um
#
# Reference h = 1.2 um is not plotted as an error point,
# but can still be shown as an axis tick.
# ------------------------------------------------------------

x_ticks = [
    1.2,
    1.4,
    1.6,
    1.8,
    2.0,
    2.2,
    2.4,
]

ax_conv.xaxis.set_major_locator(FixedLocator(x_ticks))

ax_conv.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))

# Never show scientific notation on minor log ticks.
ax_conv.xaxis.set_minor_formatter(NullFormatter())


# ------------------------------------------------------------
# Y axis: RMS error [%]
#
# Covers approximately 0.48--2.10 % for the current data.
# ------------------------------------------------------------

y_ticks = [
    0.5,
    1.0,
    1.5,
    2.0,
]

ax_conv.yaxis.set_major_locator(FixedLocator(y_ticks))

ax_conv.yaxis.set_major_formatter(
    FuncFormatter(
        lambda y, pos: f"{y:g}"
    )
)

# Remove labels such as 1.8 x 10^-1 etc.
ax_conv.yaxis.set_minor_formatter(
    NullFormatter()
)


# ------------------------------------------------------------
# Grid
# ------------------------------------------------------------

# Gridline at every labelled value.
ax_conv.grid(
    True,
    which="major",
    axis="both",
    alpha=0.5,
)

# Do not draw the dense logarithmic minor grid.
ax_conv.grid(
    False,
    which="minor",
    axis="both",
)


# ------------------------------------------------------------
# Limits
# ------------------------------------------------------------

ax_conv.set_xlim(
    1.2,
    2.5,
)

ax_conv.set_ylim(
    0.4,
    2.4,
)


# Reference annotation.
ax_conv.text(
    0.98,
    0.02,
    rf"$h_{{\mathrm{{ref}}}}={REFERENCE_H:g}$",
    transform=ax_conv.transAxes,
    fontsize=12,
    verticalalignment="bottom",
    horizontalalignment="right",
)

# ============================================================
# Save and show
# ============================================================

plt.tight_layout()
fig.tight_layout()
fig_conv.tight_layout()

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

fig.savefig(OUTPUT_PATH, dpi=300)
fig_conv.savefig(CONVERGENCE_OUTPUT_PATH, dpi=300)

print()
print(f"Plot written to: {OUTPUT_PATH}")
print(f"Plot written to: {CONVERGENCE_OUTPUT_PATH}")

plt.show()