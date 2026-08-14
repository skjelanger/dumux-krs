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

RUN_MODE = "P"       # "P" = pressure/advection
                     # "G" = gravity/buoyancy

RUN = 20

# Pressure-driven runs
P_VALUES = [
    25,
    50,
]

G_FIXED_FOR_P = 0.0

# Gravity-driven runs
G_VALUES = [
    1,
    50,
    100,
]

P_FIXED_FOR_G = 0.0

FILM_THICKNESS_FACTOR = 0.99


RUN_CASES = [
    {
        "name": "coarsest",
        "mesh_quality": "pill2normalcoarsest25_quart",
        "h": 0.06 * 0.4 * 100,
        "color": "C5",
    },
    {
        "name": "coarser",
        "mesh_quality": "pill2normalcoarser25_quart",
        "h": 0.05 * 0.4 * 100,
        "color": "C4",
    },
    {
        "name": "coarse",
        "mesh_quality": "pill2normalcoarse25_quart",
        "h": 0.04 * 0.4 * 100,
        "color": "C2",
    },
    {
        "name": "normalokay",
        "mesh_quality": "pill2normalokay25_quart",
        "h": 0.035 * 0.4 * 100,
        "color": "C1",
    },
    {
        "name": "normal",
        "mesh_quality": "pill2normalnormal25_quart",
        "h": 0.03 * 0.4 * 100,
        "color": "C0",
    },
]


# ============================================================
# Fluid properties for Stokes normalization
# ============================================================

RHO_W = 983.19       # kg/m^3
RHO_G = 1.156        # kg/m^3

MU_W = 4.656e-4
MU_N = 2.253e-5

G0 = 9.81            # m/s^2

DELTA_RHO = RHO_W - RHO_G

REFERENCE_H = 0.03 * 0.4 * 100

if RUN_MODE == "P":

    RUN_PREFIX = f"runP{RUN}"

    FORCING_VALUES = P_VALUES
    FIXED_VALUE = G_FIXED_FOR_P

    QUANTITY_NAME = "advection"
    Y_LABEL = (
        r"Advection velocity "
        r"$f_{\mathrm{adv},ij}$ [-]"
    )

    OUTPUT_BASENAME = "model_pvelocity_convergence"
    CSV_BASENAME = "P19_advection_mesh_convergence.csv"

    Y_LIMITS = (1.0, 2.1)


elif RUN_MODE == "G":

    RUN_PREFIX = f"runG{RUN}"

    FORCING_VALUES = G_VALUES
    FIXED_VALUE = P_FIXED_FOR_G

    QUANTITY_NAME = "buoyancy"
    Y_LABEL = (r"Buoyancy velocity $f_{\mathrm{buoy},ij}$ [-]")

    OUTPUT_BASENAME = "model_gvelocity_convergence"
    CSV_BASENAME = "G19_buoyancy_mesh_convergence.csv"

    Y_LIMITS = (5e-5, 1e-0)


else:

    raise ValueError(
        "RUN_MODE must be either 'P' or 'G'."
    )


DATA_MARKER = "o" if RUN_MODE == "P" else "^"


# Plot settings.
SCATTER_SIZE = 80
MARKER_LINEWIDTH = 0.8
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
    f"{OUTPUT_BASENAME}.png"
)

CONVERGENCE_CSV = (
    SCRIPT_DIR
    / CSV_BASENAME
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
                r_key = int(round(float(row["R_um"])))
                L_um = float(row["bubble_length_um"])
                Rc_um = float(row["curvature_radius_um"])

            except Exception:
                continue

            # Wetting area retained in case it is useful later.
            try:
                Aw_um2 = (float(row["cross_section_area_z0"]) * 4.0 * 1e12 )

            except Exception:
                try:
                    Aw_um2 = (float(row["wetting_area_z0"]) * 4.0 * 1e12)

                except Exception:
                    try:
                        Aw_um2 = (float(row["wetting_area_zmid"]) * 1e12)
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
):
    """
    Load one mesh-convergence dataset.

    P mode:
        specified pressure values at fixed gravity.

    G mode:
        specified gravity values at fixed pressure.
    """

    run_path = (
        DATA_DIR
        / run_dir
    ).resolve()

    csv_paths = sorted(
        run_path.glob(
            f"result_{mesh_quality}_*G_*Pa.csv")
    )

    if not csv_paths:
        return None, run_path


    r = []
    ub = []
    vb = []
    qw = []
    conductance = []
    pressure = []
    gravity = []


    for csv_path in csv_paths:

        with open(
            csv_path,
            newline="",) as f:

            reader = csv.DictReader(f)

            for row in reader:

                # Ignore failed simulations.
                if row.get(
                    "returncode"
                ) not in (
                    "0",
                    0,
                    None,
                    "",
                ):
                    continue


                # -----------------------------
                # Forcing conditions
                # -----------------------------

                try:

                    gf = float(row["gForce" ])
                    dpf = float(row["drivingPressure" ])

                except Exception:
                    continue


                # Pressure-driven case
                if RUN_MODE == "P":

                    if not np.isclose(
                        gf,
                        G_FIXED_FOR_P,
                    ):
                        continue

                    if not any(
                        np.isclose(
                            dpf,
                            value,
                        )
                        for value
                        in P_VALUES
                    ):
                        continue


                # Gravity-driven case
                elif RUN_MODE == "G":

                    if not np.isclose(
                        dpf,
                        P_FIXED_FOR_G,
                    ):
                        continue

                    if not any(
                        np.isclose(
                            gf,
                            value,
                        )
                        for value
                        in G_VALUES
                    ):
                        continue


                # -----------------------------
                # Simulation results
                # -----------------------------

                try:
                    r_val = float(row["radius_um" ])
                    ub_val = float(row["bubbleVelocity" ])
                except Exception:
                    continue


                try:
                    qw_val = float(row["waterFlux" ])
                except Exception:
                    qw_val = np.nan

                try:
                    c_val = float(row["conductance" ])
                except Exception:
                    c_val = np.nan

                try:
                    vb_val = (float(row["bubbleVolume"])* 1e18)
                except Exception:
                    vb_val = ((4.0 / 3.0)* np.pi* r_val**3)

                if not np.isfinite(r_val):
                    continue

                if not np.isfinite(ub_val):
                    continue

                # waterFlux is required only
                # for the P/advection quantity.
                if (
                    RUN_MODE == "P"
                    and not np.isfinite(qw_val)
                ):
                    continue

                r.append(r_val)
                ub.append(ub_val)
                vb.append(vb_val)
                qw.append(qw_val)
                conductance.append(c_val)
                pressure.append(dpf)
                gravity.append(gf)


    if len(r) == 0:
        return None, run_path


    r = np.asarray(r,dtype=float)
    order = np.argsort(r)

    return (
        r[order],
        np.asarray(ub,dtype=float,)[order],
        np.asarray(vb,dtype=float,)[order],
        np.asarray(qw,dtype=float,)[order],
        np.asarray(conductance,dtype=float,)[order],
        np.asarray(pressure,dtype=float,)[order],
        np.asarray(gravity, dtype=float,)[order],
    ), csv_paths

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
loaded_forcing_values = set()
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
print(f"Loading {RUN_MODE} mesh-convergence datasets")
print("=" * 90)

for case in RUN_CASES:

    run_name = case["name"]
    mesh_quality = case["mesh_quality"]
    h = case["h"]

    run_dir = (f"{RUN_PREFIX}_{mesh_quality}")

    print()
    print(f"{run_name:10s}: h={h:.1f} {run_dir}")
    summary_lookup = (load_mesh_summary(mesh_quality))


    data, csv_paths = load_dataset(
        run_dir=run_dir,
        mesh_quality=mesh_quality,
    )


    if data is None:
        print(f"  No valid rows found in:\n    {csv_paths}")
        missing_datasets.append(
            {
                "run_name": run_name,
                "h": h,
                "path": csv_paths,
            })

        continue


    (
        R_um,
        Ub,
        Vb,
        Qw,
        conductance,
        pressures,
        gravities,
    ) = data


    x = occupied_fraction_from_summary(
        R_um,
        summary_lookup,
    )

    Lb = np.array(
        [
            summary_lookup[
                int(
                    round(float(r))
                )
            ]["bubble_length_um"]
            for r in R_um
       ],        dtype=float,
    )


    Rc = np.array(
        [
            summary_lookup[
                int(
                    round(float(r))
                )
            ]["curvature_radius_um"]
            for r in R_um
       ],        dtype=float,
    )

    Uw = Qw / At_m2

    # ========================================================
    # Quantity of interest
    # ========================================================

    if RUN_MODE == "P":

        # Pressure-driven advection factor:
        #
        #     f_adv = |Ub / Uw|

        with np.errstate(
            divide="ignore",
            invalid="ignore",):

            f_value = np.abs(Ub / Uw)

        forcing = pressures


    else:

        # Gravity-driven normalized buoyancy velocity:
        rb_m = R_um * 1e-6
        g_ms2 = np.abs(gravities) * G0

        u_stokes = (
            (2.0 / 9.0)
            * DELTA_RHO
            * g_ms2
            * rb_m**2
            / MU_W)

        with np.errstate(
            divide="ignore",
            invalid="ignore",):
            f_value = np.abs(Ub / u_stokes)

        forcing = gravities


    # ========================================================
    # Split by forcing value
    # ========================================================

    for forcing_value in sorted(
        np.unique(forcing)
    ):

        forcing_mask = np.isclose(
            forcing,
            forcing_value,)


        rows.append(
            {
                "run_name": run_name,
                "run_dir": run_dir,
                "mesh_quality": mesh_quality,
                "h": h,
                "color": case["color"],
                "forcing": forcing_value,
                "R": R_um[forcing_mask],
                "Ub": Ub[forcing_mask],
                "Qw": Qw[forcing_mask],
                "Uw": Uw[forcing_mask],
                "x": x[forcing_mask],
                "f_value": f_value[forcing_mask],
                "Lb": Lb[forcing_mask],
                "Rc": Rc[forcing_mask],
                "Vb": Vb[forcing_mask],
                "conductance": conductance[forcing_mask]
            })


        valid = (
            np.isfinite(
                x[forcing_mask])
            & np.isfinite(
                f_value[forcing_mask
                ]))


        if RUN_MODE == "P":
            forcing_string = (f"P={forcing_value:+g} Pa")

        else:
            forcing_string = (f"G={forcing_value:g} G")

        print(f" {forcing_string}: {np.count_nonzero(valid)} points")
        loaded_forcing_values.add(forcing_value)

    loaded_runs.add(run_name)


if not rows:
    raise RuntimeError("No valid datasets were loaded.")

if missing_datasets:
    print()
    print("Unavailable convergence datasets:")

    for dataset in missing_datasets:
        print(f"  {dataset['run_name']:10s} (h={dataset['h']:.1f}): {dataset['path']}")


# ============================================================
# Numerical convergence against finest run
# ============================================================

reference_case = min(
    RUN_CASES,
    key=lambda c: abs(c["h"] - REFERENCE_H),
)

reference_name = reference_case["name"]

reference_available_forcing_values = {
    row["forcing"]
    for row in rows
    if row["run_name"] == reference_name
}

if not reference_available_forcing_values:
    raise RuntimeError(
        "Convergence statistics are unavailable because the configured "
        f"reference dataset ({reference_name}, h={reference_case['h']:.1f}) "
        "has no valid simulation rows."
    )

def values_for_run(run_name):
    """
    Combine all forcing results for one
    mesh-convergence run.
    """

    matching_rows = [
        row
        for row in rows
        if row["run_name"] == run_name
    ]

    if not matching_rows:
        return (
            np.array([]),
            np.array([]),)

    return (
        np.concatenate(
            [
                row["x"]
                for row in matching_rows
            ]),

        np.concatenate(
            [
                row["f_value"]
                for row in matching_rows
            ]),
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
print(
    f"Convergence relative to finest mesh "
    f"({reference_name}, h={reference_case['h']:.1f})"
)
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
        "run": f"{RUN_PREFIX}_{case['mesh_quality']}",
        "mesh_name": case["name"],
        "h": case["h"],
        "reference_run": f"{RUN_PREFIX}_{reference_case['mesh_quality']}",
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
# Top Plot: bubble-advection data
# Bottom Plot: RMS relative error against the finest h = 0.01 mesh
# ============================================================

fig, ax = plt.subplots(figsize=(6, 5))
ax_conv = ax.inset_axes([0.50, 0.50, 0.48, 0.48])


# ============================================================
# (a) Bubble-advection velocity
# ============================================================

for row in rows:
    x = np.asarray(
        row["x"],
        dtype=float,
    )

    y = np.asarray(
        row["f_value"],
        dtype=float,
    )


    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > 0.0)
        & (y > 0.0)
    )


    if not np.any(mask):
        continue


    ax.scatter(
        x[mask],
        y[mask],
        s=SCATTER_SIZE,
        marker=DATA_MARKER,
        linestyle="None",
        color=row["color"],
        edgecolor="white",
        linewidths=MARKER_LINEWIDTH,
    )


# ============================================================
# Top-panel axes
# ============================================================

ax.set_xlabel(
    r"Relative bubble length $l_{b,ij}^{*}$ [-]",
    fontsize=14,
)

ax.set_ylabel(
    Y_LABEL,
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

ax.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")
ax.set_xlim(0.0, 2.8)
ax.set_ylim(*Y_LIMITS)

ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)

if "G" in RUN_MODE:
    ax.set_yscale("log")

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
            marker=DATA_MARKER,
            markerfacecolor=case["color"],
            markeredgecolor="white",
            markeredgewidth=MARKER_LINEWIDTH,
            markersize=9,
            label=rf"$h={case['h']:.1f}$",))


mesh_bbox = (
    0.02,
    0.02,
)

p_bbox = (
    0.98,
    0.5,
)


mesh_legend = ax.legend(
    handles=mesh_handles,
    title="Mesh size",
    loc="lower left",
    bbox_to_anchor=mesh_bbox,
    borderaxespad=0.0,
    fontsize=12,
    title_fontsize=12,
)

mesh_legend._legend_box.align = "left"
ax.add_artist(mesh_legend)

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
            s=SCATTER_SIZE,
            marker=DATA_MARKER,
            color=case["color"],
            edgecolor="white",
            linewidths=MARKER_LINEWIDTH,
            zorder=2,)


# ============================================================
# Bottom-panel axes
# ============================================================

p_bbox2 = (
    0.98,
    0.7,
)

ax_conv.set_xlabel(
    r"$h$ [$\mu\mathrm{m}$]",
    fontsize=12,
)

ax_conv.set_ylabel(r"$E_{\mathrm{RMS}}$ [%]", fontsize=12,)

ax_conv.tick_params(
    axis="both",
    which="major",
    labelsize=10,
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

if RUN_MODE == "P":
    y_ticks = [
        0.5,
        1.0,
        1.5,
        2.0,
    ]

    ax_conv.set_ylim(
        0.4,
        2.4,
    )

else:
    y_ticks = [
        5,
        10,
        20,
        40,
    ]
    ax_conv.set_ylim(4.0, 45.0,)

ax_conv.yaxis.set_major_locator(FixedLocator(y_ticks))
ax_conv.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{y:g}"))

# Remove labels such as 1.8 x 10^-1 etc.
ax_conv.yaxis.set_minor_formatter(NullFormatter())


# ------------------------------------------------------------
# Grid
# ------------------------------------------------------------

# Gridline at every labelled value.
ax_conv.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")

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


# Reference annotation.
ax_conv.text(
    0.98,
    0.02,
    rf"$h_{{\mathrm{{ref}}}}={REFERENCE_H:g}$",
    transform=ax_conv.transAxes,
    fontsize=9,
    verticalalignment="bottom",
    horizontalalignment="right",
)

# ============================================================
# Save and show
# ============================================================

fig.tight_layout()

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

fig.savefig(OUTPUT_PATH, dpi=300)

print()
print(f"Plot written to: {OUTPUT_PATH}")

plt.show()