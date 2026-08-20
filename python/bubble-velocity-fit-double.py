#!/usr/bin/env python3
"""Fit one physically constrained bubble-velocity closure to raw run outputs.

The pressure and gravity runs are normalized to the reciprocal dimensionless
closure Phi(x), where x = l_b/(2 r_ij).  The two endpoint limits and fitting
model are the same as smooth_closure.py, but data are read directly from the
bubble-velocity result files and pressure-correction summary.
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt


PRESSURE_RUN = "P20"
GRAVITY_RUN = "G21"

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
    -50: "s",
    -25: "^",
    25: "o",
    50: "o",
}

g_markers = {
    1: "^",
    50: "^",
    100: "P",
}

DENSITY_DIFFERENCE = 983.19 - 1.156
GRAVITY = 9.81
PATZEK_KG = 0.5623 / 16.0

FILM = 0.01
FAXEN_INTERCEPT = 2.09626
FAXEN_CURVATURE = 1.0 / (24.0 * PATZEK_KG)
CORNER_VELOCITY_RATIO = 0.428
MIN_CLEARANCE = 0.05
MAXFEV = 800000

print("Faxen curvature:", FAXEN_CURVATURE)

MODEL_COLOR = "k"
MODEL_ALPHA = 0.8
MODEL_LW = 1.5

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "bubble-velocity-data"
MESH_BASE_DIR = SCRIPT_DIR / "../appl/bubble-velocity/mesh"
OUTPUT_PATH = SCRIPT_DIR / "bubble-velocity-fit-double.png"


def ptag(pressure: int) -> str:
    return f"n{abs(pressure)}" if pressure < 0 else str(pressure)


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "normal25" in mesh_quality or "pill2short25_quart" in mesh_quality:
        return 25.0
    if "normal40" in mesh_quality or "pill2short40_quart" in mesh_quality:
        return 40.0
    if "normal50" in mesh_quality:
        return 50.0
    raise RuntimeError(f"Throat radius not found for {mesh_quality}")


def throat_length_um_for_mesh(mesh_quality: str) -> float:
    if "normalnormal" in mesh_quality or "pill2normal" in mesh_quality:
        return 200.0
    if "short" in mesh_quality:
        return 100.0
    if "long" in mesh_quality:
        return 300.0
    raise RuntimeError(f"Throat length not found for {mesh_quality}")


def load_mesh_lengths(mesh_quality: str) -> dict[int, float]:
    path = MESH_BASE_DIR / mesh_quality / f"mesh_summary_{mesh_quality}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {path}")

    lengths = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                lengths[int(round(float(row["R_um"])))] = float(row["bubble_length_um"])
            except (KeyError, TypeError, ValueError):
                continue

    if not lengths:
        raise RuntimeError(f"No bubble lengths found in {path}")
    return lengths


def load_pressure_corrections() -> dict[tuple[str, int, int], float]:
    path = DATA_DIR / f"pressure_correction_summary_run{GRAVITY_RUN}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Pressure correction summary not found: {path}")

    corrections = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                key = (
                    row["mesh_quality"],
                    int(round(float(row["gravity"]))),
                    int(round(float(row["radius_um"]))),
                )
                corrections[key] = float(row["pressureCorrection"])
            except (KeyError, TypeError, ValueError):
                continue

    if not corrections:
        raise RuntimeError(f"No pressure corrections found in {path}")
    return corrections


def valid_result_rows(path: Path):
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("returncode") not in ("0", 0, None, ""):
                continue
            yield row


def dimensionless_position(radius_um: int, lengths: dict[int, float], throat_xy_um: float):
    bubble_length_um = lengths.get(radius_um)
    if bubble_length_um is None:
        return None
    return 0.5 * bubble_length_um / (throat_xy_um * (1.0 - FILM))


def valid_observation(x: float, value: float, clearance: float) -> bool:
    return (
        np.isfinite(x)
        and np.isfinite(value)
        and x > 0.0
        and value > 0.0
        and clearance >= MIN_CLEARANCE
    )


def load_pressure_observations(mesh_quality: str, lengths: dict[int, float]):
    directory = DATA_DIR / f"run{PRESSURE_RUN}_{mesh_quality}"
    throat_xy_um = throat_xy_um_for_mesh(mesh_quality)
    throat_length_um = throat_length_um_for_mesh(mesh_quality)
    throat_area_m2 = (2.0 * throat_xy_um * 1e-6) ** 2
    observations = []

    for path in sorted(directory.glob(f"result_{mesh_quality}_0G_*Pa.csv")):
        for row in valid_result_rows(path):
            try:
                pressure = int(round(float(row["drivingPressure"])))
                radius_um = int(round(float(row["radius_um"])))
                bubble_velocity = float(row["bubbleVelocity"])
                water_flux = float(row["waterFlux"])
            except (KeyError, TypeError, ValueError):
                continue

            x = dimensionless_position(radius_um, lengths, throat_xy_um)
            if x is None:
                continue
            clearance = (throat_length_um - lengths[radius_um]) / (2.0 * throat_xy_um)
            liquid_velocity = water_flux / throat_area_m2
            value = abs(bubble_velocity / liquid_velocity)

            if valid_observation(x, value, clearance):
                observations.append({
                    "kind": "pressure",
                    "mesh_q": mesh_quality,
                    "force": pressure,
                    "x": x,
                    "y": value,
                })

    return observations


def load_gravity_observations(
    mesh_quality: str,
    lengths: dict[int, float],
    corrections: dict[tuple[str, int, int], float],
):
    directory = DATA_DIR / f"run{GRAVITY_RUN}_{mesh_quality}"
    throat_xy_um = throat_xy_um_for_mesh(mesh_quality)
    throat_length_um = throat_length_um_for_mesh(mesh_quality)
    throat_area_m2 = (2.0 * throat_xy_um * 1e-6) ** 2
    observations = []

    for path in sorted(directory.glob(f"result_{mesh_quality}_*G_0Pa.csv")):
        for row in valid_result_rows(path):
            try:
                gravity = int(round(float(row["gForce"])))
                radius_um = int(round(float(row["radius_um"])))
                bubble_volume_m3 = 4.0 * float(row["bubbleVolume"])
                pressure_correction = corrections[(mesh_quality, gravity, radius_um)]
            except (KeyError, TypeError, ValueError):
                continue

            x = dimensionless_position(radius_um, lengths, throat_xy_um)
            if x is None:
                continue
            clearance = (throat_length_um - lengths[radius_um]) / (2.0 * throat_xy_um)
            value = (
                abs(pressure_correction / gravity)
                * throat_area_m2
                / (DENSITY_DIFFERENCE * GRAVITY * bubble_volume_m3)
            )

            if valid_observation(x, value, clearance):
                observations.append({
                    "kind": "gravity",
                    "mesh_q": mesh_quality,
                    "force": gravity,
                    "x": x,
                    "y": value,
                })

    return observations


def corner_radius(x):
    x = np.asarray(x, dtype=float)
    return np.where(x <= 1.0, x, 0.499 + 0.472 * np.maximum(x, 1.0) ** -3.487)


def areas(x):
    x = np.asarray(x, dtype=float)
    wall_films = 4.0 - (2.0 * (1.0 - FILM)) ** 2
    corners = 4.0 * (1.0 - np.pi / 4.0) * corner_radius(x) ** 2
    sphere = np.pi * np.minimum(x, 1.0) ** 2
    spherical = x <= 1.0 - FILM
    return (
        np.where(spherical, sphere, 4.0 - wall_films - corners),
        np.where(spherical, 4.0 - sphere, wall_films + corners),
    )

def lambda_square(x):
    return (1.0 - FILM) * np.asarray(x, dtype=float)

def phi(x, parameters):
    plateau, c4, cp, exponent_power = parameters
    x = np.asarray(x, dtype=float)
    span = FAXEN_INTERCEPT - plateau
    lam_sq = lambda_square(x)

    exponent = (
        (FAXEN_CURVATURE / span) * lam_sq**2
        + c4 * x**4
        + cp * x**exponent_power
    )
    return plateau + span * np.exp(-np.clip(exponent, 0.0, 700.0))


def corner_flow_limit(k=CORNER_VELOCITY_RATIO):
    bubble_area, liquid_area = (float(area) / 4.0 for area in areas(1e6))
    return 1.0 / (bubble_area + k * liquid_area)


def fit_shape(x, measured, plateau):
    shape, covariance = curve_fit(
        lambda values, *parameters: phi(values, (plateau,) + parameters),
        x,
        measured,
        p0=[0.6, 1.0, 20.0],
        bounds=([0.0, 0.0, 5.0], [50.0, 1e3, 60.0]),
        maxfev=MAXFEV,
    )
    return (plateau,) + tuple(shape), np.sqrt(np.diag(covariance))


def relative_error(predicted, measured):
    return 100.0 * (measured / predicted - 1.0)


def marker_for(observation):
    if observation["kind"] == "pressure":
        return "o"
    return "^"


def draw_observations(axis, observations, values):
    for observation, value in zip(observations, values):
        axis.scatter(
            observation["x"],
            value,
            s=80,
            marker=marker_for(observation),
            color=mesh_styles[observation["mesh_q"]]["color"],
            edgecolor="white",
            linewidths=0.6,
            zorder=3,
        )


def mesh_legend_handles(plotted_meshes):
    handles = []
    for mesh_quality in MESH_LIST:
        if mesh_quality not in plotted_meshes:
            continue
        handles.append(
            Line2D(
                [0], [0], 
                color=mesh_styles[mesh_quality]["color"], 
                linestyle="None",
                marker="s", 
                markerfacecolor=mesh_styles[mesh_quality]["color"],
                markeredgecolor="white",
                markeredgewidth=0.8,
                markersize=9,
                label=rf"${throat_length_um_for_mesh(mesh_quality):.0f}\qquad "
                      rf"{throat_xy_um_for_mesh(mesh_quality):.0f}$",
            )
        )
    return handles


def forcing_legend_handles(observations):
    kinds = {item["kind"] for item in observations}
    return [
        Line2D(
            [0], [0], color="0.25", linestyle="None", marker="o",
            markeredgecolor="white", markeredgewidth=0.8, markersize=9,
            label="Pressure runs",
        )
        for kind in ("pressure",)
        if kind in kinds
    ] + [
        Line2D(
            [0], [0], color="0.25", linestyle="None", marker="^",
            markeredgecolor="white", markeredgewidth=0.8, markersize=9,
            label="Buoyancy runs",
        )
        for kind in ("gravity",)
        if kind in kinds
    ]


def main():
    corrections = load_pressure_corrections()
    observations = []
    plotted_meshes = set()

    for mesh_quality in MESH_LIST:
        lengths = load_mesh_lengths(mesh_quality)
        mesh_observations = load_pressure_observations(mesh_quality, lengths)
        mesh_observations.extend(
            load_gravity_observations(mesh_quality, lengths, corrections)
        )
        if not mesh_observations:
            print(f"No usable direct observations for {mesh_quality}")
            continue
        observations.extend(mesh_observations)
        plotted_meshes.add(mesh_quality)

    if not observations:
        raise RuntimeError("No usable direct pressure or gravity observations loaded.")

    x = np.asarray([item["x"] for item in observations], dtype=float)
    measured = np.asarray([item["y"] for item in observations], dtype=float)
    parameters, uncertainty = fit_shape(x, measured, corner_flow_limit())
    predicted = phi(x, parameters)

    print(f"Pressure run: {PRESSURE_RUN}; gravity run: {GRAVITY_RUN}")
    print(f"Observations: {len(observations)}")
    print(
        f"Phi_inf = {parameters[0]:.5f}   "
        f"pinned, 1/(A_b/A + {CORNER_VELOCITY_RATIO} A_w/A)"
    )
    print(f"c4 = {parameters[1]:.4f} +/- {uncertainty[0]:.4f}")
    print(f"cp = {parameters[2]:.4f} +/- {uncertainty[1]:.4f}")
    print(f"p  = {parameters[3]:.2f} +/- {uncertainty[2]:.2f}")
    for kind, label in (("pressure", "f_adv"), ("gravity", "phi")):
        mask = np.asarray([item["kind"] == kind for item in observations])
        error = np.abs(relative_error(predicted[mask], measured[mask]))
        print(f"vs {label:5s}: mean {error.mean():.2f}%  max {error.max():.2f}%")

    fig, (ax, ax_error) = plt.subplots(
        2, 1, 
        figsize=(6, 6), 
        height_ratios=[2.5, 1.0], 
        sharex=True,
    )
    draw_observations(ax, observations, measured)
    draw_observations(ax_error, observations, relative_error(predicted, measured))

    xfit = np.linspace(0.0, max(2.8, 1.05 * x.max()), 800)
    ax.plot(
        xfit, phi(xfit, parameters), 
        color=MODEL_COLOR,
        linestyle="--",
        linewidth=MODEL_LW,
        alpha=MODEL_ALPHA,
        label="Model fit", 
        zorder=12,
    )
    faxen_mask = xfit <= 0.55
    lam_sq = lambda_square(xfit[faxen_mask])

    ax.plot(
        xfit[faxen_mask], 
        FAXEN_INTERCEPT - FAXEN_CURVATURE * lam_sq**2,
        color="C3", linestyle="--", linewidth=2.2, label="Faxén limit", zorder=10,
    )
    ax.axhline(parameters[0], color="C6", linestyle="--", linewidth=2, 
        label="Corner-flow limit", zorder=10)

    errors = relative_error(predicted, measured)
    error_limit = max(5.0, 5.0 * np.ceil(np.max(np.abs(errors)) / 5.0))
    ax_error.axhline(0.0, color="0.6", linewidth=1.0, zorder=1)

    ax.set_ylabel(r"Closure $\Phi$ [-]", fontsize=14)
    ax_error.set_xlabel(r"Relative bubble length $l_{b,ij}^*$ [-]", fontsize=14)
    ax_error.set_ylabel("Fit error [%]", fontsize=14)
    for axis in (ax, ax_error):
        axis.tick_params(axis="both", which="major", labelsize=12)
        axis.tick_params(axis="both", which="minor", labelsize=12)
        axis.grid(True, linewidth=0.5, alpha=0.5, color="0.75", which="major")
        axis.set_xlim(0.0, 2.8)
    ax.set_ylim(0.9, 2.2)
    ax_error.set_ylim(-error_limit, error_limit)
    ax_error.set_yticks([-5,5])

    mesh_legend = ax.legend(
        handles=mesh_legend_handles(plotted_meshes),
        title=("$\quad l_{ij}\,[\mu\mathrm{m}]" "\quad r_{ij}\,[\mu\mathrm{m}]$"),
        loc="upper right", bbox_to_anchor=(0.98, 0.98), borderaxespad=0.0,
        fontsize=12, title_fontsize=12,
    )
    mesh_legend._legend_box.align = "left"
    ax.add_artist(mesh_legend)

    dataset_legend = ax.legend(
        handles=forcing_legend_handles(observations),
        loc="upper right", bbox_to_anchor=(0.98, 0.4), borderaxespad=0.0,
        fontsize=12, title_fontsize=12,
    )
    dataset_legend._legend_box.align = "left"
    ax.add_artist(dataset_legend)

    ax.legend(
        loc="upper center", bbox_to_anchor=(0.45, 0.98), borderaxespad=0.0,
        fontsize=12, ncol=1,
    )

    plt.tight_layout()
    plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/model_double.png", dpi=300,)
    plt.show()


if __name__ == "__main__":
    main()