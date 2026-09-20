#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Throat-length convergence of the coupled pressure + gravity closure.

For every throat length, one complete closure is fitted using a paired

    pressure run + gravity run

dataset.

For throat length L, this gives

    Phi_L(x).

The convergence error shown in the inset is measured directly
against the longest available throat:

    E_RMS(L)
        = sqrt(
            mean_x[
                ((Phi_i(L) - Phi_i(l_max)) / Phi_i(l_max))^2
            ]
          ).

Consequently, the longest throat has zero reference error. This measures
finite-throat-length effects; it is not an extrapolation to infinite length.

Important:
    Comparisons are matched by bubble radius and driving mechanism. Forcing
    magnitude is omitted because the plotted closure is normalized.
        - same throat radii
        - same bubble radii
        - same pressure forcings
        - same gravity forcings
        - same filtering

"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.lines import Line2D
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    NullFormatter,
)

from scipy.optimize import (
    curve_fit,
)


# ============================================================
# Configuration
# ============================================================

# ------------------------------------------------------------
# Physical mesh geometries included in every closure fit.
#
# If all convergence runs use the same mesh-quality names,
# leave this as-is.
#
# If the mesh names themselves change with refinement, each
# FIT_CONVERGENCE_CASE below can instead define its own:
#
#     "mesh_list": [...]
#
# ------------------------------------------------------------

MESH_LIST = [
    "pill2normalfiner25_quart",
    "pill2shortfiner25_quart",
    "pill2longfiner25_quart",
]

FIT_CONVERGENCE_CASES = [
    {
        "name": "short",
        "pressure_run": "P20",
        "gravity_run": "G21",
        "h": 100.0,
        "color": "C1",
        "mesh_list": [
            "pill2shortfiner25_quart",
        ],
    },
    {
        "name": "normal",
        "pressure_run": "P20",
        "gravity_run": "G21",
        "h": 200.0,
        "color": "C2",
        "mesh_list": [
            "pill2normalfiner25_quart",
        ],
    },
    {
        "name": "long",
        "pressure_run": "P20",
        "gravity_run": "G21",
        "h": 300.0,
        "color": "C0",
        "mesh_list": [
            "pill2longfiner25_quart",
        ],
    },
]


# Permit each convergence level to retain all of its valid observations.
# The reported sample count can therefore differ between levels.
REQUIRE_IDENTICAl_PHYSICAl_DATASET = False

# Fit every refinement to the intersection of valid physical observations.
# This permits a convergence comparison when one level is missing a case.
RESTRICT_TO_COMMON_PHYSICAl_DATASET = False

# ------------------------------------------------------------
# Closure model constants
# ------------------------------------------------------------

DENSITY_DIFFERENCE = 983.19 - 1.156
GRAVITY = 9.81

PATZEK_KG = 0.5623 / 16.0

FILM = 0.01

FAXEN_INTERCEPT = 2.09626

FAXEN_CURVATURE = (
    1.0
    / (24.0 * PATZEK_KG)
)

CORNER_VELOCITY_RATIO = 0.428

MIN_CLEARANCE = 0.05

MAXFEV = 800000


# ------------------------------------------------------------
# Plot settings
# ------------------------------------------------------------

SCATTER_SIZE = 65
MARKER_LINEWIDTH = 0.6

# ============================================================
# Paths
# ============================================================

SCRIPT_DIR = Path(
    __file__
).resolve().parent
APP_DIR = SCRIPT_DIR.parent

DATA_DIR = (
    APP_DIR
    / "data"
).resolve()

MESH_BASE_DIR = (
    APP_DIR
    / "mesh"
).resolve()
PLOT_DIR = (APP_DIR / "plots").resolve()

OUTPUT_PATH = PLOT_DIR / "model_coupling_length.png"

CONVERGENCE_CSV = (
    DATA_DIR
    / "coupling_fit_length_convergence.csv"
)


# ============================================================
# General helpers
# ============================================================

def throat_xy_um_for_mesh(
    mesh_quality: str,
) -> float:
    """
    Extract nominal throat radius from mesh name.
    """

    match = re.search(
        r"(25|40|50)_quart$",
        mesh_quality,
    )

    if match is None:
        raise RuntimeError(
            "Throat radius could not be inferred from "
            f"mesh name: {mesh_quality}"
        )

    return float(
        match.group(1)
    )


def throat_length_um_for_mesh(
    mesh_quality: str,
) -> float:
    """
    Infer physical throat length from mesh name.

    short  -> 100 um
    normal -> 200 um
    long   -> 300 um
    """

    if "short" in mesh_quality:
        return 100.0

    if "long" in mesh_quality:
        return 300.0

    return 200.0


def mesh_list_for_case(
    case: dict,
) -> list[str]:
    """
    Allow a convergence case to override MESH_LIST.

    This is useful if mesh filenames change with refinement.
    """

    return case.get(
        "mesh_list",
        MESH_LIST,
    )


# ============================================================
# Input loading
# ============================================================

def load_mesh_lengths(
    mesh_quality: str,
) -> dict[int, float]:

    path = (
        MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Mesh summary not found:\n{path}"
        )

    lengths = {}

    with path.open(
        newline=""
    ) as handle:

        for row in csv.DictReader(
            handle
        ):

            try:
                radius_um = int(
                    round(
                        float(
                            row["R_um"]
                        )
                    )
                )

                bubble_length_um = float(
                    row["bubble_length_um"]
                )

            except (
                KeyError,
                TypeError,
                ValueError,
            ):
                continue

            lengths[
                radius_um
            ] = bubble_length_um

    if not lengths:
        raise RuntimeError(
            f"No bubble lengths found in:\n{path}"
        )

    return lengths


def load_pressure_corrections(
    gravity_run: str,
) -> dict[tuple[str, int, int], float]:

    path = (
        DATA_DIR
        / f"pressure_correction_summary_run{gravity_run}.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            "Pressure correction summary not found:\n"
            f"{path}"
        )

    corrections = {}

    with path.open(
        newline=""
    ) as handle:

        for row in csv.DictReader(
            handle
        ):

            try:
                key = (
                    row["mesh_quality"],
                    int(
                        round(
                            float(
                                row["gravity"]
                            )
                        )
                    ),
                    int(
                        round(
                            float(
                                row["radius_um"]
                            )
                        )
                    ),
                )

                corrections[
                    key
                ] = float(
                    row["pressureCorrection"]
                )

            except (
                KeyError,
                TypeError,
                ValueError,
            ):
                continue

    if not corrections:
        raise RuntimeError(
            "No pressure corrections found in:\n"
            f"{path}"
        )

    return corrections


def valid_result_rows(
    path: Path,
):
    """Yield only successful simulation rows."""

    with path.open(
        newline=""
    ) as handle:

        for row in csv.DictReader(
            handle
        ):

            if row.get(
                "returncode"
            ) not in (
                "0",
                0,
                None,
                "",
            ):
                continue

            yield row


# ============================================================
# Dimensionless geometry
# ============================================================

def dimensionless_position(
    radius_um: int,
    lengths: dict[int, float],
    throat_xy_um: float,
):
    """
    Relative bubble length:

        x = 0.5 l_b / [(1 - FILM) R_t]
    """

    bubble_length_um = lengths.get(
        radius_um
    )

    if bubble_length_um is None:
        return None

    return (
        0.5
        * bubble_length_um
        / (
            throat_xy_um
            * (1.0 - FILM)
        )
    )


def valid_observation(
    x: float,
    value: float,
    clearance: float,
) -> bool:

    return (
        np.isfinite(x)
        and np.isfinite(value)
        and x > 0.0
        and value > 0.0
        and clearance >= MIN_CLEARANCE
    )


# ============================================================
# Pressure observations
# ============================================================

def load_pressure_observations(
    pressure_run: str,
    mesh_quality: str,
    lengths: dict[int, float],
):

    directory = (
        DATA_DIR
        / f"run{pressure_run}_{mesh_quality}"
    )

    throat_radius_um = (
        throat_xy_um_for_mesh(
            mesh_quality
        )
    )

    throat_length_um = (
        throat_length_um_for_mesh(
            mesh_quality
        )
    )

    throat_area_m2 = (
        2.0
        * throat_radius_um
        * 1e-6
    ) ** 2

    observations = []

    paths = sorted(
        directory.glob(
            f"result_{mesh_quality}_0G_*Pa.csv"
        )
    )

    for path in paths:

        for row in valid_result_rows(
            path
        ):

            try:
                pressure = int(
                    round(
                        float(
                            row[
                                "drivingPressure"
                            ]
                        )
                    )
                )

                radius_um = int(
                    round(
                        float(
                            row[
                                "radius_um"
                            ]
                        )
                    )
                )

                bubble_velocity = float(
                    row[
                        "bubbleVelocity"
                    ]
                )

                water_flux = float(
                    row[
                        "waterFlux"
                    ]
                )

            except (
                KeyError,
                TypeError,
                ValueError,
            ):
                continue

            x = dimensionless_position(
                radius_um,
                lengths,
                throat_radius_um,
            )

            if x is None:
                continue

            bubble_length_um = lengths[
                radius_um
            ]

            clearance = (
                throat_length_um
                - bubble_length_um
            ) / (
                2.0
                * throat_radius_um
            )

            liquid_velocity = (
                water_flux
                / throat_area_m2
            )

            with np.errstate(
                divide="ignore",
                invalid="ignore",
            ):
                value = abs(
                    bubble_velocity
                    / liquid_velocity
                )

            if not valid_observation(
                x,
                value,
                clearance,
            ):
                continue

            observations.append(
                {
                    "kind": "pressure",
                    "mesh_q": mesh_quality,
                    "force": pressure,
                    "radius_um": radius_um,
                    "throat_radius_um":
                        throat_radius_um,
                    "throat_length_um":
                        throat_length_um,
                    "x": float(x),
                    "y": float(value),
                }
            )

    return observations


# ============================================================
# Gravity observations
# ============================================================

def load_gravity_observations(
    gravity_run: str,
    mesh_quality: str,
    lengths: dict[int, float],
    corrections: dict[
        tuple[str, int, int],
        float,
    ],
):

    directory = (
        DATA_DIR
        / f"run{gravity_run}_{mesh_quality}"
    )

    throat_radius_um = (
        throat_xy_um_for_mesh(
            mesh_quality
        )
    )

    throat_length_um = (
        throat_length_um_for_mesh(
            mesh_quality
        )
    )

    throat_area_m2 = (
        2.0
        * throat_radius_um
        * 1e-6
    ) ** 2

    observations = []

    paths = sorted(
        directory.glob(
            f"result_{mesh_quality}_*G_0Pa.csv"
        )
    )

    for path in paths:

        for row in valid_result_rows(
            path
        ):

            try:
                gravity_force = int(
                    round(
                        float(
                            row["gForce"]
                        )
                    )
                )

                radius_um = int(
                    round(
                        float(
                            row["radius_um"]
                        )
                    )
                )

                # Retained exactly from your existing
                # coupling-fit script.
                bubble_volume_m3 = (
                    4.0
                    * float(
                        row[
                            "bubbleVolume"
                        ]
                    )
                )

                row_pressure_correction = row.get(
                    "pressureCorrection"
                )

                if row_pressure_correction in (None, ""):
                    pressure_correction = corrections[
                        (
                            mesh_quality,
                            gravity_force,
                            radius_um,
                        )
                    ]
                else:
                    pressure_correction = float(
                        row_pressure_correction
                    )

            except (
                KeyError,
                TypeError,
                ValueError,
            ):
                continue

            x = dimensionless_position(
                radius_um,
                lengths,
                throat_radius_um,
            )

            if x is None:
                continue

            bubble_length_um = lengths[
                radius_um
            ]

            clearance = (
                throat_length_um
                - bubble_length_um
            ) / (
                2.0
                * throat_radius_um
            )

            value = (
                abs(
                    pressure_correction
                    / gravity_force
                )
                * throat_area_m2
                / (
                    DENSITY_DIFFERENCE
                    * GRAVITY
                    * bubble_volume_m3
                )
            )

            if not valid_observation(
                x,
                value,
                clearance,
            ):
                continue

            observations.append(
                {
                    "kind": "gravity",
                    "mesh_q": mesh_quality,
                    "force": gravity_force,
                    "radius_um": radius_um,
                    "throat_radius_um":
                        throat_radius_um,
                    "throat_length_um":
                        throat_length_um,
                    "x": float(x),
                    "y": float(value),
                }
            )

    return observations


# ============================================================
# Closure model
# ============================================================

def corner_radius(
    x,
):
    x = np.asarray(
        x,
        dtype=float,
    )

    return np.where(
        x <= 1.0,
        x,
        0.499
        + 0.472
        * np.maximum(
            x,
            1.0,
        ) ** -3.487,
    )


def areas(
    x,
):
    x = np.asarray(
        x,
        dtype=float,
    )

    wall_films = (
        4.0
        - (
            2.0
            * (1.0 - FILM)
        ) ** 2
    )

    corners = (
        4.0
        * (
            1.0
            - np.pi / 4.0
        )
        * corner_radius(
            x
        ) ** 2
    )

    sphere = (
        np.pi
        * np.minimum(
            x,
            1.0,
        ) ** 2
    )

    spherical = (
        x
        <= 1.0 - FILM
    )

    bubble_area = np.where(
        spherical,
        sphere,
        4.0
        - wall_films
        - corners,
    )

    liquid_area = np.where(
        spherical,
        4.0 - sphere,
        wall_films + corners,
    )

    return (
        bubble_area,
        liquid_area,
    )


def lambda_square(
    x,
):
    return (
        (1.0 - FILM)
        * np.asarray(
            x,
            dtype=float,
        )
    )


def phi(
    x,
    parameters,
):
    """
    Fitted reciprocal dimensionless closure.

    parameters:
        plateau, c4, cp, exponent_power
    """

    (
        plateau,
        c4,
        cp,
        exponent_power,
    ) = parameters

    x = np.asarray(
        x,
        dtype=float,
    )

    span = (
        FAXEN_INTERCEPT
        - plateau
    )

    lam_sq = lambda_square(
        x
    )

    exponent = (
        (
            FAXEN_CURVATURE
            / span
        )
        * lam_sq**2
        + c4 * x**4
        + cp * x**exponent_power
    )

    return (
        plateau
        + span
        * np.exp(
            -np.clip(
                exponent,
                0.0,
                700.0,
            )
        )
    )


def corner_flow_limit(
    k=CORNER_VELOCITY_RATIO,
):
    bubble_area, liquid_area = (
        float(area) / 4.0
        for area
        in areas(1e6)
    )

    return (
        1.0
        / (
            bubble_area
            + k * liquid_area
        )
    )


def fit_shape(
    x,
    measured,
    plateau,
):
    """
    Fit c4, cp, p while keeping plateau fixed.
    """

    shape, covariance = curve_fit(
        lambda values, *parameters:
            phi(
                values,
                (plateau,) + parameters,
            ),
        x,
        measured,
        p0=[
            0.6,
            1.0,
            20.0,
        ],
        bounds=(
            [
                0.0,
                0.0,
                5.0,
            ],
            [
                50.0,
                1e3,
                60.0,
            ],
        ),
        maxfev=MAXFEV,
    )

    uncertainty = np.sqrt(
        np.diag(
            covariance
        )
    )

    return (
        (plateau,)
        + tuple(shape),
        uncertainty,
    )


def relative_error_percent(
    predicted,
    measured,
):
    return (
        100.0
        * (
            measured
            / predicted
            - 1.0
        )
    )


# ============================================================
# Physical-dataset consistency
# ============================================================

def physical_observation_key(
    observation: dict,
):
    """
    Identify the same normalized physical case across throat lengths.

    Forcing magnitude is intentionally excluded because the
    pressure- and gravity-normalized closure quantities are
    assumed to be independent of forcing magnitude.
    """

    return (
        observation["kind"],
        observation["radius_um"],
        observation["throat_radius_um"],
    )


def validate_physical_datasets(
    fitted_cases: list[dict],
) -> None:

    if len(
        fitted_cases
    ) < 2:
        return

    reference = fitted_cases[0]

    reference_keys = {
        physical_observation_key(
            observation
        )
        for observation
        in reference[
            "observations"
        ]
    }

    for case in fitted_cases[1:]:

        keys = {
            physical_observation_key(
                observation
            )
            for observation
            in case[
                "observations"
            ]
        }

        missing = (
            reference_keys
            - keys
        )

        extra = (
            keys
            - reference_keys
        )

        if (
            not missing
            and not extra
        ):
            continue

        print()
        print(
            "=" * 100
        )
        print(
            "Physical dataset mismatch"
        )
        print(
            "=" * 100
        )

        print(
            f"Reference: "
            f"{reference['name']} "
            f"({reference['pressure_run']}, "
            f"{reference['gravity_run']})"
        )

        print(
            f"Current:   "
            f"{case['name']} "
            f"({case['pressure_run']}, "
            f"{case['gravity_run']})"
        )

        print(
            f"Missing observations: "
            f"{len(missing)}"
        )

        for item in sorted(
            missing
        )[:20]:
            print(
                "  missing:",
                item,
            )

        print(
            f"Extra observations: "
            f"{len(extra)}"
        )

        for item in sorted(
            extra
        )[:20]:
            print(
                "  extra:",
                item,
            )

        if REQUIRE_IDENTICAl_PHYSICAl_DATASET:
            raise RuntimeError(
                "Convergence cases do not contain "
                "the same physical fitting dataset."
            )

        print(
            "WARNING: continuing despite "
            "physical-dataset mismatch."
        )


def restrict_to_common_physical_dataset(
    loaded_cases: list[dict],
) -> None:
    """Retain only physical observations present at every refinement level."""
    if not loaded_cases:
        return

    key_sets = [
        {
            physical_observation_key(observation)
            for observation in loaded_case["observations"]
        }
        for loaded_case in loaded_cases
    ]
    common_keys_across_levels = set.intersection(*key_sets)
    common_pressure_cases = {
        key[1:]
        for key in common_keys_across_levels
        if key[0] == "pressure"
    }
    common_gravity_cases = {
        key[1:]
        for key in common_keys_across_levels
        if key[0] == "gravity"
    }
    paired_cases = common_pressure_cases & common_gravity_cases
    common_keys = {
        (kind, *physical_case)
        for physical_case in paired_cases
        for kind in ("pressure", "gravity")
    }

    if not common_keys:
        raise RuntimeError(
            "The convergence levels have no common paired P/G observations."
        )

    common_pressure_radii = sorted(
        key[1]
        for key in common_keys
        if key[0] == "pressure"
    )
    common_gravity_radii = sorted(
        key[1]
        for key in common_keys
        if key[0] == "gravity"
    )

    print()
    print("Common physical dataset:")
    print(f"  pressure radii [um]: {common_pressure_radii}")
    print(f"  gravity radii [um]:  {common_gravity_radii}")

    for loaded_case in loaded_cases:
        observations = loaded_case["observations"]
        retained = [
            observation
            for observation in observations
            if physical_observation_key(observation) in common_keys
        ]
        loaded_case["observations"] = retained
        print(
            f"  {loaded_case['case']['name']:12s}: "
            f"retained {len(retained)}/{len(observations)} observations"
        )


# ============================================================
# Fit one complete P + G coupling case
# ============================================================

def load_coupling_observations(
    case: dict,
) -> tuple[list[str], list[dict]]:

    pressure_run = case[
        "pressure_run"
    ]

    gravity_run = case[
        "gravity_run"
    ]

    corrections = (
        load_pressure_corrections(
            gravity_run
        )
    )

    observations = []

    mesh_list = (
        mesh_list_for_case(
            case
        )
    )

    for mesh_quality in mesh_list:

        lengths = load_mesh_lengths(
            mesh_quality
        )

        pressure_observations = (
            load_pressure_observations(
                pressure_run,
                mesh_quality,
                lengths,
            )
        )

        gravity_observations = (
            load_gravity_observations(
                gravity_run,
                mesh_quality,
                lengths,
                corrections,
            )
        )

        observations.extend(
            pressure_observations
        )

        observations.extend(
            gravity_observations
        )

    return mesh_list, observations


def fit_one_coupling_case(
    case: dict,
    mesh_list: list[str] | None = None,
    observations: list[dict] | None = None,
) -> dict:

    if mesh_list is None or observations is None:
        mesh_list, observations = (
            load_coupling_observations(
                case
            )
        )

    if not observations:
        raise RuntimeError(
            "No usable observations for "
            f"{case['name']}:\n"
            f"  pressure run = {case['pressure_run']}\n"
            f"  gravity run  = {case['gravity_run']}"
        )

    x = np.asarray(
        [
            observation["x"]
            for observation
            in observations
        ],
        dtype=float,
    )

    measured = np.asarray(
        [
            observation["y"]
            for observation
            in observations
        ],
        dtype=float,
    )

    parameters, uncertainty = (
        fit_shape(
            x,
            measured,
            corner_flow_limit(),
        )
    )

    predicted = phi(
        x,
        parameters,
    )

    pressure_mask = np.asarray(
        [
            item["kind"]
            == "pressure"
            for item
            in observations
        ],
        dtype=bool,
    )

    gravity_mask = ~pressure_mask

    output = {
        **case,
        "mesh_list": mesh_list,
        "observations":
            observations,
        "x": x,
        "measured":
            measured,
        "predicted":
            predicted,
        "parameters":
            parameters,
        "uncertainty":
            uncertainty,
        "number_pressure":
            int(
                np.count_nonzero(
                    pressure_mask
                )
            ),
        "number_gravity":
            int(
                np.count_nonzero(
                    gravity_mask
                )
            ),
    }

    for mask, label in (
        (
            pressure_mask,
            "pressure",
        ),
        (
            gravity_mask,
            "gravity",
        ),
    ):

        if not np.any(
            mask
        ):
            output[
                f"{label}_mean_abs_error"
            ] = np.nan

            output[
                f"{label}_max_abs_error"
            ] = np.nan

            continue

        error = np.abs(
            relative_error_percent(
                predicted[
                    mask
                ],
                measured[
                    mask
                ],
            )
        )

        output[
            f"{label}_mean_abs_error"
        ] = float(
            np.mean(
                error
            )
        )

        output[
            f"{label}_max_abs_error"
        ] = float(
            np.max(
                error
            )
        )

    return output


def observation_reference_errors(
    fitted_cases: list[dict],
) -> list[dict]:
    """Aggregate raw-observation errors relative to the longest throat."""

    finest_case = max(
        fitted_cases,
        key=lambda item: item["h"],
    )
    reference_h = float(finest_case["h"])

    reference_samples = {}
    for observation in finest_case["observations"]:
        key = physical_observation_key(observation)
        reference_samples.setdefault(key, []).append(observation["y"])

    reference_values = {
        key: float(np.mean(values))
        for key, values in reference_samples.items()
    }

    errors_by_h = {}
    for case in fitted_cases:
        samples = {}
        for observation in case["observations"]:
            key = physical_observation_key(observation)
            samples.setdefault(key, []).append(observation["y"])

        relative_errors = {
            "pressure": [],
            "gravity": [],
        }
        for key, values in samples.items():
            if key not in reference_values:
                continue

            measured = float(np.mean(values))
            reference = reference_values[key]
            if not np.isfinite(reference) or abs(reference) <= 1e-12:
                continue

            relative_errors[key[0]].append(
                abs(measured - reference) / abs(reference)
            )

        errors_by_h[float(case["h"])] = relative_errors

    rows = []
    for case in fitted_cases:
        h_value = float(case["h"])
        errors_by_kind = errors_by_h.get(
            h_value,
            {"pressure": [], "gravity": []},
        )
        pressure_errors = np.asarray(
            errors_by_kind["pressure"],
            dtype=float,
        )
        gravity_errors = np.asarray(
            errors_by_kind["gravity"],
            dtype=float,
        )
        relative_errors = np.concatenate(
            (pressure_errors, gravity_errors)
        )
        if relative_errors.size == 0:
            continue

        def rms(errors: np.ndarray) -> float:
            if errors.size == 0:
                return np.nan
            return float(np.sqrt(np.mean(errors**2)))

        def mean(errors: np.ndarray) -> float:
            if errors.size == 0:
                return np.nan
            return float(np.mean(errors))

        def maximum(errors: np.ndarray) -> float:
            if errors.size == 0:
                return np.nan
            return float(np.max(errors))

        rows.append(
            {
                "name": case["name"],
                "pressure_run": case["pressure_run"],
                "gravity_run": case["gravity_run"],
                "h": h_value,
                "color": case["color"],
                "number_observations": int(relative_errors.size),
                "number_pressure": case["number_pressure"],
                "number_gravity": case["number_gravity"],
                "number_pressure_errors": int(pressure_errors.size),
                "number_gravity_errors": int(gravity_errors.size),
                "parameters": case["parameters"],
                "uncertainty": case["uncertainty"],
                "mean_relative_error": float(np.mean(relative_errors)),
                "rms_relative_error": float(
                    np.sqrt(np.mean(relative_errors**2))
                ),
                "max_relative_error": float(np.max(relative_errors)),
                "pressure_mean_relative_error": mean(pressure_errors),
                "pressure_rms_relative_error": rms(pressure_errors),
                "pressure_max_relative_error": maximum(pressure_errors),
                "gravity_mean_relative_error": mean(gravity_errors),
                "gravity_rms_relative_error": rms(gravity_errors),
                "gravity_max_relative_error": maximum(gravity_errors),
                "reference_h": reference_h,
            }
        )

    return rows


# ============================================================
# Output CSV
# ============================================================

def write_convergence_csv(
    convergence_rows: list[dict],
) -> None:

    CONVERGENCE_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "mesh_name",
        "pressure_run",
        "gravity_run",
        "throat_length_um",
        "number_observations",
        "number_pressure",
        "number_gravity",
        "number_pressure_errors",
        "number_gravity_errors",
        "plateau",
        "c4",
        "cp",
        "p",
        "c4_uncertainty",
        "cp_uncertainty",
        "p_uncertainty",
        "reference_length_um",
        "mean_relative_error",
        "rms_relative_error",
        "max_relative_error",
        "pressure_mean_relative_error",
        "pressure_rms_relative_error",
        "pressure_max_relative_error",
        "gravity_mean_relative_error",
        "gravity_rms_relative_error",
        "gravity_max_relative_error",
    ]

    with CONVERGENCE_CSV.open(
        "w",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in convergence_rows:

            parameters = row[
                "parameters"
            ]

            uncertainty = row[
                "uncertainty"
            ]

            writer.writerow(
                {
                    "mesh_name":
                        row["name"],

                    "pressure_run":
                        row[
                            "pressure_run"
                        ],

                    "gravity_run":
                        row[
                            "gravity_run"
                        ],

                    "throat_length_um":
                        row["h"],

                    "number_observations":
                        row[
                            "number_observations"
                        ],

                    "number_pressure":
                        row[
                            "number_pressure"
                        ],

                    "number_gravity":
                        row[
                            "number_gravity"
                        ],

                    "number_pressure_errors":
                        row[
                            "number_pressure_errors"
                        ],

                    "number_gravity_errors":
                        row[
                            "number_gravity_errors"
                        ],

                    "plateau":
                        parameters[0],

                    "c4":
                        parameters[1],

                    "cp":
                        parameters[2],

                    "p":
                        parameters[3],

                    "c4_uncertainty":
                        uncertainty[0],

                    "cp_uncertainty":
                        uncertainty[1],

                    "p_uncertainty":
                        uncertainty[2],

                    "reference_length_um":
                        row["reference_h"],

                    "mean_relative_error":
                        row[
                            "mean_relative_error"
                        ],

                    "rms_relative_error":
                        row[
                            "rms_relative_error"
                        ],

                    "max_relative_error":
                        row[
                            "max_relative_error"
                        ],

                    "pressure_mean_relative_error":
                        row[
                            "pressure_mean_relative_error"
                        ],

                    "pressure_rms_relative_error":
                        row[
                            "pressure_rms_relative_error"
                        ],

                    "pressure_max_relative_error":
                        row[
                            "pressure_max_relative_error"
                        ],

                    "gravity_mean_relative_error":
                        row[
                            "gravity_mean_relative_error"
                        ],

                    "gravity_rms_relative_error":
                        row[
                            "gravity_rms_relative_error"
                        ],

                    "gravity_max_relative_error":
                        row[
                            "gravity_max_relative_error"
                        ],
                }
            )

    print(
        f"Convergence CSV written to: "
        f"{CONVERGENCE_CSV}"
    )


# ============================================================
# Plot helpers
# ============================================================

def draw_case_observations(
    ax,
    case: dict,
) -> None:

    for observation in case[
        "observations"
    ]:

        if observation[
            "kind"
        ] == "pressure":

            marker = "o"

        else:

            marker = "^"

        ax.scatter(
            observation["x"],
            observation["y"],
            s=SCATTER_SIZE,
            marker=marker,
            color=case["color"],
            edgecolor="white",
            linewidths=MARKER_LINEWIDTH,
            alpha=0.90,
            zorder=2,
        )


# ============================================================
# Main
# ============================================================

def main() -> None:

    print()
    print(
        "=" * 110
    )
    print(
        "Coupled P + G closure throat-length convergence"
    )
    print(
        "=" * 110
    )

    print(
        f"Faxen curvature: "
        f"{FAXEN_CURVATURE:.8g}"
    )

    print(
        f"Fixed corner-flow plateau: "
        f"{corner_flow_limit():.8g}"
    )


    # --------------------------------------------------------
    # Load and align the physical observations across refinement levels
    # --------------------------------------------------------

    loaded_cases = []

    for case in FIT_CONVERGENCE_CASES:

        if (
            "XX"
            in case[
                "pressure_run"
            ]
            or "XX"
            in case[
                "gravity_run"
            ]
        ):
            raise RuntimeError(
                "\nReplace the P20/G21 placeholders in "
                "FIT_CONVERGENCE_CASES before running."
            )

        mesh_list, observations = load_coupling_observations(
            case
        )
        loaded_cases.append(
            {
                "case": case,
                "mesh_list": mesh_list,
                "observations": observations,
            }
        )

    if RESTRICT_TO_COMMON_PHYSICAl_DATASET:
        restrict_to_common_physical_dataset(
            loaded_cases
        )


    # --------------------------------------------------------
    # Fit one complete closure at every convergence level
    # --------------------------------------------------------

    fitted_cases = []

    for loaded_case in loaded_cases:
        case = loaded_case["case"]
        result = fit_one_coupling_case(
            case,
            mesh_list=loaded_case["mesh_list"],
            observations=loaded_case["observations"],
        )

        fitted_cases.append(
            result
        )

        parameters = result[
            "parameters"
        ]

        uncertainty = result[
            "uncertainty"
        ]

        print()
        print(
            f"{case['name']:12s}  "
            f"L={case['h']:5.0f} um  "
            f"P={case['pressure_run']:>4s}  "
            f"G={case['gravity_run']:>4s}"
        )

        print(
            f"  observations: "
            f"{len(result['observations'])}  "
            f"(P={result['number_pressure']}, "
            f"G={result['number_gravity']})"
        )

        print(
            f"  plateau = "
            f"{parameters[0]:.8g}"
        )

        print(
            f"  c4 = "
            f"{parameters[1]:.8g} "
            f"+/- "
            f"{uncertainty[0]:.3g}"
        )

        print(
            f"  cp = "
            f"{parameters[2]:.8g} "
            f"+/- "
            f"{uncertainty[1]:.3g}"
        )

        print(
            f"  p  = "
            f"{parameters[3]:.8g} "
            f"+/- "
            f"{uncertainty[2]:.3g}"
        )

        print(
            f"  pressure fit error: "
            f"mean="
            f"{result['pressure_mean_abs_error']:.3f}%  "
            f"max="
            f"{result['pressure_max_abs_error']:.3f}%"
        )

        print(
            f"  gravity fit error:  "
            f"mean="
            f"{result['gravity_mean_abs_error']:.3f}%  "
            f"max="
            f"{result['gravity_max_abs_error']:.3f}%"
        )


    # --------------------------------------------------------
    # Confirm that all fits represent the same physical data
    # --------------------------------------------------------

    validate_physical_datasets(
        fitted_cases
    )


    # --------------------------------------------------------
    # Sort fine -> coarse by h
    # --------------------------------------------------------

    fitted_cases.sort(
        key=lambda item:
            item["h"]
    )


    # --------------------------------------------------------
    # Determine common x range represented by every dataset
    # --------------------------------------------------------

    common_x_min = max(
        float(
            np.min(
                case["x"]
            )
        )
        for case
        in fitted_cases
    )

    common_x_max = min(
        float(
            np.max(
                case["x"]
            )
        )
        for case
        in fitted_cases
    )

    if (
        common_x_max
        <= common_x_min
    ):
        raise RuntimeError(
            "No common x-domain exists between "
            "the convergence datasets."
        )

    print()
    print(
        "Common closure-convergence domain:"
    )

    print(
        f"  {common_x_min:.5g} "
        f"<= l_b* <= "
        f"{common_x_max:.5g}"
    )


    convergence_rows = observation_reference_errors(
        fitted_cases,
    )


    # --------------------------------------------------------
    # Print convergence summary
    # --------------------------------------------------------

    print()
    print(
        "=" * 110
    )

    print(
        "Raw-observation error relative to the longest throat"
    )

    print(
        "=" * 110
    )

    for row in sorted(
        convergence_rows,
        key=lambda item:
            item["h"],
        reverse=False,
    ):

        print(
            f"{row['name']:12s} "
            f"L={row['h']:5.0f} um  "
            f"N={row['number_observations']:4d}  "
            f"mean="
            f"{100.0 * row['mean_relative_error']:8.4f}%  "
            f"RMS="
            f"{100.0 * row['rms_relative_error']:8.4f}%  "
            f"RMS(P)="
            f"{100.0 * row['pressure_rms_relative_error']:8.4f}%  "
            f"RMS(G)="
            f"{100.0 * row['gravity_rms_relative_error']:8.4f}%  "
            f"max="
            f"{100.0 * row['max_relative_error']:8.4f}%"
        )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    write_convergence_csv(
        convergence_rows,
    )


    # ========================================================
    # Plot
    # ========================================================

    fig, ax = plt.subplots(figsize=(4.8, 6) )
    ax_conv = ax.inset_axes([0.50, 0.58, 0.48, 0.40])

    # --------------------------------------------------------
    # Raw pressure and buoyancy observations at every mesh level
    # --------------------------------------------------------

    for case in sorted(
        fitted_cases,
        key=lambda item: item["h"],
        reverse=False,
    ):
        draw_case_observations(
            ax,
            case,
        )

    # --------------------------------------------------------
    # Main axes
    # --------------------------------------------------------

    ax.set_xlabel(
        r"Relative bubble length "
        r"$l_{b,ij}^{*}$ [-]",
        fontsize=14,
    )

    ax.set_ylabel(
        r"Closure $\Phi$ [-]",
        fontsize=14,
    )

    ax.set_xlim(
        0.0,
        2.8,
    )

    ax.set_ylim(
        1.0,
        2.0,
    )

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=13,
    )

    ax.tick_params(
        axis="both",
        which="minor",
        labelsize=13,
    )

    ax.grid(
        True,
        linewidth=0.5,
        alpha=0.5,
        color="0.75",
        which="major",
    )


    # --------------------------------------------------------
    # Main legend
    # --------------------------------------------------------

    dataset_handles = [
        Line2D(
            [0],
            [0],
            color="0.25",
            linestyle="None",
            marker="o",
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=9,
            label="Pressure runs",
        ),
        Line2D(
            [0],
            [0],
            color="0.25",
            linestyle="None",
            marker="^",
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=9,
            label="Buoyancy runs",
        ),
    ]

    mesh_handles = [
        Line2D(
            [0],
            [0],
            color=case["color"],
            linestyle="None",
            marker="s",
            markerfacecolor=case["color"],
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=9,
            label=rf"${case['h']:.0f}$",
        )
        for case in sorted(
            fitted_cases,
            key=lambda item: item["h"],
            reverse=False,
        )
    ]

    mesh_legend = ax.legend(
        handles=mesh_handles,
        title=r"$l_{ij}\,[\mu\mathrm{m}]$",
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        borderaxespad=0.0,
        fontsize=13,
        title_fontsize=13,
    )
    mesh_legend._legend_box.align = "left"
    ax.add_artist(mesh_legend)

    dataset_legend = ax.legend(
        handles=dataset_handles,
        loc="lower center",
        bbox_to_anchor=(0.72, 0.28),
        borderaxespad=0.0,
        fontsize=13,
        title_fontsize=13,
    )
    dataset_legend._legend_box.align = "left"
    ax.add_artist(dataset_legend)


    # ========================================================
    # Convergence inset
    # ========================================================

    valid_rows = [
        row
        for row
        in convergence_rows
        if (
            np.isfinite(
                row["h"]
            )
            and np.isfinite(
                row[
                    "rms_relative_error"
                ]
            )
            and row[
                "rms_relative_error"
            ] >= 0.0
        )
    ]

    valid_rows.sort(
        key=lambda item:
            item["h"]
    )

    if not valid_rows:
        raise RuntimeError(
            "No finite convergence errors "
            "available for plotting."
        )

    h_values = np.asarray(
        [
            row["h"]
            for row
            in valid_rows
        ],
        dtype=float,
    )

    error_values = np.asarray(
        [
            100.0 * row[error_key]
            for row in valid_rows
            for error_key in (
                "pressure_rms_relative_error",
                "gravity_rms_relative_error",
            )
            if np.isfinite(row[error_key])
        ],
        dtype=float,
    )

    reference_h = float(np.max(h_values))

    # --------------------------------------------------------
    # Actual raw-observation RMS errors
    # --------------------------------------------------------

    for row in valid_rows:

        for error_key, marker, zorder in (
            ("pressure_rms_relative_error", "o", 3),
            ("gravity_rms_relative_error", "^", 4),
        ):
            error = row[error_key]
            if not np.isfinite(error):
                continue

            ax_conv.scatter(
                row["h"],
                100.0 * error,
                s=65,
                marker=marker,
                color=row["color"],
                edgecolor="white",
                linewidths=0.6,
                zorder=zorder,
            )


    # --------------------------------------------------------
    # Inset axes
    # --------------------------------------------------------

    ax_conv.set_xlabel(
        r"$l_{ij}$ [$\mu\mathrm{m}$]",
        fontsize=13,
    )

    ax_conv.set_ylabel(
        r"$E_{\mathrm{RMS},\,l_{\mathrm{ref}}}$ [%]",
        fontsize=13,
    )

    ax_conv.tick_params(
        axis="both",
        which="major",
        labelsize=13,
    )


    h_ticks = sorted(
        np.unique(
            h_values
        )
    )

    ax_conv.xaxis.set_major_locator(
        FixedLocator(
            h_ticks
        )
    )

    ax_conv.xaxis.set_major_formatter(
        FuncFormatter(
            lambda value, position:
                f"{value:.0f}"
        )
    )

    ax_conv.xaxis.set_minor_formatter(
        NullFormatter()
    )

    ax_conv.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, position:
                f"{value:g}"
        )
    )

    ax_conv.yaxis.set_minor_formatter(
        NullFormatter()
    )


    # --------------------------------------------------------
    # Dynamic inset limits
    # --------------------------------------------------------

    ax_conv.set_xlim(
        np.min(h_values) - 15.0,
        np.max(h_values) + 15.0,
    )

    maximum_error = float(np.max(error_values))

    ax_conv.set_ylim(
        -0.05 * maximum_error,
        1.15 * maximum_error,
    )

    y_ticks = MaxNLocator(nbins=4).tick_values(
        0.0,
        maximum_error,
    )
    y_ticks = y_ticks[
        (y_ticks >= 0.0)
        & (y_ticks <= 1.15 * maximum_error)
    ]
    ax_conv.yaxis.set_major_locator(
        FixedLocator(
            y_ticks
        )
    )
    ax_conv.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, position:
                f"{value:.2g}"
        )
    )
    ax_conv.yaxis.set_minor_formatter(
        NullFormatter()
    )


    # --------------------------------------------------------
    # Inset grid
    # --------------------------------------------------------

    ax_conv.grid(
        True,
        linewidth=0.5,
        alpha=0.5,
        color="0.75",
        which="major",
    )

    ax_conv.grid(
        False,
        which="minor",
        axis="both",
    )


    # --------------------------------------------------------
    # Longest-throat reference annotation
    # --------------------------------------------------------

    ax_conv.text(
        0.04,
        0.04,
        rf"$l_\mathrm{{ref}}={{{reference_h:g}}}\,\mu\mathrm{{m}}$",
        transform=ax_conv.transAxes,
        fontsize=13,
        verticalalignment="bottom",
        horizontalalignment="left",
    )


    # ========================================================
    # Save
    # ========================================================

    fig.subplots_adjust(
        left=0.19,
        right=0.97,
        bottom=0.11,
        top=0.97,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        OUTPUT_PATH,
        dpi=300,
    )

    print()
    print(
        f"Plot written to: "
        f"{OUTPUT_PATH}"
    )

    plt.show()


if __name__ == "__main__":
    main()
