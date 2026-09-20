# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Python mirror of the DuMuX no-slip bubble closure.

Keep this file numerically synchronized with bubblemodel-noslip.hh.

Multi-bubble rules:
    viscous pressure:   sum_i dp_i
    excess length:      E_total = sum_i E_i
    conductance ratio:  c_b = L / (L + E_total)
"""

from __future__ import annotations

import math
from collections.abc import Iterable

FILM_FACTOR = 0.99

# fitted curvature
GENERIC_CURVATURE_COEFFICIENT = 0.49104979
GENERIC_CURVATURE_EXPONENT = 3.5388862
GENERIC_CURVATURE_OFFSET = 0.50761251

# literatature
BOHLIN_SQUARE = 2.10444
HAPPEL_SQUARE = 1.903266
EQUIVALENT_RADIUS = BOHLIN_SQUARE / HAPPEL_SQUARE
WALL_LINEAR = 2.10443
WALL_QUADRATIC = 4.42863
FILM_AREA = 4.0 - (2.0 * FILM_FACTOR) ** 2

# fitted double
PHI0 = 2.09626
PHI_INF = 1.045
KG = 0.5623 / 16.0
PHI_C4 = 0.466
PHI_CP = 0.569
PHI_P = 15.55

# fitted conductance
C1 = 0.708
C2 = 0.160
C3 = 0.054
L_INF = 0.293
LAMBDA = 0.209

# fitted gvelocity
BYPASS_COEFFICIENT = 8.106 # a
BYPASS_AREA_EXPONENT = 1.333 # n 
BYPASS_LENGTH_EXPONENT = 1.864 # m

_EPS = 1e-12


def bubble_length(bubble_radius: float, throat_radius: float) -> float:
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        raise ValueError("bubble_length: invalid input")

    r_star = FILM_FACTOR * throat_radius

    if bubble_radius <= r_star:
        return 2.0 * bubble_radius

    x = bubble_radius / r_star
    factor = 1.82321196 - 3.09445091 * x + 2.26890731 * x * x
    result = 2.0 * factor * r_star

    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("bubble_length: invalid result")

    return result


def relative_bubble_length(bubble_radius: float, throat_radius: float) -> float:
    r_star = FILM_FACTOR * throat_radius
    x = bubble_length(bubble_radius, throat_radius) / (2.0 * r_star)

    if not math.isfinite(x) or x <= 0.0:
        raise ValueError("relative_bubble_length: invalid result")

    return x


def curvature_radius(bubble_radius: float, throat_radius: float) -> float:
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        raise ValueError("curvature_radius: invalid input")

    r_star = FILM_FACTOR * throat_radius
    if bubble_radius <= r_star:
        return bubble_radius

    x = relative_bubble_length(bubble_radius, throat_radius)
    result = (
        GENERIC_CURVATURE_COEFFICIENT * x**(-GENERIC_CURVATURE_EXPONENT)
        + GENERIC_CURVATURE_OFFSET
    ) * r_star

    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("curvature_radius: invalid result")

    return result


def phi(bubble_radius: float, throat_radius: float) -> float:
    x = relative_bubble_length(bubble_radius, throat_radius)
    span = PHI0 - PHI_INF

    exponent = (
        x * x / (24.0 * KG * span)
        + PHI_C4 * x**4
        + PHI_CP * x**PHI_P
    )

    result = PHI_INF + span * math.exp(-min(exponent, 700.0))

    if not math.isfinite(result) or result < PHI_INF or result > PHI0:
        raise ValueError("phi: invalid result")

    return result


def viscous_pressure(
    bubble_radius: float,
    throat_radius: float,
    gravity_along_throat: float,
    density_difference: float,
) -> float:
    if bubble_radius <= 0.0 or throat_radius <= 0.0 or density_difference < 0.0:
        raise ValueError("viscous_pressure: invalid input")

    if gravity_along_throat == 0.0 or density_difference == 0.0:
        return 0.0

    bubble_volume = (4.0 / 3.0) * math.pi * bubble_radius**3
    throat_area = 4.0 * throat_radius**2

    result = (
        phi(bubble_radius, throat_radius)
        * density_difference
        * gravity_along_throat
        * bubble_volume
        / throat_area
    )

    if not math.isfinite(result):
        raise ValueError("viscous_pressure: invalid result")

    return result


def total_viscous_pressure(
    bubble_radii: Iterable[float],
    throat_radius: float,
    gravity_along_throat: float,
    density_difference: float,
) -> float:
    return sum(
        viscous_pressure(
            bubble_radius=rb,
            throat_radius=throat_radius,
            gravity_along_throat=gravity_along_throat,
            density_difference=density_difference,
        )
        for rb in bubble_radii
    )


def advection_velocity(
    bubble_radius: float,
    throat_radius: float,
    water_velocity: float,
) -> float:
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        raise ValueError("advection_velocity: invalid input")

    return phi(bubble_radius, throat_radius) * water_velocity


def excess_length(bubble_radius: float, throat_radius: float) -> float:
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        raise ValueError("excess_length: invalid input")

    r = throat_radius
    r_star = FILM_FACTOR * r
    throat_area = 4.0 * r * r
    x = relative_bubble_length(bubble_radius, throat_radius)

    def spherical_excess_length(rb: float) -> float:
        gap = r - rb

        if gap <= 0.0:
            raise ValueError("excess_length: non-positive spherical gap")

        volume = (4.0 / 3.0) * math.pi * rb**3

        return (
            C1
            * volume
            / throat_area
            * (1.0 + C2 * rb / gap)
        )

    spherical_excess_at_transition = spherical_excess_length(r_star)
    kappa_c = 1.0 / (
        1.0 + spherical_excess_at_transition / (2.0 * r_star)
    )

    if x <= 1.0:
        result = spherical_excess_length(bubble_radius)
    else:
        exponent = -(x - 1.0) / LAMBDA
        exponent_clamped = max(-50.0, min(50.0, exponent))
        cap_length = L_INF + (1.0 - L_INF) * math.exp(exponent_clamped)
        w = max(0.0, min(1.0, cap_length / max(x, _EPS)))

        result = (
            2.0
            * x
            * r_star
            * (
                w / kappa_c
                + (1.0 - w) / C3
                - 1.0
            )
        )

    if not math.isfinite(result) or result < 0.0:
        raise ValueError("excess_length: invalid result")

    return result


def conductance_ratio(
    bubble_radius: float,
    throat_radius: float,
    throat_length: float,
) -> float:
    if throat_length <= 0.0:
        raise ValueError("conductance_ratio: invalid throat length")

    E = excess_length(bubble_radius, throat_radius)
    result = throat_length / (throat_length + E)

    if not math.isfinite(result) or result <= 0.0 or result > 1.0:
        raise ValueError("conductance_ratio: invalid result")

    return result


def combined_conductance_ratio(
    bubble_radii: Iterable[float],
    throat_radius: float,
    throat_length: float,
) -> float:
    if throat_length <= 0.0:
        raise ValueError("combined_conductance_ratio: invalid throat length")

    total_E = sum(excess_length(rb, throat_radius) for rb in bubble_radii)
    result = throat_length / (throat_length + total_E)

    if not math.isfinite(result) or result <= 0.0 or result > 1.0:
        raise ValueError("combined_conductance_ratio: invalid result")

    return result


def buoyancy_velocity(
    bubble_radius: float,
    throat_radius: float,
    g: float,
    density_difference: float,
    liquid_viscosity: float,
    gas_viscosity: float | None = None,
) -> float:
    del gas_viscosity

    if bubble_radius <= 0.0 or throat_radius <= 0.0 or liquid_viscosity <= 0.0:
        raise ValueError("buoyancy_velocity: invalid input")

    x = relative_bubble_length(bubble_radius, throat_radius)
    lambda_value = FILM_FACTOR * x / EQUIVALENT_RADIUS
    wall = 1.0 + WALL_LINEAR * lambda_value + WALL_QUADRATIC * lambda_value**2

    if x <= FILM_FACTOR:
        bubble_area = math.pi * x**2
        wetting_area = 4.0 - bubble_area
    else:
        curvature_ratio = curvature_radius(bubble_radius, throat_radius) / (
            FILM_FACTOR * throat_radius
        )
        corner_area = 4.0 * (1.0 - math.pi / 4.0) * curvature_ratio**2
        bubble_area = 4.0 - FILM_AREA - corner_area
        wetting_area = FILM_AREA + corner_area

    if (
        not math.isfinite(bubble_area)
        or not math.isfinite(wetting_area)
        or bubble_area <= 0.0
        or wetting_area <= 0.0
    ):
        raise ValueError("buoyancy_velocity: invalid cross-sectional areas")

    bypass = (
        BYPASS_COEFFICIENT
        * (bubble_area / wetting_area) ** BYPASS_AREA_EXPONENT
        * (2.0 * x) ** BYPASS_LENGTH_EXPONENT
    )
    factor = 1.0 / (wall + bypass)

    stokes_velocity = (
        (2.0 / 9.0)
        * bubble_radius**2
        * g
        * density_difference
        / liquid_viscosity
    )

    result = factor * stokes_velocity

    if not math.isfinite(result):
        raise ValueError("buoyancy_velocity: invalid result")

    return result
