#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Estimate bubble velocities and dimensionless flow numbers.

For a user-supplied gravity multiplier, the script evaluates the force-balance
detachment radius, the fitted advection and buoyancy closures, and the
resulting Reynolds, capillary, Bond, and Weber numbers.
"""

import math

# ============================================================
# MATERIAL PROPERTIES
# ============================================================

# Densities [kg/m^3]
rho_w = 983.19          # Water
rho_n = 1.156           # Oxygen
delta_rho = rho_w - rho_n

# Dynamic viscosities [Pa s]
mu_w = 4.656e-4         # Water
mu_n = 2.253e-5         # Oxygen

# Surface tension [N/m]
sigma_w = 0.0662

# Contact angle
theta_deg = 0.0
theta = math.radians(theta_deg)

# Standard gravitational acceleration [m/s^2]
g0 = 9.81

# ============================================================
# GEOMETRY
# ============================================================

# Typical throat inscribed radius [m]
r_ij = 70e-6            # 60 µm

# Typical throat length [m]
l_ij = 200e-6           # 200 µm

# Baseline liquid velocity in the throat [m/s]
u_w = 1e-3

# Constant bubble contact radius [m]
r_c = 0.1e-6            # 0.1 µm


# ============================================================
# CONSTANTS FROM THE NO-SLIP BUBBLE MODEL
# ============================================================

FILM_FACTOR = 0.99

BOHLIN_SQUARE = 2.10444
HAPPEL_SQUARE = 1.903266
EQUIVALENT_RADIUS = BOHLIN_SQUARE / HAPPEL_SQUARE

WALL_LINEAR = 2.10443
WALL_QUADRATIC = 4.42863

FILM_AREA = 4.0 - (2.0 * FILM_FACTOR) ** 2

GENERIC_CURVATURE_COEFFICIENT = 0.49104979
GENERIC_CURVATURE_EXPONENT = 3.5388862
GENERIC_CURVATURE_OFFSET = 0.50761251

BYPASS_COEFFICIENT = 8.0707931
BYPASS_AREA_EXPONENT = 1.3441785
BYPASS_LENGTH_EXPONENT = 1.9256598


# ============================================================
# BUBBLE GEOMETRY FUNCTIONS
# ============================================================

def bubble_length(bubble_radius: float, throat_radius: float) -> float:
    """Return the no-slip bubble length [m]."""

    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        raise ValueError("bubble_length: invalid input")

    r_star = FILM_FACTOR * throat_radius

    if bubble_radius <= r_star:
        return 2.0 * bubble_radius

    x = bubble_radius / r_star

    factor = 1.82321196 - 3.09445091 * x + 2.26890731 * x**2

    result = 2.0 * factor * r_star

    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("bubble_length: invalid result")

    return result


def relative_bubble_length(bubble_radius: float, throat_radius: float) -> float:
    """Return $l_b/(2r^*)$, where $r^*=0.99r_{ij}$."""

    r_star = FILM_FACTOR * throat_radius

    x = bubble_length(bubble_radius, throat_radius) / (2.0 * r_star)

    if not math.isfinite(x) or x <= 0.0:
        raise ValueError("relative_bubble_length: invalid result")

    return x


def curvature_radius(bubble_radius: float, throat_radius: float) -> float:
    """Return the no-slip bubble curvature radius [m]."""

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


def cross_section_areas(
    bubble_radius: float,
    throat_radius: float,
    relative_length: float,
) -> tuple[float, float]:
    """Return normalized bubble and wetting areas at the bubble mid-plane."""
    if relative_length <= FILM_FACTOR:
        bubble_area = math.pi * relative_length**2
        return bubble_area, 4.0 - bubble_area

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
        raise ValueError("cross_section_areas: invalid result")

    return bubble_area, wetting_area


def stokes_velocity(
    bubble_radius: float,
    acceleration: float,
    density_difference: float,
    liquid_viscosity: float,
) -> float:
    """Return the unconfined Stokes terminal velocity [m/s]."""
    return (
        (2.0 / 9.0)
        * bubble_radius**2
        * acceleration
        * density_difference
        / liquid_viscosity
    )


def phi(bubble_radius: float, throat_radius: float) -> float:
    """Return the no-slip advection coupling factor from the DuMuX closure."""
    x = relative_bubble_length(bubble_radius, throat_radius)
    span = 2.09626 - 1.045
    exponent = (
        x**2 / (24.0 * (0.5623 / 16.0) * span)
        + 0.484 * x**4
        + 0.508 * x**20.11
    )
    return 1.045 + span * math.exp(-min(exponent, 700.0))


def advection_velocity(
    bubble_radius: float,
    throat_radius: float,
    water_velocity: float,
) -> float:
    """Return the no-slip bubble advection velocity [m/s]."""
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        raise ValueError("advection_velocity: invalid input")

    return phi(bubble_radius, throat_radius) * water_velocity


def buoyancy_velocity(
    bubble_radius: float,
    throat_radius: float,
    g: float,
    density_difference: float,
    liquid_viscosity: float,
    gas_viscosity: float | None = None,
) -> float:
    """Return the confined no-slip bubble buoyancy velocity [m/s]."""

    del gas_viscosity

    if (
        bubble_radius <= 0.0
        or throat_radius <= 0.0
        or liquid_viscosity <= 0.0
    ):
        raise ValueError("buoyancy_velocity: invalid input")

    x = relative_bubble_length(bubble_radius, throat_radius)
    lambda_value = FILM_FACTOR * x / EQUIVALENT_RADIUS
    wall = 1.0 + WALL_LINEAR * lambda_value + WALL_QUADRATIC * lambda_value**2
    bubble_area, wetting_area = cross_section_areas(
        bubble_radius,
        throat_radius,
        x,
    )

    bypass = (
        BYPASS_COEFFICIENT
        * (bubble_area / wetting_area)
        ** BYPASS_AREA_EXPONENT
        * (2.0 * x)
        ** BYPASS_LENGTH_EXPONENT
    )

    factor = 1.0 / (wall + bypass)
    result = factor * stokes_velocity(
        bubble_radius,
        g,
        density_difference,
        liquid_viscosity,
    )

    if not math.isfinite(result):
        raise ValueError("buoyancy_velocity: invalid result")

    return result


# ============================================================
# DETACHMENT RADIUS
# ============================================================

def detachment_radius(gamma: float) -> float:
    """Return the force-balance detachment radius [m] at `gamma` G."""
    if gamma <= 0.0:
        raise ValueError("Gamma must be greater than zero.")

    acceleration = gamma * g0
    return (
        3.0 * r_c * sigma_w / (2.0 * acceleration * delta_rho)
    ) ** (1.0 / 3.0)


# ============================================================
# DIMENSIONLESS NUMBERS
# ============================================================

def dimensionless_numbers(gamma: float) -> dict[str, float]:
    """Calculate bubble size, velocity, and dimensionless groups at `gamma` G."""
    if gamma <= 0.0:
        raise ValueError("Gamma must be greater than zero.")

    a_eff = gamma * g0
    r_d = detachment_radius(gamma)
    r_b = (2.0 ** (1.0 / 3.0)) * r_d # bubble with twice the volume of the detachment bubble
    #r_b = r_d
    u_stokes = stokes_velocity(r_b, a_eff, delta_rho, mu_w)
    u_buoy = buoyancy_velocity(
        bubble_radius=r_b,
        throat_radius=r_ij,
        g=a_eff,
        density_difference=delta_rho,
        liquid_viscosity=mu_w,
        gas_viscosity=mu_n,
    )
    u_adv = advection_velocity(r_b, r_ij, u_w)
    u_b = u_adv + u_buoy


    Re = rho_w * u_b * r_ij / mu_w
    Ca = mu_w * u_b / sigma_w
    Bo = (
        delta_rho
        * a_eff
        * r_ij
        * r_ij
        / (sigma_w)
    )

    relative_length = relative_bubble_length(r_b, r_ij)

    return {
        "Gamma": gamma,
        "a_eff": a_eff,
        "r_d": r_d,
        "r_b": r_b,
        "relative_bubble_length": relative_length,
        "u_stokes": u_stokes,
        "u_adv": u_adv,
        "u_buoy": u_buoy,
        "u_b": u_b,
        "Re": Re,
        "Ca": Ca,
        "Bo": Bo,
    }


# ============================================================
# USER INPUT
# ============================================================

if __name__ == "__main__":
    gamma = float(input("Enter effective G-level Gamma: "))
    results = dimensionless_numbers(gamma)

    print("\n========================================")
    print("BUBBLE AND DIMENSIONLESS NUMBER RESULTS")
    print("========================================")

    print(f"Gamma                  =  {results['Gamma']:.4f} G")
    print(f"Baseline liquid velocity u_w =  {u_w:.4f} m/s")
    print(f"Effective acceleration =  {results['a_eff']:.4f} m/s²")

    print("\n--- Bubble size ---")
    print(f"Detachment radius r_d  =  {results['r_d'] * 1e6:.4f} µm")
    print(f"Bubble radius r_b      =  {results['r_b'] * 1e6:.4f} µm")
    print(f"r_b / r_ij             =  {results['r_b'] / r_ij:.4f}")
    print(f"Relative bubble length =  {results['relative_bubble_length']:.4f}")

    print("\n--- Bubble velocity ---")
    print(f"Pure Stokes velocity   =  {results['u_stokes']:.6e} m/s")
    print(f"Liquid velocity u_w    =  {u_w:.6e} m/s")
    print(f"Advection velocity     =  {results['u_adv']:.6e} m/s")
    print(f"Buoyancy velocity      =  {results['u_buoy']:.6e} m/s")
    print(f"Total bubble velocity  =  {results['u_b']:.6e} m/s")

    print("\n--- Dimensionless numbers ---")
    print(f"Re =  {results['Re']:.6e}")
    print(f"Ca =  {results['Ca']:.6e}")
    print(f"Bo =  {results['Bo']:.6e}")
    print(f"We =  {results['Re']*results['Ca']:.6e}")
