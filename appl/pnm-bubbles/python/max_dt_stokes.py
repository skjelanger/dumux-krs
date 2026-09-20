#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Estimate a conservative PNM time-step limit from a Stokes velocity.

The limit keeps the estimated bubble displacement below half the shortest
throat length. The detachment radius can be supplied or calculated from the
gravity multiplier using the configured capillary force balance.
"""

import sys


if len(sys.argv) not in (3, 4):
    print("Usage:")
    print("python3 max_dt_stokes.py G Lmin [Rd]")
    print("")
    print("G     = gravity multiplier [-]")
    print("Lmin  = minimum throat length [m]")
    print("Rd    = optional fixed detachment radius [m]")
    print("        If omitted, Rd is calculated from G.")
    sys.exit(1)


# ---------------------------------------------------------------------
# Command-line inputs
# ---------------------------------------------------------------------

G = float(sys.argv[1])
Lmin = float(sys.argv[2])

# Optional detachment radius
Rd = float(sys.argv[3]) if len(sys.argv) == 4 else None

gravity_acceleration = 9.81 * G


# ---------------------------------------------------------------------
# Fluid properties
# ---------------------------------------------------------------------

muL = 4.656e-4
rhoL = 983.19
rhoG = 1.156
sigma = 0.0662

contact_radius = 100e-9

density_difference = rhoL - rhoG


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

if G <= 0.0:
    raise ValueError(
        "G must be positive."
    )

if Lmin <= 0.0:
    raise ValueError(
        "Lmin must be positive."
    )

if Rd is not None and Rd <= 0.0:
    raise ValueError(
        "Rd must be positive when provided."
    )


# ---------------------------------------------------------------------
# Detachment radius
# ---------------------------------------------------------------------

if Rd is not None:
    detachment_radius = Rd
    detachment_radius_source = "fixed input"

else:
    detachment_radius = (
        3.0
        * contact_radius
        * sigma
        / (
            2.0
            * gravity_acceleration
            * density_difference
        )
    ) ** (1.0 / 3.0)

    detachment_radius_source = "calculated from G"


# ---------------------------------------------------------------------
# Stokes velocity
# ---------------------------------------------------------------------

def stokes_velocity(Rb, gravity_acceleration):
    return (
        (2.0 / 9.0)
        * Rb**2
        * gravity_acceleration
        * density_difference
        / muL
    )


u_stokes = stokes_velocity(
    detachment_radius,
    gravity_acceleration,
)


# ---------------------------------------------------------------------
# Maximum timestep
#
# Limit displacement to half the minimum throat length.
# ---------------------------------------------------------------------

max_dt = Lmin / (2.0 * u_stokes)


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------

print("")
print("=== Maximum timestep estimate ===")
print(f"Gravity multiplier       : {G:.6e} G")
print(f"Gravity acceleration     : {gravity_acceleration:.6e} m/s^2")
print(f"Minimum throat length    : {Lmin:.6e} m")
print(f"Contact radius           : {contact_radius:.6e} m")
print(f"Detachment radius        : {detachment_radius:.6e} m")
print(f"Detachment radius source : {detachment_radius_source}")
print(f"Stokes velocity          : {u_stokes:.6e} m/s")
print("")
print(f"Maximum timestep dt_max  : {max_dt:.6e} s")
