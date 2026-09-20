#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Check the gravity-driven capillary entry condition for one throat."""

import math
import sys


if len(sys.argv) != 5:
    print("Usage:")
    print("python3 entry_condition.py G Rd Rij Lij")
    print("")
    print("G    = gravity multiplier [-]")
    print("Rd   = bubble/detachment radius [m]")
    print("Rij  = throat radius [m]")
    print("Lij  = throat length [m]")
    sys.exit(1)


# ---------------------------------------------------------------------
# Command-line inputs
# ---------------------------------------------------------------------

G = float(sys.argv[1])
Rd = float(sys.argv[2])
Rij = float(sys.argv[3])
Lij = float(sys.argv[4])
gravity_acceleration = 9.81 * G


# ---------------------------------------------------------------------
# Fluid and wetting properties
# ---------------------------------------------------------------------

rhoL = 983.19
rhoG = 1.156
sigma = 0.0662
contact_angle = 0.8727

density_difference = rhoL - rhoG
contact_angle_factor = math.cos(contact_angle)


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

if G < 0.0:
    raise ValueError("G must be non-negative.")
if Rd <= 0.0:
    raise ValueError("Rd must be positive.")
if Rij <= 0.0:
    raise ValueError("Rij must be positive.")
if Lij <= 0.0:
    raise ValueError("Lij must be positive.")
if contact_angle_factor <= 0.0:
    raise ValueError("The contact angle must have a positive cosine.")


# ---------------------------------------------------------------------
# Entry condition with no imposed pressure difference (Delta p_ij = 0):
#
#   ((Delta rho * a_eff * Lij) * Rij)
#   ---------------------------------  >=  1 - Rij/Rd
#       2 sigma cos(theta)
# ---------------------------------------------------------------------

gravity_driving_pressure = density_difference * gravity_acceleration * Lij
requires_deformation = Rd > Rij

if requires_deformation:
    capillary_entry_pressure = (
        2.0
        * sigma
        * contact_angle_factor
        * (1.0 / Rij - 1.0 / Rd)
    )
else:
    capillary_entry_pressure = 0.0

entry_lhs = (
    gravity_driving_pressure
    * Rij
    / (2.0 * sigma * contact_angle_factor)
)
entry_rhs = 1.0 - Rij / Rd

pressure_condition_satisfied = (
    not requires_deformation
    or entry_lhs >= entry_rhs
)
pressure_margin = gravity_driving_pressure - capillary_entry_pressure

if requires_deformation and capillary_entry_pressure > 0.0:
    safety_factor = gravity_driving_pressure / capillary_entry_pressure
else:
    safety_factor = math.inf


# ---------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------

print("")
print("=== Bubble entry-condition check ===")
print(f"Gravity multiplier            : {G:.6e} G")
print(f"Gravity acceleration          : {gravity_acceleration:.6e} m/s^2")
print(f"Bubble/detachment radius Rd   : {Rd:.6e} m")
print(f"Throat radius Rij             : {Rij:.6e} m")
print(f"Throat length Lij             : {Lij:.6e} m")
print(f"Liquid density                : {rhoL:.6e} kg/m^3")
print(f"Gas density                   : {rhoG:.6e} kg/m^3")
print(f"Density difference            : {density_difference:.6e} kg/m^3")
print(f"Surface tension               : {sigma:.6e} N/m")
print(f"Contact angle                 : {contact_angle:.6e} rad")
print(f"cos(contact angle)            : {contact_angle_factor:.6e}")
print("")
print(f"Requires deformation          : {requires_deformation}")
print(f"Gravity driving pressure      : {gravity_driving_pressure:.6e} Pa")
print(f"Capillary entry pressure      : {capillary_entry_pressure:.6e} Pa")
print(f"Pressure margin               : {pressure_margin:.6e} Pa")
print(f"Dimensionless left side       : {entry_lhs:.6e}")
print(f"Dimensionless right side      : {entry_rhs:.6e}")

if math.isfinite(safety_factor):
    print(f"Driving/capillary ratio       : {safety_factor:.6e}")
else:
    print("Driving/capillary ratio       : not limiting")

print("")
if pressure_condition_satisfied:
    print("Entry pressure condition      : SATISFIED")
else:
    print("Entry pressure condition      : NOT SATISFIED")

print(
    "Velocity-direction condition : not evaluated "
    "(requires the local pressure/velocity solution)"
)
