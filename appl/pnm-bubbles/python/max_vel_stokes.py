#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Calculate an unconfined Stokes velocity for a specified bubble.

The script also reports the force-balance detachment radius associated with
the supplied gravitational acceleration and the configured contact radius.
"""

import sys

if len(sys.argv) != 3:
    print("Usage:")
    print("python3 max_vel_stokes.py Rbub G")
    print("")
    print("Rbub  = Bubble radius [m]")
    print("G     = gravitational strength [m/s^2]")
    sys.exit(1)

# command line inputs
Rbub = float(sys.argv[1])
G = float(sys.argv[2])

# fluid properties
muL = 4.656e-4
rhoL = 983.19
rhoG = 1.156
sigma = 0.0662

# contact radius
contact_radius = 100e-9

if G <= 0.0:
    raise ValueError("G must be positive to calculate detachment radius.")

if Rbub<= 0.0:
    raise ValueError("Rbub must be positive.")

density_difference = rhoL - rhoG

# detachment radius
detachment_radius = (
    3.0 * contact_radius * sigma
    / (2.0 * G * density_difference)
) ** (1.0 / 3.0)

def stokes_velocity(Rb, G):
    return (
        (2.0 / 9.0)
        * Rb**2
        * G
        * density_difference
        / muL
    )


u_stokes = stokes_velocity(Rbub, G)

print("")
print(f"Gravity strength        : {G:.6e} m/s^2")
print(f"Detachment radius       : {detachment_radius:.6e} m")
print(f"Bubble radius           : {Rbub:.6e} m")
print(f"Stokes velocity         : {u_stokes:.6e} m/s")
