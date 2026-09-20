#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Evaluate bubble-induced viscous pressure loss and conductance reduction.

For one throat, bubble radius, and bubble velocity, the script calculates the
fitted bubble length, curvature radius, viscous pressure drop, and normalized
throat conductance.
"""

import math
import sys

if len(sys.argv) != 5:
    print("Usage:")
    print("python3 viscous_check.py Lt Rt Rb Ub")
    print("")
    print("Lt  = throat length [m]")
    print("Rt  = throat radius [m]")
    print("Rb  = bubble radius [m]")
    print("Ub  = bubble velocity [m/s]")
    sys.exit(1)

Lt = float(sys.argv[1])
Rt = float(sys.argv[2])
Rb = float(sys.argv[3])
Ub = float(sys.argv[4])
muL = 4.656e-4

def bubble_length(Rb, Rt):
    if Rb <= 0.0 or Rt <= 0.0:
        raise ValueError("Rb and Rt must be positive")

    if Rb < 0.99 * Rt:
        return 2.0 * Rb

    x = Rb / Rt
    factor = 1.72997102 - 2.9692941*x + 2.24028309*x*x
    return 2.0 * factor * Rt

def curvature_radius(Rb, Rt):
    if Rb <= 0.0 or Rt <= 0.0:
        raise ValueError("Rb and Rt must be positive")

    if Rb < 0.99 * Rt:
        return Rb

    Lb = bubble_length(Rb, Rt)
    LbRt = 0.5 * Lb / Rt
    factor = 0.4718388 * LbRt**(-3.48675645) + 0.49909267
    return factor * Rt

def viscous_pressure(Rb, Rt, Ub, muL):
    if Rb <= 0.0 or Rt <= 0.0 or muL <= 0.0:
        raise ValueError("Rb, Rt, and muL must be positive")

    if Ub == 0.0:
        return 0.0

    Lb = bubble_length(Rb, Rt)
    Rc = curvature_radius(Rb, Rt)
    x = 0.5 * Lb / Rt

    if x < 0.99:
        pv = math.exp(-3.32256329 + 11.28931526*x - 9.71273253*x*x + 6.93893575*x*x*x)
    else:
        pv = -137.81638742 + 307.88220629*x

    scale = 1.0 / (Rc*Rc / (Lb * Ub * muL))
    return pv * scale

def conductance_ratio(Rb, Rt, Lt):
    if Rb <= 0.0 or Rt <= 0.0 or Lt <= 0.0:
        raise ValueError("Rb, Rt, and Lt must be positive")

    Lb = bubble_length(Rb, Rt)
    Rc = curvature_radius(Rb, Rt)
    x = 0.5 * Lb / Rt

    if x <= 0.96:
        return 1.0

    base = 1.0 + 19.01622677 * ((x / 0.90059522) - 1.0)
    fc = 0.03955165 + base**(-0.92475311)

    curvature_scale = (Rc / (0.5 * Lb))**(-1.0)
    aspect_scale = (Rt / Lt)**(-1.0 / 3.0)

    return curvature_scale * aspect_scale * fc

Lb = bubble_length(Rb, Rt)
Rc = curvature_radius(Rb, Rt)
x = 0.5 * Lb / Rt

dp_visc = viscous_pressure(Rb, Rt, Ub, muL)
g_ratio = conductance_ratio(Rb, Rt, Lt)

print("")
print("=== Bubble viscous pressure / conductance check ===")
print(f"Throat radius          : {Rt:.6e} m")
print(f"Bubble radius          : {Rb:.6e} m")
print(f"Bubble velocity        : {Ub:.6e} m/s")
print(f"Throat length          : {Lt:.6e} m")
print(f"Liquid viscosity       : {muL:.6e} Pa s")
print("")
print(f"Bubble length          : {Lb:.6e} m")
print(f"Curvature radius       : {Rc:.6e} m")
print(f"x = 0.5*Lb/Rt          : {x:.6e}")
print("")
print(f"Viscous pressure drop  : {dp_visc:.6e} Pa")
print(f"Conductance ratio      : {g_ratio:.6e}")
print(f"Transmissibility factor: {g_ratio:.6e}")
