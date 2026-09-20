#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Evaluate the fitted bubble-velocity closure for one throat.

The command-line inputs define the throat and bubble geometry, gravity, and
pressure difference. The script reports the liquid velocity and the separate
advection, buoyancy, and total bubble-velocity contributions.
"""

import math
import sys

# Model selection: True = no slip, False = free slip
USE_NO_SLIP = True

XCUT = 0.99

if len(sys.argv) != 6:
    print("Usage:")
    print("python3 velocity_check.py Lt Rt Rb G dP")
    print("")
    print("Lt  = throat length [m]")
    print("Rt  = throat radius [m]")
    print("Rb  = bubble radius [m]")
    print("G   = gravity acceleration [m/s^2]")
    print("dP  = pressure difference [Pa]")
    sys.exit(1)

Lt = float(sys.argv[1])
Rt = float(sys.argv[2])
Rb = float(sys.argv[3])
G = float(sys.argv[4])
dP = float(sys.argv[5])

muL = 4.656e-4
muG = 2.253e-5
rhoL = 983.19
rhoG = 1.156
drho = rhoL - rhoG

if Lt <= 0.0 or Rt <= 0.0 or Rb <= 0.0:
    raise ValueError("Lt, Rt, and Rb must be positive.")

def bubble_length(Rb, Rt):
    if Rb < 0.99*Rt:
        return 2.0*Rb
    x = Rb/Rt
    factor = 1.72997102 - 2.9692941*x + 2.24028309*x*x
    length = 2.0*factor*Rt
    if length <= 0.0:
        raise ValueError("Calculated bubble length is zero or negative.")
    return length

def relative_bubble_length(Rb, Rt):
    return 0.5*bubble_length(Rb, Rt)/Rt

def advection_factor_free_slip(x):
    xxc = x/XCUT
    if x < XCUT:
        y0, A, p, q = 2.07917, 0.1756, 4.8053, 2.9126
        return y0/(1.0 + A*xxc**p)**q
    y_cut, alpha, lam, n = 1.2977, 0.8346, 0.2357, 0.5907
    shifted = (xxc - 1.0)/lam
    return y_cut*(alpha + (1.0 - alpha)*math.exp(-(shifted**n)))

def advection_factor_no_slip(x):
    xxc = x/XCUT
    if x < XCUT:
        y_cut, delta_y, p = 1.1507, 0.9372, 1.6378
        return y_cut + delta_y*(1.0 - xxc**p)
    y_cut, alpha, lam, n = 1.1507, 0.8985, 0.01651, 0.6620
    shifted = (xxc - 1.0)/lam
    return y_cut*(alpha + (1.0 - alpha)*math.exp(-(shifted**n)))

def buoyancy_factor_free_slip(x):
    xxc = x/XCUT
    if x < XCUT:
        return 0.9212*math.exp(-0.6404*xxc - 3.5434*xxc**3)
    base = 1.0 + 5.9714*(xxc - 1.0)
    if base <= 0.0:
        raise ValueError("Invalid free-slip buoyancy power-law base.")
    return 0.01403/base**1.4731

def buoyancy_factor_no_slip(x):
    xxc = x/XCUT
    if x < XCUT:
        return 0.9798*math.exp(-2.2296*xxc - 2.7798*xxc**3)
    base = 1.0 + 5.9207*(xxc - 1.0)
    if base <= 0.0:
        raise ValueError("Invalid no-slip buoyancy power-law base.")
    return 0.006539/base**1.4865

def advection_velocity(Rb, Rt, water_velocity, no_slip):
    x = relative_bubble_length(Rb, Rt)
    factor = advection_factor_no_slip(x) if no_slip else advection_factor_free_slip(x)
    return factor*water_velocity

def buoyancy_velocity(Rb, Rt, gravity, no_slip):
    x = relative_bubble_length(Rb, Rt)
    if no_slip:
        reference_velocity = (2.0/9.0)*(Rb*Rb*gravity*drho/muL)
        return buoyancy_factor_no_slip(x)*reference_velocity
    viscosity_ratio = (muL + muG)/(2.0*muL + 3.0*muG)
    reference_velocity = (2.0/3.0)*(Rb*Rb*gravity*drho/muL)*viscosity_ratio
    return buoyancy_factor_free_slip(x)*reference_velocity

def throat_conductance(Rt, Lt):
    area = (2.0*Rt)**2
    return (0.5623/16.0)*(area*area/(muL*Lt))

At = (2.0*Rt)**2
gij = throat_conductance(Rt, Lt)
uW = gij*dP/At
x = relative_bubble_length(Rb, Rt)
uAdv = advection_velocity(Rb, Rt, uW, USE_NO_SLIP)
uBuoy = buoyancy_velocity(Rb, Rt, G, USE_NO_SLIP)
uTot = uAdv + uBuoy
model_name = "NoSlip" if USE_NO_SLIP else "FreeSlip"

if USE_NO_SLIP:
    reference_buoyancy_velocity = (2.0/9.0)*(Rb*Rb*G*drho/muL)
else:
    viscosity_ratio = (muL + muG)/(2.0*muL + 3.0*muG)
    reference_buoyancy_velocity = (2.0/3.0)*(Rb*Rb*G*drho/muL)*viscosity_ratio

print("")
print("=== Bubble velocity model ===")
print(f"Slip condition          : {model_name}")
print(f"Throat length           : {Lt:.6e} m")
print(f"Throat radius           : {Rt:.6e} m")
print(f"Bubble radius           : {Rb:.6e} m")
print(f"Relative bubble length  : {x:.6e}")
print(f"Gravity                 : {G:.6e} m/s^2")
print(f"Pressure drop           : {dP:.6e} Pa")
print("")
print(f"Throat conductance gij  : {gij:.6e} m^3/(Pa s)")
print(f"Water velocity uW       : {uW:.6e} m/s")
print(f"Reference buoyancy vel. : {reference_buoyancy_velocity:.6e} m/s")
print("")
print(f"Advection velocity      : {uAdv:.6e} m/s")
print(f"Buoyancy velocity       : {uBuoy:.6e} m/s")
print(f"Total velocity          : {uTot:.6e} m/s")
