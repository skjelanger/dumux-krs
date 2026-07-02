# velocity_check.py

import math
import sys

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

# command line inputs
Lt = float(sys.argv[1])
Rt = float(sys.argv[2])
Rb = float(sys.argv[3])
G  = float(sys.argv[4])
dP = float(sys.argv[5])

# fluid properties
muL = 4.656e-4
muG = 2.253e-5
rhoL = 983.19
rhoG = 1.156

def bubble_length(Rb, Rt):
    if Rb < 0.99 * Rt:
        return 2 * Rb

    x = Rb / Rt
    factor = 1.72997102 - 2.9692941*x + 2.24028309*x*x
    return 2 * factor * Rt

def advection_velocity(Rb, Rt, uW):
    x = 0.5 * bubble_length(Rb, Rt) / Rt

    if x < 0.99:
        fp = 2.0855755 - 0.8032235 * (x / 0.99)**4
    else:
        fp = 1.0938771 + 0.16232781 * x**(-4.22428503)

    return fp * uW

def buoyancy_velocity(Rb, Rt, uHR):
    x = 0.5 * bubble_length(Rb, Rt) / Rt

    if x < 0.99:
        fg = 1.33324993 - 2.47410188*x + 1.15133038*x*x
    else:
        fg = (1 + 77.81412203*((x/0.81892343)-1))**(-1.51221057)

    return fg * uHR

def throat_conductance(Rt, Lt):
    At = (2*Rt)*(2*Rt)
    return (0.5623/16.0) * (At*At / (muL * Lt))

# calculations
At = (2*Rt)*(2*Rt)
gij = throat_conductance(Rt, Lt)

uW = gij * dP / At

ratio = (muL + muG) / (2*muL + 3*muG)
uHR = (2.0/3.0) * (Rb*Rb * 9.81 * (rhoL-rhoG) / muL) * ratio

uAdv = advection_velocity(Rb, Rt, uW)
uBuoy = buoyancy_velocity(Rb, Rt, uHR) * G
uTot = uAdv + uBuoy

print("")
print("=== Bubble velocity model ===")
print(f"Throat length      : {Lt:.6e} m")
print(f"Throat radius      : {Rt:.6e} m")
print(f"Bubble radius      : {Rb:.6e} m")
print(f"Gravity            : {G:.6e} m/s^2")
print(f"Pressure drop      : {dP:.6e} Pa")
print("")
print(f"Throat conductance gij  : {gij:.6e} m/s")
print(f"Water velocity uW  : {uW:.6e} m/s")
print(f"HR velocity uHR    : {uHR*G:.6e} m/s")
print("")
print(f"Advection velocity : {uAdv:.6e} m/s")
print(f"Buoyancy velocity  : {uBuoy:.6e} m/s")
print(f"Total velocity     : {uTot:.6e} m/s")