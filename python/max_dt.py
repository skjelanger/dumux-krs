# timestep_check.py

import sys

if len(sys.argv) != 3:
    print("Usage:")
    print("python3 timestep_check.py G Lmin")
    print("")
    print("Lmin  = minimum throat length [m]")
    print("G     = gravitational strength [m/s^2]")
    sys.exit(1)

# command line inputs
Lmin = float(sys.argv[1])
G = float(sys.argv[2])

# fluid properties
muL = 4.656e-4
muG = 2.253e-5
rhoL = 983.19
rhoG = 1.156
sigma = 0.0662

# contact radius
contact_radius = 100e-9

if G <= 0.0:
    raise ValueError("G must be positive to calculate detachment radius.")

if Lmin <= 0.0:
    raise ValueError("Lmin must be positive.")

# detachment radius
detachment_radius = (
    3.0 * contact_radius * sigma
    / (2.0 * G * (rhoL - rhoG))
) ** (1.0 / 3.0)

def hadamard_rybczynski_velocity(Rb, G):
    ratio = (muL + muG) / (2.0 * muL + 3.0 * muG)
    return (2.0 / 3.0) * (Rb * Rb * G * (rhoL - rhoG) / muL) * ratio

uHR = hadamard_rybczynski_velocity(detachment_radius, G)

# maximum time-step size: distance / velocity
max_dt = Lmin / (2*uHR)

print("")
print("=== Maximum timestep estimate ===")
print(f"Gravity strength        : {G:.6e} m/s^2")
print(f"Minimum throat length   : {Lmin:.6e} m")
print(f"Contact radius          : {contact_radius:.6e} m")
print(f"Detachment radius       : {detachment_radius:.6e} m")
print(f"HR velocity             : {uHR:.6e} m/s")
print("")
print(f"Maximum timestep dt_max : {max_dt:.6e} s")