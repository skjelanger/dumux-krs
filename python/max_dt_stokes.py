# timestep_check.py

import sys

if len(sys.argv) != 3:
    print("Usage:")
    print("python3 timestep_check.py G Lmin")
    print("")
    print("G     = gravitational strength [m/s^2]")
    print("Lmin  = minimum throat length [m]")
    sys.exit(1)

# command line inputs
G = float(sys.argv[1])
Lmin = float(sys.argv[2])

gravity_acceleration = 9.81 * G

# fluid properties
muL = 4.656e-4
rhoL = 983.19
rhoG = 1.156
sigma = 0.0662

# contact radius
contact_radius = 100e-9

if G <= 0.0:
    raise ValueError(
        "G must be positive to calculate detachment radius."
    )

if Lmin <= 0.0:
    raise ValueError(
        "Lmin must be positive."
    )

density_difference = rhoL - rhoG

detachment_radius = (
    3.0 * contact_radius * sigma
    / (
        2.0
        * gravity_acceleration
        * density_difference
    )
) ** (1.0 / 3.0)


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

max_dt = Lmin / (2.0 * u_stokes)


u_stokes = stokes_velocity(
    detachment_radius,
    gravity_acceleration,
)

# Maximum timestep:
# limit displacement to half the minimum throat length.
max_dt = Lmin / (2.0 * u_stokes)


print("")
print("=== Maximum timestep estimate ===")
print(f"Gravity multiplier      : {G:.6e} G")
print(f"Gravity acceleration    : {gravity_acceleration:.6e} m/s^2")
print(f"Minimum throat length   : {Lmin:.6e} m")
print(f"Contact radius          : {contact_radius:.6e} m")
print(f"Detachment radius       : {detachment_radius:.6e} m")
print(f"Stokes velocity         : {u_stokes:.6e} m/s")
print("")
print(f"Maximum timestep dt_max : {max_dt:.6e} s")