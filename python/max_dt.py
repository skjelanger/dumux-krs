# timestep_check.py

import sys


def parse_bool(value):
    """Parse a command-line boolean."""
    value = value.lower()

    if value in ("true", "1", "yes", "y", "hr"):
        return True

    if value in ("false", "0", "no", "n", "stokes"):
        return False

    raise ValueError(
        "Velocity model must be true/false "
        "(true = Hadamard-Rybczynski, false = Stokes)."
    )


if len(sys.argv) != 4:
    print("Usage:")
    print("python3 timestep_check.py G Lmin use_HR")
    print("")
    print("G       = gravitational strength [m/s^2]")
    print("Lmin    = minimum throat length [m]")
    print("use_HR  = true for Hadamard-Rybczynski, false for Stokes")
    print("")
    print("Examples:")
    print("python3 timestep_check.py 9.81 1e-4 true")
    print("python3 timestep_check.py 9.81 1e-4 false")
    sys.exit(1)


# ============================================================
# Command-line inputs
# ============================================================

G = float(sys.argv[1])
Lmin = float(sys.argv[2])
use_HR = parse_bool(sys.argv[3])


# ============================================================
# Fluid properties
# ============================================================

muL = 4.656e-4
muG = 2.253e-5

rhoL = 983.19
rhoG = 1.156

sigma = 0.0662

density_difference = rhoL - rhoG


# ============================================================
# Contact radius
# ============================================================

contact_radius = 100e-9


# ============================================================
# Input checks
# ============================================================

if G <= 0.0:
    raise ValueError(
        "G must be positive to calculate detachment radius."
    )

if Lmin <= 0.0:
    raise ValueError(
        "Lmin must be positive."
    )


# ============================================================
# Detachment radius
# ============================================================

detachment_radius = (
    3.0 * contact_radius * sigma
    / (2.0 * G * density_difference)
) ** (1.0 / 3.0)


# ============================================================
# Velocity models
# ============================================================

def stokes_velocity(Rb, G):
    return (
        (2.0 / 9.0)
        * Rb**2
        * G
        * density_difference
        / muL
    )


def hadamard_rybczynski_velocity(Rb, G):
    viscosity_factor = (
        (muL + muG)
        / (2.0 * muL + 3.0 * muG)
    )

    return (
        (2.0 / 3.0)
        * Rb**2
        * G
        * density_difference
        / muL
        * viscosity_factor
    )


# ============================================================
# Select velocity model
# ============================================================

if use_HR:
    velocity = hadamard_rybczynski_velocity(
        detachment_radius,
        G,
    )
    velocity_model = "Hadamard-Rybczynski"
else:
    velocity = stokes_velocity(
        detachment_radius,
        G,
    )
    velocity_model = "Stokes"


# ============================================================
# Maximum timestep
#
# Limit displacement to half the minimum throat length.
# ============================================================

max_dt = Lmin / (2.0 * velocity)


# ============================================================
# Output
# ============================================================

print("")
print("=== Maximum timestep estimate ===")
print(f"Velocity model          : {velocity_model}")
print(f"Gravity strength        : {G:.6e} m/s^2")
print(f"Minimum throat length   : {Lmin:.6e} m")
print(f"Contact radius          : {contact_radius:.6e} m")
print(f"Detachment radius       : {detachment_radius:.6e} m")
print(f"Bubble velocity         : {velocity:.6e} m/s")
print("")
print(f"Maximum timestep dt_max : {max_dt:.6e} s")