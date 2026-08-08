#!/usr/bin/env python3
"""Estimate capillary, Weber, and Bond numbers for a bubble in a pore.

The script computes the estimates twice:
1. using a Stokes-like bubble velocity,
2. using a Hadamard-Rybczynski bubble velocity.

Usage:
    python3 dimensionless_numbers.py <pore_size_m> <gravity_m_s2>
"""

import math
import sys
import numpy as np


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage:")
        print("python3 dimensionless_numbers.py <pore_size_m> <gravity_m_s2>")
        print("")
        print("Examples:")
        print("  python3 dimensionless_numbers.py 2.5e-5 9.81")
        sys.exit(1)

    pore_size = float(sys.argv[1])
    g = float(sys.argv[2]) * 9.81  # Convert to m/s^2 if input is in g's

    # Material properties (from the supplied table)
    T = 333.0
    theta = math.radians(40.0)
    rho_w = 983.19
    rho_n = 1.156
    mu_w = 4.656e-4
    mu_n = 2.253e-5
    sigma = 0.0662

    if pore_size <= 0.0:
        raise ValueError("pore_size_m must be positive")
    if g <= 0.0:
        raise ValueError("gravity_m_s2 must be positive")

    # Detachment radius from the supplied relation
    r_c = 0.1e-6
    Rb = (3.0 * r_c * sigma / (2.0 * g * (rho_w - rho_n))) ** (1.0 / 3.0)

    # Characteristic velocity estimates
    def stokes_velocity(Rb, g):
        return (2.0 / 9.0) * (rho_w - rho_n) * g * (Rb * Rb) / mu_w

    def hadamard_rybczynski_velocity(Rb, g):
        ratio = (mu_w + mu_n) / (2.0 * mu_w + 3.0 * mu_n)
        return (2.0 / 3.0) * (Rb * Rb * g * (rho_w - rho_n) / mu_w) * ratio

    U_stokes = stokes_velocity(Rb, g)
    U_hr = hadamard_rybczynski_velocity(Rb, g)

    # Dimensionless groups
    def capillary_number(U):
        return mu_w * U / sigma

    def weber_number(U, characteristic_length):
        return rho_w * U * U * characteristic_length / sigma

    def bond_number(characteristic_length):
        return (rho_w - rho_n) * g * characteristic_length * characteristic_length / sigma

    Bo_bubble = bond_number(Rb)
    Bo_pore = bond_number(pore_size)

    print("")
    print("=== Dimensionless numbers for bubble motion ===")
    print(f"Bubble radius           : {Rb:.6e} m")
    print(f"Contact radius          : {r_c:.6e} m")
    print(f"Pore size               : {pore_size:.6e} m")
    print(f"Gravity                 : {g:.6e} m/s^2")
    print(f"Temperature             : {T:.6f} K")
    print(f"Contact angle           : {math.degrees(theta):.2f} deg")
    print("")
    print("Characteristic velocities")
    print(f"  Stokes velocity       : {U_stokes:.6e} m/s")
    print(f"  Hadamard-Rybczynski   : {U_hr:.6e} m/s")
    print("")
    print("Bond number")
    print(f"  Bo (bubble radius) = {Bo_bubble:.6e}")
    print(f"  Bo (pore size)     = {Bo_pore:.6e}")
    print("")
    print("Using Stokes velocity")
    print(f"  Ca = {capillary_number(U_stokes):.6e}")
    print(f"  We (bubble radius) = {weber_number(U_stokes, Rb):.6e}")
    print(f"  We (pore size)     = {weber_number(U_stokes, pore_size):.6e}")
    print("rd/Rh (Magnini 2020) = ", 0.7+0.5*np.exp(-2.25*capillary_number(U_stokes)**(0.445)))
    print("")
    print("Using Hadamard-Rybczynski velocity")
    print(f"  Ca = {capillary_number(U_hr):.6e}")
    print(f"  We (bubble radius) = {weber_number(U_hr, Rb):.6e}")
    print(f"  We (pore size)     = {weber_number(U_hr, pore_size):.6e}")
    print("rd/Rh (Magnini 2020) = ", 0.7+0.5*np.exp(-2.25*capillary_number(U_hr)**(0.445)))


if __name__ == "__main__":
    main()
