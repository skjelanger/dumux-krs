#!/usr/bin/env python3
"""
Estimate the long-bubble corner velocity ratio k from reciprocal
pressure/advection and gravity/buoyancy datasets.

Definitions
-----------
Phi = U_b A / Q_w                                  (pressure/advection)
Phi = |p_b| A / (Delta_rho * G * g * V_b)         (gravity/buoyancy)

For a long confined bubble, with wetting-area fraction alpha = A_w/A,

    Phi = 1 / [(1-alpha) + k alpha]

so each observation gives

    k = [1/Phi - (1-alpha)] / alpha.

The script:
  * reads pressure-dataP20.csv and gravity-data-G20.csv by default;
  * keeps only sufficiently long bubbles (default x >= 2);
  * removes bubbles too close to the throat ends (default clearance >= 0.5 r_t);
  * estimates k separately from pressure and gravity data;
  * reports a combined reciprocal estimate;
  * reports the pressure-vs-gravity reciprocity mismatch;
  * writes all retained rowwise estimates to corner_k_estimates.csv;
  * saves a diagnostic plot to corner_k_estimate.png.

IMPORTANT:
The supplied *_quart datasets store one-quarter of the bubble volume.
Therefore VOLUME_FACTOR defaults to 4.0. Change it if your CSV is changed
to contain full bubble volume.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DENSITY_DIFFERENCE = 983.19 - 1.156  # kg/m^3
GRAVITY = 9.81                       # m/s^2
VOLUME_FACTOR = 4.0                  # quarter-domain CSV -> full bubble volume


def resolve_csv(path_string: str) -> Path:
    """Accept either 'file' or 'file.csv'."""
    path = Path(path_string)
    candidates = [path]
    if path.suffix.lower() != ".csv":
        candidates.append(Path(str(path) + ".csv"))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find CSV. Tried: {tried}")


def read_csv(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def f(row, name):
    return float(row[name])


def long_bubble_ok(x, clearance, alpha, phi, xmin, min_clearance):
    return (
        np.isfinite(x)
        and np.isfinite(clearance)
        and np.isfinite(alpha)
        and np.isfinite(phi)
        and x >= xmin
        and clearance >= min_clearance
        and 0.0 < alpha < 1.0
        and phi > 0.0
    )


def k_from_phi(phi, alpha):
    return (1.0 / phi - (1.0 - alpha)) / alpha


def pressure_observations(rows, xmin, min_clearance):
    observations = []

    for row in rows:
        try:
            mesh = row["mesh_quality"]
            x = f(row, "xvalues")
            radius = f(row, "bubble_radius_um")
            throat_radius = f(row, "throat_half_width_um")
            throat_length = f(row, "throat_length_um")
            bubble_length = f(row, "bubble_length_um")

            area_um2 = f(row, "throat_area_um2")
            wetting_area_um2 = f(row, "wetting_area_um2")
            bubble_velocity = f(row, "bubble_velocity")
            wetting_flux = f(row, "wetting_flux_m3s")

            area_m2 = area_um2 * 1e-12
            phi = abs(bubble_velocity) * area_m2 / abs(wetting_flux)
            alpha = wetting_area_um2 / area_um2

            # Mean free distance from one bubble end to one throat end,
            # normalized by throat half-width.
            clearance = (throat_length - bubble_length) / (2.0 * throat_radius)

            if not long_bubble_ok(
                x, clearance, alpha, phi, xmin, min_clearance
            ):
                continue

            observations.append(
                {
                    "dataset": "pressure",
                    "mesh_quality": mesh,
                    "bubble_radius_um": radius,
                    "x": x,
                    "clearance": clearance,
                    "phi": phi,
                    "alpha_w": alpha,
                    "k": k_from_phi(phi, alpha),
                }
            )
        except (KeyError, ValueError, ZeroDivisionError):
            continue

    return observations


def gravity_observations(
    rows, xmin, min_clearance, density_difference, gravity_acceleration,
    volume_factor
):
    observations = []

    for row in rows:
        try:
            mesh = row["mesh_quality"]
            x = f(row, "xvalues")
            radius = f(row, "bubble_radius_um")
            throat_radius = f(row, "throat_radius_um")
            throat_length = f(row, "throat_length_um")
            bubble_length = f(row, "bubble_length_um")

            gravity_multiplier = abs(f(row, "gravity"))
            pressure_correction = abs(f(row, "pressure_correction"))

            area_um2 = f(row, "throat_area_um2")
            wetting_area_um2 = f(row, "wetting_area_um2")

            # The supplied *_quart files contain one quarter of the bubble volume.
            bubble_volume_m3 = (
                volume_factor * f(row, "bubble_volume_um3") * 1e-18
            )
            area_m2 = area_um2 * 1e-12

            phi = (
                pressure_correction * area_m2
                / (
                    density_difference
                    * gravity_multiplier
                    * gravity_acceleration
                    * bubble_volume_m3
                )
            )

            alpha = wetting_area_um2 / area_um2
            clearance = (throat_length - bubble_length) / (2.0 * throat_radius)

            if not long_bubble_ok(
                x, clearance, alpha, phi, xmin, min_clearance
            ):
                continue

            observations.append(
                {
                    "dataset": "gravity",
                    "mesh_quality": mesh,
                    "bubble_radius_um": radius,
                    "x": x,
                    "clearance": clearance,
                    "phi": phi,
                    "alpha_w": alpha,
                    "k": k_from_phi(phi, alpha),
                }
            )
        except (KeyError, ValueError, ZeroDivisionError):
            continue

    return observations


def fit_constant_k(observations):
    """
    Least-squares fit of

        1/Phi - (1-alpha) = k alpha

    through the origin.

    This is preferable to simply averaging rowwise k because it fits the
    actual long-bubble flux-balance equation.
    """
    if not observations:
        return np.nan

    alpha = np.asarray([o["alpha_w"] for o in observations], dtype=float)
    z = np.asarray(
        [1.0 / o["phi"] - (1.0 - o["alpha_w"]) for o in observations],
        dtype=float,
    )

    denominator = np.dot(alpha, alpha)
    if denominator == 0.0:
        return np.nan

    return float(np.dot(alpha, z) / denominator)


def summarize(name, observations):
    if not observations:
        print(f"{name:12s}: no retained observations")
        return np.nan

    ks = np.asarray([o["k"] for o in observations])
    phis = np.asarray([o["phi"] for o in observations])
    fitted_k = fit_constant_k(observations)

    q25, median, q75 = np.percentile(ks, [25, 50, 75])

    print(
        f"{name:12s}: N={len(observations):2d}   "
        f"k_LS={fitted_k:.5f}   "
        f"k_median={median:.5f}   "
        f"IQR=[{q25:.5f}, {q75:.5f}]   "
        f"mean Phi={phis.mean():.5f}"
    )
    return fitted_k


def matched_reciprocity_report(pressure, gravity):
    """
    Match pressure and gravity rows by mesh and nominal bubble radius.
    Prints the discrepancy in Phi for matched long-bubble states.
    """
    p = {
        (o["mesh_quality"], round(o["bubble_radius_um"], 8)): o
        for o in pressure
    }
    g = {
        (o["mesh_quality"], round(o["bubble_radius_um"], 8)): o
        for o in gravity
    }

    keys = sorted(set(p) & set(g))
    if not keys:
        print("\nNo matched pressure/gravity long-bubble observations.")
        return

    mismatch = []
    print("\nMatched reciprocity check:")
    print(
        "  mesh_quality                     Rb[um]      x"
        "      Phi_P      Phi_G    (Phi_G/Phi_P-1)[%]"
    )
    for key in keys:
        po = p[key]
        go = g[key]
        err = 100.0 * (go["phi"] / po["phi"] - 1.0)
        mismatch.append(err)
        print(
            f"  {po['mesh_quality']:<32s}"
            f"{po['bubble_radius_um']:7.1f}"
            f"{po['x']:8.3f}"
            f"{po['phi']:11.5f}"
            f"{go['phi']:11.5f}"
            f"{err:14.3f}"
        )

    mismatch = np.asarray(mismatch)
    print(
        f"  mean absolute reciprocity mismatch = "
        f"{np.mean(np.abs(mismatch)):.3f}%"
    )


def sensitivity_report(all_pressure_rows, all_gravity_rows, args):
    thresholds = sorted(set([args.xmin, 2.2, 2.4, 2.6]))

    print("\nSensitivity to long-bubble cutoff x_min:")
    print("  x_min       N_P       k_P       N_G       k_G     k_combined")

    for xmin in thresholds:
        p = pressure_observations(
            all_pressure_rows, xmin, args.min_clearance
        )
        g = gravity_observations(
            all_gravity_rows,
            xmin,
            args.min_clearance,
            args.density_difference,
            args.g,
            args.volume_factor,
        )
        combined = p + g

        kp = fit_constant_k(p)
        kg = fit_constant_k(g)
        kc = fit_constant_k(combined)

        def show(v):
            return "   nan  " if not np.isfinite(v) else f"{v:9.5f}"

        print(
            f"  {xmin:4.2f}"
            f"{len(p):10d}{show(kp)}"
            f"{len(g):10d}{show(kg)}"
            f"{show(kc)}"
        )


def write_output(path, observations):
    fields = [
        "dataset",
        "mesh_quality",
        "bubble_radius_um",
        "x",
        "clearance",
        "phi",
        "alpha_w",
        "k",
    ]

    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(observations)


def plot_results(path, pressure, gravity, kp, kg, kc):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    if pressure:
        ax.scatter(
            [o["x"] for o in pressure],
            [o["k"] for o in pressure],
            marker="o",
            label="Pressure/advection",
        )
    if gravity:
        ax.scatter(
            [o["x"] for o in gravity],
            [o["k"] for o in gravity],
            marker="^",
            label="Gravity/buoyancy",
        )

    if np.isfinite(kp):
        ax.axhline(kp, linestyle="--", linewidth=1.2, label=f"Pressure fit: {kp:.3f}")
    if np.isfinite(kg):
        ax.axhline(kg, linestyle=":", linewidth=1.2, label=f"Gravity fit: {kg:.3f}")
    if np.isfinite(kc):
        ax.axhline(kc, linestyle="-.", linewidth=1.5, label=f"Combined fit: {kc:.3f}")

    ax.set_xlabel(r"Relative bubble length $x=l_b/(2r_t)$")
    ax.set_ylabel(r"Effective corner velocity ratio $k$")
    ax.grid(True, alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pressure",
        default=f"pressure-data-P20",
        help="Pressure/advection CSV ('.csv' may be omitted)",
    )
    parser.add_argument(
        "--gravity",
        default=f"gravity-data-G21",
        help="Gravity/buoyancy CSV ('.csv' may be omitted)",
    )
    parser.add_argument(
        "--xmin",
        type=float,
        default=2.0,
        help="Minimum relative bubble length x used for k estimation",
    )
    parser.add_argument(
        "--min-clearance",
        type=float,
        default=0.5,
        help=(
            "Minimum end clearance (L_t-L_b)/(2 r_t). "
            "Use 0 to disable this filter."
        ),
    )
    parser.add_argument(
        "--density-difference",
        type=float,
        default=DENSITY_DIFFERENCE,
    )
    parser.add_argument("--g", type=float, default=GRAVITY)
    parser.add_argument(
        "--volume-factor",
        type=float,
        default=VOLUME_FACTOR,
        help="Multiply bubble_volume_um3 by this factor; use 4 for quarter meshes",
    )
    parser.add_argument(
        "--output-csv",
        default="corner_k_estimates.csv",
    )
    parser.add_argument(
        "--output-plot",
        default="corner_k_estimate.png",
    )
    args = parser.parse_args()

    pressure_path = resolve_csv(args.pressure)
    gravity_path = resolve_csv(args.gravity)

    pressure_rows = read_csv(pressure_path)
    gravity_rows = read_csv(gravity_path)

    pressure = pressure_observations(
        pressure_rows, args.xmin, args.min_clearance
    )
    gravity = gravity_observations(
        gravity_rows,
        args.xmin,
        args.min_clearance,
        args.density_difference,
        args.g,
        args.volume_factor,
    )

    combined = pressure + gravity

    print(f"Pressure file : {pressure_path}")
    print(f"Gravity file  : {gravity_path}")
    print(f"x_min         : {args.xmin}")
    print(f"min clearance : {args.min_clearance}")
    print(f"volume factor : {args.volume_factor}")
    print()

    kp = summarize("pressure", pressure)
    kg = summarize("gravity", gravity)
    kc = summarize("combined", combined)

    if np.isfinite(kp) and np.isfinite(kg):
        print(
            "\nWARNING: pressure and gravity should approach the same Phi "
            "under exact reciprocity."
        )
        print(
            f"The fitted k values differ by {abs(kp-kg):.5f}. "
            "Do not interpret the combined k alone without checking this mismatch."
        )

    matched_reciprocity_report(pressure, gravity)
    sensitivity_report(pressure_rows, gravity_rows, args)

    write_output(args.output_csv, combined)
    plot_results(args.output_plot, pressure, gravity, kp, kg, kc)

    print(f"\nWrote rowwise estimates to: {args.output_csv}")
    print(f"Saved diagnostic plot to : {args.output_plot}")


if __name__ == "__main__":
    main()