import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
import csv

SCRIPT_DIR = Path(__file__).resolve().parent
#DATA_DIR = (SCRIPT_DIR / "../build-cmake/appl/bubble-velocity/sweep_runs").resolve()
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data/").resolve()

# parameters
muw = 4.656e-4          # liquid viscosity
mun = 2.253e-5          # gas viscosity
drho = 983.19 - 1.156   # density difference

def HR_velocity(R_um):
    """Hadamard–Rybczynski terminal velocity [m/s] as function of R in µm."""
    R_m = R_um * 1e-6
    factor = (muw + mun) / (2*muw + 3*mun)
    return ((2/3) * R_m**2 * 9.81 * drho / muw) * factor

# Create smooth curve for the model.
R_fitlin = np.linspace(1, 50, 400)
HR_fitlin = HR_velocity(R_fitlin)
phi_fit = 1.0 - np.pi * R_fitlin**2 / 100.0**2
bubble_velocity = 0.862075 * (phi_fit**3.268933) * HR_fitlin

def load_csv_points(gForce=None, drivingPressure=None, meshQuality=None, folder=None):
    r, vb, C, vw = [], [], [], []
    pTag = f"n{abs(drivingPressure)}" if drivingPressure < 0 else f"{drivingPressure}"
    csv_file = DATA_DIR / f"{meshQuality}_{gForce}G_{pTag}Pa" / f"result_{meshQuality}_{gForce}G_{pTag}Pa.csv"

    if folder:
        csv_file = DATA_DIR / f"{folder}" / f"result_{meshQuality}_{gForce}G_{pTag}Pa.csv"

    print("csv: ", csv_file)

    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("returncode") not in ("0", 0, None):
                continue

            gf = float(row["gForce"])
            dp = float(row["drivingPressure"])

            if (gForce is not None) and (abs(gf - gForce) > 1e-9):
                continue
            if (drivingPressure is not None) and (abs(dp - drivingPressure) > 1e-9):
                continue

            r.append(float(row["radius_um"]))
            try:
                vb.append(float(row["bubbleVelocity"]))
            except:
                vb.append(-float(row["wallVelocity"]))
            C.append(float(row["conductance"]))
            try:
                vw.append(float(row["waterVelocity"]))
            except:
                pass

    # sort by radius
    order = np.argsort(r)
    r = np.array(r)[order]
    vb = np.array(vb)[order]
    C = np.array(C)[order]
    try:
        vw = np.array(vw)[order]
    except:
        pass
    return r, vb, C, vw


# plot from .csv
#r_normal_200G_100Pa, v_normal_200G_100Pa, C_normal_200G_100Pa, _ = load_csv_points(gForce=200, drivingPressure=100, meshQuality="normal")
#r_normal_200G_n100Pa, v_normal_200G_n100Pa, C_normal_200G_n100Pa, _ = load_csv_points(gForce=200, drivingPressure=-100, meshQuality="normal")

#r_normal_quart_100G_n100Pa, vb_normal_quart_100G_n100Pa, C_normal_quart_100G_n100Pa, vw_normal_quart_100G_n100Pa = load_csv_points(gForce=100, drivingPressure=-100, meshQuality="normal")
#r_normal_quart_200G_n100Pa, vb_normal_quart_200G_n100Pa, C_normal_quart_200G_n100Pa, vw_normal_quart_200G_n100Pa = load_csv_points(gForce=200, drivingPressure=-100, meshQuality="normal")

r_coarse_quart_1G_n100Pa, vb_coarse_quart_1G_n100Pa, C_coarse_quart_1G_n100Pa, vw_coarse_quart_1G_n100Pa = load_csv_points(gForce=1, drivingPressure=-100, meshQuality="coarse_quart", folder="run_coarse_quart")
r_coarse_quart_100G_n100Pa, vb_coarse_quart_100G_n100Pa, C_coarse_quart_100G_n100Pa, vw_coarse_quart_100G_n100Pa = load_csv_points(gForce=100, drivingPressure=-100, meshQuality="coarse_quart", folder="run_coarse_quart")
r_coarse_quart_200G_n100Pa, vb_coarse_quart_200G_n100Pa, C_coarse_quart_200G_n100Pa, vw_coarse_quart_200G_n100Pa = load_csv_points(gForce=200, drivingPressure=-100, meshQuality="coarse_quart", folder="run_coarse_quart")

r_coarse_quart_1G_100Pa, vb_coarse_quart_1G_100Pa, C_coarse_quart_1G_100Pa, vw_coarse_quart_1G_100Pa = load_csv_points(gForce=1, drivingPressure=100, meshQuality="coarse_quart", folder="run_coarse_quart")
r_coarse_quart_100G_100Pa, vb_coarse_quart_100G_100Pa, C_coarse_quart_100G_100Pa, vw_coarse_quart_100G_100Pa = load_csv_points(gForce=100, drivingPressure=100, meshQuality="coarse_quart", folder="run_coarse_quart")
r_coarse_quart_200G_100Pa, vb_coarse_quart_200G_100Pa, C_coarse_quart_200G_100Pa, vw_coarse_quart_200G_100Pa = load_csv_points(gForce=200, drivingPressure=100, meshQuality="coarse_quart", folder="run_coarse_quart")


r_normal_quart_1G_n100Pa, vb_normal_quart_1G_n100Pa, C_normal_quart_1G_n100Pa, vw_normal_quart_1G_n100Pa = load_csv_points(gForce=1, drivingPressure=-100, meshQuality="normal_quart", folder="run_normal_quart")
r_normal_quart_100G_n100Pa, vb_normal_quart_100G_n100Pa, C_normal_quart_100G_n100Pa, vw_normal_quart_100G_n100Pa = load_csv_points(gForce=100, drivingPressure=-100, meshQuality="normal_quart", folder="run_normal_quart")
r_normal_quart_200G_n100Pa, vb_normal_quart_200G_n100Pa, C_normal_quart_200G_n100Pa, vw_normal_quart_200G_n100Pa = load_csv_points(gForce=200, drivingPressure=-100, meshQuality="normal_quart", folder="run_normal_quart")

r_normal_quart_1G_100Pa, vb_normal_quart_1G_100Pa, C_normal_quart_1G_100Pa, vw_normal_quart_1G_100Pa = load_csv_points(gForce=1, drivingPressure=100, meshQuality="normal_quart", folder="run_normal_quart")
r_normal_quart_100G_100Pa, vb_normal_quart_100G_100Pa, C_normal_quart_100G_100Pa, vw_normal_quart_100G_100Pa = load_csv_points(gForce=100, drivingPressure=100, meshQuality="normal_quart", folder="run_normal_quart")
r_normal_quart_200G_100Pa, vb_normal_quart_200G_100Pa, C_normal_quart_200G_100Pa, vw_normal_quart_200G_100Pa = load_csv_points(gForce=200, drivingPressure=100, meshQuality="normal_quart", folder="run_normal_quart")

r_coarse_1G_n100Pa, vb_coarse_1G_n100Pa, C_coarse_1G_n100Pa, vw_coarse_1G_n100Pa = load_csv_points(gForce=1, drivingPressure=-100, meshQuality="coarse", folder="run_coarse")
r_coarse_100G_n100Pa, vb_coarse_100G_n100Pa, C_coarse_100G_n100Pa, vw_coarse_100G_n100Pa = load_csv_points(gForce=100, drivingPressure=-100, meshQuality="coarse", folder="run_coarse")
r_coarse_200G_n100Pa, vb_coarse_200G_n100Pa, C_coarse_200G_n100Pa, vw_coarse_200G_n100Pa = load_csv_points(gForce=200, drivingPressure=-100, meshQuality="coarse", folder="run_coarse")

r_coarse_1G_100Pa, vb_coarse_1G_100Pa, C_coarse_1G_100Pa, vw_coarse_1G_100Pa = load_csv_points(gForce=1, drivingPressure=100, meshQuality="coarse", folder="run_coarse")
r_coarse_100G_100Pa, vb_coarse_100G_100Pa, C_coarse_100G_100Pa, vw_coarse_100G_100Pa = load_csv_points(gForce=100, drivingPressure=100, meshQuality="coarse", folder="run_coarse")
r_coarse_200G_100Pa, vb_coarse_200G_100Pa, C_coarse_200G_100Pa, vw_coarse_200G_100Pa = load_csv_points(gForce=200, drivingPressure=100, meshQuality="coarse", folder="run_coarse")


# ----------------------------
# Data 1G
# ----------------------------
r_1G = np.array([5, 10, 15, 
                20, 25, 
                30, 35, 37.5, 38, 39, 
                40, 42.5, 45, 47.5, 49], dtype=float)

# Final wall (bubble) velocities [m/s]
velocity_neg_1G = np.array([0.781142, 0.775711, 0.768701, 
                        0.762134, 0.753821, 
                        0.738233, 0.712091, 0.690954, 0.68546, 0.598989, 
                        0.543425, 0.494387, 0.479346, 0.483308, 0.471037], dtype=float)

velocity_pos_1G = np.array([-0.780797, -0.774468, -0.766171, 
                        -0.758093, -0.748256, 
                        -0.731264, -0.704055, -0.682589, -0.677037, -0.59169,
                        -0.537007, -0.488644, -0.473639, -0.47738, -0.465166], dtype=float)

# Throat transmissibility / conductance [m^3/(s·Pa)]
conductance_neg_1G = np.array([3.72049e-11, 3.71609e-11, 3.70805e-11, 
                            3.70145e-11, 3.70323e-11, 
                            3.71942e-11, 3.76370e-11, 3.78859e-11, 3.79121e-11, 3.60876e-11, 
                            3.54021e-11, 3.69563e-11, 3.93459e-11, 4.22857e-11, 4.27976e-11], dtype=float)

conductance_pos_1G = np.array([3.72042e-11, 3.71544e-11, 3.70580e-11, 
                            3.69609e-11, 3.69282e-11, 
                            3.70168e-11, 3.73649e-11, 3.7561e-11, 3.75759e-11, 3.57651e-11,
                            3.50867e-11, 3.66023e-11, 3.89323e-11, 4.1805e-11, 4.22939e-11], dtype=float)

# ----------------------------
# Data 100G
# ----------------------------
r_100G = np.array([2.5, 5, 10, 15, 
                20, 25, 27.5,
                30, 32.5, 35, 37.5, 38, 39, 
                40, 42.5, 45, 47.5, 49], dtype=float) # µm

# Final wall (bubble) velocities [m/s]
velocity_neg_100G = np.array([0.790059, 0.798245, 0.837237, 0.893953, 
                            0.962129, 1.02929, 1.05884,
                            1.08323, 1.10093, 1.10983, 1.10505, 1.10242, 0.960281,
                            0.861094, 0.77871, 0.761863, 0.776767, 0.761661], dtype=float)

velocity_pos_100G = np.array([-0.774277, -0.763695, -0.763695, -0.640919, 
                            -0.558098, -0.472704, -0.430254,
                            -0.386374, -0.347606, -0.306253, -0.268561, -0.260085, -0.230421,
                            -0.219258, -0.204344, -0.191164, -0.183948, -0.174504], dtype=float)

# Throat transmissibility / conductance [m^3/(s·Pa)]
conductance_neg_100G = np.array([3.72273e-11, 3.7239e-11, 3.74828e-11, 3.81951e-11, 
                                3.96686e-11, 4.21839e-11, 4.39195e-11,
                                4.59758e-11, 4.83937e-11, 5.11064e-11, 5.39703e-11, 5.45506e-11, 5.20555e-11,
                                5.10125e-11, 5.44797e-11, 5.98203e-11, 6.60817e-11, 6.77295e-11], dtype=float)

conductance_pos_100G = np.array([3.7223e-11, 3.71701e-11, 3.71701e-11, 3.59434e-11, 
                                3.43069e-11, 3.1775e-11, 3.01461e-11,
                                2.82379e-11, 2.62163e-11, 2.38933e-11, 2.14791e-11, 2.09379e-11, 1.97982e-11,
                                1.94724e-11, 1.90803e-11, 1.84609e-11, 1.80112e-11, 1.73587e-11], dtype=float)


# ----------------------------
# Data 200G
# ----------------------------
r_200G = np.array([2.5, 5, 10, 15, 
                    20, 25, 27.5,
                    30, 32.5, 35, 37.5, 38, 39, 
                    40, 42.5, 45, 47.5, 49], dtype=float) # µm

# Final wall (bubble) velocities [m/s]

velocity_neg_200G = np.array([0.797951, 0.815529, 0.899359, 1.02021, 
                            1.16402, 1.30762, 1.37322,
                            1.43164, 1.47758, 1.51165, 1.52327, 1.52355,1.32516,
                            1.18205, 1.06586, 1.04717, 1.07317, 1.05526], dtype=float)

velocity_pos_200G = np.array([-0.766386, -0.746426, -0.650751, -0.514402, 
                            -0.355961, -0.194454, -0.116057,
                            -0.0379348, 0.0290681, 0.0955071, 0.149701, 0.161127, 0.134559,
                            0.101625, 0.0828694, 0.0942237, 0.112469, 0.119054], dtype=float)

# Throat transmissibility / conductance [m^3/(s·Pa)]

conductance_neg_200G = np.array([3.72295e-11, 3.72734e-11, 3.78079e-11, 3.93186e-11, 
                                4.23479e-11, 4.73891e-11, 5.08083e-11,
                                5.48444e-11, 5.94822e-11, 6.47139e-11, 7.02152e-11, 7.13553e-11, 6.81819e-11,
                                6.67844e-11, 7.21775e-11, 8.04972e-11, 9.01164e-11, 9.29168e-11], dtype=float)

conductance_pos_200G = np.array([3.72209e-11, 3.71357e-11, 3.6507e-11, 3.48176e-11, 
                                3.16244e-11, 2.65713e-11, 2.32614e-11,
                                1.93686e-11, 1.51272e-11, 1.02877e-11, 5.23279e-12, 4.12983e-12, 3.66741e-12,
                                3.70404e-12, 1.37874e-12, -2.22165e-12, -6.02466e-12, -7.82482e-12], dtype=float)

# Analytical single-phase conductance (constant)
q_analytical = 3.77403e-11


# Plotting
fig, axs = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
fig.suptitle("Bubble velocity and throat transmissibility vs bubble radius")
plot_diff = False

# ----------------------------
# (a) Velocity – water flowing up
# ----------------------------
ax = axs[0, 0]

if not plot_diff:

    ax.plot(r_1G, velocity_neg_1G, marker='o', linestyle='--', color="C0", label="1G original")
    ax.plot(r_100G, velocity_neg_100G, marker='d', linestyle='--', color="C0", label="100G original")
    ax.plot(r_200G, velocity_neg_200G, marker='^', linestyle='--', color="C0", label="200G original")
    #ax.plot(r_normal_200G_n100Pa, v_normal_200G_n100Pa, marker='+', linestyle='--', color="C4", label="200G")
    #ax.plot(r_normal_quart_100G_n100Pa, vb_normal_quart_100G_n100Pa, marker='<', linestyle='--', color="C5", label="100G q")
    #ax.plot(r_normal_quart_200G_n100Pa, vb_normal_quart_200G_n100Pa, marker='<', linestyle='--', color="C6", label="200G q")

    ax.plot(r_coarse_quart_1G_n100Pa, vb_coarse_quart_1G_n100Pa, marker='v', linestyle='-.', color="C1", label="0G coarse quart")
    ax.plot(r_coarse_quart_100G_n100Pa, vb_coarse_quart_100G_n100Pa, marker='s', linestyle='-.', color="C1", label="100G coarse quart")
    ax.plot(r_coarse_quart_200G_n100Pa, vb_coarse_quart_200G_n100Pa, marker='p', linestyle='-.', color="C1", label="200G coarse quart")

    ax.plot(r_normal_quart_1G_n100Pa, vb_normal_quart_1G_n100Pa, marker='v', linestyle='-.', color="C2", label="0G normal quart")
    ax.plot(r_normal_quart_100G_n100Pa, vb_normal_quart_100G_n100Pa, marker='s', linestyle='-.', color="C2", label="100G normal quart")
    ax.plot(r_normal_quart_200G_n100Pa, vb_normal_quart_200G_n100Pa, marker='p', linestyle='-.', color="C2", label="200G normal quart")

    ax.plot(r_coarse_1G_n100Pa, vb_coarse_1G_n100Pa, marker='v', linestyle='-.', color="C3", label="0G coarse")
    ax.plot(r_coarse_100G_n100Pa, vb_coarse_100G_n100Pa, marker='s', linestyle='-.', color="C3", label="100G coarse")
    ax.plot(r_coarse_200G_n100Pa, vb_coarse_200G_n100Pa, marker='p', linestyle='-.', color="C3", label="200G coarse")

elif plot_diff:
    ax.plot(r_normal_quart_1G_n100Pa, vb_normal_quart_1G_n100Pa-vw_normal_quart_1G_n100Pa, marker='<', linestyle='-.', color="C6", label="diff 0 G")
    ax.plot(r_normal_quart_100G_n100Pa, vb_normal_quart_100G_n100Pa-vw_normal_quart_100G_n100Pa, marker='<', linestyle='-.', color="C7", label="diff 100 G")
    ax.plot(r_normal_quart_200G_n100Pa, vb_normal_quart_200G_n100Pa-vw_normal_quart_200G_n100Pa, marker='<', linestyle='-.', color="C8", label="diff 200 G")

    ax.plot(R_fitlin, bubble_velocity*1, linestyle=':', color="C6", label="model 1", alpha=0.6)
    ax.plot(R_fitlin, bubble_velocity*100, linestyle=':', color="C7", label="model 100", alpha=0.6)
    ax.plot(R_fitlin, bubble_velocity*200, linestyle=':', color="C8", label="model 200", alpha=0.6)

ax.set_ylabel("Velocity [m/s]")
ax.set_title("(a) Velocity – water flowing up")
ax.set_xlim(0, 50)
ax.set_ylim(0, 1.6)
ax.grid(True)
ax.legend(loc="upper left", fontsize=8)

# ----------------------------
# (b) Conductance – water flowing up
# ----------------------------
ax = axs[0, 1]
ax.plot(r_1G, conductance_neg_1G, marker='o', linestyle='--', color="C0", label="1G original")
ax.plot(r_100G, conductance_neg_100G, marker='d', linestyle='--', color="C0", label="100G original")
ax.plot(r_200G, conductance_neg_200G, marker='^', linestyle='--', color="C0", label="200G original")
#ax.plot(r_normal_200G_n100Pa, C_normal_200G_n100Pa, marker='+', linestyle='--', color="C4", label="200G")

ax.plot(r_coarse_quart_1G_n100Pa, abs(C_coarse_quart_1G_n100Pa), marker='v', linestyle='-.', color="C1", label="1G coarse quart ")
ax.plot(r_coarse_quart_100G_n100Pa, abs(C_coarse_quart_100G_n100Pa), marker='s', linestyle='-.', color="C1", label="100G coarse quart")
ax.plot(r_coarse_quart_200G_n100Pa, abs(C_coarse_quart_200G_n100Pa), marker='p', linestyle='-.', color="C1", label="200G coarse quart")

ax.plot(r_normal_quart_1G_n100Pa, abs(C_normal_quart_1G_n100Pa), marker='v', linestyle='-.', color="C2", label="1G normal quart")
ax.plot(r_normal_quart_100G_n100Pa, abs(C_normal_quart_100G_n100Pa), marker='s', linestyle='-.', color="C2", label="100G normal quart")
ax.plot(r_normal_quart_200G_n100Pa, abs(C_normal_quart_200G_n100Pa), marker='p', linestyle='-.', color="C2", label="200G normal quart")

ax.plot(r_coarse_1G_n100Pa, abs(C_coarse_1G_n100Pa), marker='v', linestyle='-.', color="C3", label="1G coarse")
ax.plot(r_coarse_100G_n100Pa, abs(C_coarse_100G_n100Pa), marker='s', linestyle='-.', color="C3", label="100G coarse")
ax.plot(r_coarse_200G_n100Pa, abs(C_coarse_200G_n100Pa), marker='p', linestyle='-.', color="C3", label="200G coarse")

ax.axhline(q_analytical, linestyle=':', color="C9", lw=1.5, label="analytical", alpha=0.6)
ax.set_ylabel("Conductance [m³/(s·Pa)]")
ax.set_title("(b) Conductance – water flowing up")
ax.set_ylim(2e-11, 9e-11)
ax.grid(True)
ax.legend(loc="upper left", fontsize=8)

# ----------------------------
# (c) Velocity – water flowing down
# ----------------------------
ax = axs[1, 0]

if not plot_diff:
    ax.plot(r_1G, velocity_pos_1G, marker='o', linestyle='--', color="C0", label="1G original")
    ax.plot(r_100G, velocity_pos_100G, marker='d', linestyle='--', color="C0", label="100G original")
    ax.plot(r_200G, velocity_pos_200G, marker='^', linestyle='--', color="C0", label="200G original")
    #x.plot(r_normal_200G_100Pa, v_normal_200G_100Pa, marker='+', linestyle='--', color="C4", label="200G")

    ax.plot(r_coarse_quart_1G_100Pa, vb_coarse_quart_1G_100Pa, marker='v', linestyle='--', color="C1", label="1G coarse quart")
    ax.plot(r_coarse_quart_100G_100Pa, vb_coarse_quart_100G_100Pa, marker='s', linestyle='--', color="C1", label="100G coarse quart")
    ax.plot(r_coarse_quart_200G_100Pa, vb_coarse_quart_200G_100Pa, marker='p', linestyle='--', color="C1", label="200G coarse quart ")

    ax.plot(r_normal_quart_1G_100Pa, vb_normal_quart_1G_100Pa, marker='v', linestyle='--', color="C2", label="1G normal quart")
    ax.plot(r_normal_quart_100G_100Pa, vb_normal_quart_100G_100Pa, marker='s', linestyle='--', color="C2", label="100G normal quart")
    ax.plot(r_normal_quart_200G_100Pa, vb_normal_quart_200G_100Pa, marker='p', linestyle='--', color="C2", label="200G normal quart ")

    ax.plot(r_coarse_1G_100Pa, vb_coarse_1G_100Pa, marker='v', linestyle='--', color="C3", label="1G coarse")
    ax.plot(r_coarse_100G_100Pa, vb_coarse_100G_100Pa, marker='s', linestyle='--', color="C3", label="100G coarse")
    ax.plot(r_coarse_200G_100Pa, vb_coarse_200G_100Pa, marker='p', linestyle='--', color="C3", label="200G coarse ")

elif plot_diff:
    ax.plot(r_normal_quart_1G_100Pa, vb_normal_quart_1G_100Pa-vw_normal_quart_1G_100Pa, marker='<', linestyle='-.', color="C6", label="diff 1G")
    ax.plot(r_normal_quart_100G_100Pa, vb_normal_quart_100G_100Pa-vw_normal_quart_100G_100Pa, marker='<', linestyle='-.', color="C7", label="diff 100G")
    ax.plot(r_normal_quart_200G_100Pa, vb_normal_quart_200G_100Pa-vw_normal_quart_200G_100Pa, marker='<', linestyle='-.', color="C8", label="diff 200G")

    ax.plot(R_fitlin, bubble_velocity*1, linestyle=':', color="C6", label="model 1", alpha=0.6)
    ax.plot(R_fitlin, bubble_velocity*100, linestyle=':', color="C7", label="model 100", alpha=0.6)
    ax.plot(R_fitlin, bubble_velocity*200, linestyle=':', color="C8", label="model 100", alpha=0.6)

ax.set_xlabel("Bubble radius R (µm)")
ax.set_ylabel("Velocity [m/s]")
ax.set_title("(c) Velocity – water flowing down")
ax.set_xlim(0, 50)
ax.set_ylim(-1, 0.6)
ax.grid(True)
ax.legend(loc="upper left", fontsize=8)

# ----------------------------
# (d) Conductance – water flowing down
# ----------------------------
ax = axs[1, 1]
ax.plot(r_1G, conductance_pos_1G, marker='o', linestyle='--', color="C0", label="1G original")
ax.plot(r_100G, conductance_pos_100G, marker='d', linestyle='--', color="C0", label="100G original")
ax.plot(r_200G, conductance_pos_200G, marker='^', linestyle='--', color="C0", label="200G original")
#x.plot(r_normal_200G_100Pa, C_normal_200G_100Pa, marker='+', linestyle='--', color="C4", label="200G")

ax.plot(r_coarse_quart_1G_100Pa, abs(C_coarse_quart_1G_100Pa), marker='v', linestyle='--', color="C1", label="0G coarse quart")
ax.plot(r_coarse_quart_100G_100Pa, abs(C_coarse_quart_100G_100Pa), marker='s', linestyle='--', color="C1", label="100G coarse quart")
ax.plot(r_coarse_quart_200G_100Pa, abs(C_coarse_quart_200G_100Pa), marker='p', linestyle='--', color="C1", label="200G coarse quart")

ax.plot(r_normal_quart_1G_100Pa, abs(C_normal_quart_1G_100Pa), marker='v', linestyle='--', color="C2", label="0G normal quart")
ax.plot(r_normal_quart_100G_100Pa, abs(C_normal_quart_100G_100Pa), marker='s', linestyle='--', color="C2", label="100G normal quart")
ax.plot(r_normal_quart_200G_100Pa, abs(C_normal_quart_200G_100Pa), marker='p', linestyle='--', color="C2", label="200G normal quart")

ax.plot(r_coarse_1G_100Pa, abs(C_coarse_1G_100Pa), marker='v', linestyle='--', color="C3", label="0G coarse")
ax.plot(r_coarse_100G_100Pa, abs(C_coarse_100G_100Pa), marker='s', linestyle='--', color="C3", label="100G coarse")
ax.plot(r_coarse_200G_100Pa, abs(C_coarse_200G_100Pa), marker='p', linestyle='--', color="C3", label="200G coarse")


ax.axhline(q_analytical, linestyle=':', color="C9", lw=1.5, label="analytical", alpha=0.6)
ax.set_xlabel("Bubble radius R (µm)")
ax.set_ylabel("Conductance [m³/(s·Pa)]")
ax.set_title("(d) Conductance – water flowing down")
ax.set_ylim(0, 5e-11)
ax.grid(True)
ax.legend(loc="upper left", fontsize=8)

plt.tight_layout()
plt.show()

