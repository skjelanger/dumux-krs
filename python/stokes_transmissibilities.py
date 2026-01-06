import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Data 1G
# ----------------------------
r_1G = np.array([5, 10, 15, 20, 
                25, 30, 35, 37.5, 38, 39, 
                40, 42.5, 45, 47.5], dtype=float)

# Final wall (bubble) velocities [m/s]
velocity_neg_1G = np.array([-0.781142, -0.775711, -0.768701, -0.762134, 
                    -0.753821, -0.738233, -0.712091, -0.690954, -0.68546, -0.598989, 
                    -0.543425, -0.494387, -0.479346, -0.483308], dtype=float)

velocity_pos_1G = np.array([ 0.780797, 0.774468, 0.766171, 0.758093,
                        0.748256, 0.731264, 0.704055, 0.682589, 0.677037, 0.59169,
                        0.537007, 0.488644, 0.473639, 0.47738], dtype=float)

# Throat transmissibility / conductance [m^3/(s·Pa)]
conductance_neg_1G = np.array([3.72049e-11, 3.71609e-11, 3.70805e-11, 3.70145e-11, 
                3.70323e-11, 3.71942e-11, 3.76370e-11, 3.78859e-11, 3.79121e-11, 3.60876e-11, 
                3.54021e-11, 3.69563e-11, 3.93459e-11, 4.22857e-11], dtype=float)

conductance_pos_1G = np.array([3.72042e-11, 3.71544e-11, 3.70580e-11, 3.69609e-11, 
                3.69282e-11, 3.70168e-11, 3.73649e-11, 3.7561e-11, 3.75759e-11, 3.57651e-11,
                3.50867e-11, 3.66023e-11, 3.89323e-11, 4.1805e-11], dtype=float)

# ----------------------------
# Data 100G
# ----------------------------
r_100G = np.array([5, 10, 15, 20, 25,
                30, 35, 37.5, 40, 
                42.5, 45, 47.5], dtype=float) # µm

# Final wall (bubble) velocities [m/s]
velocity_neg_100G = np.array([-0.798245, -0.837237, -0.893953, -0.962129, -1.02929,
                    -1.08323, -1.10983, -1.10505, -0.861094, 
                    -0.77871, -0.761863, -0.776767], dtype=float)

velocity_pos_100G = np.array([0.763695, 0.763695, 0.640919, 0.558098, 0.472704,
                    0.386374, 0.306253, 0.268561, 0.219258, 
                    0.204344, 0.191164, 0.183948], dtype=float)

# Throat transmissibility / conductance [m^3/(s·Pa)]
conductance_neg_100G = np.array([3.7239e-11, 3.74828e-11, 3.81951e-11, 3.96686e-11, 4.21839e-11,
                4.59758e-11, 5.11064e-11, 5.39703e-11, 5.10125e-11, 
                5.44797e-11, 5.98203e-11, 6.60817e-11], dtype=float)

conductance_pos_100G = np.array([3.71701e-11, 3.71701e-11, 3.59434e-11, 3.43069e-11, 3.1775e-11, 
                2.82379e-11, 2.38933e-11, 2.14791e-11, 1.94724e-11, 
                1.90803e-11, 1.84609e-11, 1.80112e-11], dtype=float)

# Analytical single-phase conductance (constant)
q_analytical = 3.77403e-11

# ----------------------------
# Two figures figure with twin y-axes
# ----------------------------
fig, (ax1, ax2) = plt.subplots(figsize=(12, 9), nrows=2, ncols=1)
fig.suptitle("Bubble velocity and throat transmissibility vs bubble radius")


# Top plot
# left axis
ax1.plot(r_1G,    abs(velocity_neg_1G),   marker='o', linestyle='-.',  label="Velocity (1G)", color="C0")
ax1.plot(r_100G,  abs(velocity_neg_100G), marker='d', linestyle='--', label="Velocity (100G)", color="C0")
ax1.set_xlabel("Bubble radius R (µm)")
ax1.set_ylabel("Velocity [$m/s$]")
ax1.grid(True)
ax1.set_xlim(0,50)
ax1.set_ylim(0,1.4)

# right axis
ax1r = ax1.twinx()
ax1r.plot(r_1G,   conductance_neg_1G,   marker='o', linestyle='-.',  label="Conductance (1G)", color="C1")
ax1r.plot(r_100G, conductance_neg_100G, marker='d', linestyle='--', label="Conductance (100G)", color="C1")
ax1r.axhline(q_analytical, linestyle=':', linewidth=1.5, label=f"Conductance (analytical)", color="C3")
ax1r.set_ylabel("Throat conductance [$m³/(s·Pa)$]")
ax1r.set_ylim(1e-11,8e-11)

# combined legend
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1r.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left")
ax1.set_title("Water flowing up")


# Top plot
# left axis
ax2.plot(r_1G,    velocity_pos_1G,   marker='o', linestyle='-.',  label="Velocity (1G)", color="C0")
ax2.plot(r_100G,  velocity_pos_100G, marker='d', linestyle='--', label="Velocity (100G)", color="C0")
ax2.set_xlabel("Bubble radius R (µm)")
ax2.set_ylabel("Velocity [$m/s$]")
ax2.grid(True)
ax2.set_xlim(0,50)
ax2.set_ylim(0,1.4)

# right axis
ax2r = ax2.twinx()
ax2r.plot(r_1G,   conductance_pos_1G,   marker='s', linestyle='-.',  label="Conductance (1G)", color="C1")
ax2r.plot(r_100G, conductance_pos_100G, marker='d', linestyle='--', label="Conductance (100G)", color="C1")
ax2r.axhline(q_analytical, linestyle=':', linewidth=1.5, label=f"Conductance (analytical)", color="C3")
ax2r.set_ylabel("Throat conductance [$m³/(s·Pa)$]")
ax2.set_title("Water flowing down")
ax2r.set_ylim(1e-11,8e-11)

# combined legend
h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper left")


plt.tight_layout()
plt.show()
