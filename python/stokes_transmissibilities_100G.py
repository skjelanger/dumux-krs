import numpy as np
import matplotlib.pyplot as plt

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
# Single figure with twin y-axes
# ----------------------------
fig, ax1 = plt.subplots(figsize=(8.5, 5.0))

# Left axis: bubble velocity
ax1.plot(r_100G, velocity_neg_100G, marker='o', label="Bubble velocity (-100 Pa)", color="C0")
ax1.plot(r_100G, velocity_pos_100G, marker='o', linestyle='--', label="Bubble velocity (+100 Pa)", color="C0")
ax1.set_xlabel("Bubble radius R (µm)")
ax1.set_ylabel("Velocity [$m/s$]")
ax1.grid(True)
ax1.set_xlim(0,50)
ax1.set_ylim(-1.5,1.5)

# Right axis: transmissibility
ax2 = ax1.twinx()
ax2.plot(r_100G, conductance_neg_100G, marker='s', label="Transmissibility (-100 Pa)", color="C1")
ax2.plot(r_100G, conductance_pos_100G, marker='s', linestyle='--', label="Transmissibility (+100 Pa)", color="C1")
ax2.axhline(q_analytical, linestyle=':', linewidth=1.5, label=f"Analytical (single-phase) = {q_analytical:.3e}")
ax2.set_ylabel("Throat conductance [$m³/(s·Pa)$]")
ax1.set_title("Bubble velocity and throat conductance (100G)")
ax2.set_ylim(1e-11,1e-10)

# Combined legend
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left")

plt.tight_layout()
plt.show()
