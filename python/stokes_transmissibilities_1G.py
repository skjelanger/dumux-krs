import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Data (radius in micrometers)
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

# Analytical single-phase conductance (constant)
q_analytical = 3.77403e-11

# ----------------------------
# Single figure with twin y-axes
# ----------------------------
fig, ax1 = plt.subplots(figsize=(8.5, 5.0))

# Left axis: bubble velocity
ax1.plot(r_1G,  velocity_neg_1G, marker='o', label="Bubble velocity (-100 Pa)", color="C0")
ax1.plot(r_1G,  velocity_pos_1G, marker='o', linestyle='--', label="Bubble velocity (+100 Pa)", color="C0")
ax1.set_xlabel("Bubble radius R (µm)")
ax1.set_ylabel("Velocity [$m/s$]")
ax1.grid(True)
ax1.set_xlim(0,50)
ax1.set_ylim(-1,1)

# Right axis: transmissibility
ax2 = ax1.twinx()
ax2.plot(r_1G, conductance_neg_1G, marker='s', label="Transmissibility (-100 Pa)", color="C1")
ax2.plot(r_1G, conductance_pos_1G, marker='s', linestyle='--', label="Transmissibility (+100 Pa)", color="C1")
ax2.axhline(q_analytical, linestyle=':', linewidth=1.5, label=f"Analytical (single-phase) = {q_analytical:.3e}")
ax2.set_ylabel("Throat conductance [$m³/(s·Pa)$]")
ax1.set_title("Bubble velocity and throat transmissibility vs bubble radius")
ax2.set_ylim(1e-11,1e-10)


# Combined legend
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left")

plt.tight_layout()
plt.show()
