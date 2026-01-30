# Fit the velocity model to the data from the bubble-velocity stokes solver results.
# Plots the results together with the validation data.s

import numpy as np
import matplotlib.pyplot as plt

# ====== Parameters. ======
muw = 4.656e-4          # liquid viscosity
mun = 2.253e-5          # gas viscosity
drho = 983.19 - 1.156   # density difference

def HR_velocity(R_um):
    """Hadamard–Rybczynski terminal velocity [m/s] as function of R in µm."""
    R_m = R_um * 1e-6
    factor = (muw + mun) / (2*muw + 3*mun)
    return ((2/3) * R_m**2 * 9.81 * drho / muw) * factor

# ====== Siulation results for 100µm ======
R = np.array([3, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 
            30, 32.5, 35, 37.5, 40, 42.5, 45, 47.5, 49, 49.9], dtype=float)
V = np.array([
    5.85399e-5, 0.000160966,    # 3,5
    0.000335628, 0.000560606,   # 6.5, 10
    0.000800868, 0.00103127,    # 12.5, 15
    0.00127406, 0.00147058,     # 17.5, 20
    0.00162057, 0.00172201,     # 22.5, 25
    0.00175879, 0.00172675,     # 27.5, 30
    0.0016141, 0.00144489,      # 32.5, 35
    0.00122648, 0.000792437,    # 37.5, 40
    0.000507722, 0.000336307,   # 42.5, 25
    0.000217855, 0.000164625,   # 47.5, 49
    0.000139378                 # 49.9
])

# ====== Fit the model equation to the simulation results. ======
# model V = a * φ^b * HR
# rewrite as   ln(V/HR) = ln(a) + b ln(φ)

HR = HR_velocity(R)
phi = 1.0 - np.pi * R**2 / (100.0**2)

y = np.log(V / HR)
X = np.column_stack([np.ones_like(phi), np.log(phi)])
coeffs, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)    
ln_a, b = coeffs
a = np.exp(ln_a)

print(f"Residual sum of squares (RSS) = {residuals[0]:.6e}")
print(f"RMSE (fit error)              = {np.sqrt(residuals[0] / len(y)):.6e}")
print(f"a = {a:.6f}")
print(f"b = {b:.6f}")

# ====== Create smooth curve for the model at 100µm. ======
R_fitlin = np.linspace(1, 50, 400)
HR_fitlin = HR_velocity(R_fitlin)
phi_fit = 1.0 - np.pi * R_fitlin**2 / 100.0**2
model_fit = a * (phi_fit**b) * HR_fitlin

print("phi_fit: ", phi_fit)

# ====== Simulation results for 50µm ======
R_val = np.array([3, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 24, 24.9], dtype=float)
V_val = np.array([
    5.94848e-05,                # 3
    0.000160966, 0.000258063,   # 5, 7.5
    0.000368156, 0.00043136,    # 10, 12.5
    0.000430698, 0.00036211,    # 15, 17.5
    0.000198028, 8.40548e-5,    # 20, 22.5
    4.97051e-5, 3.544e-05      # 24, 24.9
])

# ====== Create smooth curve for the model at 50µm ======
R_vallin = np.linspace(R_val.min(), R_val.max(), 400)
HR_val = HR_velocity(R_vallin)
phi_val = 1.0 - np.pi * R_vallin**2 / 50.0**2
model_val = a * (phi_val**b) * HR_val

# ====== Plot the results ======
plt.figure(figsize=(7,5))

# Hadamard Rybczynski
plt.plot(R_fitlin, HR_fitlin, color='C0', linestyle='--', label="Hadamard-Rybczynski", linewidth=1.2)

# origninal 100x100
plt.scatter(R, V, marker='d', color='C1', label="Data $d_t=100 µm$")
plt.plot(R_fitlin, model_fit, color='C1', linestyle=':', label="Model $d_t=100 µm$", linewidth=2)

# validation 50x50
plt.scatter(R_val, V_val, marker='d', color='C2',label="Data $d_t=50 µm$")
plt.plot(R_vallin, model_val, linestyle=':', color='C2', label="Model $d_t=50 µm$", linewidth=2)

# plot settings
plt.xlabel("Bubble radius R [µm]")
plt.ylabel("Bubble velocity [m/s]")
plt.title("Bubble velocity in square throat")
plt.grid(True)
plt.xlim(2, 50)
plt.ylim(0, 0.002)
plt.legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()
