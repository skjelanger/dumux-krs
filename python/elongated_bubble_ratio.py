# ============================================================
# Plot normalized bubble geometry
#
# x-axis:
#   R / R_throat
#
# y-axis:
#   bubble_length / R
#
# Fit model (second degree):
#   L/R = a + b (R/R_throat) + c (R/R_throat)^2
#
# Fit only for R >= 50 µm
#
# Script location:
#   dumux-krs/python
#
# Mesh summary location:
#   dumux-krs/appl/bubble-velocity/mesh/<mesh_quality>
# ============================================================

from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt


# ----------------------------
# Configuration
# ----------------------------
MESH_QUALITY = "pillcoarse_quart"

FIT_MIN_RADIUS = 50.0     # µm
THROAT_RADIUS_UM = 50.0   # µm


# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()


# ----------------------------
# Load mesh summary
# ----------------------------
def load_mesh_summary(mesh_quality: str):

    csv_path = (
        MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {csv_path}")

    r_vals = []
    bubble_length_vals = []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:

            try:
                r_um = float(row["R_um"])
            except Exception:
                continue

            bubble_length_um = None

            for key in ("bubble_length_um", "bubble_length"):
                if key in row and str(row[key]).strip() != "":
                    try:
                        bubble_length_um = float(row[key])
                        break
                    except Exception:
                        pass

            if bubble_length_um is None:
                continue

            if not np.isfinite(r_um) or not np.isfinite(bubble_length_um):
                continue

            r_vals.append(r_um)
            bubble_length_vals.append(bubble_length_um)

    if not r_vals:
        raise RuntimeError(f"No valid data found in: {csv_path}")

    R_um = np.asarray(r_vals)
    bubble_length_um = np.asarray(bubble_length_vals)

    order = np.argsort(R_um)

    return (
        R_um[order],
        bubble_length_um[order],
        csv_path
    )


# ----------------------------
# Main
# ----------------------------
R_um, bubble_length_um, csv_path = load_mesh_summary(MESH_QUALITY)

print(f"Loaded: {csv_path}")

# normalized quantities
R_norm = R_um / THROAT_RADIUS_UM
ratio = bubble_length_um / R_um


# ----------------------------
# Select fit region
# ----------------------------
fit_mask = R_um >= FIT_MIN_RADIUS

R_fit_data = R_norm[fit_mask]
ratio_fit_data = ratio[fit_mask]

if len(R_fit_data) < 3:
    raise RuntimeError("Need at least 3 points to fit a second-degree polynomial.")


# ----------------------------
# Second-degree fit
# ----------------------------
coeff = np.polyfit(R_fit_data, ratio_fit_data, 2)

c = coeff[0]
b = coeff[1]
a = coeff[2]

ratio_eval = a + b * R_fit_data + c * R_fit_data**2
rmse = float(np.sqrt(np.mean((ratio_eval - ratio_fit_data) ** 2)))

print("\n===== Second-degree fit (R >= 50 µm) =====")
print("Model: L/R = a + b (R/R_throat) + c (R/R_throat)^2")
print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"RMSE = {rmse:.6e}")


# smooth curve
R_curve = np.linspace(np.min(R_norm), np.max(R_norm), 500)
ratio_curve = a + b * R_curve + c * R_curve**2


# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7,5))

# all data
ax.scatter(
    R_norm,
    ratio,
    s=45,
    edgecolors="k",
    alpha=0.5,
    label="Data"
)

# highlight fit region
ax.scatter(
    R_fit_data,
    ratio_fit_data,
    s=60,
    edgecolors="k",
    alpha=0.9,
    label=r"Data used for fit ($R \geq 50\,\mu$m)"
)

# fitted curve
ax.plot(
    R_curve,
    ratio_curve,
    linewidth=2,
    label="Second-degree fit"
)

ax.set_title(f"Normalized bubble geometry ({MESH_QUALITY})")

ax.set_xlabel(r"Normalized radius $R/R_{throat}$")
ax.set_ylabel(r"$L_{bubble} / R$")

ax.grid(True)
ax.legend()


# ----------------------------
# Text box with fit parameters
# ----------------------------
fit_text = "\n".join([
    r"$\frac{L}{R} = a + b\left(\frac{R}{R_{throat}}\right) + c\left(\frac{R}{R_{throat}}\right)^2$",
    "",
    f"a = {a:.4g}",
    f"b = {b:.4g}",
    f"c = {c:.4g}",
    f"RMSE = {rmse:.3e}",
])

ax.text(
    0.05, 0.95,
    fit_text,
    transform=ax.transAxes,
    ha="left",
    va="top",
    fontsize=9,
    bbox=dict(
        boxstyle="round,pad=0.35",
        facecolor="white",
        edgecolor="0.3",
        alpha=0.85,
    ),
)

plt.tight_layout()
plt.show()