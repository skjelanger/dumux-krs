from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt


# ============================================================
# Plot normalized bubble geometry for multiple mesh qualities
#
# x-axis:
#   R / R_throat
#
# y-axis:
#   bubble_length / R
#
# Shared fit model (second degree):
#   L/R = a + b (R/R_throat) + c (R/R_throat)^2
#
# Fit only for R >= FIT_MIN_RADIUS
# ============================================================


# ----------------------------
# Configuration
# ----------------------------
MESH_LIST = [
    "pillcoarse_quart",
    "pillcoarse25_quart",
    # "pillnormal_quart",
]

FIT_MIN_RADIUS = 50.0   # µm

# throat radius by mesh quality
THROAT_RADIUS_BY_MESH = {
    "pillcoarse_quart": 50.0,
    "pillnormal_quart": 50.0,
    "pillfine_quart": 50.0,
    "pillcoarse25_quart": 25.0,
    "pillnormal25_quart": 25.0,
    "pillfine25_quart": 25.0,
}

mesh_styles = {
    "pillcoarse_quart": dict(color="C0", marker="o"),
    "pillnormal_quart": dict(color="C1", marker="s"),
    "pillfine_quart": dict(color="C2", marker="^"),
    "pillcoarse25_quart": dict(color="C3", marker="d"),
    "pillnormal25_quart": dict(color="C4", marker="v"),
    "pillfine25_quart": dict(color="C5", marker=">"),
}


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
    return R_um[order], bubble_length_um[order], csv_path


def throat_radius_um_for_mesh(mesh_quality: str) -> float:
    if mesh_quality in THROAT_RADIUS_BY_MESH:
        return THROAT_RADIUS_BY_MESH[mesh_quality]

    if "25" in mesh_quality:
        return 25.0
    return 50.0


# ----------------------------
# Collect all datasets
# ----------------------------
all_data = []
R_fit_all = []
ratio_fit_all = []

for mesh_quality in MESH_LIST:
    R_um, bubble_length_um, csv_path = load_mesh_summary(mesh_quality)
    print(f"Loaded: {csv_path}")

    throat_radius_um = throat_radius_um_for_mesh(mesh_quality)

    R_norm = R_um / throat_radius_um
    ratio = bubble_length_um / R_um

    fit_mask = R_um >= FIT_MIN_RADIUS
    R_fit_data = R_norm[fit_mask]
    ratio_fit_data = ratio[fit_mask]

    all_data.append({
        "mesh_quality": mesh_quality,
        "R_um": R_um,
        "bubble_length_um": bubble_length_um,
        "R_norm": R_norm,
        "ratio": ratio,
        "fit_mask": fit_mask,
        "R_fit_data": R_fit_data,
        "ratio_fit_data": ratio_fit_data,
    })

    if len(R_fit_data) > 0:
        R_fit_all.append(R_fit_data)
        ratio_fit_all.append(ratio_fit_data)

if not R_fit_all:
    raise RuntimeError("No fit data found across the selected mesh qualities.")

R_fit_all = np.concatenate(R_fit_all)
ratio_fit_all = np.concatenate(ratio_fit_all)

if len(R_fit_all) < 3:
    raise RuntimeError("Need at least 3 total points to fit a second-degree polynomial.")


# ----------------------------
# Shared second-degree fit
# ----------------------------
coeff = np.polyfit(R_fit_all, ratio_fit_all, 2)

c = coeff[0]
b = coeff[1]
a = coeff[2]

ratio_eval = a + b * R_fit_all + c * R_fit_all**2
rmse = float(np.sqrt(np.mean((ratio_eval - ratio_fit_all) ** 2)))

print("\n===== Shared second-degree fit =====")
print("Model: L/R = a + b (R/R_throat) + c (R/R_throat)^2")
print(f"Meshes: {MESH_LIST}")
print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"RMSE = {rmse:.6e}")


# smooth curve
R_min = min(np.min(d["R_norm"]) for d in all_data)
R_max = max(np.max(d["R_norm"]) for d in all_data)

R_curve = np.linspace(R_min, R_max, 500)
ratio_curve = a + b * R_curve + c * R_curve**2


# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

for d in all_data:
    mesh_quality = d["mesh_quality"]
    style = mesh_styles.get(mesh_quality, dict(color=None, marker="o"))

    ax.scatter(
        d["R_norm"],
        d["ratio"],
        s=45,
        alpha=0.45,
        label=f"{mesh_quality} data",
        color=style.get("color", None),
        marker=style.get("marker", "o"),
        edgecolors="k",
    )

    if np.any(d["fit_mask"]):
        ax.scatter(
            d["R_fit_data"],
            d["ratio_fit_data"],
            s=65,
            alpha=0.9,
            label=f"{mesh_quality} fit data",
            color=style.get("color", None),
            marker=style.get("marker", "o"),
            edgecolors="k",
        )

ax.plot(
    R_curve,
    ratio_curve,
    linewidth=1.7,
    linestyle = '--',
    color="C2",
    label="Shared second-degree fit",
)

ax.set_title("Normalized bubble geometry")
ax.set_xlabel(r"Normalized radius $R/R_{throat}$")
ax.set_ylabel(r"$L_{bubble} / R$")
ax.grid(True)
ax.legend(fontsize=8)


# ----------------------------
# Text box with fit parameters
# ----------------------------
fit_text = "\n".join([
    r"$\frac{L}{R} = a + b\left(\frac{R}{R_{throat}}\right) + c\left(\frac{R}{R_{throat}}\right)^2$",
    "",
    f"Shared fit",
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