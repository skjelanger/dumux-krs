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
# Fit rule:
#   - for 25 µm throat meshes: use only R > 25 µm
#   - for 50 µm throat meshes: use only R > 50 µm
# ============================================================


# ----------------------------
# Configuration
# ----------------------------
MESH_LIST = [
    "normal50_quart",
    "normal25_quart",
    "pillnormal50_quart",
    "pillnormal25_quart",
    "pillugly25_quart",
    "pillugly50_quart",
    "pillokay25_quart",
    "pillokay50_quart",
]

mesh_labels = {
    "normal50_quart": "normal50",
    "normal25_quart": "normal25",
    "pillnormal50_quart": "pillnormal50",
    "pillnormal25_quart": "pillnormal25",
    "pillugly25_quart": "pillugly25",
    "pillugly50_quart": "pillugly50",
    "pillokay25_quart": "pillokay25",
    "pillokay50_quart": "pillokay50",
}

mesh_styles = {
    "normal50_quart": dict(color="C1"),
    "normal25_quart": dict(color="C4"),
    "pillnormal50_quart": dict(color="C6"),
    "pillnormal25_quart": dict(color="C7"),
    "pillugly25_quart": dict(color="C8"),
    "pillugly50_quart": dict(color="C9"),
    "pillokay25_quart": dict(color="C5"),
    "pillokay50_quart": dict(color="C3"),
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

    R_um = np.asarray(r_vals, dtype=float)
    bubble_length_um = np.asarray(bubble_length_vals, dtype=float)

    order = np.argsort(R_um)
    return R_um[order], bubble_length_um[order], csv_path


def throat_radius_um_for_mesh(mesh_quality: str) -> float:
    if "25" in mesh_quality:
        return 25.0
    elif "50" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError(f"No throat size encoded in mesh name: {mesh_quality}")

def fit_min_radius_um_for_mesh(mesh_quality: str) -> float:
    throat_radius_um = throat_radius_um_for_mesh(mesh_quality)
    return throat_radius_um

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
    fit_min_radius_um = fit_min_radius_um_for_mesh(mesh_quality)

    R_norm = R_um / throat_radius_um
    ratio = bubble_length_um / R_um

    fit_mask = R_um >= fit_min_radius_um
    R_fit = R_norm[fit_mask]
    ratio_fit = ratio[fit_mask]

    bubbleVolume = (4/3)*np.pi*(R_um*1e-6)**3 # quarter volume
    throatVolume = (bubble_length_um*1e-6) * (2*throat_radius_um * 1e-6)**2

    occupiedVolume = bubbleVolume / throatVolume
    relativeLength = bubble_length_um / throat_radius_um

    print(
        f"  throat radius = {throat_radius_um:.1f} µm, "
        f"fit uses R > {fit_min_radius_um:.1f} µm, "
        f"n_fit = {len(R_fit)}"
    )

    all_data.append({
        "mesh_quality": mesh_quality,
        "throat_radius_um": throat_radius_um,
        "fit_min_radius_um": fit_min_radius_um,
        "R_um": R_um,
        "bubble_length_um": bubble_length_um,
        "occupied_volume": occupiedVolume,
        "relative_length": relativeLength,
        "R_norm": R_norm,
        "ratio": ratio,
        "fit_mask": fit_mask,
        "R_fit": R_fit,
        "ratio_fit": ratio_fit,
    })

    if len(R_fit) > 0:
        R_fit_all.append(R_fit)
        ratio_fit_all.append(ratio_fit)

if not R_fit_all:
    raise RuntimeError("No fit data found across the selected mesh qualities.")

R_fit_all = np.concatenate(R_fit_all)
ratio_fit_all = np.concatenate(ratio_fit_all)

if len(R_fit_all) < 3:
    raise RuntimeError("Need at least 3 total fit points to fit a second-degree polynomial.")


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
print("Fit rule:")
print("  - 25 µm throat meshes: use R > 25 µm")
print("  - 50 µm throat meshes: use R > 50 µm")
print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"c = {c:.6f}")
print(f"RMSE = {rmse:.6e}")


# ----------------------------
# Smooth curve
# ----------------------------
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
    style = mesh_styles.get(mesh_quality, {"color": None, "marker": "o"})
    label = mesh_labels.get(mesh_quality, mesh_quality)

    ax.scatter(
        d["R_norm"],
        d["ratio"],
        s=45,
        alpha=0.45,
        label=label,
        color=style.get("color", None),
        marker=style.get("marker", "o"),
    )

    if np.any(d["fit_mask"]):
        ax.scatter(
            d["R_fit"],
            d["ratio_fit"],
            s=65,
            alpha=0.9,
            label= None, #f"{label} fit",
            color=style.get("color", None),
            marker=style.get("marker", "o"),
            edgecolors="k",
        )

ax.plot(
    R_curve,
    ratio_curve,
    linewidth=1.7,
    linestyle="--",
    color="C2",
    label="Shared second-degree fit",
)

ax.set_title("Normalized bubble geometry")
ax.set_xlabel(r"Normalized radius $R/R_{throat}$")
ax.set_ylabel(r"Occupied volume $V_{bubble} / V_{throat}$")
ax.grid(True)
ax.legend(fontsize=8)
ax.set_xlim(0.6, 1.4)
# ax.set_yscale("log")
ax.set_ylim(1.8, 2.7)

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