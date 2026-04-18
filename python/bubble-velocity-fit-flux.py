import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ============================================================
# Plot dimensionless bubble velocity using occupied
# cross-sectional area fraction as normalization.
#
# x-axis:
#   phi_A = A_bub / A_throat
#
# where
#   - for spherical bubbles: A_bub = pi * Rc^2
#   - for pill bubbles:      A_bub = A_throat - (4-pi) * Rc^2
#
# y-axis:
#   U_b / u_w
# ============================================================

# ----------------------------
# Configuration
# ----------------------------
RUN = "P16"
G_FIXED = 0
P_LIST = [-25, 50]
MESH_LIST = [
    "coarse10_quart",
    "coarse25_quart",
    "coarse50_quart",
    # "pillnormal50_quart",
    # "pillnormal25_quart",
    "pillokay10_quart",
    "pillokay25_quart",
    "pillokay50_quart",
]

THROAT_Z_UM = 200.0
muw = 4.656e-4  # liquid viscosity [Pa s]

# ----------------------------
# Styles
# ----------------------------
mesh_labels = {
    "coarse10_quart": "coarse10",
    "coarse25_quart": "coarse25",
    "coarse50_quart": "coarse50",
    "pillnormal50_quart": "pillnormal50",
    "pillnormal25_quart": "pillnormal25",
    "pillokay10_quart": "pillokay10",
    "pillokay25_quart": "pillokay25",
    "pillokay50_quart": "pillokay50",
}

p_markers = {
    -100: "^",
    -50: "v",
    50: "<",
    100: ">",
    -25: "D",
}

mesh_styles = {
    "coarse10_quart": dict(color="C0"),
    "coarse25_quart": dict(color="C1"),
    "coarse50_quart": dict(color="C2"),
    "pillnormal50_quart": dict(color="C6"),
    "pillnormal25_quart": dict(color="C7"),
    "pillokay10_quart": dict(color="C8"),
    "pillokay25_quart": dict(color="C5"),
    "pillokay50_quart": dict(color="C3"),
}

# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()

# ----------------------------
# Helpers
# ----------------------------
def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pillnormal25" in mesh_quality:
        return 26.0
    elif "pillnormal50" in mesh_quality:
        return 51.0
    elif "10" in mesh_quality:
        return 10.0
    elif "25" in mesh_quality:
        return 25.0
    elif "50" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError("Throat radius not found.")

def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    """
    Returns:
        radius_um -> {
            "bubble_length_um": ...,
            "curvature_radius_um": ...,
            "cross_section_area_um2": ...,
        }
    """
    summary_path = (
        MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {summary_path}")

    out = {}
    throat_xy_um = throat_xy_um_for_mesh(mesh_quality)

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                r_key = int(round(float(row["R_um"])))
            except Exception:
                continue

            try:
                L_um = float(row["bubble_length_um"])
                Rc_um = float(row["curvature_radius_um"])
                print(f"Throat radius: {throat_xy_um}, bubble radius: {r_key}, curvature: {Rc_um}.")

            except Exception:
                L_um = float(2*r_key)
                Rc_um = float(r_key)

            try:
                Aw_um2 = float(row["cross_section_area_z0"]) * 4 * 1e12
            except:
                Aw_um2 = float(row["wetting_area_z0"]) * 4 * 1e12

            out[r_key] = {
                "bubble_length_um": L_um,
                "curvature_radius_um": Rc_um,
                "wetting_area_um2": Aw_um2,
            }

    if not out:
        raise RuntimeError(f"No valid mesh summary data found in: {summary_path}")

    return out

def load_dataset(mesh_quality: str, G: int, P: int = 0):
    """
    Returns:
        R_um, Ub
    """
    csv_path = (DATA_DIR / f"run{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv" ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r, ub, vb, qw = [], [], [], []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue

            try:
                gf = float(row.get("gForce", G))
                dpf = float(row.get("drivingPressure", P))
                if abs(gf - G) > 1e-9:
                    continue
                if abs(dpf - P) > 1e-9:
                    continue
            except Exception:
                continue

            try:
                r_val = float(row["radius_um"])
                ub_val = float(row["bubbleVelocity"])
            except Exception:
                continue

            try:
                vb_val = float(row["bubbleVolume"]) * (1e+6)**3
            except Exception:
                vb_val = (4/3) * np.pi * (r_val**3)


            qw_val = float(row["waterFlux"])

            if not np.isfinite(r_val) or not np.isfinite(ub_val):
                continue

            r.append(r_val)
            ub.append(ub_val)
            vb.append(vb_val)
            qw.append(qw_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r, dtype=float)[order]
    Ub = np.asarray(ub, dtype=float)[order]
    Vb = np.asarray(vb, dtype=float)[order]
    Qw = np.asarray(qw, dtype=float)[order]

    return (R, Ub, Vb, Qw), csv_path

def occupied_fraction_from_summary(
    R_um: np.ndarray,
    summary_lookup: dict[int, dict],
    throat_xy_um: float
) -> np.ndarray:
    """
    Returns:
        phi_A = A_bub / A_throat
    """
    R_um = np.asarray(R_um, dtype=float)
    phi_A = np.full_like(R_um, np.nan, dtype=float)

    Rt = throat_xy_um
    At = (2 *Rt) ** 2

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Aw = row["wetting_area_um2"]
        Lb = row["bubble_length_um"]
        Ab = At - Aw
        phi_A[i] =  (Ab / At) #  r/Rt #   #*(Lb/(2*Rt)) #

    return phi_A

def throat_water_flux(
    P_pa: float,
    Aw_um: float,
    throat_xy_um: float,
    throat_z_um: float = 200.0,
) -> float:
    throat_length = throat_z_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6

    At_m = (2*(throat_xy_m))**2

    # Patzek and Silin transmissibility
    gij = (0.5623 * At_m**2) / (16*throat_length * muw)

    return -gij * P_pa

def throat_water_flux_ransohoffRadke(
    P_pa: float,
    aw_um: float,
    ra_um: float,
    throat_xy_um: float,
    throat_z_um: float = 200.0,
    theta_deg: float = 0.0,
    f: float = 0.0,
) -> float:
    beta_corner = np.pi / 4.0
    theta = np.deg2rad(theta_deg)
    rC = ra_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6
    throat_length = throat_z_um * 1e-6

    A_throat = (2.0 * throat_xy_m) ** 2
    Aw = aw_um * (1e-6)**2

    alpha = beta_corner
    sinAlpha = np.sin(alpha)
    sinSum = np.sin(alpha + theta)
    cosSum = np.cos(alpha + theta)

    phi1 = cosSum * cosSum + cosSum * sinSum * np.tan(alpha)
    phi2 = 1.0 - theta / (np.pi / 2.0 - alpha)
    phi3 = cosSum / np.cos(alpha)
    B = (np.pi / 2.0 - alpha) * np.tan(alpha)

    crevice_beta = (
        12.0 * sinAlpha * sinAlpha * (1.0 - B) * (1.0 - B) * (phi1 - B * phi2) * (phi3 + f * B * phi2) ** 2
        / ((1.0 - sinAlpha) * (1.0 - sinAlpha) * B * B * (phi1 - B * phi2) ** 3)
    )

    gij = Aw * rC * rC / (throat_length * crevice_beta * muw)

    return -(gij * P_pa)


# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_p = set()
plotted_meshes = set()

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Rt = throat_xy_um

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
            continue

        R_um, Ub, Vb, Qw = data

        x = occupied_fraction_from_summary(R_um, summary_lookup, throat_xy_um)
        
        Aw = np.array([
            summary_lookup[int(round(float(r)))]["wetting_area_um2"]
            for r in R_um
        ], dtype=float)

        Ra = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R_um
        ], dtype=float)

        Qa = np.array([
            throat_water_flux(P, aw, throat_xy_um, THROAT_Z_UM )
            for aw in Aw
        ], dtype=float)

        Qr = np.array([
            throat_water_flux_ransohoffRadke(P, aw_um, ra_um, Rt, THROAT_Z_UM )
            for aw_um, ra_um in zip(Aw, Ra)
        ])

        At = (2*Rt)**2
        Wt = 2.0 * Rt
        Ab = At - Aw
        y = (Qw/Qr ) #* (Lb / 200)#* (Wt/Lb) #* (Ra/R_um) #* (Aw/At)#* ((Wt)/Lb) #* (1-((Lb - 2*R_um)/Wt))
        #y = (Qw / Qa)* ( (Lb - 2*R_um)/(Lb))

        print(f"Mesh_q: {mesh_q}, P: {P}")
        print(f"x: {x}")
        print(f"y: {y}")

        ax.scatter(
            x,
            y,
            s=40,
            marker=p_markers.get(P, "o"),
            linestyle="None",
            edgecolors="k",
            linewidths=0.6,
            alpha=0.75,
            **mesh_styles[mesh_q],
        )

        plotted_p.add(P)
        plotted_meshes.add(mesh_q)

ax.set_title(f"Water flux vs bubble area (run {RUN}, G={G_FIXED})")
ax.set_xlabel(r"Occupied bubble area $\phi_A = A_{bub}/A_{throat}$")
ax.set_ylabel(r"Dimensionless flux $\left(Q_w/Q_a \right)$")
ax.grid(True)

#ax.set_xscale("log")
#ax.set_yscale("log")
ax.set_xlim(0,1)
# ax.set_ylim(0.1, 1.3)

mesh_legend = [
    Line2D([0], [0],
           color=mesh_styles[k]["color"],
           linestyle="-",
           lw=2.0,
           label=mesh_labels.get(k, k))
    for k in MESH_LIST if k in plotted_meshes
]

p_legend = [
    Line2D([0], [0],
           color="k",
           marker=p_markers.get(p, "o"),
           linestyle="None",
           markersize=6,
           label=f"{p} Pa")
    for p in sorted(plotted_p)
]

leg1 = ax.legend(handles=mesh_legend, title="Mesh / model", loc="lower left")
ax.add_artist(leg1)
ax.legend(handles=p_legend, title="Pressure", loc="upper right")

plt.tight_layout()
plt.show()