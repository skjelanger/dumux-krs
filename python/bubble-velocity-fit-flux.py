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
RUN = "P14"
G_FIXED = 0
P_LIST = [-25, 50]
MESH_LIST = [
    "normal50_quart",
    "normal25_quart",
    "pillnormal50_quart",
    "pillnormal25_quart",
]

THROAT_Z_UM = 200.0
muw = 4.656e-4  # liquid viscosity [Pa s]

# ----------------------------
# Styles
# ----------------------------
mesh_labels = {
    "normal50_quart": "normal50",
    "normal25_quart": "normal25",
    "pillnormal50_quart": "pillnormal50",
    "pillnormal25_quart": "pillnormal25",
}

p_markers = {
    -100: "^",
    -50: "v",
    -25: "d",
    25: "+",
    50: "<",
    100: ">",
}

mesh_styles = {
    "normal50_quart": dict(color="C1"),
    "normal25_quart": dict(color="C4"),
    "pillnormal50_quart": dict(color="C6"),
    "pillnormal25_quart": dict(color="C7"),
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
    if "25" in mesh_quality:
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
            "bubble_area_um2": ...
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
                A_cross_um2 = float(row["cross_section_area_z0"]) * 1e12
                A_bubble_um2 = float(row["bubble_area_z0"]) * 1e12 * 4
            except Exception:
                L_um = float(2*r_key)
                Rc_um = float(r_key)
                A_cross_um2 = float(np.pi * r_key**2)
                A_bubble_um2 = float(row["bubble_cross_section_area_m2"]) * 1e12 * 4

            out[r_key] = {
                "bubble_length_um": L_um,
                "curvature_radius_um": Rc_um,
                "cross_section_area_um2": A_cross_um2,
                "bubble_area_um2": A_bubble_um2,
            }

    if not out:
        out[r_key] = {
            "bubble_length_um": L_um,
            "curvature_radius_um": Rc_um,
            "cross_section_area_um2": A_cross_um2,
            "bubble_area_um2": A_bubble_um2,
        }
        raise RuntimeError(f"No valid mesh summary data found in: {summary_path}")

    return out

def load_dataset(mesh_quality: str, G: int, P: int = 0):
    """
    Returns:
        R_um, Ub
    """
    csv_path = (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r, Qw = [], []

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
                Qw_val = float(row["waterFlux"])
                Qwq_val = float(row["waterFluxQuart"])
            except Exception:
                continue

            if (abs(4-(Qw_val/Qwq_val)) > 0.001):
                raise RuntimeError(f"Flux: {Qw_val}, quart: {Qwq_val}, ratio: {Qw_val/Qwq_val}")

            if not np.isfinite(r_val) or not np.isfinite(Qw_val):
                continue

            r.append(r_val)
            Qw.append(Qw_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r, dtype=float)[order]
    Qw = np.asarray(Qw, dtype=float)[order]

    return (R, Qw), csv_path

def occupied_area_fraction_from_summary(
    R_um: np.ndarray,
    summary_lookup: dict[int, dict],
    throat_xy_um: float
) -> np.ndarray:
    """
    Returns:
        phi_A = A_bub / A_throat

    Geometry model:
        spherical: A_bub = pi Rc^2
        pill:      A_bub = A_throat - (4-pi) Rc^2
    """
    R_um = np.asarray(R_um, dtype=float)
    phi_A = np.full_like(R_um, np.nan, dtype=float)

    # Total area
    if throat_xy_um == 50:
        rt_um = (throat_xy_um+1) 
    elif throat_xy_um == 25:
        rt_um = (throat_xy_um+1.0)

    A_throat_um = (2*rt_um)**2

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Lb_um = row["bubble_length_um"]
        Rc = row["curvature_radius_um"]
        Ab = row["bubble_area_um2"]
        Aw = A_throat_um - Ab

        print(f"Radius {r} has curvature radius {Rc}, and length {Lb_um}")

        V_bub_um = (4/3) * np.pi * r**3
        V_throat_um = Lb_um * A_throat_um
        V_w_um = V_throat_um - V_bub_um
        Vratio = V_bub_um / V_throat_um

        Aratio = (Ab / A_throat_um)

        phi_A[i] = Aratio
        
    return phi_A

def throat_water_flux(
    P_pa: float,
    throat_xy_um: float,
    throat_z_um: float = 200.0,
    Ab_um: float = 0.0,
) -> float:
    throat_length = throat_z_um * 1e-6

    # Total area
    if throat_xy_um == 50:
        throat_xy_m = (throat_xy_um+1) * 1e-6
    elif throat_xy_um == 25:
        throat_xy_m = (throat_xy_um+1.0) * 1e-6

    At = (2*(throat_xy_m))**2

    # Patzek and Silin transmissibility
    gij = (0.5623 * At**2) / (16*throat_length * muw)
    
    # average flux
    Qa = -gij * P_pa

    return Qa

def throat_water_flux_ransohoffRadke(
    P_pa: float,
    throat_xy_um: float,
    ra_um: float,
    throat_z_um: float = 200.0,
    theta_deg: float = 0.0,
    f: float = 0.0,
) -> float:
    beta_corner = np.pi / 4.0   # square throat corner half-angle alpha
    theta = np.deg2rad(theta_deg)

    throat_xy_m = (throat_xy_um+1) * 1e-6
    throat_length = throat_z_um * 1e-6
    A_throat = (2.0 * throat_xy_m) ** 2
    rC = ra_um * 1e-6

    # Total wetting layer area (fully wetting)
    Aw = (2*rC)**2 - np.pi * rC**2

    # DuMux Zhou beta(alpha, theta, f)
    alpha = beta_corner
    sinAlpha = np.sin(alpha)
    sinSum = np.sin(alpha + theta)
    cosSum = np.cos(alpha + theta)

    phi1 = cosSum*cosSum + cosSum*sinSum*np.tan(alpha)
    phi2 = 1.0 - theta/(np.pi/2.0 - alpha)
    phi3 = cosSum/np.cos(alpha)
    B = (np.pi/2.0 - alpha)*np.tan(alpha)

    crevice_beta = (
        12.0*sinAlpha*sinAlpha*(1.0 - B)*(1.0 - B)*(phi1 - B*phi2)*(phi3 + f*B*phi2)**2
        / ((1.0 - sinAlpha)*(1.0 - sinAlpha)*B*B*(phi1 - B*phi2)**3)
    )

    # DuMux-style geometric transmissibility summed over 4 identical corners
    g_geom = Aw * rC*rC / (throat_length * crevice_beta)

    # If you want hydraulic conductance like your old gij, divide by viscosity
    gij = g_geom / muw

    # Convert conductance to flux
    return -(gij ) * P_pa

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_p = set()
plotted_meshes = set()

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
            continue

        R_um, Qw = data

        x = occupied_area_fraction_from_summary(R_um, summary_lookup, throat_xy_um)

        ra_um = np.array([
            summary_lookup[int(round(float(r)))]["curvature_radius_um"]
            for r in R_um
        ], dtype=float)

        Ab_um2 = np.array([
            summary_lookup[int(round(float(r)))]["bubble_area_um2"]
            for r in R_um
        ], dtype=float)


        Qa = np.array([
            throat_water_flux(P,throat_xy_um, THROAT_Z_UM,  Ab, )
            for Ab in Ab_um2
        ], dtype=float)

        # Qa = np.array([
        #     throat_water_flux_ransohoffRadke(P, throat_xy_um, ra, THROAT_Z_UM)
        #     for ra in ra_um
        # ], dtype=float)

        y = Qw / Qa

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

ax.set_title(f"Dimensionless water flux vs cross-sectional area (run {RUN}, G={G_FIXED})")
ax.set_xlabel(r"Occupied area fraction $\phi_A = A_{bub}/A_{throat}$")
ax.set_ylabel(r"Dimensionless flux $Q_w/Q_a$")
ax.grid(True)


#ax.set_xscale("log")
# ax.set_yscale("log")
ax.set_ylim(0.5, 1.3)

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

leg1 = ax.legend(handles=mesh_legend, title="Mesh / model", loc="upper left")
ax.add_artist(leg1)
ax.legend(handles=p_legend, title="Pressure", loc="upper right")

plt.tight_layout()
plt.show()