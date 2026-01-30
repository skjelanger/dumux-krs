import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path
import re

# ---------------- constants ----------------
UM_TO_M = 1e-6
M3_TO_NL = 1e12  # m^3 -> nL

# grid ranges (start coarse; zoom in later)
A_MIN, A_MAX, A_STEPS = -5.0, 5.0, 401
B_MIN, B_MAX, B_STEPS = -5.0, 5.0, 401

# where we switch the internal L(R) model for plotting/evaluation
CUT_R_UM = 49.0

# ---------------- paths ----------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()

RUN_TAG = "G4"
G_FIT = 1

FOLDER_COARSE = f"run{RUN_TAG}_coarse_quart"
FOLDER_PILL   = f"run{RUN_TAG}_pillcoarse_quart"

GEOM_CSV = (SCRIPT_DIR / "../appl/bubble-velocity/mesh/pillcoarse_quart/mesh_summary_pillcoarse_quart.csv").resolve()

def stokes_csv_path(run_folder: str, mesh_quality: str, g_force: int) -> Path:
    return (DATA_DIR / run_folder / f"result_{mesh_quality}_{g_force}G_0Pa.csv").resolve()

# ---------------- physics ----------------
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
gForce = 1.0

A_THROAT = (100e-6) ** 2  # m^2

def HR_velocity(R_um):
    R_m = np.asarray(R_um, float) * UM_TO_M
    factor = (muw + mun) / (2 * muw + 3 * mun)
    return ((2 / 3) * R_m**2 * (gForce * 9.81) * drho / muw) * factor

def bubble_volume_from_R_um(R_um):
    R_m = np.asarray(R_um, float) * UM_TO_M
    return (4.0 / 3.0) * np.pi * R_m**3

def bubble_volume_nL_from_R_um(R_um):
    return bubble_volume_from_R_um(R_um) * M3_TO_NL

# If you ever want volume->radius later:
def radius_um_from_volume_m3(V_m3):
    V_m3 = np.asarray(V_m3, float)
    R_m = (3.0 * V_m3 / (4.0 * np.pi)) ** (1.0 / 3.0)
    return R_m / UM_TO_M

# ---------------- I/O ----------------
def load_stokes_no_dp(run_folder: str, mesh_quality: str, g_force: int):
    csv_file = stokes_csv_path(run_folder, mesh_quality, g_force)
    print("stokes csv:", csv_file)
    if not csv_file.exists():
        raise FileNotFoundError(csv_file)

    r, vb = [], []
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue
            bv = row.get("bubbleVelocity", "")
            if bv in ("", None):
                continue
            r.append(float(row["radius_um"]))
            vb.append(float(bv))

    r = np.asarray(r, float)
    vb = np.asarray(vb, float)
    order = np.argsort(r)
    return r[order], vb[order]

def parse_R_from_mesh_name(mesh_name: str):
    m = re.search(r"_r(\d+)", str(mesh_name))
    return float(m.group(1)) if m else None

def load_bubble_length_map(geom_csv: Path, length_scale_to_m: float = 1e-4):
    if not geom_csv.exists():
        raise FileNotFoundError(f"Geometry CSV not found: {geom_csv}")

    out = {}
    with open(geom_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            R_key = None
            if row.get("R_um"):
                try:
                    R_key = float(row["R_um"])
                except Exception:
                    R_key = None
            if R_key is None:
                R_key = parse_R_from_mesh_name(row.get("mesh_name", ""))

            if R_key is None:
                continue

            try:
                L = float(row["bubble_length"])
            except Exception:
                continue

            out[R_key] = L * length_scale_to_m
    return out

def bubble_length_interp(R_um, L_map):
    R_um = np.asarray(R_um, float)
    keys = np.array(sorted(L_map.keys()), float)
    vals = np.array([L_map[k] for k in keys], float)
    return np.interp(R_um, keys, vals, left=np.nan, right=np.nan)

# ---------------- internal L(R) model ----------------
def L_of_R_um(R_um, L_map, cut_um=CUT_R_UM):
    """
    Internal length model used everywhere (fit + prediction).
    Only input is R.
      - R < cut:  L = 2R
      - R >= cut: L = interp(table)
    """
    R_um = np.asarray(R_um, float)
    L = np.empty_like(R_um, float)

    m_low = R_um < cut_um
    L[m_low] = 2.0 * R_um[m_low] * UM_TO_M
    L[~m_low] = bubble_length_interp(R_um[~m_low], L_map)
    return L

# ---------------- merged dataset (no L stored) ----------------
def merge_datasets(r_cq, v_cq, r_pq, v_pq):
    r_all = np.concatenate([r_cq, r_pq])
    v_all = np.concatenate([v_cq, v_pq])
    order = np.argsort(r_all)
    return r_all[order], v_all[order]

# ---------------- model + fit ----------------
def compute_phi_from_R(R_um, L_map):
    R_um = np.asarray(R_um, float)
    L_m = L_of_R_um(R_um, L_map)
    Vbubble = bubble_volume_from_R_um(R_um)
    Vthroat = A_THROAT * L_m
    return Vbubble / Vthroat  # phi(R)

def model_velocity_R_only(R_um, L_map, a, b, c):
    """
    V(R) = (1-phi(R))^a * HR(R) + phi(R)^b * c
    (only input needed is R, because phi uses internal L(R))
    """
    HR = HR_velocity(R_um)
    phi = compute_phi_from_R(R_um, L_map)
    om = np.clip(1.0 - phi, 1e-12, None)
    ph = np.clip(phi, 1e-12, None)
    return (om ** a) * HR + (ph ** b) * c

def fit_a_b_c_R_only(R_um, Vb, L_map,
                     a_min=A_MIN, a_max=A_MAX, a_steps=A_STEPS,
                     b_min=B_MIN, b_max=B_MAX, b_steps=B_STEPS):
    """
    Fit: V = (1-phi(R))^a * HR + phi(R)^b * c
    For each (a,b) solve best c by least squares (scalar).
    """
    R_um = np.asarray(R_um, float)
    Vb = np.asarray(Vb, float)

    HR = HR_velocity(R_um)
    phi = compute_phi_from_R(R_um, L_map)

    om = np.clip(1.0 - phi, 1e-12, None)
    ph = np.clip(phi, 1e-12, None)

    m = np.isfinite(Vb) & np.isfinite(HR) & np.isfinite(phi)
    m &= (Vb > 0) & (HR > 0) & (phi >= 0)

    Vbm = Vb[m]
    HRm = HR[m]
    omm = om[m]
    phm = ph[m]

    a_grid = np.linspace(a_min, a_max, a_steps)
    b_grid = np.linspace(b_min, b_max, b_steps)

    best_rmse = None
    best_params = None

    for a in a_grid:
        base = (omm ** a) * HRm
        y = Vbm - base

        for b in b_grid:
            g = phm ** b
            gg = float(np.dot(g, g))
            c_hat = float(np.dot(g, y) / gg) if gg > 0 else 0.0
            resid = y - g * c_hat
            rmse = float(np.sqrt(np.mean(resid**2)))

            if (best_rmse is None) or (rmse < best_rmse):
                best_rmse = rmse
                best_params = (float(a), float(b), float(c_hat))

    a_best, b_best, c_best = best_params
    return a_best, b_best, c_best, best_rmse

# ---------------- main ----------------
def main():
    r_cq, vb_cq = load_stokes_no_dp(FOLDER_COARSE, "coarse_quart", G_FIT)
    r_pq, vb_pq = load_stokes_no_dp(FOLDER_PILL,   "pillcoarse_quart", G_FIT)

    print(f"Coarse:     N={len(r_cq)}, R=[{r_cq.min():g}, {r_cq.max():g}] µm")
    print(f"Pillcoarse: N={len(r_pq)}, R=[{r_pq.min():g}, {r_pq.max():g}] µm")

    L_map = load_bubble_length_map(GEOM_CSV, length_scale_to_m=1e-4)
    m_pill_plot = r_pq >= 50.0

    # merged dataset (R,V only)
    r_data, v_data = merge_datasets(r_cq, vb_cq, r_pq, vb_pq)

    a, b, c, rmse = fit_a_b_c_R_only(r_data, v_data, L_map)
    print("\nMerged fit (R-only API): V = (1-phi(R))^a * HR(R) + phi(R)^b * c")
    print(f"  a = {a:.6g}")
    print(f"  b = {b:.6g}")
    print(f"  c = {c:.6g}   [m/s]")
    print(f"  RMSE = {rmse:.6e}  [m/s]")

    # Plot vs volume
    R_fit = np.linspace(r_data.min(), r_data.max(), 800)
    V_fit = model_velocity_R_only(R_fit, L_map, a, b, c)
    HR_fit = HR_velocity(R_fit)

    # coarse: plot all
    x_cq = bubble_volume_nL_from_R_um(r_cq)
    x_pq = bubble_volume_nL_from_R_um(r_pq[m_pill_plot])  
    x_fit = bubble_volume_nL_from_R_um(R_fit)

    mask = np.isfinite(V_fit) & np.isfinite(x_fit)

    plt.figure(figsize=(7, 5))
    plt.scatter(x_cq, vb_cq, marker="o", label="Coarse data")
    plt.scatter(x_pq, vb_pq[m_pill_plot], marker="d",
                label="Pillcoarse data (R ≥ 50 µm)")    
    plt.plot(x_fit[mask], V_fit[mask], linestyle=":", linewidth=2,
             label=r"Fit: $(1-\phi(R))^a HR(R) + \phi(R)^b c$")

    plt.xlabel("Bubble volume [nL]")
    plt.ylabel("Bubble velocity [m/s]")
    plt.ylim(0,0.01)
    plt.title("Bubble velocity vs bubble volume (merged fit, R-only evaluation)")
    plt.grid(True)
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
