import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path
import re

# ---------------- constants ----------------
UM_TO_M = 1e-6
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
gForce = 1

A_THROAT = (100e-6) ** 2  # m^2

def HR_velocity(R_um):
    R_m = np.asarray(R_um, float) * UM_TO_M
    factor = (muw + mun) / (2 * muw + 3 * mun)
    return ((2/3) * R_m**2 * gForce * 9.81 * drho / muw) * factor

def bubble_volume_from_R_um(R_um):
    R_m = np.asarray(R_um, float) * UM_TO_M
    return (4.0/3.0) * np.pi * R_m**3

# ---------------- I/O helpers ----------------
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
            r.append(float(row["radius_um"]))
            bv = row.get("bubbleVelocity", "")
            vb.append(float(bv))

    r = np.asarray(r, float)
    vb = np.asarray(vb, float)
    order = np.argsort(r)
    return r[order], vb[order]

def parse_R_from_mesh_name(mesh_name: str):
    m = re.search(r"_r(\d+)", str(mesh_name))
    return float(m.group(1)) if m else None

def load_bubble_length_map(geom_csv: Path):
    """Return dict: R_um -> L_m (from geometry CSV)."""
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

            out[R_key] = L * 1e-4  # <-- keep your current scaling
    return out

def bubble_length_interp(R_um, L_map):
    """Smooth L(R) via linear interpolation over L_map keys."""
    R_um = np.asarray(R_um, float)
    keys = np.array(sorted(L_map.keys()), float)
    vals = np.array([L_map[k] for k in keys], float)
    return np.interp(R_um, keys, vals, left=np.nan, right=np.nan)

# ---------------- dataset assembly ----------------
def splice_datasets(r_coarse, v_coarse, r_pill, v_pill, cut_um=CUT_R_UM):
    """Use coarse for R<cut, pill for R>=cut. Returns sorted arrays."""
    m_c = r_coarse < cut_um
    m_p = r_pill >= cut_um
    r = np.concatenate([r_coarse[m_c], r_pill[m_p]])
    v = np.concatenate([v_coarse[m_c], v_pill[m_p]])
    order = np.argsort(r)
    return r[order], v[order]

def bubble_length_piecewise(R_um, L_map, cut_um=CUT_R_UM):
    """L = 2R for R<cut, else interpolated geometry table."""
    R_um = np.asarray(R_um, float)
    L = np.empty_like(R_um, dtype=float)

    m_coarse = R_um < cut_um
    L[m_coarse] = 2.0 * R_um[m_coarse] * UM_TO_M  # 2R in meters
    L[~m_coarse] = bubble_length_interp(R_um[~m_coarse], L_map)
    return L

# ---------------- fit/model ----------------
def fit_a_b_on_volume_fraction(R_um, Vb, L_m):
    HR = HR_velocity(R_um)
    Vbubble = bubble_volume_from_R_um(R_um)
    Vthroat = A_THROAT * L_m
    psi = 1.0 - (Vbubble / Vthroat)

    m = np.isfinite(Vb) & np.isfinite(HR) & np.isfinite(psi)
    m &= (Vb > 0) & (HR > 0) & (psi > 0)

    y = np.log(Vb[m] / HR[m])
    X = np.column_stack([np.ones_like(y), np.log(psi[m])])

    coeffs, residuals, *_ = np.linalg.lstsq(X, y, rcond=None)
    ln_a, b = coeffs
    a = float(np.exp(ln_a))

    rss = float(residuals[0]) if residuals.size else float(np.sum((X @ coeffs - y) ** 2))
    rmse = float(np.sqrt(rss / len(y)))
    return a, float(b), rmse

def model_velocity_volume_fraction(R_um, L_m, a, b):
    HR = HR_velocity(R_um)
    Vbubble = bubble_volume_from_R_um(R_um)
    Vthroat = A_THROAT * L_m
    psi = 1.0 - (Vbubble / Vthroat)
    return a * (psi**b) * HR

# ---------------- main ----------------
r_cq, vb_cq = load_stokes_no_dp(FOLDER_COARSE, "coarse_quart", G_FIT)
r_pq, vb_pq = load_stokes_no_dp(FOLDER_PILL,   "pillcoarse_quart", G_FIT)

r_data, v_data = splice_datasets(r_cq, vb_cq, r_pq, vb_pq, CUT_R_UM)
print(f"Using {np.sum(r_cq < CUT_R_UM)} coarse points (R<{CUT_R_UM:g}) and {np.sum(r_pq >= CUT_R_UM)} pill points (R>={CUT_R_UM:g})")
print("R range:", r_data.min(), "to", r_data.max())

L_map = load_bubble_length_map(GEOM_CSV)
L_data = bubble_length_piecewise(r_data, L_map, CUT_R_UM)

a, b, rmse = fit_a_b_on_volume_fraction(r_data, v_data, L_data)
print("\nFit vs volume fraction (psi = 1 - Vbubble/Vthroat):")
print(f"a = {a:.6g}")
print(f"b = {b:.6g}")
print(f"RMSE = {rmse:.6e}")

R_fit = np.linspace(1, 65, 600)
L_fit = bubble_length_piecewise(R_fit, L_map, CUT_R_UM)

V_fit = model_velocity_volume_fraction(R_fit, L_fit, a, b)
HR_fit = HR_velocity(R_fit)

mask = np.isfinite(V_fit)

plt.figure(figsize=(7, 5))
plt.plot(R_fit, HR_fit, linestyle="--", linewidth=1.2, label="Hadamard–Rybczynski")
plt.scatter(r_data, v_data, marker="d", label="Fresh data (spliced)")
plt.plot(R_fit[mask], V_fit[mask], linestyle=":", linewidth=2, label="Fit (volume fraction model)")

plt.xlabel("Bubble radius R [µm]")
plt.ylabel("Bubble velocity [m/s]")
plt.title("Bubble velocity in square throat (volume-fraction fit)")
plt.grid(True)
plt.legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()
