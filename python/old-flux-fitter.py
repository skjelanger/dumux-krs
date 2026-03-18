import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

# ---------------- constants ----------------
UM_TO_M = 1e-6

# ---------------- paths ----------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()

RUN_TAG = "G4"
MESH_QUALITY = "coarse_quart"
RUN_FOLDER = f"run{RUN_TAG}_{MESH_QUALITY}"

# ---- choose G values ----
G_list = [1, 100]     # add more if you have CSVs
G_FIT = 1             # fit only at this G

def stokes_csv_path(run_folder: str, mesh_quality: str, g_force: int) -> Path:
    return (DATA_DIR / run_folder / f"result_{mesh_quality}_{g_force}G_0Pa.csv").resolve()

# ---------------- geometry ----------------
d_t = 101e-6
A_THROAT = d_t ** 2  # [m^2]

def bubble_area_from_r_um(r_um):
    """Ab = pi R^2 [m^2]."""
    r_m = np.asarray(r_um, float) * UM_TO_M
    return np.pi * r_m**2

def phiA_from_r_um(r_um):
    """phiA = Ab/At (dimensionless)."""
    return bubble_area_from_r_um(r_um) / A_THROAT

def bubble_volume_from_R_um(R_um):
    R_m = np.asarray(R_um, float) * UM_TO_M
    return (4.0/3.0) * np.pi * R_m**3

def channel_volume_from_R_um(R_um):
    # your channel volume definition from the other script
    R_m = np.asarray(R_um, float) * UM_TO_M
    return A_THROAT * (2.0 * R_m)

def phi_from_volume_fraction(R_um):
    Vb = bubble_volume_from_R_um(R_um)
    Vc = channel_volume_from_R_um(R_um)
    with np.errstate(divide="ignore", invalid="ignore"):
        return Vb / Vc

# ---------------- HR velocity ----------------
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
g0 = 9.81

def HR_velocity(R_um, g_force):
    """Hadamard–Rybczynski velocity scale U_HR(R,G)."""
    R_m = np.asarray(R_um, float) * UM_TO_M
    factor = (muw + mun) / (2 * muw + 3 * mun)
    return ((2/3) * R_m**2 * (g_force * g0) * drho / muw) * factor

# ---------------- I/O ----------------
def load_stokes_water_velocity(run_folder: str, mesh_quality: str, g_force: int):
    csv_file = stokes_csv_path(run_folder, mesh_quality, g_force)
    print("stokes csv:", csv_file)
    if not csv_file.exists():
        raise FileNotFoundError(csv_file)

    r_um, uw = [], []
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue
            wv = row.get("waterVelocity", "")
            if wv in ("", None):
                continue
            r_um.append(float(row["radius_um"]))
            uw.append(float(wv))

    r_um = np.asarray(r_um, float)
    uw = np.asarray(uw, float)
    order = np.argsort(r_um)
    return r_um[order], uw[order]

# ---------------- fit: y = a*x through origin ----------------
def fit_a_through_origin(x, y):
    """
    Fit |y| ≈ a*x through origin.
    Returns a, rmse(|y|), r2_0 on |y|, mask_used
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    Y = np.abs(y)
    m = np.isfinite(x) & np.isfinite(Y) & (x > 0) & (Y > 0)
    x = x[m]; Y = Y[m]
    if x.size < 2:
        return np.nan, np.nan, np.nan, m

    a_hat = float(np.dot(x, Y) / np.dot(x, x))

    Y_pred = a_hat * x
    rmse = float(np.sqrt(np.mean((Y - Y_pred) ** 2)))

    ss_res = float(np.sum((Y - Y_pred) ** 2))
    ss_tot0 = float(np.sum(Y ** 2))
    r2_0 = 1.0 - ss_res / ss_tot0 if ss_tot0 > 0 else np.nan
    return a_hat, rmse, r2_0, m

def eval_rmse_r2_through_origin(x, y, a_hat):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(a_hat)
    x = x[m]; y = y[m]
    if x.size < 2:
        return np.nan, np.nan
    y_pred = a_hat * x
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot0 = float(np.sum(y ** 2))
    r2_0 = 1.0 - ss_res / ss_tot0 if ss_tot0 > 0 else np.nan
    return rmse, r2_0


def Vb_model(R_um, g_force):
    phi = phi_from_volume_fraction(R_um)
    psi = 1.0 - phi
    psi = np.clip(psi, 1e-12, None)   # safety
    return (psi ** 2.25) * HR_velocity(R_um, g_force)

def Abubble(R_um):
    R_m = np.asarray(R_um, float) * UM_TO_M
    return np.pi * R_m**2

def predictor_X(R_um, g_force):
    return Vb_model(R_um, g_force) * Abubble(R_um)   # [m^3/s]

def Ab_over_Athroat(R_um):
    return bubble_area_from_r_um(R_um) / A_THROAT

# ---------------- main ----------------

# 1) load reference G and fit a_hat at G_FIT
r_ref, uw_ref = load_stokes_water_velocity(RUN_FOLDER, MESH_QUALITY, G_FIT)
Qw_ref = uw_ref * A_THROAT
X_ref = predictor_X(r_ref, G_FIT)
a_fit, rmse_fit, r2_fit, m_fit = fit_a_through_origin(X_ref, Qw_ref)

print("\n==== FIT (reference) ====")
print(f"G_FIT = {G_FIT}")
print(f"a_fit = {a_fit:.6e}  [-]")
print(f"RMSE(G={G_FIT}) = {rmse_fit:.6e}")
print(f"R^2_0(G={G_FIT}) = {r2_fit:.6g}")
print(f"Points used: {int(np.sum(m_fit))}/{len(m_fit)}")

# 2) plot all G data + scaled fits
plt.figure(figsize=(7.5, 5.5))

for G in G_list:
    r, uw = load_stokes_water_velocity(RUN_FOLDER, MESH_QUALITY, G)
    Qw = uw * A_THROAT
    phiA = phiA_from_r_um(r)

    # data
    plt.scatter(phiA, Qw, s=25, marker="d", label=f"Data G={G}")

    # scale slope using HR(G)
    X = predictor_X(r, G)
    Q_pred_mag = a_fit * X

    # put sign back to match data
    sign_q = float(np.sign(np.nanmedian(Qw))) if np.isfinite(np.nanmedian(Qw)) else 1.0
    if sign_q == 0:
        sign_q = 1.0
    Q_pred = sign_q * Q_pred_mag

    rmse_G, r2_G = eval_rmse_r2_through_origin(X, np.abs(Qw), a_fit)
    print(f"\n---- Evaluate scaled fit at G={G} ----")
    print(f"RMSE(G={G}) = {rmse_G:.6e}")
    print(f"R^2_0(G={G}) = {r2_G:.6g}")

    # overlay curve in phiA space (sorted)
    order = np.argsort(phiA)
    plt.plot(phiA[order], Q_pred[order], linestyle=":", linewidth=2, alpha=0.9,
            label=f"Fit: $Q=a V_b \,A$  G={G}")    

# annotation
fit_text = (
    r"$|Q_w| = a\,V_b A$" "\n"
    r"$V_b=(1-\phi)^{2.25}\,V_{HR}(R,G)$" "\n"
    rf"$a={a_fit:.3g}$ (fit at $G={G_FIT}$)"
)

plt.text(
    0.02, 0.75, fit_text,
    transform=plt.gca().transAxes,
    fontsize=9,
    va="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
)

plt.xlabel(r"Area fraction $\phi_A = A_b/A_t$")
plt.ylabel(r"Water volumetric flux $Q_w$ [m$^3$/s]")
plt.title("Water volumetric flux vs area fraction")
plt.grid(True)
plt.legend(loc="best", fontsize=8)
plt.tight_layout()
plt.show()
