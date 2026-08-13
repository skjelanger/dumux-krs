import re
import subprocess
from pathlib import Path
import csv
import time
import datetime
import gc
import os
import traceback

# ----------------- user config -----------------
RUN = "20"
TYPE = "P"    
BUBBLE_NOSLIP = True  # True: bubble has no-slip, False: bubble has free-slip


# mesh_quality = "pill2normalcoarsest25_quart"
mesh_quality = "pill2normalcoarser25_quart"
# mesh_quality = "pill2normalcoarse25_quart"
# mesh_quality = "pill2normalokay25_quart"
# mesh_quality = "pill2normalnormal25_quart"

RADII = [40, 39, 38, 37, 36, 34, 32, 30, 28, 26, 24, 23, 20, 17, 15, 12, 10, 8, 5, 3]



# mesh_quality = "pill2shortnormal25_quart"
# RADII = [12,37]#[30, 28, 25, 20, 15, 12, 10, 8, 6, 4, 2]

# mesh_quality = "pill2longnormal25_quart"
# RADII =[48, 45, 40, 38, 35, 32, 30, 28,25]



# mesh_quality = "pill2normalnormal40_quart"
# RADII = [64, 62, 60, 59, 57, 55, 52, 50, 47, 45, 43, 41, 40, 38, 35, 31, 26, 20, 15, 10, 6]

# mesh_quality = "pill2shortnormal40_quart"
# RADII =[45, 40, 38, 35, 30, 25, 20, 15, 10, 5]

# mesh_quality = "pill2longnormal40_quart"
# RADII =[70, 65, 60, 55, 50, 45]



# mesh_quality = "pill2normalnormal50_quart"
# RADII =[70, 67, 65, 63, 61, 59, 57, 54, 52, 51, 50, 49, 48, 45, 42, 38, 35, 31, 26, 20, 15, 10]


GRAVITY = [0] # 1, 50, 100
PRESSURE = [25] # -50, -25, 25, 50

enableQuarterization = mesh_quality.endswith("_quart")
convergeFlux = False
applyPressureCorrection = False

if (applyPressureCorrection and convergeFlux):
    print(f"WARNING: Applied pressure correction {appliedPressureCorrection}, while converging flux!")
elif (convergeFlux):
    print("Converging flux.")
elif (applyPressureCorrection):
    print("Applying pressure correction.")
elif (TYPE=="G" and not convergeFlux):
    print("WARNING: No pressure correction or flux convergence applied for TYPE=G. This may lead to unphysical results.")
elif (TYPE=="P" and convergeFlux):
    print("WARNING: Converging flux for TYPE=P. This may lead to unphysical results.")
elif (TYPE=="PG" and (not applyPressureCorrection or convergeFlux)):
    print("WARNING: TYPE=PG requires both pressure correction and flux. This may lead to unphysical results.")
else:
    print("No pressure correction or flux convergence applied.")

# ----------------- directories -----------------
SCRIPT_DIR = Path(__file__).resolve().parent
BUILD_DIR = (SCRIPT_DIR / "../build-cmake/appl/bubble-velocity").resolve()
print("BUILD DIR: ", BUILD_DIR)

RUN_ID = f"run{TYPE}{RUN}_{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}"
PRESSURE_CORR_CSV = (SCRIPT_DIR / "bubble-velocity-data" / f"pressure_correction_summary_runG{RUN}.csv").resolve()
EXE = BUILD_DIR / "bubble_velocity_stokes"
BASE_INPUT = BUILD_DIR / "params.input"
BASE_OUT = BUILD_DIR / "sweep_runs"
OUT_DIR = BASE_OUT / RUN_ID
OUT_DIR.mkdir(parents=True, exist_ok=True)
MESH_DIR = (BUILD_DIR / "../../../appl/bubble-velocity/mesh" / mesh_quality).resolve()

def load_pressure_corrections(csv_path: Path) -> dict[tuple[str, int, int], float]:
    """
    Returns lookup:
        (mesh_quality, gravity, radius_um) -> pressureCorrection
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Pressure correction CSV not found: {csv_path}")

    table = {}

    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                mq = str(row["mesh_quality"]).strip()
                g = int(float(row["gravity"]))

                r = int(float(row["radius_um"]))
                pc = float(row["pressureCorrection"])
            except Exception:
                continue

            table[(mq, g, r)] = pc

    if not table:
        raise RuntimeError(f"No valid pressure correction entries found in: {csv_path}")

    return table

if (applyPressureCorrection):
    PRESSURE_CORR_TABLE = load_pressure_corrections(PRESSURE_CORR_CSV)

def get_pressure_correction(mesh_quality: str, G: int, R: int) -> float:
    key = (mesh_quality, G, R)

    if key not in PRESSURE_CORR_TABLE:
        raise KeyError(
            f"No pressureCorrection found for mesh_quality={mesh_quality}, G={G}, R={R}"
        )

    return PRESSURE_CORR_TABLE[key]

# convert seconds to hours minutes, and seconds, in string format.
def fmt_hms(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"

MPI_NP = None

# mesh elements parser
_mesh_elem_cache = {}

def msh2_element_count(mesh_path: Path) -> int | None:
    p = str(mesh_path)
    if p in _mesh_elem_cache:
        return _mesh_elem_cache[p]

    try:
        with mesh_path.open("r", errors="ignore") as f:
            for line in f:
                if line.strip() == "$Elements":
                    n = int(next(f).strip())
                    _mesh_elem_cache[p] = n
                    return n
    except Exception:
        pass

    _mesh_elem_cache[p] = None
    return None

# Run each simulation and extract relevant data.
re_iter = re.compile(r"^=+\s*ITERATION\s+(\d+)\s*=+")
re_results_header = re.compile(r"^\[RESULTS\]\s*$")
re_kv = re.compile(r"(\w+)=([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)")
re_bbtree = re.compile( r"Computed bounding box tree with\s+(\d+)\s+nodes\s+for\s+(\d+)\s+grid entities", re.IGNORECASE)
re_dofs = re.compile(r"Total number of dofs on rank 0:\s+(\d+)", re.IGNORECASE)

def run_case(R: int, G:int, P:int, name: str, bubbleNoSlip: bool) -> dict:
    mesh_name = f"channel_r{R}_{mesh_quality}.msh"
    mesh_path = (MESH_DIR / mesh_name).resolve()
    if not mesh_path.exists():
        print(f"  [R={R} um] Mesh not found! Path: {mesh_path}.")
        return None

    appliedPressureCorrection = 0.0
    if (applyPressureCorrection):
        try:
            appliedPressureCorrection = get_pressure_correction(mesh_quality, G, R)
            print(f"Applying pressure correction {appliedPressureCorrection} Pa")
        except:
            print(f"  [R={R} um] Failed to retrieve pressure correction.")
            return None

    overrides = [
        "-Grid.File", str(mesh_path),
        "-Problem.Name", str(name),
        "-Problem.EnableQuarterization", str(enableQuarterization).lower(),
        "-Problem.ConvergeFlux", str(convergeFlux).lower(),
        "-Problem.BubbleRadius", f"{R}e-6",
        "-Problem.gForce", str(G),
        "-Problem.DrivingPressure", str(P),
        "-Problem.PressureCorrection", str(appliedPressureCorrection),
        "-Problem.Epsilon", "2e-8",
        "-Problem.MaxBalancingIterations", "8",
        "-Problem.BubbleNoSlip", str(bubbleNoSlip).lower()
    ]

    cmd = []
    if MPI_NP is not None:
        cmd += ["mpirun", "-np", str(MPI_NP)]
    cmd += [str(EXE), str(BASE_INPUT), *overrides]

    t_case0 = time.perf_counter()

    # Stream output live
    proc = subprocess.Popen(
        cmd,
        cwd=str(BUILD_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,  # line buffered
        universal_newlines=True,
    )

    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append(line)

        m_it = re_iter.match(line.strip())
        if m_it:
            it = m_it.group(1)
            elapsed_case = time.perf_counter() - t_case0
            print(f"  [R={R} um] starting ITERATION {it}  (elapsed {elapsed_case:.1f}s)")

    proc.wait()
    output = "".join(lines)

    # --- parse mesh / problem size info from log ---
    bbtree_nodes = None
    grid_entities = None
    matches = list(re_bbtree.finditer(output))
    if matches:
        m = matches[-1]
        bbtree_nodes = int(m.group(1))
        grid_entities = int(m.group(2))

    dofs_rank0 = None
    m = re_dofs.search(output)
    if m:
        dofs_rank0 = int(m.group(1))
        
    # find elements
    elements_msh = msh2_element_count(mesh_path)

    # Save log
    log_path = OUT_DIR / f"{name}.log"
    log_path.write_text(output)

    # Parse RESULT line
    kv_pairs = {}
    lines_out = output.splitlines()
    for i, line in enumerate(lines_out):
        if re_results_header.match(line.strip()):
            if i + 1 < len(lines_out):
                kv_pairs = dict(re_kv.findall(lines_out[i + 1]))
            break

    def get_float(key):
        v = kv_pairs.get(key)
        return float(v) if v is not None else None

    case_elapsed = time.perf_counter() - t_case0
    print(f"  [R={R} um] done, returncode={proc.returncode}, time={case_elapsed:.1f}s")

    return {
        "radius_um": R,
        "mesh": mesh_name,
        "grid_entities": grid_entities,
        "bbtree_nodes": bbtree_nodes,
        "dofs_rank0": dofs_rank0,
        "elements_msh": elements_msh,
        "returncode": proc.returncode,
        "case_time_s": case_elapsed,
        "wallVelocity": get_float("wallVelocity"),
        "bubbleVelocity": get_float("bubbleVelocity"),
        "bubbleVolume": get_float("bubbleVolume"),
        "conductance": get_float("conductance"),
        "bubbleRadius": get_float("bubbleRadius"),
        "gForce": get_float("gForce"),
        "waterFlux": get_float("waterFlux"),
        "waterFluxQuart": get_float("waterFluxQuart"),
        "waterVelocity": get_float("waterVelocity"),
        "pressureGradient": get_float("pressureGradient"),
        "initialPressureGradient": get_float("initialPressureGradient"),
        "drivingPressure": get_float("drivingPressure"),
        "appliedPressureCorrection": appliedPressureCorrection,
        "pressureCorrection": get_float("pressureCorrection"),
        "log": str(log_path),
        "cmd": " ".join(cmd),
    }

def main():
    t0 = time.perf_counter()

    if not EXE.exists():
        raise FileNotFoundError(f"Executable not found: {EXE}")
    if not BASE_INPUT.exists():
        raise FileNotFoundError(f"Base input not found: {BASE_INPUT}")

    CLEAN_FIELDS = [
        "radius_um",
        "mesh",
        "elements_msh",
        "grid_entities",
        "bbtree_nodes",
        "dofs_rank0",
        "returncode",
        "case_time_s",
        "wallVelocity",
        "bubbleVelocity",
        "bubbleVolume",
        "conductance",
        "bubbleRadius",
        "gForce",
        "waterFlux",
        "waterFluxQuart",
        "waterVelocity",
        "pressureGradient",
        "initialPressureGradient",
        "drivingPressure",
        "appliedPressureCorrection",
        "pressureCorrection",
    ]

    N_total = len(PRESSURE) * len(GRAVITY) * len(RADII)
    sum_case_time = 0.0
    done = 0

    for P in PRESSURE:
        pTag = f"n{abs(P)}" if P < 0 else f"{P}"

        for G in GRAVITY:
            if (G == 0 and convergeFlux):
                raise RuntimeError("Should never converge flux when gravity is zero.")

            OUT_CSV = OUT_DIR / f"result_{mesh_quality}_{G}G_{pTag}Pa.csv"

            # Open once per (G,P) and append per radius
            OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
            file_exists = OUT_CSV.exists()
            file_empty = (not file_exists) or (OUT_CSV.stat().st_size == 0)

            with OUT_CSV.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CLEAN_FIELDS)

                if file_empty:
                    writer.writeheader()
                    f.flush()
                    os.fsync(f.fileno())

                for R in RADII:
                    print(f"\n=== Running: {R} um, {G} G, {P} Pa, {mesh_quality}. ===")
                    t1 = time.perf_counter()
                    name = f"bubblevelocity_{TYPE}{RUN}_{mesh_quality}_r{R:02d}_{G}G_{pTag}Pa"

                    gc.collect()
                    time.sleep(3)

                    try:
                        result = run_case(R, G, P, name, BUBBLE_NOSLIP)
                    except Exception as exc:
                        print(f"  [R={R} um] ERROR during simulation: {exc}")
                        traceback.print_exc()
                        done += 1
                        elapsed_s = time.perf_counter() - t1
                        eta_s = elapsed_s * (N_total - done)
                        print(f"Estimated remaining time: {fmt_hms(eta_s)}\n")
                        continue

                    if result is None:
                        print(f"  [R={R} um] run cancelled.")
                    elif result["returncode"] == 0:
                        writer.writerow({k: result.get(k) for k in CLEAN_FIELDS})
                        f.flush()
                        os.fsync(f.fileno())
                        print(f"  [R={R} um] appended row to {OUT_CSV.name}")
                    else:
                        print(f"  [R={R} um] NOT writing row (returncode={result['returncode']}).")

                    # ---- progress / ETA ----
                    done += 1
                    elapsed_s = time.perf_counter() - t1
                    eta_s = elapsed_s * (N_total - done)
                    print(f"Estimated remaining time: {fmt_hms(eta_s)}\n")

            print(f"CSV updated: {OUT_CSV}")

    elapsed = time.perf_counter() - t0
    print(f"\nDone. Total sweep time: {elapsed:.2f} s")
    print(f"Logs in: {OUT_DIR}/")

if __name__ == "__main__":
    main()
