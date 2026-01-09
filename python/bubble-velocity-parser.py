import re
import subprocess
from pathlib import Path
import csv
import time
import datetime
import gc

RUN_ID = f"run_{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}"

# ----------------- user config -----------------
SCRIPT_DIR = Path(__file__).resolve().parent
BUILD_DIR = (SCRIPT_DIR / "../build-cmake/appl/bubble-velocity").resolve()
print("BUILD DIR: ", BUILD_DIR)

EXE = BUILD_DIR / "bubble_velocity_stokes"
BASE_INPUT = BUILD_DIR / "params.input"
BASE_OUT = BUILD_DIR / "sweep_runs"
MESH_DIR = (BUILD_DIR / "../../../appl/bubble-velocity").resolve()
OUT_DIR = BASE_OUT / RUN_ID

RADII_UM = [5, 10, 15, 20, 25, 30, 32, 35, 38, 40, 42, 45, 49]
mesh_quality = "normal"
enableQuarterization = "true"
gForce = 200
pressure = -100

pTag = f"n{abs(pressure)}" if pressure < 0 else f"{pressure}"

MPI_NP = None
# ------------------------------------------------

OUT_DIR.mkdir(parents=True, exist_ok=True)

re_iter = re.compile(r"^=+\s*ITERATION\s+(\d+)\s*=+")
re_result_line = re.compile(r"^RESULT\b(.*)$")
re_kv = re.compile(r"(\w+)=([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)")

def run_case(r_um: int, name: str) -> dict:
    mesh_name = f"channel_r{r_um}_{mesh_quality}_.msh"
    if enableQuarterization:
        mesh_name = f"channel_r{r_um}_{mesh_quality}_quart.msh"
    mesh_path = (MESH_DIR / mesh_name).resolve()
    if not mesh_path.exists():
        raise FileNotFoundError(f"Mesh not found: {mesh_path}")

    overrides = [
        "-Grid.File", str(mesh_path),
        "-Problem.Name", str(name),
        "-Problem.EnableQuarterization", str(enableQuarterization),
        "-Problem.BubbleRadius", f"{r_um}e-6",
        "-Problem.gForce", str(gForce),
        "-Problem.DrivingPressure", str(pressure),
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
            print(f"  [R={r_um} um] starting ITERATION {it}  (elapsed {elapsed_case:.1f}s)")

    proc.wait()
    output = "".join(lines)

    # Save log
    log_path = OUT_DIR / f"{name}.log"
    log_path.write_text(output)

    # Parse RESULT line
    kv_pairs = {}
    for line in output.splitlines():
        m = re_result_line.match(line)
        if m:
            kv_pairs = dict(re_kv.findall(m.group(1)))
            break

    def get_float(key):
        v = kv_pairs.get(key)
        return float(v) if v is not None else None

    case_elapsed = time.perf_counter() - t_case0
    print(f"  [R={r_um} um] done, returncode={proc.returncode}, time={case_elapsed:.1f}s")

    return {
        "radius_um": r_um,
        "mesh": mesh_name,
        "returncode": proc.returncode,
        "case_time_s": case_elapsed,
        "wallVelocity": get_float("wallVelocity"),
        "bubbleVelocity": get_float("bubbleVelocity"),
        "conductance": get_float("conductance"),
        "bubbleRadius": get_float("bubbleRadius"),
        "gForce": get_float("gForce"),
        "drivingPressure": get_float("drivingPressure"),
        "waterVelocity": get_float("waterVelocity"),
        "log": str(log_path),
        "cmd": " ".join(cmd),
    }

def main():
    t0 = time.perf_counter()

    if not EXE.exists():
        raise FileNotFoundError(f"Executable not found: {EXE}")
    if not BASE_INPUT.exists():
        raise FileNotFoundError(f"Base input not found: {BASE_INPUT}")

    rows = []
    for r_um in RADII_UM:
        print(f"\n=== Running: {r_um} um, {gForce} G, {pressure} Pa, {mesh_quality}. ===")

        name = f"bubblevelocity_{mesh_quality}_r{r_um:02d}_{gForce}G_{pTag}Pa"
        OUT_CSV = OUT_DIR / f"result_{mesh_quality}_{gForce}G_{pTag}Pa.csv"
        if enableQuarterization:
            name = f"bubblevelocity_{mesh_quality}_quart_r{r_um:02d}_{gForce}G_{pTag}Pa"
            OUT_CSV = OUT_DIR / f"result_{mesh_quality}_quart_{gForce}G_{pTag}Pa.csv"

        gc.collect()
        time.sleep(3)
        rows.append(run_case(r_um, name))
    
    CLEAN_FIELDS = [
        "radius_um",
        "mesh",
        "returncode",
        "case_time_s",
        "wallVelocity",
        "bubbleVelocity",
        "conductance",
        "bubbleRadius",
        "gForce",
        "drivingPressure",
        "waterVelocity",
    ]

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CLEAN_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in CLEAN_FIELDS})

    elapsed = time.perf_counter() - t0
    print(f"\nDone. Total sweep time: {elapsed:.2f} s")
    print(f"Logs in: {OUT_DIR}/")
    print(f"CSV written to: {OUT_CSV}")

if __name__ == "__main__":
    main()
