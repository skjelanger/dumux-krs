#!/usr/bin/env python3
import subprocess
from pathlib import Path
import shutil
import time
import numpy as np
import meshio

def fmt_s(seconds: float) -> str:
    return f"{seconds:.2f}s"

def run_checked(cmd, cwd: Path):
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed\nCWD: {cwd}\nCMD: {' '.join(map(str, cmd))}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}\n"
        )
    return res

def _unique_rows(a: np.ndarray) -> np.ndarray:
    """Return unique rows of an (n,k) int array, preserving arbitrary order."""
    if a.size == 0:
        return a
    # Use a structured view for fast row-uniqueness
    b = np.ascontiguousarray(a)
    dtype = np.dtype((np.void, b.dtype.itemsize * b.shape[1]))
    _, idx = np.unique(b.view(dtype), return_index=True)
    return b[np.sort(idx)]

def convert_mesh_medit_to_msh2_meshio(
    in_mesh: Path,
    out_msh: Path,
    *,
    keep: tuple[str, ...] = ("tetra",),
    dedup: bool = True,
):
    import numpy as np
    import meshio

    def _unique_rows(a: np.ndarray) -> np.ndarray:
        if a.size == 0:
            return a
        b = np.ascontiguousarray(a)
        dtype = np.dtype((np.void, b.dtype.itemsize * b.shape[1]))
        _, idx = np.unique(b.view(dtype), return_index=True)
        return b[np.sort(idx)]

    mesh = meshio.read(str(in_mesh))

    new_cells = []
    for block in mesh.cells:  # CellBlock objects
        cell_type = block.type
        data = block.data
        if cell_type not in keep:
            continue
        before = len(data)
        data_sorted = np.sort(data, axis=1)  # canonicalize orientation
        data2 = _unique_rows(data_sorted) if dedup else data
        after = len(data2)

        if dedup and after < before:
            print(f"[meshio] WARNING: {cell_type}: removed {before - after} duplicates "
                f"({before} → {after})")
        new_cells.append((cell_type, data2))


    out = meshio.Mesh(
        points=mesh.points,
        cells=new_cells,
        point_data=mesh.point_data if mesh.point_data else None,
        # keep field_data; cell_data handling omitted for simplicity/robustness
        field_data=mesh.field_data if mesh.field_data else None,
    )

    meshio.write(str(out_msh), out, file_format="gmsh22", binary=False)


def cgal_bubble_all_radii(radii: list[int], mesh_quality: str, mesh_dir: Path, *, force: bool = False):
    MESH_PRESETS = {
        "pillcoarse": dict(Ntarget=40000),
        "pillnormal": dict(Ntarget=100000),
        "pillfine":   dict(Ntarget=400000),
        "pillcoarse_quart": dict(Ntarget=20000),
        "pillnormal_quart": dict(Ntarget=150000),
        "pillfine_quart":   dict(Ntarget=500000),
    }

    if mesh_quality not in MESH_PRESETS:
        raise ValueError(f"Unknown mesh_quality '{mesh_quality}'. Options: {list(MESH_PRESETS)}")
    Ntarget = MESH_PRESETS[mesh_quality]["Ntarget"]

    script_dir = Path(__file__).resolve().parent
    workdir = (script_dir).resolve()

    # Always locate run_evolver.py relative to THIS script
    run_evolver_py = (script_dir / "run_evolver.py").resolve()
    if not run_evolver_py.exists():
        raise FileNotFoundError(f"run_evolver.py not found at: {run_evolver_py}")

    cgal_exe = (script_dir / "../build-cmake/appl/cgal-mesher/cgal_pill_mesher").resolve()
    if not cgal_exe.exists():
        raise FileNotFoundError(f"CGAL mesher executable not found: {cgal_exe}")

    gmsh = shutil.which("gmsh")
    if not gmsh:
        raise RuntimeError("gmsh not found on PATH (needed to convert .mesh -> .msh).")

    mesh_dir.mkdir(parents=True, exist_ok=True)

    bubble_off = workdir / "bubble.off"
    bubble_mesh = workdir / "bubble.mesh"

    out_paths: list[Path] = []

    for R_um in radii:
        R = R_um *1e-6  # convention (75 -> 75e-6)
        msh_name = f"channel_r{R_um}_{mesh_quality}.msh"
        msh_path = (mesh_dir / msh_name).resolve()

        if msh_path.exists() and not force:
            print(f"[skip] exists: {msh_path.name}")
            out_paths.append(msh_path)
            continue
        if msh_path.exists() and force:
            msh_path.unlink()

        print(f"\n==== {msh_name} (R={R}) ====")
        t00 = time.time()

        if force:
            bubble_off.unlink(missing_ok=True)
            bubble_mesh.unlink(missing_ok=True)

        # 1) run evolver (converge + export OFF)
        print("[Evolver] generating bubble.off ...")
        t0 = time.time()
        resE = run_checked(
            [
                "python3",
                str(run_evolver_py),
                "--rad",
                str(R_um/100),
                "--workdir",
                str(workdir),   # keep if your run_evolver.py supports it
            ],
            cwd=workdir
        )
        print(f"    evolver done in {fmt_s(time.time() - t0)}")

        if not bubble_off.exists() or bubble_off.stat().st_size == 0:
            raise RuntimeError(f"Evolver did not produce {bubble_off}")

        # show last few iter lines from evolver
        for line in resE.stdout.splitlines()[-8:]:
            if line.strip().startswith("iter") or "Converged" in line:
                print("   ", line)

        # 2) CGAL mesher
        print("[CGAL] meshing ...")
        t0 = time.time()
        res = run_checked(
            [str(cgal_exe), str(Ntarget), str(R_um/100), str(bubble_off)],
            cwd=workdir
        )        
        print(f"    mesher done in {fmt_s(time.time() - t0)}")

        if not bubble_mesh.exists() or bubble_mesh.stat().st_size == 0:
            raise RuntimeError(f"CGAL mesher did not produce {bubble_mesh}")

        # print summary lines from CGAL output
        for line in res.stdout.splitlines():
            if ("Number of tetrahedra:" in line) or ("h value" in line):
                print("   ", line.strip())

        # 3) Convert .mesh -> .msh (meshio)
        print("[meshio] converting ...")
        t0 = time.time()
        convert_mesh_medit_to_msh2_meshio(
            bubble_mesh,
            msh_path,
            keep=("tetra",),   # only volume elements; add "triangle" if you also want surface
            dedup=True,        # removes duplicate tets (by identical node connectivity)
        )

        # 4) Gmsh sanity check
        m = meshio.read(str(msh_path))
        tets = m.cells_dict.get("tetra")
        print("    tetrahedra:", 0 if tets is None else len(tets))
        print(f"    wrote: {msh_path} ({msh_path.stat().st_size/1e6:.2f} MB)")
        print(f"    convert done in {fmt_s(time.time() - t0)}")

        out_paths.append(msh_path)
        print(f"[Done] {msh_name} completed in {fmt_s(time.time() - t00)}")

    print(f"\nGenerated/verified {len(out_paths)} meshes for {mesh_quality}.")
    return out_paths


if __name__ == "__main__":
    RADII = [65, 62, 60, 57, 55, 52, 51, 50, 49, 47, 45]
    mesh_quality = "pillnormal_quart"

    SCRIPT_DIR = Path(__file__).resolve().parent
    MESH_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh" / mesh_quality).resolve()

    cgal_bubble_all_radii(RADII, mesh_quality, MESH_DIR, force=True)
