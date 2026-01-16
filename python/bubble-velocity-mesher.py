import subprocess
from pathlib import Path
import numpy as np

def gmsh_all_radii(
    radii_um: list[int],
    mesh_quality: str,
    mesh_dir: Path,
    force: bool = False,
) -> list[Path]:
    """
    Generate meshes for all radii for the given mesh_quality.
    Returns list of .msh Paths.
    """
    # Tune these presets to match your intentions
    MESH_PRESETS = {
        # quarterized gmsh
        "supercoarse_quart": dict(kind="quart", Ntarget=10000,  C=0.8),
        "coarse_quart": dict(kind="quart", Ntarget=20000,  C=0.8),
        "normal_quart": dict(kind="quart", Ntarget=200000, C=0.8),
        "fine_quart":   dict(kind="quart", Ntarget=400000, C=0.8),

        # full domain gmsh
        "coarse": dict(kind="full", Ntarget=100000, C=3.75),
        "normal": dict(kind="full", Ntarget=300000, C=3.75),
        "fine":   dict(kind="full", Ntarget=400000, C=3.75),
    }

    if mesh_quality not in MESH_PRESETS:
        raise ValueError(f"Unknown mesh_quality '{mesh_quality}'. Options: {list(MESH_PRESETS)}")

    preset = MESH_PRESETS[mesh_quality]
    kind = preset["kind"]
    Ntarget = preset["Ntarget"]
    C = preset["C"]

    # Point these to your .geo templates
    GEO_QUART = (mesh_dir / "../../channel_smart_q.geo").resolve()
    GEO_FULL  = (mesh_dir / "../../channel_smart.geo").resolve()

    geo = GEO_QUART if kind == "quart" else GEO_FULL
    if not geo.exists():
        raise FileNotFoundError(f"Geo template not found: {geo}")

    mesh_dir.mkdir(parents=True, exist_ok=True)

    out_paths: list[Path] = []
    for R_um in radii_um:
        msh_name = f"channel_r{R_um}_{mesh_quality}.msh"
        msh_path = (mesh_dir / msh_name).resolve()

        if msh_path.exists() and not force:
            print(f"[mesh] exists, skip: {msh_path.name}")
            out_paths.append(msh_path)
            continue

        if msh_path.exists() and force:
            msh_path.unlink()

        R_m = R_um * 1e-6
        R_str = str(R_um * 1e-6)

        cmd = [
            "gmsh",
            "-3",
            str(geo),
            "-format", "msh2",
            "-o", str(msh_path),
            "-setnumber", "R", R_str,
            "-setnumber", "Ntarget", str(Ntarget),
            "-setnumber", "C", str(C),
        ]

        print("[mesh] running:", " ".join(cmd), "\n")
        res = subprocess.run(cmd, cwd=str(mesh_dir), capture_output=True, text=True)

        if res.returncode != 0:
            raise RuntimeError(
                f"gmsh failed for R={R_str} um ({mesh_quality})\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{res.stdout}\n"
                f"STDERR:\n{res.stderr}"
            )

        # 4) Gmsh sanity check
        print("[GMSH] checking mesh ...")
        subprocess.run([gmsh, str(msh_path), "-check"], cwd=workdir)

        resQ = subprocess.run(
            [gmsh, str(msh_path), "-run", "AnalyzeMeshQuality"],
            cwd=workdir
        )

        for line in resQ.stdout.splitlines():
            if "Quality" in line or "Worst" in line:
                print("   ", line)
                
        print("    mesh check passed.")

        out_paths.append(msh_path)

    print(f"[mesh] done. Generated/verified {len(out_paths)} meshes for {mesh_quality}.")
    return

if __name__ == "__main__":
    #RADII = [49, 50,51, 55, 60, 65]
    RADII = [52,55,57,60,65]
    mesh_quality = "normal_quart"
    SCRIPT_DIR = Path(__file__).resolve().parent
    MESH_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh"/mesh_quality).resolve()   

    # mesh
    gmsh_all_radii(RADII, mesh_quality, MESH_DIR, force=True)

