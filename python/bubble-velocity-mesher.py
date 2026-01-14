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

        out_paths.append(msh_path)

    print(f"[mesh] done. Generated/verified {len(out_paths)} meshes for {mesh_quality}.")
    return

import subprocess
from pathlib import Path

def cgal_mesh_all_radii(
    radii_um: list[int],
    mesh_quality: str,
    mesh_dir: Path,
    force: bool = False,
) -> list[Path]:
    """
    Generate 'dice' meshes using CGAL executable test_cgal_mesher, then convert to .msh via gmsh.
    Returns list of .msh Paths.
    """

    MESH_PRESETS = {
        "dicecoarse":        dict(Ntarget=50000,  C=100),
        "dicenormal":        dict(Ntarget=200000, C=5.0),
        "dicecoarse_quart":  dict(Ntarget=20000,  C=0.8),
        "dicenormal_quart":  dict(Ntarget=200000, C=0.8),
    }

    if mesh_quality not in MESH_PRESETS:
        raise ValueError(f"Unknown mesh_quality '{mesh_quality}'. Options: {list(MESH_PRESETS)}")

    preset = MESH_PRESETS[mesh_quality]
    Ntarget = preset["Ntarget"]
    C = preset["C"]

    mesh_dir.mkdir(parents=True, exist_ok=True)

    # IMPORTANT: use mesh_dir (argument), not MESH_DIR (global)
    cgal_exe = (mesh_dir / "../../../../build-cmake/appl/cgal-mesher/test_cgal_mesher").resolve()
    if not cgal_exe.exists():
        raise FileNotFoundError(f"CGAL mesher executable not found: {cgal_exe}")

    out_paths: list[Path] = []

    for R_um in radii_um:
        msh_name = f"channel_r{R_um}_{mesh_quality}.msh"
        msh_path = (mesh_dir / msh_name).resolve()

        if msh_path.exists() and not force:
            print(f"[dice] exists, skip: {msh_path.name}")
            out_paths.append(msh_path)
            continue

        if msh_path.exists() and force:
            msh_path.unlink()

        # Clean up old intermediate meshes if force=True
        if force:
            for f in mesh_dir.glob("*.mesh"):
                f.unlink(missing_ok=True)
            (mesh_dir / "out.mesh").unlink(missing_ok=True)

        # Run CGAL mesher
        cmd_mesh = [str(cgal_exe), str(Ntarget), str(C), str(R_um)]
        print("[dice] running:", " ".join(cmd_mesh))
        res = subprocess.run(cmd_mesh, cwd=str(mesh_dir), capture_output=True, text=True)

        if res.returncode != 0:
            raise RuntimeError(
                f"CGAL mesher failed for R={R_um} um ({mesh_quality})\n"
                f"CWD: {mesh_dir}\n"
                f"CMD: {' '.join(cmd_mesh)}\n"
                f"STDOUT:\n{res.stdout}\n"
                f"STDERR:\n{res.stderr}\n"
            )

        # Find the produced Medit mesh:
        # - either out.mesh (old behavior)
        # - or some *.mesh (new behavior)
        medit_path = None

        out_mesh = mesh_dir / "out.mesh"
        if out_mesh.exists():
            medit_path = out_mesh
        else:
            candidates = sorted(mesh_dir.glob("*.mesh"), key=lambda p: p.stat().st_mtime, reverse=True)
            if candidates:
                medit_path = candidates[0]

        if medit_path is None or not medit_path.exists():
            raise RuntimeError(
                f"CGAL mesher did not produce a Medit mesh (.mesh or out.mesh)\n"
                f"CWD: {mesh_dir}\n"
                f"STDOUT:\n{res.stdout}\n"
                f"STDERR:\n{res.stderr}\n"
            )

        mn, mx, n = bounds_medit_mesh("out.mesh")  # adjust name
        print("nverts", n)
        print("min", mn)
        print("max", mx)

        # Convert to .msh (Dune usually likes msh2)
        cmd_conv = ["gmsh", str(medit_path), "-3", "-format", "msh2", "-o", str(msh_path)]
        print("[dice] converting:", " ".join(cmd_conv))
        conv = subprocess.run(cmd_conv, cwd=str(mesh_dir), capture_output=True, text=True)
        if conv.returncode != 0:
            raise RuntimeError(
                f"gmsh conversion failed for {medit_path.name}\n"
                f"CWD: {mesh_dir}\n"
                f"CMD: {' '.join(cmd_conv)}\n"
                f"STDOUT:\n{conv.stdout}\n"
                f"STDERR:\n{conv.stderr}\n"
            )

        out_paths.append(msh_path)

    print(f"[dice] done. Generated/verified {len(out_paths)} dice meshes for {mesh_quality}.")
    return out_paths


def bounds_medit_mesh(path):
    txt = Path(path).read_text().splitlines()
    # find "Vertices"
    i = next(i for i,l in enumerate(txt) if l.strip().lower() == "vertices")
    n = int(txt[i+1].strip())
    pts = []
    for k in range(n):
        parts = txt[i+2+k].split()
        pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
    pts = np.array(pts)
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    return mn, mx, n

if __name__ == "__main__":
    RADII = [65]
    mesh_quality = "dicecoarse"
    SCRIPT_DIR = Path(__file__).resolve().parent
    MESH_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh"/mesh_quality).resolve()   

    # mesh
    if "dice" in mesh_quality:
        cgal_mesh_all_radii(RADII, mesh_quality, MESH_DIR, force=True)
    else:
        gmsh_all_radii(RADII, mesh_quality, MESH_DIR, force=True)

