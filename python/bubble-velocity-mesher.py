import subprocess
from pathlib import Path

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
    GEO_FULL  = (mesh_dir / "../../channel_3d.geo").resolve()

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
        R_str = f"{R_m:.6e}"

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

def cgal_mesh__all_radii(
    radii_um: list[int],
    mesh_quality: str,
    mesh_dir: Path,
    force: bool = False,
) -> list[Path]:
    """
    Generate 'dice' meshes using CGAL executable test_cgal_mesher, then convert to .msh via gmsh.
    Returns list of .msh Paths.
    """

    # You can reuse the same presets as your gmsh meshes
    MESH_PRESETS = {
        # pick whatever makes sense for CGAL
        "dicecoarse": dict(Ntarget=200000, C=5.0),
        "dicenormal": dict(Ntarget=200000, C=5.0),
        "dicecoarse_quart":      dict(Ntarget=20000,  C=0.8),
        "dicenormal_quart":      dict(Ntarget=200000, C=0.8),
    }

    if mesh_quality not in MESH_PRESETS:
        raise ValueError(f"Unknown mesh_quality '{mesh_quality}'. Options: {list(MESH_PRESETS)}")

    cgal_exe = (MESH_DIR / "../../../../build-cmake/appl/cgal-mesher/test_cgal_mesher").resolve()
    cwd = (MESH_DIR / "../../../../python").resolve()

    if not cgal_exe.exists():
        raise FileNotFoundError(f"CGAL mesher executable not found: {cgal_exe}")

    preset = MESH_PRESETS[mesh_quality]
    Ntarget = preset["Ntarget"]
    C = preset["C"]

    mesh_dir.mkdir(parents=True, exist_ok=True)

    out_paths: list[Path] = []
    for R_um in radii_um:
        msh_name = f"dice_r{R_um}_{mesh_quality}.msh"
        msh_path = (mesh_dir / msh_name).resolve()

        if msh_path.exists() and not force:
            print(f"[dice] exists, skip: {msh_path.name}")
            out_paths.append(msh_path)
            continue

        if msh_path.exists() and force:
            msh_path.unlink()

        # Run CGAL mesher in mesh_dir so out.mesh lands here
        # Args: Ntarget C R_um
        cmd_mesh = [str(cgal_exe), str(Ntarget), str(C), str(R_um)]
        print("[dice] running:", " ".join(cmd_mesh))

        res = subprocess.run(cmd_mesh, cwd=str(cwd), capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Command failed\n"
                f"CWD: {cwd}\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{res.stdout}\n"
                f"STDERR:\n{res.stderr}\n"
            )
        return res

        # CGAL writes out.mesh (Medit)
        medit_tmp = mesh_dir / "out.mesh"
        if not medit_tmp.exists():
            raise RuntimeError(
                f"CGAL mesher did not produce out.mesh\n"
                f"Check stdout/stderr above.\n"
            )

        # Rename to stable name (optional but nice)
        medit_name = f"dice_r{R_um}_{mesh_quality}.mesh"
        medit_path = mesh_dir / medit_name
        if medit_path.exists():
            medit_path.unlink()
        medit_tmp.rename(medit_path)

        # Convert to .msh
        cmd_conv = ["gmsh", str(medit_path), "-3", "-format", "msh2", "-o", str(msh_path)]
        print("[dice] converting:", " ".join(cmd_conv), "\n")
        run(cmd_conv, cwd=mesh_dir)

        out_paths.append(msh_path)

    print(f"[dice] done. Generated/verified {len(out_paths)} dice meshes for {mesh_quality}.")
    return out_paths



if __name__ == "__main__":
    RADII = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49]
    mesh_quality = "dicecoarse"
    SCRIPT_DIR = Path(__file__).resolve().parent
    MESH_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh"/mesh_quality).resolve()   

    # mesh
    #gmsh_all_radii(RADII, mesh_quality, MESH_DIR, force=True)

    cgal_mesh__all_radii(RADII, mesh_quality, MESH_DIR, force=True)

