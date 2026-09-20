# CGAL pill mesher

`cgal_pill_mesher` creates a tetrahedral fluid-domain mesh for a bubble in a
quarter of a square pore throat. It subtracts a closed bubble surface from the
throat box, checks the resulting surface, tetrahedralizes it with CGAL, and
writes a Medit mesh.

CGAL and Eigen3 are required when configuring this application.

## Build

From the `dumux-krs` directory:

```bash
cmake --build build-cmake --target cgal_pill_mesher -j
```

## Recommended workflow

The mesher is normally called by
`../bubble-velocity/python/run_cgal_mesher.py`.
That script generates `bubble.off` with Surface Evolver, invokes this
executable, converts the resulting `bubble.mesh` to Gmsh format with `meshio`,
and records mesh and geometry diagnostics.

The version-controlled Surface Evolver input definitions are located in
`../bubble-velocity/python/evolver_files/`. Generated Evolver states and
surfaces are kept with the meshes, not with simulation data: the CGAL workflow
uses `../bubble-velocity/mesh/_work_throat<radius>/r<bubble-radius>/` as a
geometry cache. The cache contains files such as `_state.fe`, `bubble.off`,
`bubble.stl`, and diagnostic VTK output. The
`_work_throat25/r*/bubble.off` surfaces are published with the repository so
that 25 micrometre-throat meshes can be generated without rerunning Surface
Evolver; the other cache contents remain ignored by Git.

Select `mesh_quality` and its radius list near the bottom of
`run_cgal_mesher.py`, then run from the `dumux-krs` directory:

```bash
python3 appl/bubble-velocity/python/run_cgal_mesher.py
```

Use `--force` to rebuild all selected meshes or `--force-evolver` to recreate
the bubble surfaces.

## Direct use

The executable can also be called directly:

```text
cgal_pill_mesher TARGET_TETS BUBBLE_RADIUS BUBBLE_OFF THROAT_RADIUS_UM THROAT_LENGTH_UM [--h MESH_SIZE]
```

For example, from a working directory containing `bubble.off`:

```bash
/path/to/cgal_pill_mesher 500000 0.25 bubble.off 25 200 --h 0.02
```

`BUBBLE_RADIUS` and `MESH_SIZE` use the mesher's internal coordinate scale,
where one unit corresponds to 100 micrometres. The throat radius and length
arguments are given in micrometres. `bubble.off` must be a closed,
non-self-intersecting surface in the internal coordinate system.

Without `--h`, a mesh size is estimated from `TARGET_TETS`. With `--h`, the
explicit mesh size is used, but the target-tetrahedra argument is still
required by the current command-line interface.

The program writes `bubble.mesh` in the current directory. Coordinates are
scaled to metres before export.

## License

This application is licensed under `GPL-3.0-or-later`. It uses CGAL packages
provided under CGAL's GPL/LGPL open-source licensing scheme. See the
repository-level `LICENSE.md`, `NOTICE.md`, and `REUSE.toml` for details.
