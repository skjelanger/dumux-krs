# Bubble-velocity simulation

This application solves stationary creeping flow around a bubble in a square
pore throat. The calculation is performed in the bubble frame and determines
the wall velocity for which the force on the bubble vanishes. It can also
adjust the pressure gradient to enforce zero net liquid flux.

The resulting bubble velocity, liquid flux, pressure correction, drag, and
conductance are used to fit the closure relations in `../pnm-bubbles`.

## Build and run

From the `dumux-krs` directory:

```bash
cmake --build build-cmake --target bubble_velocity_stokes -j
cd build-cmake/appl/bubble-velocity
./bubble_velocity_stokes params.input
```

`params.input` is linked into the build directory by CMake. The default input
uses the bundled 30 µm bubble mesh, so the example can be run without first
generating a mesh.

Three quarter-domain meshes are included under
`mesh/pill2normalnormal25_quart`:

- `channel_r20_pill2normalnormal25_quart.msh`
- `channel_r30_pill2normalnormal25_quart.msh`
- `channel_r40_pill2normalnormal25_quart.msh`

The `r20`, `r30`, and `r40` names denote equivalent bubble radii in
micrometres. When selecting a different mesh, set `Problem.BubbleRadius` to
the corresponding value in metres.

### Mesh naming

Current mesh names follow this pattern:

```text
channel_r<BUBBLE_RADIUS_UM>_pill2<LENGTH><RESOLUTION><THROAT_RADIUS_UM>_quart.msh
```

The parts are:

- `channel_r30`: an equivalent bubble radius of 30 µm;
- `pill2`: the bubble geometry with a 1% wall-film allowance;
- the first word, `LENGTH`: 
                    `short` = 100 µm, 
                    `normal` = 200 µm,
                    `long` = 300 µm,
                    `extreme` = 600 µm.
- the second word, `RESOLUTION`: one of `coarsest`, `coarser`, `coarse`,
  `okay`, `normal`, `fine`, or `finer`;
- the following number: throat radius in micrometres; and
- `_quart`: a quarter-symmetry domain.

Thus `channel_r30_pill2normalnormal25_quart.msh` contains a 30 µm bubble in a
200 µm long, 25 µm radius throat using the `normal` mesh-size preset and
quarter symmetry. Older target-element-count presets omit the separate
resolution word.

Important settings include:

- `Problem.BubbleRadius`: equivalent bubble radius in metres.
- `Problem.EnableGravity` and `Problem.gForce`: buoyancy forcing.
- `Problem.DrivingPressure`: imposed pressure difference.
- `Problem.ConvergeFlux`: also solve for the pressure correction that gives
  zero net liquid flux.
- `Problem.BubbleNoSlip`: select the bubble-surface velocity condition.
- `Problem.EnableQuarterization`: account for a quarter-symmetry mesh.

The executable writes VTK output using `Problem.Name` and prints a final
`[RESULTS]` line consumed by the scripts in `python/`.

## Mesh and data workflow

`python/run_cgal_mesher.py` generates quarter-domain meshes under `mesh/`. It
uses Surface Evolver for the bubble surface, the `cgal_pill_mesher`
application for tetrahedralization, and `meshio` for Gmsh conversion. The
alternative `python/run_gmsh_mesher.py` workflow uses Gmsh for
tetrahedralization.

The reusable Surface Evolver `.fe` definitions remain with the meshing tools
in `python/evolver_files/`. Outputs produced from those definitions belong to
the mesh workflow: generated `_state.fe`, `.off`, `.stl`, and diagnostic VTK
files are placed below `mesh/`. The Gmsh workflow uses a mesh-family `_work/`
directory, while the CGAL workflow caches surfaces in
`mesh/_work_throat<radius>/r<bubble-radius>/` so geometrically identical
surfaces can be reused between mesh-resolution and throat-length variants.
Intermediate files are ignored by Git, except for 31 valid
`mesh/_work_throat25/r*/bubble.off` surfaces published with the repository.
`run_cgal_mesher.py` reuses these files automatically, including when
`--force` is used to rebuild a volume mesh. Only `--force-evolver` regenerates
the surface, allowing new 25 µm-throat meshes to be made without rerunning
Surface Evolver.

The simulation campaign and plotting scripts are located in `python/`.
`run_bubble_velocity.py` writes timestamped raw campaigns under
`build-cmake/appl/bubble-velocity/sweep_runs/`. Curated campaign results and
CSV summaries used by the analysis scripts are stored in [`data/`](data/README.txt), while
rendered figures are written to `plots/`. The `plot_fit_*.py` scripts fit the
closure components, and `plot_convergence_*.py` and `plot_length_*.py` scripts
evaluate mesh and throat-length convergence. The curated datasets and three
example meshes described above are published with the repository, together
with the 25 µm-throat OFF surface cache. Temporary sweep directories,
additional generated meshes, and rendered plots remain ignored by Git.

The remaining utilities are organized by purpose:

- `run_cgal_mesher.py`, `run_gmsh_mesher.py`, and
  `run_spherical_mesher.py` generate meshes;
- `run_evolver.py`, `evolver_files/`, and `channel_bubble_from_stl.geo`
  provide the bubble surfaces used by the pill meshers;
- `richardson_extrapolation.py` provides the shared convergence helper; and
- `parse_traction_flux.py` extracts traction and flux diagnostics from run
  logs.

## License

The application and its Python tools are licensed under
`GPL-3.0-or-later`. Published meshes, documentation, and result data are
licensed under `CC-BY-4.0`. See the repository-level `LICENSE.md`,
`NOTICE.md`, and `REUSE.toml` for the authoritative file-level declarations.
