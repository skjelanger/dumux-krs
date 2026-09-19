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

`params.input` is linked into the build directory by CMake. Its `Grid.File`
entry must point to an existing Gmsh volume mesh.

Important settings include:

- `Problem.BubbleRadius`: equivalent bubble radius in metres.
- `Problem.EnableGravity` and `Problem.gForce`: buoyancy forcing.
- `Problem.DrivingPressure`: imposed pressure difference.
- `Problem.ConvergeFlux`: also solve for the pressure correction that gives
  zero net liquid flux.
- `Problem.BubbleNoSlip`: select the bubble-surface velocity condition.
- `Problem.EnableQuarterization`: account for a quarter-symmetry mesh.

The executable writes VTK output using `Problem.Name` and prints a final
`[RESULTS]` line consumed by the scripts in `../../python`.

## Mesh and data workflow

`../../python/pill_mesher.py` generates the quarter-domain meshes under
`mesh/`. It uses Surface Evolver for the bubble surface, the
`cgal_pill_mesher` application for tetrahedralization, and `meshio` for Gmsh
conversion.

The simulation campaigns and fitting scripts are located in `../../python`.
In particular, `bubble-velocity-parser.py` runs parameter sweeps, while the
`bubble-velocity-fit-*` and `bubble-velocity-convergence-*` scripts analyze
the collected results. Generated meshes and result data are intentionally
ignored by Git.
