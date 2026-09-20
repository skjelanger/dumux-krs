Bubble-velocity campaign data
=============================

This directory contains the resolved bubble-velocity campaigns and derived
CSV summaries used by the fitting and convergence scripts under
`appl/bubble-velocity/python`.

Campaign directories
--------------------

Campaign directories follow the general pattern

    run<FORCING><VERSION>_<MESH_FAMILY>

where:

- `P` denotes pressure-driven simulations;
- `G` denotes gravity-driven simulations;
- `PG` denotes simulations with both pressure and gravity;
- `20` and `21` are campaign/model revisions; and
- `<MESH_FAMILY>` describes the bubble shape, throat length, mesh resolution,
  throat radius, and symmetry domain.

For example, `runG21_pill2normalfiner25_quart` is a gravity campaign using a
200 micrometre throat, the `finer` mesh preset, a 25 micrometre throat radius,
and a quarter-symmetry domain. The complete mesh naming convention is
described in `appl/bubble-velocity/README.md`.

Revision 21 accounts for the weight of the gas inside the bubble. This has no
effect on pressure-only runs and only a small effect on the gravity runs.
Consequently, the validated model datasets primarily use `P20`, `G21`, and
`PG21`. Older `G20` data is retained for comparison and for pressure-
correction reconstruction.

Files inside a campaign
-----------------------

Each campaign normally contains:

- `result_<MESH_FAMILY>_<G>G_<P>Pa.csv`: one collected row per bubble radius;
- `bubblevelocity_<RUN>_<MESH_FAMILY>_r<RADIUS>_<G>G_<P>Pa.log`: the detailed
  solver output for an individual radius; and
- occasional subdirectories containing older or repeated raw runs.

Negative pressure values use `n` in filenames, so `n10Pa` means `-10 Pa`.
The result CSVs include mesh size and element counts, return status and run
time, wall and bubble velocities, bubble volume and radius, conductance,
forcing, liquid flux and velocity, and pressure-gradient/correction values.

Top-level summaries
-------------------

- `pressure_correction_summary_runG20.csv` and
  `pressure_correction_summary_runG21.csv` collect the pressure correction by
  mesh quality, gravity, and bubble radius.
- `coupling_fit_mesh_convergence.csv` records fitted closure coefficients,
  Richardson orders, uncertainties, and pressure/gravity error measures for
  the mesh-convergence study.

The `plot_fit_*.py` scripts consume the pressure and gravity campaigns to fit
the analytical closure. The `plot_convergence_*.py` scripts compare mesh
families, while the `plot_length_*.py` scripts compare throat lengths.

License
-------

The published data in this directory is licensed under `CC-BY-4.0`. See the
repository-level `LICENSE.md` and `REUSE.toml` for details.
