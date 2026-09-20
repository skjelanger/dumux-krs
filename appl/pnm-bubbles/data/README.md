# PNM campaign data

This directory contains generated pore-network campaign folders, including
their run inputs, metadata, logs, time series, summaries, and derived plots.
These files are published with the repository except for per-timestep `.vtp`
snapshots and crash core dumps.

`python/run_pnm.py` creates campaign directories here and updates their
`campaign_summary.csv` files. The steady-run plotting scripts read these
summaries and write their outputs back into the selected campaign directory.

Each simulation directory may contain:

- `case.json`, containing the runner parameters and run status;
- a copied `showcase*.input` file with the exact simulation configuration;
- `stdout.log` and `stderr.log`;
- `gas_exit_timeseries.csv` and optional bubble/pore/throat time series;
- `.pvd` collection manifests; and
- derived CSV statistics and PNG plots.

The included `.pvd` manifests can reference `.vtp` snapshots that were
intentionally omitted because of their size. Run the corresponding input file
again to generate a complete local visualization sequence.

## Campaign-directory names

Campaign directories follow

```text
campaign[_steady]_runs[_<showcase>]_<slip-condition>
```

- `_steady` is present when steady-state measurements are enabled.
- `<showcase>` identifies a non-default input, such as `showcase_large` or
  `showcase_larger`. It is omitted for the default `showcase.input`.
- `<slip-condition>` is the lowercase bubble model, normally `noslip` or
  `freeslip`.

For example, `campaign_steady_runs_showcase_large_noslip` contains steady
no-slip runs based on `showcase_large.input`.

## Run-directory names

Every simulation directory follows

```text
<Slip>_G<G>[_rd<Rd>]_mean<Rmean>_std<Rstd>_del<Pdel>_seed<seed>_maxDt<dt>
```

The fields are:

- `<Slip>`: bubble slip model, such as `NoSlip` or `FreeSlip`;
- `G<G>`: gravitational acceleration as a multiple of standard gravity;
- `_rd<Rd>`: optional fixed detachment radius in metres. If it is absent,
  the detachment radius is calculated from the force balance;
- `mean<Rmean>`: mean pore inscribed radius in metres;
- `std<Rstd>`: standard deviation of the pore inscribed radius in metres;
- `del<Pdel>`: network-throat deletion probability;
- `seed<seed>`: random seed used for network generation; and
- `maxDt<dt>`: maximum simulation timestep in seconds.

Lengths and timesteps use scientific notation. For example,
`NoSlip_G100_mean7e-05_std2e-05_del0.6_seed31_maxDt5e-05` denotes a no-slip
run at 100 G, with a 70 micrometre mean pore radius, 20 micrometre standard
deviation, deletion probability 0.6, random seed 31, and a maximum timestep
of 50 microseconds. A name containing `rd5e-05` additionally uses a fixed
50 micrometre detachment radius.

`campaign_summary.csv` contains one row per unique run name, while
`campaign_summary_partial.csv` preserves intermediate progress. Directories
whose names begin with `plots_` contain derived figures and statistics rather
than simulation runs.

The published campaign data in this directory is licensed under
`CC-BY-4.0`. Per-timestep `.vtp` files and crash core dumps are not included
in the repository.
