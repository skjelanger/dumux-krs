#!/usr/bin/env python3
"""
Plot bubble histogram + stats written by BubbleHistogramLogger.

Usage:
  python plot_bubble_hist.py [path/to/bubble_hist.csv]

If no argument is given, it defaults to:
  ../../build-cmake/appl/pnm-bubbles/bubble_hist.csv

Notes:
- The default is made *absolute* based on the location of this script,
  so it works no matter which directory you run it from.
"""

import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_logger_csv(path: str):
    df = pd.read_csv(path)

    # Identify histogram bin columns
    bin_cols = [c for c in df.columns if c.startswith("bin[")]
    if not bin_cols:
        raise RuntimeError("No histogram columns found (expected columns starting with 'bin[').")

    # Parse edges from column names: ..._<left>_to_<right>
    edges_lr = []
    for c in bin_cols:
        m = re.search(r"_([0-9eE\.\+-]+)_to_([0-9eE\.\+-]+)$", c)
        if not m:
            raise RuntimeError(f"Could not parse bin edges from column name: {c}")
        edges_lr.append((float(m.group(1)), float(m.group(2))))

    left_edges = np.array([a for a, _ in edges_lr], dtype=float)
    right_edges = np.array([b for _, b in edges_lr], dtype=float)

    # Build full edges array (nbins+1)
    edges = np.concatenate([left_edges[:1], right_edges])
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = (edges[1:] - edges[:-1])

    counts = df[bin_cols].to_numpy(dtype=float)  # shape: (ntimes, nbins)

    return df, bin_cols, edges, centers, widths, counts


def default_csv_path() -> Path:
    """
    Default location of bubble_hist.csv, made absolute based on this script's folder.
    """
    script_dir = Path(__file__).resolve().parent
    return (script_dir / "../../build-cmake/appl/pnm-bubbles/bubble_hist.csv").resolve()


def resolve_csv_path(arg: str | None) -> Path:
    """
    Resolve the CSV path. If arg is given:
      - use it as-is if absolute
      - otherwise resolve relative to current working directory
      - if not found, also try resolving relative to the script directory
    If arg not given, use the default absolute path.
    """
    if arg is None:
        p = default_csv_path()
        if not p.is_file():
            raise FileNotFoundError(f"Default CSV not found at: {p}")
        return p

    p = Path(arg)
    if p.is_absolute():
        if not p.is_file():
            raise FileNotFoundError(f"CSV not found: {p}")
        return p

    # relative to CWD
    p_cwd = (Path.cwd() / p).resolve()
    if p_cwd.is_file():
        return p_cwd

    # relative to script directory
    p_script = (Path(__file__).resolve().parent / p).resolve()
    if p_script.is_file():
        return p_script

    raise FileNotFoundError(
        "CSV not found. Tried:\n"
        f"  {p_cwd}\n"
        f"  {p_script}\n"
    )


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    csv_path = resolve_csv_path(arg)

    print(f"Loading: {csv_path}")
    df, bin_cols, edges, centers, widths, counts = load_logger_csv(str(csv_path))

    # Basic checks
    if "time" not in df.columns:
        raise RuntimeError("CSV must contain a 'time' column.")
    t = df["time"].to_numpy(dtype=float)

    # --- Plot 1: number of active bubbles vs time
    if "nActive" in df.columns:
        plt.figure()
        plt.plot(t, df["nActive"].to_numpy(dtype=float))
        plt.xlabel("time [s]")
        plt.ylabel("active bubbles [-]")
        plt.title("Number of active bubbles vs time")
        plt.tight_layout()

    # --- Plot 2: size stats vs time (mean + optional quantiles)
    plt.figure()
    if "rMean" in df.columns:
        plt.plot(t, df["rMean"].to_numpy(dtype=float), label="mean")
    if "p50" in df.columns:
        plt.plot(t, df["p50"].to_numpy(dtype=float), label="median (p50)")
    if "p10" in df.columns:
        plt.plot(t, df["p10"].to_numpy(dtype=float), label="p10")
    if "p90" in df.columns:
        plt.plot(t, df["p90"].to_numpy(dtype=float), label="p90")
    plt.xlabel("time [s]")
    plt.ylabel("radius [m]")
    plt.title("Bubble radius statistics vs time")
    plt.legend()
    plt.tight_layout()

    # --- Plot 3: heatmap of histogram counts over time
    # Show log10(count+1) so you can see both small/large counts
    plt.figure()
    im = plt.imshow(
        np.log10(counts.T + 1.0),
        aspect="auto",
        origin="lower",
        extent=[t.min(), t.max(), edges[0], edges[-1]],
    )
    plt.xlabel("time [s]")
    plt.ylabel("radius [m]")
    plt.yscale("log")  # makes sense if you used log bins
    plt.title("Bubble radius distribution over time (log10(count+1))")
    plt.colorbar(im, label="log10(count+1)")
    plt.tight_layout()

    # --- Plot 4: histogram at a chosen time (closest to t_target)
    t_target = 0.2  # seconds
    i = int(np.argmin(np.abs(t - t_target)))
    plt.figure()
    plt.bar(centers, counts[i], width=widths, align="center")
    plt.xscale("log")
    plt.xlabel("radius [m]")
    plt.ylabel("count")
    plt.title(f"Histogram at t={t[i]:.6g} s (closest to {t_target} s)")
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
