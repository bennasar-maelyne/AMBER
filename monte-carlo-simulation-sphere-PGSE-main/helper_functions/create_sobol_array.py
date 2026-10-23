#!/usr/bin/env python3
"""Generate the quasi-random design for a LUT campaign.

Reads a bounds file (one "lower upper" line per parameter, then a final line
with the number of samples) and writes sobol_array.txt next to it.

2026-09-23 -- the sampler changed, and it matters
------------------------------------------------
This script used to call SALib.sample.sobol, which is NOT a plain Sobol
sequence: it is Saltelli's cross-sampling scheme, built to estimate Sobol
sensitivity indices. It returns N*(D+2) rows arranged as a matrix A, a matrix
B, and D hybrid matrices where a single column of A is swapped for B's. Two
consequences, both bad for a lookup table:

  1. Only 2N rows are independent. With N*(D+2) = 1024 and D = 6, each axis
     carried just 256 distinct values out of 1024 points.
  2. Rows differing only in the columns that a sub-block drops become exact
     duplicates in that sub-block's projection. The single-population block
     (block S) projects onto (Dex, rmean, cv, f) and dropped kappa_dead and
     f_alive: 256 of its 1024 points -- a quarter -- collapsed onto 128
     locations, i.e. 256 identical simulations and an ill-defined Delaunay
     triangulation.

A plain scrambled Sobol sequence fixes both, gives a slightly better
interpolation (median error 0.0177 vs 0.0195 on a smooth test function in 6D)
and a wider convex hull -- and it is what the paper's Methods section already
claims is being used.

Reproducible: fixed scrambling seed, so the same bounds file always yields the
same design.
"""

import argparse
import os
import sys

import numpy as np
from scipy.stats import qmc

SEED = 20260923   # graine de brouillage -- fixe, pour que le design soit reproductible


def read_bounds(file_path):
    """Return (bounds, n_samples) from the parameter file written by MATLAB."""
    try:
        with open(file_path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: The file at '{file_path}' was not found.", file=sys.stderr)
        return None, None
    if not lines:
        print("Error: The file is empty.", file=sys.stderr)
        return None, None
    try:
        n_value = int(float(lines[-1]))
        bounds = []
        for line in lines[:-1]:
            parts = line.split()
            bounds.append([float(parts[0]), float(parts[1])])
    except (ValueError, IndexError) as e:
        print("Error: Could not parse file. Check for non-numeric values or "
              "incorrect formatting.", file=sys.stderr)
        print(f"Details: {e}", file=sys.stderr)
        return None, None
    return bounds, n_value


def create_samples(bounds, n_value):
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    d = len(bounds)

    print("--- Problem Definition ---")
    print(f"Sample Size (N): {n_value}")
    print(f"Number of Variables: {d}")
    print(f"Bounds: {bounds}")
    print(f"Sampler: scrambled Sobol sequence (scipy.stats.qmc), seed {SEED}")
    print("--------------------------\n")

    if n_value & (n_value - 1):
        print(f"Note: N = {n_value} is not a power of two; a Sobol sequence keeps its "
              "balance properties best at powers of two.")

    unit = qmc.Sobol(d=d, scramble=True, seed=SEED).random(n_value)
    return lo + unit * (hi - lo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a scrambled Sobol design from a parameter file.",
        epilog="Example: python create_sobol_array.py my_params.txt")
    parser.add_argument("file_path", help="The path to the input parameter file.")
    args = parser.parse_args()

    bounds, n_value = read_bounds(args.file_path)
    if bounds is None:
        sys.exit(1)

    param_values = create_samples(bounds, n_value)
    print(f"Successfully generated parameter array with shape: {param_values.shape}")

    # Un doublon exact rendrait la triangulation de Delaunay mal definie, et
    # c'est exactement ce que l'ancien echantillonneur produisait en projection.
    n_uniq = len(np.unique(np.round(param_values, 12), axis=0))
    if n_uniq != len(param_values):
        print(f"Error: {len(param_values) - n_uniq} duplicate rows in the design.",
              file=sys.stderr)
        sys.exit(1)

    try:
        output_path = os.path.join(os.path.dirname(args.file_path), "sobol_array.txt")
        np.savetxt(output_path, param_values, fmt="%.8f", delimiter=" ")
        print("\nArray successfully saved to:")
        print(os.path.abspath(output_path))
    except Exception as e:
        print("\nError: Could not save the output file.", file=sys.stderr)
        print(f"Details: {e}", file=sys.stderr)
        sys.exit(1)
