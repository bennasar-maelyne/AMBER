# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # LUT interpolation convergence — reviewer point (Paper_v5)
#
# Reviewer/postdoc comment: "Do you have evidence that your interpolation
# adequately converged? [...] the most thorough thing would be to simulate
# some left-out cases and test signal after interpolation vs left out cases
# to show stable interpolation."
#
# Ground-truth RMS-simulated signal already exists at every node of
# `lookup_table_val.mat`, so convergence of the Delaunay *interpolation*
# (as opposed to the underlying Monte Carlo simulation noise at each node,
# a separate question) can be tested entirely downstream, with no GPU
# re-simulation: repeatedly hold out a random subset of the base Sobol
# points, rebuild the triangulation on the remainder, interpolate the
# signal at the held-out points, and compare against their true simulated
# signal.
#
# The manually-added boundary/corner points (appended after the Sobol
# block in cellsize_sphere_PGSE_with_dictionary_creation_V2.m, so they sit
# in the LAST rows of `params`) are NEVER held out: removing them would
# test extrapolation robustness, which is a different question the corner
# sampling was deliberately designed to avoid (paper text: "ensuring the
# convex hull encompassed the full parameter range").
#
# Two things are measured:
#   1. Interpolation error at the LUT's shipped density (all 1024 Sobol
#      points available as training pool) -> "how accurate is the LUT as
#      shipped", pooled and broken down by b-value.
#   2. Error vs N (sub-sampling the Sobol pool to smaller sizes before each
#      fold) -> convergence curve for the supplementary figure.
#
# Usage:
#     python lut_interpolation_convergence.py
#
# Output:
#     Validation_histo/results/lut_interp_convergence_vs_N.csv
#     Validation_histo/results/lut_interp_error_by_bvalue.csv
#     Paper/Figures/figS_lut_interp_convergence.png

# %%
import os
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from scipy.optimize import curve_fit

os.chdir(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = "results"
FIG_DIR = os.path.join("..", "Paper", "Figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

N_SOBOL_BASE = 2 ** 10       # Ncombos in cellsize_sphere_PGSE_with_dictionary_creation_V2.m
HOLDOUT_FRAC = 0.10          # fraction of the training Sobol pool held out per fold
N_FOLDS = 30                 # repeated random folds per N level (convergence sweep)
N_FOLDS_FULL = 50            # more folds at full N for a stable error-vs-b profile
N_LEVELS = [32, 64, 128, 192, 256, 384, 512, 768, N_SOBOL_BASE]
SEED = 0

# %% [markdown]
# ## Load LUT and split Sobol block vs manually-added corner block

# %%
with h5py.File("lookup_table_val.mat", "r") as f:
    params_lut = np.array(f["params"]).T                              # (N, 4): f, Dex, rmean, rsd
    signals_lut = np.transpose(np.array(f["signals_4D"]), (3, 2, 1, 0))  # (N, TD, bval, dir)
    bvals_lut = np.array(f["sequence"]["bval"]).flatten()
    TDs_lut = np.array(f["sequence"]["TD"]).flatten()

N_total = params_lut.shape[0]
N_corners = N_total - N_SOBOL_BASE
sobol_idx_all = np.arange(N_SOBOL_BASE)          # first N_SOBOL_BASE rows
corner_idx = np.arange(N_SOBOL_BASE, N_total)    # manually-added corners, appended last

if N_corners <= 0:
    raise ValueError(
        f"N_SOBOL_BASE ({N_SOBOL_BASE}) >= LUT size ({N_total}); "
        "check that lookup_table_val.mat still appends corner points after the Sobol block.")

# Sanity check: corner rows should sit at/near the parameter bounds more often
# than a typical Sobol row (Sobol is space-filling, corners are extremes).
bounds_lo, bounds_hi = params_lut.min(axis=0), params_lut.max(axis=0)
at_bound = np.isclose(params_lut, bounds_lo, atol=1e-6) | np.isclose(params_lut, bounds_hi, atol=1e-6)
frac_at_bound_corners = at_bound[corner_idx].any(axis=1).mean()
frac_at_bound_sobol = at_bound[sobol_idx_all].any(axis=1).mean()
print(f"LUT: {N_total} points = {N_SOBOL_BASE} Sobol + {N_corners} corners")
print(f"  fraction touching a param bound: corners={frac_at_bound_corners:.2f}, "
      f"sobol={frac_at_bound_sobol:.2f}")
if frac_at_bound_corners < frac_at_bound_sobol:
    print("  WARNING: corner block does not look like extreme/boundary points -- "
          "re-check N_SOBOL_BASE / row order assumption before trusting results below.")

signals_mean = np.mean(signals_lut, axis=-1)   # (N, TD, bval) -- average over gradient directions


# %% [markdown]
# ## Leave-out interpolation error for one fold

# %%
def batched_barycentric_interp(query_params, tri, train_params, train_signals):
    """
    Interpolate `train_signals` (n_train, TD, bval) at `query_params` (M, 4)
    using barycentric coordinates on the Delaunay triangulation `tri` of
    `train_params`. Points outside the training convex hull are marked
    invalid (not filled with a nearest-neighbour fallback) so extrapolation
    cases are excluded from the interpolation-accuracy metric rather than
    silently masked.

    Also returns, for each interpolated (inside) point, its minimum
    barycentric coordinate `bc_min` within its enclosing simplex -- a
    continuous measure of how close the query sits to a simplex facet
    (bc_min -> 0: right at the boundary of its local simplex, structurally
    close to needing extrapolation; bc_min close to 1/(d+1): well-centred).
    This lets boundary-proximity be examined as a gradient rather than only
    the hard inside/outside split.

    Returns
    -------
    out    : (M, TD, bval) array, NaN where inside=False
    inside : (M,) bool mask
    bc_min : (M,) array, NaN where inside=False
    """
    simplices = tri.find_simplex(query_params)
    inside = simplices != -1
    out = np.full((query_params.shape[0],) + train_signals.shape[1:], np.nan)
    bc_min = np.full(query_params.shape[0], np.nan)
    for i in np.flatnonzero(inside):
        vidx = tri.simplices[simplices[i]]
        verts = train_params[vidx]
        T = verts[1:] - verts[0]
        v = query_params[i] - verts[0]
        try:
            bc = np.linalg.solve(T.T, v)
        except np.linalg.LinAlgError:
            inside[i] = False
            continue
        bc = np.append(1.0 - bc.sum(), bc)
        out[i] = np.tensordot(bc, train_signals[vidx], axes=(0, 0))
        bc_min[i] = bc.min()
    return out, inside, bc_min


def run_fold(rng, N_level):
    """One leave-out fold: sub-sample the Sobol pool to N_level, hold out
    HOLDOUT_FRAC of it, train on the rest + all corners, interpolate the
    held-out points. Returns per-point residuals (n_inside, TD, bval), the
    matching bc_min (n_inside,), the held-out LUT indices that were inside
    the hull, and the count of held-out points that fell outside it
    (excluded, not extrapolated)."""
    sobol_pool = rng.choice(sobol_idx_all, size=N_level, replace=False)
    n_holdout = max(1, int(round(HOLDOUT_FRAC * N_level)))
    holdout = rng.choice(sobol_pool, size=n_holdout, replace=False)
    train_idx = np.concatenate([np.setdiff1d(sobol_pool, holdout, assume_unique=True), corner_idx])

    tri = Delaunay(params_lut[train_idx])
    pred, inside, bc_min = batched_barycentric_interp(
        params_lut[holdout], tri, params_lut[train_idx], signals_mean[train_idx])

    true = signals_mean[holdout]
    resid = pred[inside] - true[inside]
    return resid, bc_min[inside], holdout[inside], int((~inside).sum())


# %% [markdown]
# ## Sweep 1 — RMSE vs N (convergence curve)

# %%
rng = np.random.default_rng(SEED)
rows_conv = []
for N_level in N_LEVELS:
    print(f"N = {N_level}")
    n_holdout = max(1, int(round(HOLDOUT_FRAC * N_level)))
    for fold in range(N_FOLDS):
        resid, _, _, n_excluded = run_fold(rng, N_level)
        rmse = float(np.sqrt(np.mean(resid ** 2))) if resid.size else np.nan
        rows_conv.append({
            "N": N_level, "fold": fold, "rmse": rmse,
            "n_holdout": n_holdout, "n_excluded": n_excluded,
            "exclusion_rate": n_excluded / n_holdout,
        })

df_conv = pd.DataFrame(rows_conv)
out_conv = os.path.join(RESULTS_DIR, "lut_interp_convergence_vs_N.csv")
df_conv.to_csv(out_conv, index=False, float_format="%.6f")
print(f"Saved -> {out_conv}")

# NOTE: rmse above is computed ONLY over held-out points that fell inside the
# reconstructed convex hull (excluded/extrapolated points are dropped, not
# penalized). This under-counts the harder cases, especially at low N where
# exclusion is more frequent -- always read rmse together with
# exclusion_rate below, never in isolation.
summary_N = df_conv.groupby("N")[["rmse", "exclusion_rate"]].agg(["mean", "std"])
summary_N.columns = ["_".join(c) for c in summary_N.columns]
summary_N = summary_N.reset_index()
print("\n" + summary_N.to_string(index=False))

# %% [markdown]
# ## Slope diagnostics -- is N=1024 actually on a plateau?
#
# A raw % change between the last two N-levels is noise-sensitive (only two
# point estimates) and has no principled threshold. Two more rigorous checks
# instead:
#   1. Local log-log slope (RMSE ~ N^-p) between each consecutive pair of
#      N-levels, plus a z-test on whether that pairwise decrease is
#      statistically distinguishable from zero (using the fold-to-fold
#      standard error of the mean at each N).
#   2. A global power-law-with-floor fit, RMSE(N) = floor + A*N^-p, across
#      all N-levels at once, giving an asymptotic floor estimate with a
#      confidence interval instead of reading it off the last data point.

# %%
summary_N["se"] = summary_N["rmse_std"] / np.sqrt(N_FOLDS)

print(f"\n{'N interval':>15} | {'local exponent p':>17} | {'z (decrease)':>13} | {'significant?':>13}")
for i in range(len(summary_N) - 1):
    N0, N1 = summary_N["N"].iloc[i], summary_N["N"].iloc[i + 1]
    m0, m1 = summary_N["rmse_mean"].iloc[i], summary_N["rmse_mean"].iloc[i + 1]
    se0, se1 = summary_N["se"].iloc[i], summary_N["se"].iloc[i + 1]
    p_exp = -(np.log(m1) - np.log(m0)) / (np.log(N1) - np.log(N0))
    se_diff = np.sqrt(se0 ** 2 + se1 ** 2)
    z = (m0 - m1) / se_diff if se_diff > 0 else np.nan
    sig = "yes (|z|>1.96)" if abs(z) > 1.96 else "no"
    print(f"{N0:>6} -> {N1:<6} | {p_exp:>17.3f} | {z:>13.2f} | {sig:>13}")
print("(p ~ 0 and z not significant -> that interval is consistent with a plateau;\n"
      " p >> 0 and z significant -> RMSE is still genuinely decreasing over that interval)")


# A free-exponent fit (floor + A*N^-p, 3 free params) was tried first but is
# NOT identifiable with only len(N_LEVELS) noisy mean-RMSE points: floor and
# A trade off against each other whenever p is small over the observed N
# range, and the fit collapses (floor pinned to its lower bound, absurd
# uncertainty). Instead fix p from interpolation theory: a piecewise-linear
# (simplicial/Delaunay) interpolant of a C^2 function has worst-case error
# O(h^2) with local spacing h ~ N^-1/d, so RMSE(N) ~ N^-2/d; here d=4 free
# LUT parameters (f, Dex, rmean, rsd) -> p = 2/4 = 0.5. That leaves only
# (floor, A) to fit, which is well-conditioned with 9 data points.
P_EXPONENT = 0.5  # = 2/d, d = 4 LUT parameters


def _power_law_floor(N, floor, A):
    return floor + A * N ** (-P_EXPONENT)


N_arr = summary_N["N"].to_numpy(dtype=float)
rmse_arr = summary_N["rmse_mean"].to_numpy()
se_arr = summary_N["se"].to_numpy()

popt, pcov = curve_fit(_power_law_floor, N_arr, rmse_arr, p0=[0.012, 0.05],
                        sigma=se_arr, absolute_sigma=True,
                        bounds=([0, 0], [rmse_arr.min(), 1.0]), maxfev=20000)
floor_fit, A_fit = popt
floor_se, A_se = np.sqrt(np.diag(pcov))
pred_1024 = _power_law_floor(N_SOBOL_BASE, *popt)
decaying_share_pct = 100 * (pred_1024 - floor_fit) / pred_1024
print(f"\nGlobal fit  RMSE(N) = floor + A*N^-{P_EXPONENT}  (p fixed from interpolation theory, d=4):")
print(f"  floor = {floor_fit:.5f} +/- {floor_se:.5f}  "
      f"(95% CI: [{floor_fit - 1.96*floor_se:.5f}, {floor_fit + 1.96*floor_se:.5f}])")
print(f"  A = {A_fit:.4f} +/- {A_se:.4f}")
print(f"  fit-predicted RMSE at N={N_SOBOL_BASE}: {pred_1024:.5f}  (observed: {rmse_arr[-1]:.5f})")
print(f"  still-decaying term's share of RMSE at N={N_SOBOL_BASE}: {decaying_share_pct:.1f}%  "
      f"({'small -> supports a genuine plateau' if decaying_share_pct < 15 else '>=15% -> not fully plateaued yet'})")


# %% [markdown]
# ## Sweep 2 — error vs b-value at full N (shipped LUT density)

# %%
print(f"\nFull-N profile: {N_FOLDS_FULL} folds at N = {N_SOBOL_BASE}")
resid_list, bc_min_list = [], []
for fold in range(N_FOLDS_FULL):
    resid, bc_min, _, _ = run_fold(rng, N_SOBOL_BASE)   # (n_inside, TD, bval), (n_inside,)
    resid_list.append(resid)
    bc_min_list.append(bc_min)
resid_all = np.concatenate(resid_list, axis=0)      # (n_total_holdouts, TD, bval)
bc_min_all = np.concatenate(bc_min_list, axis=0)    # (n_total_holdouts,)

rows_b = []
for td_i, TD in enumerate(TDs_lut):
    for b_i, bv in enumerate(bvals_lut):
        d = resid_all[:, td_i, b_i]
        rows_b.append({
            "TD": TD, "b": bv, "n": len(d),
            "mean_abs_delta": np.mean(np.abs(d)),
            "rmse": np.sqrt(np.mean(d ** 2)),
            "std_delta": np.std(d),
        })
df_b = pd.DataFrame(rows_b)
out_b = os.path.join(RESULTS_DIR, "lut_interp_error_by_bvalue.csv")
df_b.to_csv(out_b, index=False, float_format="%.6f")
print(f"Saved -> {out_b}")

overall_rmse = np.sqrt(np.mean(resid_all ** 2))
print(f"\nOverall RMSE at N={N_SOBOL_BASE} (pooled over TD, b-value, held-out points): "
      f"{overall_rmse:.5f}  (S/S0 units, {resid_all.shape[0]} held-out points x "
      f"{N_FOLDS_FULL} folds)")


# %% [markdown]
# ## Boundary-proximity diagnostic: does error degrade smoothly near the hull
# edge, or is the inside/outside split hiding a cliff?
#
# The interpolation-only RMSE above and the exclusion rate treat "inside the
# convex hull" as a hard binary. A point that barely makes it inside (its
# enclosing simplex is thin/near-degenerate) may be structurally almost as
# fragile as one just outside. `bc_min` -- the smallest barycentric
# coordinate of a query within its enclosing simplex -- is a continuous
# proxy for that: bc_min -> 0 means the query sits right on a simplex facet
# (as close to needing extrapolation as an "inside" point can be); for a
# 4-D simplex (5 vertices) bc_min -> 1/5 = 0.2 means a well-centred query.

# %%
point_rmse = np.sqrt(np.mean(resid_all ** 2, axis=(1, 2)))  # per held-out point, pooled over TD & b

bc_bin_edges = np.quantile(bc_min_all, np.linspace(0, 1, 6))  # 5 roughly equal-count bins
bc_bin_edges[0], bc_bin_edges[-1] = 0.0, bc_min_all.max()
bin_idx = np.digitize(bc_min_all, bc_bin_edges[1:-1])

rows_bc = []
for b in range(len(bc_bin_edges) - 1):
    mask = bin_idx == b
    if not mask.any():
        continue
    rows_bc.append({
        "bc_min_lo": bc_bin_edges[b], "bc_min_hi": bc_bin_edges[b + 1],
        "n": int(mask.sum()),
        "rmse": np.sqrt(np.mean(resid_all[mask] ** 2)),
        "mean_point_rmse": point_rmse[mask].mean(),
    })
df_bc = pd.DataFrame(rows_bc)
out_bc = os.path.join(RESULTS_DIR, "lut_interp_error_by_bcmin.csv")
df_bc.to_csv(out_bc, index=False, float_format="%.6f")
print(f"\nSaved -> {out_bc}")
print(df_bc.to_string(index=False))

spearman_r = pd.Series(bc_min_all).corr(pd.Series(point_rmse), method="spearman")
print(f"\nSpearman r(bc_min, per-point RMSE) = {spearman_r:.3f}  "
      f"({'error decreases away from the boundary, as expected' if spearman_r < -0.1 else 'no clear boundary-proximity gradient detected'})")
print(f"RMSE in the closest-to-boundary bin vs the most-central bin: "
      f"{df_bc['rmse'].iloc[0]:.5f} vs {df_bc['rmse'].iloc[-1]:.5f}  "
      f"({df_bc['rmse'].iloc[0] / df_bc['rmse'].iloc[-1]:.2f}x)")


# %% [markdown]
# ## Figure — convergence curve + error-vs-b profile + boundary-proximity

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

ax = axes[0]
ax.errorbar(summary_N["N"], summary_N["rmse_mean"], yerr=summary_N["rmse_std"],
            fmt="o-", color="#1f77b4", capsize=3.5, elinewidth=1.0, markersize=5, lw=1.5,
            label="RMSE (interpolable held-out points)")
ax.set_xlabel("Sobol training-pool size N")
ax.set_ylabel("Held-out RMSE ($S/S_0$)", color="#1f77b4")
ax.tick_params(axis="y", labelcolor="#1f77b4")
ax.set_title("(A) Interpolation error vs LUT density")
ax.grid(True, alpha=0.2, lw=0.6)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

ax2 = ax.twinx()
ax2.plot(summary_N["N"], 100 * summary_N["exclusion_rate_mean"], "s--", color="#d62728",
         markersize=4, lw=1.2, label="% held-out points excluded (extrapolation)")
ax2.set_ylabel("Excluded held-out points (%)", color="#d62728")
ax2.tick_params(axis="y", labelcolor="#d62728")
ax2.spines["top"].set_visible(False)
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper right", frameon=False)

ax = axes[1]
TD_COLORS = {19: "#1f77b4", 49: "#ff7f0e"}
for TD in TDs_lut:
    sub = df_b[df_b["TD"] == TD].sort_values("b")
    col = TD_COLORS.get(int(TD), None)
    ax.plot(sub["b"], sub["rmse"], "o-", color=col, label=f"TD = {int(TD)} ms",
             markersize=4, lw=1.5)
ax.set_xlabel("$b$-value (ms/µm²)")
ax.set_ylabel("Held-out RMSE ($S/S_0$)")
ax.set_title(f"(B) Interpolation error vs $b$ (N = {N_SOBOL_BASE})")
ax.legend(frameon=False)
ax.grid(True, alpha=0.2, lw=0.6)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

ax = axes[2]
bc_mid = 0.5 * (df_bc["bc_min_lo"] + df_bc["bc_min_hi"])
ax.plot(bc_mid, df_bc["rmse"], "o-", color="#2ca02c", markersize=5, lw=1.5)
ax.set_xlabel("$bc_{min}$ (0 = at simplex facet, 0.2 = well-centred)")
ax.set_ylabel("RMSE ($S/S_0$)")
ax.set_title(f"(C) Error vs distance to simplex boundary\n(N = {N_SOBOL_BASE}, Spearman r = {spearman_r:.2f})")
ax.grid(True, alpha=0.2, lw=0.6)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

fig.tight_layout()
out_fig = os.path.join(FIG_DIR, "figS_lut_interp_convergence.png")
fig.savefig(out_fig, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\nFigure saved -> {out_fig}")
