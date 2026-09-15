"""
Boundary diagnostic for the (b-value, TD) CNR optimum — reviewer point S3 / M2.

Reviewer 1 (W1): TD* sits at the grid boundary for every pair at Level 1 (80 ms,
the upper bound) and for most pairs at Level 2 (20 ms, the lower bound); two
pairs also reach the upper b* bound (3.5 ms/um^2). The question this script
answers: is the CNR curve still rising steeply at the boundary (truncation
artifact -> a wider grid would likely move the optimum further out), or is it
flattening out (boundary optimum, but the marginal gain from extending the
grid would be small)?

For each pair and each level, extracts the 1D CNR profile along TD (at the
optimal b) and along b (at the optimal TD), and reports:
  - which axis/side the optimum sits on (if any)
  - the relative step gain into the boundary point (% of the boundary CNR
    value gained in the last grid step)
  - whether the step gains are decelerating (concave -> plateauing) or
    accelerating (convex -> still ramping) going into the boundary

Usage:
    python boundary_diagnostic.py

Output:
    Acquisition_Opti/results/boundary_diagnostic.csv
    Acquisition_Opti/Figures/boundary_diagnostic/fig_td_profiles_L1.png
    Acquisition_Opti/Figures/boundary_diagnostic/fig_td_profiles_L2.png
    Acquisition_Opti/Figures/boundary_diagnostic/fig_b_profiles_boundary.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(THIS_DIR, "results")
FIG_DIR     = os.path.join(THIS_DIR, "Figures", "boundary_diagnostic")
os.makedirs(FIG_DIR, exist_ok=True)

# Step gain below this threshold (% of the boundary CNR value) is treated as
# "near-plateau" rather than a truncation red flag.
PLATEAU_THRESHOLD_PCT = 5.0


def load():
    d = np.load(os.path.join(RESULTS_DIR, "opt_results.npz"))
    TD   = d["TD"]
    bval = d["bval_use"]
    pairs = sorted({
        k[:-len("__CNR")] for k in d.files
        if k.endswith("__CNR") and not k.startswith("snr__")
    })
    return d, TD, bval, pairs


def boundary_side(idx, n):
    if idx == 0:
        return "lower"
    if idx == n - 1:
        return "upper"
    return None


def step_diagnostics(profile, opt_idx):
    """
    Diagnose the approach to a boundary optimum along a 1D CNR profile.

    Returns None if opt_idx is not at a boundary of `profile`.
    Otherwise returns dict with:
      last_step_gain_pct : % of the boundary CNR value gained in the final
                            grid step (small -> near plateau)
      trend               : "plateauing" only if the steps into the boundary
                             are BOTH decelerating (last step smaller than
                             the second-to-last) AND the last step itself is
                             below PLATEAU_THRESHOLD_PCT of the boundary CNR
                             value; "still rising" otherwise. A decelerating
                             but still-large last step (e.g. 6% right at the
                             edge) is NOT a safe plateau and must not be
                             labelled as one — only >= 3 points are available on that side
    """
    n = len(profile)
    side = boundary_side(opt_idx, n)
    if side is None:
        return None

    if side == "upper":
        seq = profile
    else:
        seq = profile[::-1]

    diffs = np.diff(seq)  # step-to-step increase approaching the boundary
    last_gain_pct = 100.0 * diffs[-1] / seq[-1] if seq[-1] != 0 else np.nan

    trend = "n/a (only 2 pts on this side)"
    if len(diffs) >= 2:
        decelerating = diffs[-1] < diffs[-2]
        small_enough = last_gain_pct < PLATEAU_THRESHOLD_PCT
        trend = "plateauing" if (decelerating and small_enough) else "still rising"

    return {
        "side": side,
        "last_step_gain_pct": last_gain_pct,
        "trend": trend,
        "profile": profile,
    }


def analyze_level(d, TD, bval, pairs, key_prefix, level_name):
    rows = []
    profiles_td = {}
    profiles_b  = {}

    for pair in pairs:
        key = f"{key_prefix}{pair}__CNR" if key_prefix else f"{pair}__CNR"
        CNR = d[key]  # (N_TD, N_BVAL)
        if np.all(np.isnan(CNR)):
            continue

        ti, bi = np.unravel_index(np.nanargmax(CNR), CNR.shape)

        td_profile = CNR[:, bi]
        b_profile  = CNR[ti, :]

        td_diag = step_diagnostics(td_profile, ti)
        b_diag  = step_diagnostics(b_profile, bi)

        rows.append({
            "level": level_name,
            "pair": pair,
            "TD_star_ms": TD[ti],
            "b_star": bval[bi],
            "CNR_star": CNR[ti, bi],
            "TD_boundary_side": td_diag["side"] if td_diag else "interior",
            "TD_last_step_gain_pct": td_diag["last_step_gain_pct"] if td_diag else np.nan,
            "TD_trend": td_diag["trend"] if td_diag else "n/a",
            "b_boundary_side": b_diag["side"] if b_diag else "interior",
            "b_last_step_gain_pct": b_diag["last_step_gain_pct"] if b_diag else np.nan,
            "b_trend": b_diag["trend"] if b_diag else "n/a",
        })

        profiles_td[pair] = td_profile
        profiles_b[pair]  = b_profile

    return pd.DataFrame(rows), profiles_td, profiles_b


def plot_profiles(profiles, x, xlabel, title, out_path, boundary_only_pairs=None):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for pair, profile in profiles.items():
        if boundary_only_pairs is not None and pair not in boundary_only_pairs:
            continue
        ax.plot(x, profile, marker="o", label=pair.replace("_vs_", " / ").replace("_", " "))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CNR")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    d, TD, bval, pairs = load()

    df_l1, prof_td_l1, prof_b_l1 = analyze_level(d, TD, bval, pairs, "", "L1")
    df_l2, prof_td_l2, prof_b_l2 = analyze_level(d, TD, bval, pairs, "snr__", "L2")

    df = pd.concat([df_l1, df_l2], ignore_index=True)
    out_csv = os.path.join(RESULTS_DIR, "boundary_diagnostic.csv")
    df.to_csv(out_csv, index=False, float_format="%.3f")
    print(f"Saved -> {out_csv}\n")

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    print(df.to_string(index=False))

    # Verdict counts
    for level_name, sub in [("L1", df_l1), ("L2", df_l2)]:
        n_td_boundary = (sub["TD_boundary_side"] != "interior").sum()
        n_td_plateau  = (sub["TD_trend"] == "plateauing").sum()
        n_b_boundary  = (sub["b_boundary_side"] != "interior").sum()
        n_b_plateau   = (sub["b_trend"] == "plateauing").sum()
        print(f"\n[{level_name}] TD* at boundary: {n_td_boundary}/{len(sub)} "
              f"(plateauing: {n_td_plateau}/{n_td_boundary if n_td_boundary else 1})")
        print(f"[{level_name}] b* at boundary:  {n_b_boundary}/{len(sub)} "
              f"(plateauing: {n_b_plateau}/{n_b_boundary if n_b_boundary else 1})")

    # Plots
    plot_profiles(prof_td_l1, TD, "TD (ms)", "Level 1 — CNR vs TD (at b*), all pairs",
                  os.path.join(FIG_DIR, "fig_td_profiles_L1.png"))
    plot_profiles(prof_td_l2, TD, "TD (ms)", "Level 2 — CNR vs TD (at b*), all pairs",
                  os.path.join(FIG_DIR, "fig_td_profiles_L2.png"))

    b_boundary_pairs = set(df_l1.loc[df_l1["b_boundary_side"] != "interior", "pair"]) | \
                        set(df_l2.loc[df_l2["b_boundary_side"] != "interior", "pair"])
    if b_boundary_pairs:
        plot_profiles(prof_b_l1, bval, "b-value (ms/um^2)",
                      "Level 1 — CNR vs b (at TD*), pairs with b* at boundary",
                      os.path.join(FIG_DIR, "fig_b_profiles_boundary.png"),
                      boundary_only_pairs=b_boundary_pairs)

    print(f"\nFigures -> {FIG_DIR}")


if __name__ == "__main__":
    main()
