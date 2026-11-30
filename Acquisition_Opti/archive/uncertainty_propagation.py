"""
Propagate the §3.2 LUT validation residual into the §3.3 CNR optimization
(reviewer point S2 / M1) — assesses whether the recommended (b*, TD*) per
phenotype pair is robust to the LUT's known model error, rather than
checking cross-pair ranking stability (which is a secondary diagnostic
already covered by the Level 1 vs Level 2 comparison in the paper).

Model-error scale
------------------
Validation_histo/model_error_profile.py showed the LUT-vs-measured residual
(S_sim - S_DWI) is far flatter in ABSOLUTE S/S0 units than in relative terms
across b-values (CV 0.59 vs 1.23) — so the error is modeled as an additive,
zero-mean perturbation with a b-dependent standard deviation taken from the
empirical std(delta) profile (Validation_histo/results/model_error_profile.csv),
interpolated onto LUT2's b-grid. TD-dependence is not modeled separately
(consistent with the paper's own §3.1 finding that diffusion time has a
modest effect relative to b-value).

The residual's *mean* is deliberately not injected: at a given b it is
fairly consistent in sign across patients (a shape bias in the forward
model), which would affect both phenotypes similarly and largely cancel in
the CNR difference |mu_A - mu_B| — only the *dispersion* (std) represents
the part of the error that could differ between phenotypes A and B and
therefore actually threaten discriminability. Perturbing every LHS sample of
a phenotype by the same per-(TD,b) draw (rather than sampling independently
per draw) shifts the ensemble mean while leaving its LHS-driven spread
(sigma_bio) untouched, isolating the model-error contribution from the
already-quantified biological/parameter variability.

Usage:
    python uncertainty_propagation.py

Output:
    Acquisition_Opti/results/uncertainty_propagation.csv
"""

import os
import numpy as np
import pandas as pd

from opt_engine import discrimination_metrics, discrimination_metrics_snr
import opt_engine as oe

THIS_DIR      = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR   = os.path.join(THIS_DIR, "results")
VALIDATION_DIR = os.path.join(THIS_DIR, "..", "Validation_histo", "results")

N_DRAWS = 300
SEED    = 0


def load_error_profile_lut2(bval_use):
    """Interpolate std(delta) from the §3.2 residual onto LUT2's b-grid."""
    df = pd.read_csv(os.path.join(VALIDATION_DIR, "model_error_profile.csv"))
    df = df.sort_values("b")
    std_lut2 = np.interp(bval_use, df["b"].to_numpy(), df["std_delta"].to_numpy())
    return std_lut2


def propagate_pair(sigs_A, sigs_B, TD, bval_use, delta, std_b, n_draws=N_DRAWS, seed=SEED):
    """
    Monte Carlo propagation of the model-error std into CNR for one pair.

    Returns a dict with point-estimate optimum, draw-wise optima, and
    CNR distribution at the point-estimate optimum, for both Level 1 and
    Level 2 (T2/SNR-corrected).
    """
    rng = np.random.default_rng(seed)
    N_TD, N_BVAL = len(TD), len(bval_use)

    CNR_l1_point = discrimination_metrics(sigs_A, sigs_B)
    CNR_l2_point = discrimination_metrics_snr(sigs_A, sigs_B, TD, delta, oe.T2_MS, oe.SNR0)

    ti1, bi1 = np.unravel_index(np.nanargmax(CNR_l1_point), CNR_l1_point.shape)
    ti2, bi2 = np.unravel_index(np.nanargmax(CNR_l2_point), CNR_l2_point.shape)

    draws_l1 = np.full((n_draws, 2), -1, dtype=int)
    draws_l2 = np.full((n_draws, 2), -1, dtype=int)
    cnr_l1_at_point = np.full(n_draws, np.nan)
    cnr_l2_at_point = np.full(n_draws, np.nan)

    # Broadcastable per-(TD, b) std, same for both phenotypes' error scale
    # (it's the LUT's own accuracy, not a phenotype property).
    std_grid = np.broadcast_to(std_b[np.newaxis, :], (N_TD, N_BVAL))

    for k in range(n_draws):
        eps_A = rng.normal(0.0, std_grid)
        eps_B = rng.normal(0.0, std_grid)

        sigs_A_pert = sigs_A + eps_A[np.newaxis, :, :]
        sigs_B_pert = sigs_B + eps_B[np.newaxis, :, :]

        CNR_l1_k = discrimination_metrics(sigs_A_pert, sigs_B_pert)
        CNR_l2_k = discrimination_metrics_snr(sigs_A_pert, sigs_B_pert, TD, delta, oe.T2_MS, oe.SNR0)

        if not np.all(np.isnan(CNR_l1_k)):
            ti, bi = np.unravel_index(np.nanargmax(CNR_l1_k), CNR_l1_k.shape)
            draws_l1[k] = (ti, bi)
            cnr_l1_at_point[k] = CNR_l1_k[ti1, bi1]
        if not np.all(np.isnan(CNR_l2_k)):
            ti, bi = np.unravel_index(np.nanargmax(CNR_l2_k), CNR_l2_k.shape)
            draws_l2[k] = (ti, bi)
            cnr_l2_at_point[k] = CNR_l2_k[ti2, bi2]

    def _stability(draws, ti0, bi0):
        valid = draws[:, 0] >= 0
        d = draws[valid]
        exact = np.mean((d[:, 0] == ti0) & (d[:, 1] == bi0))
        adjacent = np.mean((np.abs(d[:, 0] - ti0) <= 1) & (np.abs(d[:, 1] - bi0) <= 1))
        return exact, adjacent

    exact_l1, adj_l1 = _stability(draws_l1, ti1, bi1)
    exact_l2, adj_l2 = _stability(draws_l2, ti2, bi2)

    return {
        "TD1_star": TD[ti1], "b1_star": bval_use[bi1], "CNR1_star": CNR_l1_point[ti1, bi1],
        "CNR1_p05": np.nanpercentile(cnr_l1_at_point, 5),
        "CNR1_p95": np.nanpercentile(cnr_l1_at_point, 95),
        "stability_exact_L1": exact_l1, "stability_adjacent_L1": adj_l1,
        "TD2_star": TD[ti2], "b2_star": bval_use[bi2], "CNR2_star": CNR_l2_point[ti2, bi2],
        "CNR2_p05": np.nanpercentile(cnr_l2_at_point, 5),
        "CNR2_p95": np.nanpercentile(cnr_l2_at_point, 95),
        "stability_exact_L2": exact_l2, "stability_adjacent_L2": adj_l2,
    }


def main():
    d = np.load(os.path.join(RESULTS_DIR, "opt_results.npz"))
    TD, bval_use = d["TD"], d["bval_use"]
    delta = float(d["delta"][0])

    std_b = load_error_profile_lut2(bval_use)
    print("Model-error std interpolated onto LUT2 b-grid:")
    for b, s in zip(bval_use, std_b):
        print(f"  b={b:.2f}: std={s:.5f}")

    pairs = sorted({
        k[:-len("__CNR")] for k in d.files
        if k.endswith("__CNR") and not k.startswith("snr__")
    })

    rows = []
    for pair in pairs:
        sigs_A = d[f"{pair}__sigs_A"]
        sigs_B = d[f"{pair}__sigs_B"]
        res = propagate_pair(sigs_A, sigs_B, TD, bval_use, delta, std_b)
        res["pair"] = pair
        rows.append(res)
        print(f"{pair:30s} L1: (b*,TD*)=({res['b1_star']:.2f},{res['TD1_star']:.0f}) "
              f"stable(exact/adj)={res['stability_exact_L1']:.0%}/{res['stability_adjacent_L1']:.0%}  |  "
              f"L2: (b*,TD*)=({res['b2_star']:.2f},{res['TD2_star']:.0f}) "
              f"stable(exact/adj)={res['stability_exact_L2']:.0%}/{res['stability_adjacent_L2']:.0%}")

    df_out = pd.DataFrame(rows)
    cols = ["pair", "b1_star", "TD1_star", "CNR1_star", "CNR1_p05", "CNR1_p95",
            "stability_exact_L1", "stability_adjacent_L1",
            "b2_star", "TD2_star", "CNR2_star", "CNR2_p05", "CNR2_p95",
            "stability_exact_L2", "stability_adjacent_L2"]
    df_out = df_out[cols]
    out_csv = os.path.join(RESULTS_DIR, "uncertainty_propagation.csv")
    df_out.to_csv(out_csv, index=False, float_format="%.4f")
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
