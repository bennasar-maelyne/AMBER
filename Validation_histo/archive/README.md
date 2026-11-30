# Archive: validation analyses not used in the paper

These scripts are kept for reference. They were written for the **previous** validation LUT
(before the November 2026 GPU regeneration) and read `../df_summary.csv`, the patient data
and `lookup_table_val.mat` relative to `Validation_histo/`: run from there, or adjust the paths.
Their numbers are not valid for the current LUT. The full pre-cleanup state is in the git tag
`archive-2026-11`.

| File | Content |
|---|---|
| `Average_signal.py` | Original end-to-end pipeline: QuPath extraction, Abercrombie correction, joint chi² inference (Dex, k_det), Rician NLL, the three bootstrap approaches, `df_summary.csv`. Superseded by `Paper-revision/p1_1d_revalidate.py`. |
| `bootstrap_methods.md` | Description of the three bootstrap approaches (intra-ROI, inter-ROI, spatial) and why the spatial bootstrap was kept. |
| `identifiability.py` + `identifiability_*.csv/.npz` | Identifiability of (k_det, Dex_19, Dex_49): Fisher information matrix and MCMC (emcee). To be ported to the new LUT. |
| `model_error_profile.py` + `results/model_error_profile*.csv` | LUT-vs-DWI residual per b-value, absolute vs relative. Input of `Acquisition_Opti/archive/uncertainty_propagation.py`. |
| `lut_interpolation_convergence.py` + `results/lut_interp_*.csv` | Leave-one-out Delaunay interpolation test on the previous validation LUT (reviewer comment on v5). |
| `lut_sensitivity.py` | Sensitivity of the signal to the LUT parameters (scatter, decay, heatmaps, Pearson correlations, k_det effect). |
