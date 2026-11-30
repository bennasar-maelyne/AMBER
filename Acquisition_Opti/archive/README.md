# Archive: optimization approaches not retained in the paper

Kept for reference. These scripts import `opt_engine` / `tumor_catalog` from `Acquisition_Opti/`
and were last run on the catalog v1 and the pre-necrosis-fix LUT (September 2026): their
outputs are not valid for the current LUT. The full pre-cleanup state is in the git tag
`archive-2026-11`.

| File | Content |
|---|---|
| `crlb_maps.py` | "Approach C": Cramér-Rao lower bounds on f, Dex, rmean over (b, TD), i.e. optimizing estimation precision instead of contrast. |
| `sensitivity_maps.py` | "Approach B": maps of dS/dθ over the (b, TD) grid for each phenotype. |
| `t2_phenotype.py` | "Option B": phenotype-specific T2 instead of a single T2 for all tissues. |
| `uncertainty_propagation.py` | Adds the validation model error (`Validation_histo/archive/model_error_profile.py`) to the CNR to test the robustness of (b*, TD*). |
