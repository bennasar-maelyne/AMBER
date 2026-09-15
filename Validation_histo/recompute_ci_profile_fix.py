"""
Recompute Dex_19_CI / Dex_49_CI for all 8 ROIs using the corrected profile
likelihood (re-minimise over k_det at each candidate Dex) instead of the
buggy slice at k_det_best. Compares old vs new CI width, and writes a
corrected df_summary.csv (backing up the original).

Point estimates (k_det_best, Dex_19_best, Dex_49_best) are NOT touched --
they were already correct (the 3-parameter problem is separable, so the
factorised argmin over k_det, then Dex, finds the true joint minimum).
Only the marginal CI curves for Dex_19 / Dex_49 change.
"""
import os
import shutil
import numpy as np
import pandas as pd
import h5py
from scipy.io import loadmat
from scipy.spatial import Delaunay
from scipy.stats import chi2 as chi2_dist

os.chdir(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, ".")
from lut_utils import get_signal_curve_lut, extract_patient_curves, PATIENT_FILE_ID

# ── LUT ──────────────────────────────────────────────────────────────────
with h5py.File("lookup_table_val.mat", "r") as _f:
    params_lut  = np.array(_f["params"]).T
    _sig_raw    = np.array(_f["signals_4D"])
    signals_lut = np.transpose(_sig_raw, (3, 2, 1, 0))
    _bval  = np.array(_f["sequence"]["bval"]).flatten()
    _TD    = np.array(_f["sequence"]["TD"]).flatten()
    _bvecs = np.array(_f["sequence"]["bvecs"]).T

sequence_lut = {"bval": np.array([[_bval]]), "TD": np.array([[_TD]]),
                 "bvecs": np.array([[_bvecs]])}
tri = Delaunay(params_lut)
bval_lut_min = _bval.min()

# ── DWI data ─────────────────────────────────────────────────────────────
data_p1 = loadmat("./Patient_1/combined/CON_0101SP_12072016_tumor_all.mat")
data_p2 = loadmat("./Patient_3/combined/CON_03_V01_tumor_all.mat")
df_p1 = extract_patient_curves(data_p1, slice_idx=36, center=(49, 49), roi_size=3, roi_type="square")
df_p2 = extract_patient_curves(data_p2, slice_idx=31, center=(73, 28), roi_size=3, roi_type="square")
dwi_map = {1: df_p1, 2: df_p2}

DATA_DIR = os.path.join("Qupath_project", "text_data")
Dex_grid   = np.linspace(1.0, 3.0, 400)
k_det_grid = np.linspace(0.05, 1.0, 50)
k_r = 1.0
bval_max = 7.5
slice_w  = 4.0
exp_infer = 3
delta_3 = chi2_dist.ppf(0.95, df=3)


def _ci_bounds_interp(grid, profile, best_value, delta):
    threshold = best_value + delta
    below = profile <= threshold
    if not np.any(below):
        best_idx = int(np.nanargmin(profile))
        return float(grid[best_idx]), float(grid[best_idx])
    idx_in = np.where(below)[0]
    i_lo, i_hi = int(idx_in[0]), int(idx_in[-1])
    if i_lo > 0 and np.isfinite(profile[i_lo - 1]):
        x0, x1 = grid[i_lo - 1], grid[i_lo]
        y0, y1 = profile[i_lo - 1], profile[i_lo]
        ci_low = x0 + (threshold - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x1
    else:
        ci_low = float(grid[i_lo])
    if i_hi < len(grid) - 1 and np.isfinite(profile[i_hi + 1]):
        x0, x1 = grid[i_hi], grid[i_hi + 1]
        y0, y1 = profile[i_hi], profile[i_hi + 1]
        ci_high = x0 + (threshold - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x0
    else:
        ci_high = float(grid[i_hi])
    return float(ci_low), float(ci_high)


def _dwi_arrays(pat_id, TD):
    df = dwi_map[pat_id]
    td_str = f"{TD}ms"
    df_td = df[df["TD"] == td_str].copy()
    df_td["bval_um2"] = df_td["b_value"] / 1000
    df_td = df_td[(df_td["bval_um2"] > 0) & (df_td["bval_um2"] <= bval_max) &
                  (df_td["bval_um2"] >= bval_lut_min)].sort_values("bval_um2")
    bv  = df_td["bval_um2"].to_numpy()
    sm  = df_td["signal"].to_numpy()
    sig = np.where(df_td["noise"].to_numpy() < 1e-6, 1e-6, df_td["noise"].to_numpy())
    return bv, sm, sig


def run_inference(pat_id, he, roi_name, exp):
    cell_file  = os.path.join(DATA_DIR, f"Patient_{PATIENT_FILE_ID[pat_id]}_H&E_{he}_exp_{exp}.txt")
    annot_file = os.path.join(DATA_DIR, f"Patient_{PATIENT_FILE_ID[pat_id]}_H&E_{he}_annot.txt")
    df_cells = pd.read_csv(cell_file, sep="\t", engine="python")
    df_annot = pd.read_csv(annot_file, sep="\t", engine="python")
    df_roi = df_cells[df_cells["Parent"] == roi_name]
    roi_area = df_annot[df_annot["Name"] == roi_name]["Area µm^2"].to_numpy()[0]

    max_cal = df_roi["Cell: Max caliper"].to_numpy()
    min_cal = df_roi["Cell: Min caliper"].to_numpy()
    areas   = df_roi["Cell: Area"].to_numpy()
    mean_max = max_cal.mean(); std_max = max_cal.std(ddof=1)
    mean_min = min_cal.mean(); std_min = min_cal.std(ddof=1)
    r2D   = np.sqrt(mean_max * mean_min / 4)
    r3D   = 1.27 * r2D / k_r
    std_r3D = 1.27 * (0.25 * np.sqrt((mean_max/mean_min)*std_min**2 +
                                       (mean_min/mean_max)*std_max**2)) / k_r
    N_v   = len(areas) / ((slice_w + 2 * r2D / k_r) * roi_area)
    f_vivo = N_v * (4/3) * np.pi * r3D**3

    bv_19, S_19, sig_19 = _dwi_arrays(pat_id, 19)
    bv_49, S_49, sig_49 = _dwi_arrays(pat_id, 49)

    chi2_map_19 = np.full((len(k_det_grid), len(Dex_grid)), np.nan)
    chi2_map_49 = np.full((len(k_det_grid), len(Dex_grid)), np.nan)
    for i, k in enumerate(k_det_grid):
        f_eff = f_vivo * k
        for j, Dex in enumerate(Dex_grid):
            for td, bv, S, sigma, store in [(19, bv_19, S_19, sig_19, chi2_map_19),
                                             (49, bv_49, S_49, sig_49, chi2_map_49)]:
                bv_c, sc = get_signal_curve_lut(f_eff, Dex, r3D, std_r3D, td, tri,
                                                 signals_lut, params_lut, sequence_lut=sequence_lut)
                log_sc = np.log(np.clip(sc, 1e-10, None))
                sp = np.exp(np.interp(bv, bv_c, log_sc))
                if not np.any(np.isnan(sp)):
                    store[i, j] = np.sum(((S - sp) / sigma) ** 2)

    loss_19 = np.nanmin(chi2_map_19, axis=1)
    loss_49 = np.nanmin(chi2_map_49, axis=1)
    total   = loss_19 + loss_49
    i_best  = int(np.nanargmin(total))
    j19_old = int(np.nanargmin(chi2_map_19[i_best]))
    j49_old = int(np.nanargmin(chi2_map_49[i_best]))
    chi2_tot = float(chi2_map_19[i_best, j19_old] + chi2_map_49[i_best, j49_old])

    # OLD (buggy): slice at k_det_best
    old_d19_ci = _ci_bounds_interp(Dex_grid, chi2_map_19[i_best], chi2_map_19[i_best, j19_old], delta_3)
    old_d49_ci = _ci_bounds_interp(Dex_grid, chi2_map_49[i_best], chi2_map_49[i_best, j49_old], delta_3)

    # NEW (fixed): true profile, re-minimise over k_det
    profile_19 = np.nanmin(chi2_map_19 + loss_49[:, None], axis=0)
    profile_49 = np.nanmin(chi2_map_49 + loss_19[:, None], axis=0)
    new_d19_ci = _ci_bounds_interp(Dex_grid, profile_19, chi2_tot, delta_3)
    new_d49_ci = _ci_bounds_interp(Dex_grid, profile_49, chi2_tot, delta_3)
    new_k_ci   = _ci_bounds_interp(k_det_grid, total, chi2_tot, delta_3)

    return dict(
        Dex_19_best=Dex_grid[j19_old], Dex_49_best=Dex_grid[j49_old],
        old_d19_ci=old_d19_ci, old_d49_ci=old_d49_ci,
        new_d19_ci=new_d19_ci, new_d49_ci=new_d49_ci, new_k_ci=new_k_ci,
    )


df_summary = pd.read_csv("df_summary.csv")
rows_out = []
for _, row in df_summary.iterrows():
    pat_id, he, roi = int(row["Patient"]), int(row["H&E"]), str(row["ROI"])
    res = run_inference(pat_id, he, roi, exp_infer)
    old_w19 = res["old_d19_ci"][1] - res["old_d19_ci"][0]
    new_w19 = res["new_d19_ci"][1] - res["new_d19_ci"][0]
    old_w49 = res["old_d49_ci"][1] - res["old_d49_ci"][0]
    new_w49 = res["new_d49_ci"][1] - res["new_d49_ci"][0]
    print(f"P{pat_id} HE{he} {roi}: "
          f"Dex19 width {old_w19:.3f}->{new_w19:.3f} (x{new_w19/old_w19:.2f})  "
          f"Dex49 width {old_w49:.3f}->{new_w49:.3f} (x{new_w49/old_w49:.2f})")
    rows_out.append(dict(
        Patient=pat_id, HE=he, ROI=roi,
        Dex_19_CI_low=round(res["new_d19_ci"][0], 3), Dex_19_CI_high=round(res["new_d19_ci"][1], 3),
        Dex_49_CI_low=round(res["new_d49_ci"][0], 3), Dex_49_CI_high=round(res["new_d49_ci"][1], 3),
        k_det_CI_low=round(res["new_k_ci"][0], 3), k_det_CI_high=round(res["new_k_ci"][1], 3),
    ))

df_new = pd.DataFrame(rows_out)
df_new.to_csv("ci_profile_fix_results.csv", index=False)
print("\nSaved: ci_profile_fix_results.csv")
