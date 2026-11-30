"""
Characterize the empirical model-error magnitude between LUT-predicted and
measured DWI signal (S_sim vs S_DWI), independent of the noisemap_all/sigma
scale question (see email to Josh) — this only uses raw S/S0 units.

For each (Patient, H&E, ROI, TD, b-value), computes:
  delta      = S_sim - S_DWI            (absolute error, S/S0 units)
  rel_delta  = (S_sim - S_DWI) / S_DWI   (relative error)

Then aggregates by b-value bin to check whether the error is better described
as roughly constant in absolute terms or in relative terms across the b-value
range — this determines how the error profile should be interpolated onto
LUT2's b-value grid for the uncertainty-propagation step (S2).

Usage:
    python model_error_profile.py

Output:
    Validation_histo/results/model_error_profile.csv
"""

import os
import functools
import numpy as np
import pandas as pd
import h5py
from scipy.spatial import Delaunay

import lut_utils
from lut_utils import get_signal_curve_lut, extract_patient_curves, PATIENT_FILE_ID

THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(THIS_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_lut1():
    with h5py.File(os.path.join(THIS_DIR, "lookup_table_val.mat"), "r") as f:
        params_lut  = np.array(f["params"]).T
        sig_raw     = np.array(f["signals_4D"])
        signals_lut = np.transpose(sig_raw, (3, 2, 1, 0))
        seq   = f["sequence"]
        bval  = np.array(seq["bval"]).flatten()
        TD    = np.array(seq["TD"]).flatten()
        bvecs = np.array(seq["bvecs"]).T

    sequence_lut = {"bval": np.array([[bval]]), "TD": np.array([[TD]]), "bvecs": np.array([[bvecs]])}
    get_signal_curve_lut_p = functools.partial(lut_utils.get_signal_curve_lut, sequence_lut=sequence_lut)
    tri = Delaunay(params_lut)
    return params_lut, signals_lut, tri, get_signal_curve_lut_p


def main():
    from scipy.io import loadmat

    params_lut, signals_lut, tri, get_signal_curve_lut_p = load_lut1()

    data_p1 = loadmat(os.path.join(THIS_DIR, "Patient_1/Combined/CON_0101SP_12072016_tumor_all.mat"))
    data_p2 = loadmat(os.path.join(THIS_DIR, "Patient_3/Combined/CON_03_V01_tumor_all.mat"))
    df_p1 = extract_patient_curves(data_p1, slice_idx=36, center=(49, 49), roi_size=3, roi_type="square")
    df_p2 = extract_patient_curves(data_p2, slice_idx=31, center=(73, 28), roi_size=3, roi_type="square")
    dwi_map = {1: df_p1, 2: df_p2}

    df_summary = pd.read_csv(os.path.join(THIS_DIR, "df_summary.csv"))
    full_path_dir = os.path.join(THIS_DIR, "Qupath_project", "text_data")
    exp_infer = 3
    k_r_fixed = 1.0

    rows = []
    for _, row in df_summary.iterrows():
        pat_id, he, roi_name = int(row["Patient"]), int(row["H&E"]), row["ROI"]
        Dex_19, Dex_49, k_det_b = row["Dex_19_best"], row["Dex_49_best"], row["k_det_best"]
        r3D_v = row["r3D_vivo (µm)"]

        cell_file  = f"Patient_{PATIENT_FILE_ID[pat_id]}_H&E_{he}_exp_{exp_infer}.txt"
        annot_file = f"Patient_{PATIENT_FILE_ID[pat_id]}_H&E_{he}_annot.txt"
        df_cells = pd.read_csv(os.path.join(full_path_dir, cell_file), sep="\t", engine="python")
        df_annot = pd.read_csv(os.path.join(full_path_dir, annot_file), sep="\t", engine="python")
        df_roi = df_cells[df_cells["Parent"] == roi_name]

        max_cal, min_cal = df_roi["Cell: Max caliper"].to_numpy(), df_roi["Cell: Min caliper"].to_numpy()
        mean_max, mean_min = np.mean(max_cal), np.mean(min_cal)
        std_max, std_min = np.std(max_cal, ddof=1), np.std(min_cal, ddof=1)
        r2D_hist  = np.sqrt(mean_max * mean_min / 4)
        std_r2D_h = 0.25 * np.sqrt((mean_max / mean_min) * std_min**2 + (mean_min / mean_max) * std_max**2)
        std_r3D_v = 1.27 * std_r2D_h / k_r_fixed

        area_vals = df_annot[df_annot["Name"] == roi_name]["Area µm^2"].to_numpy()
        roi_area = area_vals[0]
        slice_width_um = 4
        r2D_vivo = r2D_hist / k_r_fixed
        N_v_vivo = len(df_roi) / ((slice_width_um + 2 * r2D_vivo) * roi_area)
        f_vivo = N_v_vivo * (4 / 3) * np.pi * r3D_v**3
        f_eff = f_vivo * k_det_b

        for TD, Dex_b in [(19, Dex_19), (49, Dex_49)]:
            bvals_curve, sig_curve = get_signal_curve_lut_p(f_eff, Dex_b, r3D_v, std_r3D_v, TD, tri, signals_lut, params_lut)
            log_sig = np.log(np.clip(sig_curve, 1e-10, None))

            td_str = f"{TD}ms"
            df_td = (dwi_map[pat_id][dwi_map[pat_id]["TD"] == td_str].copy()
                        .assign(bval_um2=lambda d: d["b_value"] / 1000)
                        .query("bval_um2 > 0 and bval_um2 <= 7.5")
                        .sort_values("bval_um2"))
            bvals_um2 = df_td["bval_um2"].to_numpy()
            S_dwi = df_td["signal"].to_numpy()
            S_sim = np.exp(np.interp(bvals_um2, bvals_curve, log_sig))

            delta     = S_sim - S_dwi
            rel_delta = delta / S_dwi

            for b_i, s_sim_i, s_dwi_i, d_i, rd_i in zip(bvals_um2, S_sim, S_dwi, delta, rel_delta):
                rows.append({
                    "Patient": pat_id, "H&E": he, "ROI": roi_name, "TD": TD,
                    "b": round(b_i, 3), "S_sim": s_sim_i, "S_DWI": s_dwi_i,
                    "delta": d_i, "rel_delta": rd_i,
                })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RESULTS_DIR, "model_error_profile_raw.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved raw residuals -> {out_csv}  ({len(df)} rows)\n")

    # ── Bin by b-value and compare absolute vs relative error dispersion ──
    bins = sorted(df["b"].unique())
    print(f"{'b (ms/um2)':>10} | {'n':>3} | {'mean|delta|':>12} {'std(delta)':>11} | "
          f"{'mean|rel|':>10} {'std(rel)':>9} | {'mean S_DWI':>10}")
    print("-" * 90)
    agg_rows = []
    for b in bins:
        sub = df[df["b"] == b]
        mean_abs_delta = sub["delta"].abs().mean()
        std_delta      = sub["delta"].std()
        mean_abs_rel   = sub["rel_delta"].abs().mean()
        std_rel        = sub["rel_delta"].std()
        mean_S         = sub["S_DWI"].mean()
        print(f"{b:>10.3f} | {len(sub):>3} | {mean_abs_delta:>12.5f} {std_delta:>11.5f} | "
              f"{mean_abs_rel:>10.3f} {std_rel:>9.3f} | {mean_S:>10.4f}")
        agg_rows.append(dict(b=b, n=len(sub), mean_abs_delta=mean_abs_delta,
                              std_delta=std_delta, mean_abs_rel=mean_abs_rel,
                              std_rel=std_rel, mean_S_DWI=mean_S))

    df_agg = pd.DataFrame(agg_rows)
    out_agg = os.path.join(RESULTS_DIR, "model_error_profile.csv")
    df_agg.to_csv(out_agg, index=False, float_format="%.5f")
    print(f"\nSaved aggregated profile -> {out_agg}")

    # Coefficient of variation across b-bins: whichever is smaller/flatter is
    # the more stable ("more constant") description of the error.
    cv_abs = df_agg["mean_abs_delta"].std() / df_agg["mean_abs_delta"].mean()
    cv_rel = df_agg["mean_abs_rel"].std() / df_agg["mean_abs_rel"].mean()
    print(f"\nCoefficient of variation across b-bins:")
    print(f"  mean|delta|      (absolute error): CV = {cv_abs:.3f}")
    print(f"  mean|rel_delta|  (relative error): CV = {cv_rel:.3f}")
    print(f"  -> {'ABSOLUTE' if cv_abs < cv_rel else 'RELATIVE'} error is flatter across b-values "
          f"(lower coefficient of variation) -> use that form for the LUT2 interpolation.")


if __name__ == "__main__":
    main()
