"""
Construit la LUT de validation (LUT1) a partir des sorties RMS brutes renvoyees
par le GPU (campagne `validation`, nov. 2026, 1040 spheres) et des geometries
reellement empaquetees.

Format : celui que lisent Average_signal.py, validation.py, etc. (h5py) --
    params      (4, N)                 [f, Dex, rmean, rsd] ; f, rmean, rsd MESURES
    signals_4D  (n_bvec, n_bval, n_TD, N)   S/S0 par direction, sans b = 0
    sequence/   bval (1, n_bval) ms/um2, TD (1, n_TD), delta, bvecs (3, n_bvec), ...
(dimensions HDF5 dans l'ordre inverse de numpy, comme l'ancien .mat v7.3).

Coordonnees mesurees (meme convention que Acquisition_Opti/build_lut_V5.py) :
    f = sum(4/3 pi r^3) (boite de cote 1), rmean = mean(r) * res,
    rsd = std(r, ddof=1) * res. Bloc sans necrose : pas de correction de gonflement.

Spheres retirees : toute sphere dont le signal moyenne sur les directions est
negatif a au moins un (b, TD) -- signal vrai sous le plancher MC, valeur
inconnue ; la sphere entiere sort car Delaunay a besoin du vecteur complet.
Choix de Maelyne (2026-11-23) : on garde les 13 b-values du protocole clinique
(Tableau 1), donc on retire toutes ces spheres (120 sur 1040).

Sorties (dans Validation_histo/) :
    lookup_table_val.mat        la LUT (l'ancienne est archivee dans
                                archive_LUT_pre_gpu_nov2026/)
    lut_val_coordinates.csv     coordonnees demandees et mesurees de chaque
                                sphere, colonne dropped_negative

Usage:
    python build_lut_val.py
"""

import os

import h5py
import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
GEOM = r"C:\Users\maely\AMBER_geometries\AMBER_maelyne\lognorm_population_V5_validation"
RES = r"C:\Users\maely\AMBER_geometries\results_maelyne-nov2026\lognorm_population_V5_validation"
OUT_MAT = os.path.join(THIS_DIR, "lookup_table_val.mat")
OUT_CSV = os.path.join(THIS_DIR, "lut_val_coordinates.csv")
NPAR = 1e5


def txt(path):
    return np.loadtxt(path, ndmin=1)


def read_sequence(simdir):
    """b (s/mm2), TD, delta, bvecs depuis les fichiers de gradient (cf. lut_extraction_necrosis.m)."""
    bstab = txt(os.path.join(simdir, "gradient_bvalstab.txt"))
    _, first = np.unique(bstab, return_index=True)
    n_bvec = int(np.sort(first)[1] - np.sort(first)[0])
    btab = txt(os.path.join(simdir, "gradient_btab.txt")).reshape(-1, 4)   # (b, gx, gy, gz)
    bvecs = btab[:n_bvec, 1:]
    DELdel = txt(os.path.join(simdir, "gradient_DELdel.txt")).reshape(-1, 2)
    TD = txt(os.path.join(simdir, "TD_array.txt"))
    assert np.allclose(DELdel[:, 0], TD), (DELdel, TD)
    return np.unique(bstab), TD, DELdel[:, 1], bvecs, n_bvec


def measure(simdir):
    r = txt(os.path.join(simdir, "phantom_rCir.txt"))
    res = float(txt(os.path.join(simdir, "phantom_res.txt"))[0])
    ct = txt(os.path.join(simdir, "phantom_cellType.txt"))
    pop = txt(os.path.join(simdir, "population_para.txt"))
    sim = txt(os.path.join(simdir, "simParamInput.txt"))
    assert (ct == 0).all(), f"{simdir} : cellules mortes dans la LUT de validation"
    f = float(np.sum(4 / 3 * np.pi * r ** 3))
    f_file = float(txt(os.path.join(simdir, "phantom_f_achieved.txt"))[0])
    assert abs(f - f_file) < 2e-6, (simdir, f, f_file)
    return dict(f_nom=pop[3], f_meas=f, Dex=float(sim[4]),
                rmean_nom=pop[0], rmean_meas=r.mean() * res,
                rsd_nom=pop[1], rsd_meas=r.std(ddof=1) * res, n_cells=len(r))


def main():
    spheres = sorted(d for d in os.listdir(GEOM) if d.startswith("sphere_"))
    b_all, TD, delta, bvecs, n_bvec = read_sequence(os.path.join(GEOM, spheres[0]))
    keep_b = b_all > 0
    rows, sigs = [], []
    for s in spheres:
        seq_s = read_sequence(os.path.join(GEOM, s))
        assert np.allclose(seq_s[0], b_all) and np.allclose(seq_s[1], TD) and np.allclose(seq_s[3], bvecs), s
        raw = txt(os.path.join(RES, s, "sig_diffusion.txt"))
        S = raw.reshape(len(TD), len(b_all), n_bvec)          # MATLAB [bvec, b, TD] colonne-majeur
        assert np.allclose(S[:, 0, :], NPAR), s
        sigs.append(S[:, keep_b, :] / NPAR)                    # (TD, b, bvec), S/S0
        row = measure(os.path.join(GEOM, s))
        row["sphere_id"] = s
        rows.append(row)
    df = pd.DataFrame(rows)
    sig = np.stack(sigs)                                       # (N, TD, b, bvec)
    neg = (sig.mean(axis=3) < 0).any(axis=(1, 2))
    df["dropped_negative"] = neg
    kept = ~neg
    print(f"{len(df)} spheres, {neg.sum()} retirees (signal moyen negatif), {kept.sum()} gardees")

    params = df[["f_meas", "Dex", "rmean_meas", "rsd_meas"]].to_numpy(float)
    params_nom = df[["f_nom", "Dex", "rmean_nom", "rsd_nom"]].to_numpy(float)
    bval = b_all[keep_b] / 1000.0                              # s/mm2 -> ms/um2
    with h5py.File(OUT_MAT, "w") as f:
        # numpy (N, 4) -> HDF5 (4, N) ; (N, TD, b, bvec) -> (bvec, b, TD, N)
        f["params"] = params[kept].T
        f["params_nominal"] = params_nom[kept].T
        f["signals_4D"] = np.transpose(sig[kept], (3, 2, 1, 0))
        f["sphere_id"] = np.array(df.loc[kept, "sphere_id"], dtype="S11")
        g = f.create_group("sequence")
        g["bval"] = bval[None, :]
        g["TD"] = TD[None, :]
        g["delta"] = delta[None, :]
        g["bvecs"] = bvecs.T
        g["n_bval"] = np.array([[len(bval)]], float)
        g["n_del"] = np.array([[len(TD)]], float)
        g["n_bvec"] = np.array([[n_bvec]], float)
        f.attrs["params_columns"] = "[f, Dex, rmean, rsd] -- f, rmean, rsd MESURES sur la geometrie"
        f.attrs["source"] = ("RMS GPU nov. 2026, campagne validation (1040 spheres, "
                             "python_generation/generate_geometries.py) ; build_lut_val.py")
        f.attrs["dropped_negative"] = int(neg.sum())
    df.to_csv(OUT_CSV, index=False, float_format="%.6g")

    k = df[kept]
    cv = k.rsd_meas / k.rmean_meas
    print(f"Ecrit : {OUT_MAT}\n  params {params[kept].shape}, signals_4D (bvec, b, TD, N) = "
          f"{(n_bvec, len(bval), len(TD), int(kept.sum()))}")
    print(f"  b (ms/um2) : {bval.tolist()}\n  TD : {TD.tolist()}, delta : {delta.tolist()}")
    print(f"  domaine garde : f {k.f_meas.min():.3f}-{k.f_meas.max():.3f}, Dex {k.Dex.min():.2f}-{k.Dex.max():.2f},"
          f" rmean {k.rmean_meas.min():.2f}-{k.rmean_meas.max():.2f}, cv {cv.min():.3f}-{cv.max():.3f}")
    print(f"Ecrit : {OUT_CSV}")


if __name__ == "__main__":
    main()
