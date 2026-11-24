"""
Construit la LUT d'optimisation V5 (tache A1 du plan) a partir des CSV renvoyes
par le cluster et des geometries reellement empaquetees.

Pourquoi ce script plutot que lut_extraction_necrosis.m
------------------------------------------------------
Le chercheur a extrait les signaux avec son propre script : les CSV de
monte-carlo-simulation-sphere-PGSE-main/data/AMBER-opti-10-26/ portent les
coordonnees DEMANDEES (f, rmean, rsd, f_alive). Or la LUT doit etre indexee par
la geometrie OBTENUE -- c'est exactement le defaut qui a rendu les anciennes LUT
fausses (P1.1, Paper-revision/p1_1_findings.md). On joint donc chaque ligne de
CSV, par sphere_id, au dossier de geometrie correspondant et on y mesure :

    f       = sum(4/3 pi r^3)            (r en unites boite, cote = 1 ; toutes
                                          les cellules, mortes gonflees comprises)
    rmean   = mean(r0) * res             (res = phantom_res.txt, en um)
    rsd     = std(r0, ddof=1) * res      (meme convention que std() MATLAB)
    f_alive = fraction de cellules vivantes (phantom_cellType.txt, 0 = vivante)

ou r0 = r pour les cellules vivantes et r / swelling pour les mortes. rmean et
rsd decrivent donc la population AVANT gonflement, comme la consigne du
generateur et les bornes du catalogue : sur toutes les cellules, rmean
augmenterait de (swelling - 1) * (1 - f_alive), jusqu'a +20 % a f_alive = 0, et
ne voudrait pas dire la meme chose pour Necrosis que pour les autres phenotypes.
Mesure sur la campagne : r0 redonne le rmean demande a 1.3 % pres au p90.
Dans le bloc S (f_alive = 1), les deux definitions coincident.

Dex, kappa_dead, kappa_alive et swelling ne passent pas par le packer : on les
reprend des CSV apres avoir verifie qu'ils concordent avec simParamInput.txt /
population_para.txt.

Sorties (dans Acquisition_Opti/) :
    lookup_table_V5_optimisation.mat   bloc principal (kappa_alive = 0.01,
                                       swelling = 1.2), lu par opt_engine.py
    lookup_table_V5_sensitivity.mat    les 3 bras de sensibilite
    lut_V5_coordinates.csv             coordonnees demandees ET mesurees de
                                       chaque sphere -- seule trace de la
                                       geometrie une fois le dossier supprime
                                       (y compris les spheres retirees pour
                                       signal negatif, colonne dropped_negative)

Correctif necrose (nov. 2026)
-----------------------------
Dans la campagne d'octobre, cellType et kappa n'etaient pas alignes sur les
spheres triees (kappa_dead sur des spheres au hasard) : les 1576 spheres a
f_alive < 1 ont ete re-empaquetees (campagne necrosis_fix, memes numeros de
sphere) et re-simulees sur GPU. Par defaut, pour ces spheres, la geometrie est
lue dans --fix-geom et le signal dans les sig_diffusion.txt bruts de --fix-res
(moyenne sur les directions, en nombre de marcheurs comme les CSV) ; les autres
spheres (f_alive = 1) gardent les CSV d'octobre. --no-fix redonne l'ancienne LUT.
Les anciennes sorties sont archivees dans archive_LUT_pre_gpu_nov2026/.

Usage:
    python build_lut_V5.py [--geom DOSSIER] [--fix-geom DOSSIER --fix-res DOSSIER | --no-fix]
"""

import argparse
import os
import re

import numpy as np
import pandas as pd
import scipy.io as sio

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
CSV_DIR = os.path.join(ROOT, "monte-carlo-simulation-sphere-PGSE-main", "data",
                       "AMBER-opti-10-26")
GEOM_DEFAULT = r"C:/Users/maely/AMBER_geometries/AMBER_maelyne/lognorm_population_V5_optimisation"
FIX_GEOM_DEFAULT = r"C:/Users/maely/AMBER_geometries/AMBER_maelyne/lognorm_population_V5_optimisation_necrosisfix"
FIX_RES_DEFAULT = r"C:/Users/maely/AMBER_geometries/results_maelyne-nov2026/lognorm_population_V5_optimisation_necrosisfix"
NPAR = 1e5

ARMS = {  # bras -> (fichier CSV, valeur attendue de sensitivity_dim.txt)
    "main":                  ("necrosis_LUT2_main_2026-10-04.csv", "none"),
    "kappa_alive":           ("necrosis_LUT2_sensitivity_kappa_alive_2026-10-04.csv", "kappa_alive"),
    "kappa_alive_phenotype": ("necrosis_LUT2_sensitivity_kappa_alive_phenotype_2026-10-04.csv",
                              "kappa_alive_phenotype"),
    "swelling_factor":       ("necrosis_LUT2_sensitivity_swelling_factor_2026-10-04.csv",
                              "swelling_factor"),
}

OUT_MAIN = os.path.join(THIS_DIR, "lookup_table_V5_optimisation.mat")
OUT_SENS = os.path.join(THIS_DIR, "lookup_table_V5_sensitivity.mat")
OUT_COORDS = os.path.join(THIS_DIR, "lut_V5_coordinates.csv")


def _read_txt(path):
    return np.loadtxt(path, ndmin=1)


def _read_str(path):
    with open(path) as fh:
        return fh.read().strip()


def measure_geometry(simdir):
    """Coordonnees mesurees sur la geometrie empaquetee + parametres de simulation."""
    r = _read_txt(os.path.join(simdir, "phantom_rCir.txt"))
    res = float(_read_txt(os.path.join(simdir, "phantom_res.txt"))[0])
    cell_type = _read_txt(os.path.join(simdir, "phantom_cellType.txt"))
    sim = _read_txt(os.path.join(simdir, "simParamInput.txt"))
    pop = _read_txt(os.path.join(simdir, "population_para.txt"))
    swelling = float(pop[7])
    if len(r) == 0 or not np.isfinite(res) or r.mean() <= 0:
        raise ValueError(f"{simdir} : geometrie degeneree")
    if len(cell_type) != len(r):
        raise ValueError(f"{simdir} : {len(cell_type)} types pour {len(r)} spheres")
    r0 = np.where(cell_type == 1, r / swelling, r)       # rayons avant gonflement
    return dict(
        f_meas=float(np.sum(4 / 3 * np.pi * r ** 3)),
        rmean_meas=float(r0.mean() * res),
        rsd_meas=float(r0.std(ddof=1) * res),
        f_alive_meas=float(np.mean(cell_type == 0)),
        n_cells=len(r),
        f_achieved_file=float(_read_txt(os.path.join(simdir, "phantom_f_achieved.txt"))[0]),
        # simParamInput : dt, TN, NPar, Din, Dex, kappa_alive, kappa_dead, f_alive, ...
        Dex_sim=float(sim[4]), kappa_alive_sim=float(sim[5]), kappa_dead_sim=float(sim[6]),
        # population_para : rmean, rsd, perc, f, kappa_alive, kappa_dead, f_alive, swelling
        swelling_sim=swelling,
        is_sensitivity=_read_str(os.path.join(simdir, "is_sensitivity.txt")),
        sensitivity_dim=_read_str(os.path.join(simdir, "sensitivity_dim.txt")),
        phenotype_label_geom=_read_str(os.path.join(simdir, "phenotype_label.txt")),
    )


def read_sequence(simdir, sig_cols):
    """Grille (b, TD) lue dans les en-tetes CSV, verifiee contre les fichiers de gradient."""
    pat = re.compile(r"sig_b(\d+)_TD(\d+)$")
    pairs = [tuple(int(x) for x in pat.match(c).groups()) for c in sig_cols]
    bvals = sorted({b for b, _ in pairs})
    TDs = list(dict.fromkeys(td for _, td in pairs))     # ordre des colonnes
    expected = [f"sig_b{b}_TD{td}" for td in TDs for b in bvals]
    if list(sig_cols) != expected:
        raise ValueError("Colonnes de signal hors de l'ordre TD-majeur / b-mineur attendu")

    TD_file = _read_txt(os.path.join(simdir, "TD_array.txt"))
    DELdel = _read_txt(os.path.join(simdir, "gradient_DELdel.txt")).reshape(-1, 2)
    b_file = np.unique(_read_txt(os.path.join(simdir, "gradient_bvalstab.txt")))
    assert np.allclose(TD_file, TDs), (TD_file, TDs)
    assert np.allclose(DELdel[:, 0], TDs), DELdel
    assert np.allclose(b_file, bvals), (b_file, bvals)
    assert np.allclose(DELdel[:, 1], DELdel[0, 1])

    return dict(bval=np.array(bvals, float) / 1000.0,   # s/mm^2 -> ms/um^2
                TD=np.array(TDs, float),
                delta=np.full(len(TDs), DELdel[0, 1]),
                n_bval=len(bvals), n_del=len(TDs))


def raw_signal(resdir, simdir, n_TD, n_b):
    """sig_diffusion.txt brut -> moyenne sur les directions, ordre TD-majeur / b-mineur
    (celui des colonnes CSV), en nombre de marcheurs comme les CSV."""
    sig = _read_txt(os.path.join(resdir, "sig_diffusion.txt"))
    n_bvec = sig.size // (n_TD * n_b)
    assert n_bvec * n_TD * n_b == sig.size, resdir
    assert int(_read_txt(os.path.join(simdir, "gradient_Nbtab.txt"))[0]) == n_b * n_bvec, simdir
    # ordre MATLAB [n_bvec, n_bval, n_TD] colonne-majeur -> numpy (TD, b, bvec)
    return sig.reshape(n_TD, n_b, n_bvec).mean(axis=2).ravel()


def main(geom_dir, fix_geom=None, fix_res=None):
    frames = []
    for arm, (fname, _) in ARMS.items():
        df = pd.read_csv(os.path.join(CSV_DIR, fname))
        df["arm"] = arm
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if df["sphere_id"].duplicated().any():
        raise ValueError("sphere_id en double entre les CSV")
    sig_cols = [c for c in df.columns if c.startswith("sig_")]
    print(f"{len(df)} lignes CSV ({', '.join(f'{a} {n}' for a, n in df['arm'].value_counts().items())})")

    # Spheres corrigees (necrosis_fix) : geometrie et signal pris dans la nouvelle campagne
    fixed = set()
    if fix_geom:
        fixed = {d for d in os.listdir(fix_geom) if d.startswith("sphere_")}
        missing = fixed - set(df["sphere_id"])
        assert not missing, f"spheres necrosis_fix absentes des CSV : {sorted(missing)[:5]}"
    df["source"] = np.where(df["sphere_id"].isin(fixed), "gpu_nov2026_necrosisfix", "csv_oct2026")

    rows = []
    for sid in df["sphere_id"]:
        rows.append(measure_geometry(os.path.join(fix_geom if sid in fixed else geom_dir, sid)))
    df = pd.concat([df, pd.DataFrame(rows)], axis=1)
    seq = read_sequence(os.path.join(geom_dir, df["sphere_id"].iloc[0]), sig_cols)
    if fixed:
        seq_fix = read_sequence(os.path.join(fix_geom, sorted(fixed)[0]), sig_cols)
        assert all(np.allclose(seq[k], seq_fix[k]) for k in ("bval", "TD", "delta")), "sequences differentes"
        m_fix = df["sphere_id"].isin(fixed).to_numpy()
        df.loc[m_fix, sig_cols] = np.stack([
            raw_signal(os.path.join(fix_res, sid), os.path.join(fix_geom, sid), seq["n_del"], seq["n_bval"])
            for sid in df.loc[m_fix, "sphere_id"]])
        print(f"Spheres necrosis_fix remplacees : {m_fix.sum()} "
              f"({', '.join(f'{a} {n}' for a, n in df.loc[m_fix, 'arm'].value_counts().items())})")
        assert (df.loc[m_fix, "f_alive_meas"] < 1).all(), "sphere corrigee a f_alive = 1"
        assert (df.loc[~m_fix, "f_alive_meas"] >= 1 - 1e-9).all(), "sphere a f_alive < 1 non corrigee"

    # ── Controles de jointure ─────────────────────────────────────────────
    expected_dim = df["arm"].map({a: d for a, (_, d) in ARMS.items()})
    checks = {
        "Dex CSV = simParamInput": np.isclose(df["Dex_um2_per_ms"], df["Dex_sim"], rtol=1e-4),
        "kappa_dead CSV = simParamInput": np.isclose(df["kappa_dead"], df["kappa_dead_sim"], rtol=1e-4),
        "kappa_alive CSV = simParamInput": np.isclose(df["kappa_alive"], df["kappa_alive_sim"], rtol=1e-4),
        "swelling CSV = population_para": np.isclose(df["swelling_factor"], df["swelling_sim"], rtol=1e-4),
        "bras = sensitivity_dim.txt": df["sensitivity_dim"] == expected_dim,
        "is_sensitivity coherent": df["is_sensitivity"] == np.where(df["arm"] == "main", "0", "1"),
        "phenotype CSV = geometrie": df["phenotype_label"].fillna("NA").astype(str) == df["phenotype_label_geom"],
        "f mesure = phantom_f_achieved": np.isclose(df["f_meas"], df["f_achieved_file"], atol=2e-6),
        "b0 = NPar": np.isclose(df[[f"sig_b0_TD{int(t)}" for t in seq["TD"]]], 1e5).all(axis=1),
    }
    print("\nControles de jointure CSV <-> geometrie :")
    bad = False
    for name, ok in checks.items():
        n_bad = int((~np.asarray(ok)).sum())
        print(f"  {'OK ' if n_bad == 0 else 'ECHEC'} {name}" + (f"  ({n_bad} spheres)" if n_bad else ""))
        bad |= n_bad > 0
    if bad:
        raise SystemExit("Jointure incoherente -- rien n'est ecrit.")

    # ── Ecart demande / mesure ────────────────────────────────────────────
    print("\nEcart demande -> mesure :")
    for col, meas in [("f", "f_meas"), ("rmean_um", "rmean_meas"),
                      ("rsd_um", "rsd_meas"), ("f_alive", "f_alive_meas")]:
        for arm_sel, lab in [(df["arm"] == "main", "main"), (df["arm"] != "main", "sens")]:
            d = (df.loc[arm_sel, meas] - df.loc[arm_sel, col]).abs()
            rel = d / df.loc[arm_sel, col].abs().clip(lower=1e-12)
            print(f"  {col:9s} [{lab}] |abs| med {d.median():.4g}  max {d.max():.4g}"
                  f"   |rel| med {100 * rel.median():.2f} %  p90 {100 * rel.quantile(.9):.1f} %")

    # ── Assemblage ────────────────────────────────────────────────────────
    params = df[["f_meas", "Dex_um2_per_ms", "rmean_meas", "rsd_meas",
                 "kappa_dead", "f_alive_meas"]].to_numpy(float)
    # (N, n_TD, n_b, 1) : les CSV sont deja moyennes sur les directions.
    sig = df[sig_cols].to_numpy(float).reshape(len(df), seq["n_del"], seq["n_bval"], 1)

    # Spheres a signal negatif : retirees, pas plafonnees a 0. Elles sont toutes
    # a f <= 0.034, Dex >= 2.1, b >= 2.5 ms/um^2, ou le vrai signal (~1e-4) est
    # sous le plancher MC (~0.002) : on ne sait pas ce qu'il vaut, et 0 serait
    # une valeur inventee. Delaunay ayant besoin du vecteur complet, c'est la
    # sphere entiere qui sort. Trace : colonne dropped_negative du CSV.
    neg = (sig < 0).any(axis=(1, 2, 3))
    df["dropped_negative"] = neg
    print(f"\nSpheres a signal negatif retirees : {neg.sum()} "
          f"(main {int((neg & (df['arm'] == 'main')).sum())}, "
          f"sensibilite {int((neg & (df['arm'] != 'main')).sum())}), "
          f"{int((sig < 0).sum())} valeurs")

    m = ((df["arm"] == "main") & ~neg).to_numpy()
    ka, sw = df.loc[m, "kappa_alive"].unique(), df.loc[m, "swelling_factor"].unique()
    assert len(ka) == 1 and len(sw) == 1, (ka, sw)

    params_note = "[f, Dex, rmean, rsd, kappa_dead, f_alive] -- f, rmean, rsd, f_alive MESURES sur la geometrie"
    source_note = ("CSV oct. 2026 + spheres f_alive < 1 re-simulees (GPU nov. 2026, necrosis_fix)"
                   if fixed else "CSV oct. 2026 (avant correctif necrose)")
    sio.savemat(OUT_MAIN, {
        "source": source_note,
        "params": params[m], "signals_4D": sig[m],
        "sphere_id": df.loc[m, "sphere_id"].to_numpy(object),
        "params_nominal": df.loc[m, ["f", "Dex_um2_per_ms", "rmean_um", "rsd_um",
                                     "kappa_dead", "f_alive"]].to_numpy(float),
        "params_columns": params_note,
        "sequence": dict(seq, n_bvec=1, kappa_alive_fixed=float(ka[0]),
                         swelling_factor_fixed=float(sw[0])),
    }, do_compression=True)

    s = ((df["arm"] != "main") & ~neg).to_numpy()
    sio.savemat(OUT_SENS, {
        "source": source_note,
        "params": params[s], "signals_4D": sig[s],
        "sphere_id": df.loc[s, "sphere_id"].to_numpy(object),
        "kappa_alive": df.loc[s, "kappa_alive"].to_numpy(float),
        "swelling_factor": df.loc[s, "swelling_factor"].to_numpy(float),
        "sens_dim": df.loc[s, "arm"].to_numpy(object),
        "sens_phenotype": df.loc[s, "phenotype_label_geom"].to_numpy(object),
        "params_columns": params_note,
        "sequence": dict(seq, n_bvec=1),
    }, do_compression=True)

    coord_cols = ["sphere_id", "arm", "phenotype_label_geom", "Dex_um2_per_ms",
                  "kappa_dead", "kappa_alive", "swelling_factor",
                  "f", "f_meas", "rmean_um", "rmean_meas", "rsd_um", "rsd_meas",
                  "f_alive", "f_alive_meas", "n_cells", "dropped_negative", "source"]
    df[coord_cols].rename(columns={"f": "f_nom", "rmean_um": "rmean_nom",
                                   "rsd_um": "rsd_nom", "f_alive": "f_alive_nom",
                                   "phenotype_label_geom": "phenotype_label"}
                          ).to_csv(OUT_COORDS, index=False, float_format="%.6g")

    print(f"\nEcrit : {os.path.relpath(OUT_MAIN, ROOT)}  params {params[m].shape}, signals {sig[m].shape}")
    print(f"        kappa_alive = {ka[0]}, swelling = {sw[0]}")
    print(f"Ecrit : {os.path.relpath(OUT_SENS, ROOT)}  params {params[s].shape}")
    print(f"Ecrit : {os.path.relpath(OUT_COORDS, ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", default=GEOM_DEFAULT)
    ap.add_argument("--fix-geom", default=FIX_GEOM_DEFAULT)
    ap.add_argument("--fix-res", default=FIX_RES_DEFAULT)
    ap.add_argument("--no-fix", action="store_true", help="ancienne LUT, sans le correctif necrose")
    a = ap.parse_args()
    main(a.geom, None if a.no_fix else a.fix_geom, None if a.no_fix else a.fix_res)
