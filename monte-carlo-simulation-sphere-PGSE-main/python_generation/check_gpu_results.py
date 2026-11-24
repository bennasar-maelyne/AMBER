"""
Etape 1 du retour GPU (nov. 2026) : controle des sorties RMS renvoyees par le
chercheur, AVANT toute construction de LUT. Lecture seule : n'ecrit qu'un
rapport texte (et un CSV de mesures) dans le dossier --out.

Controles, pour chaque campagne (validation, necrosis_fix) :
  1. completude : un sig_diffusion.txt par sphere de geometrie, longueur
     n_bvec * n_bval * n_TD lue dans les fichiers de gradient ;
  2. parametres : sim_para.txt (sortie) == simParamInput.txt (entree) ;
  3. signaux : pas de NaN/inf, b0 == NPar, nombre de valeurs negatives ;
  4. geometrie : f, rmean, cv MESURES (comme build_lut_V5.py) contre les bornes
     annoncees dans le Tableau 1 ;
  5. necrosis_fix seulement : comparaison aux anciens signaux (CSV du 2026-10-04,
     memes numeros de sphere). Les spheres a f_alive = 0 ne sont pas touchees par
     le defaut cellType/kappa : leur ecart doit rester au niveau du bruit MC
     (+ variabilite d'empaquetage si la geometrie a change). Les spheres mixtes
     (0 < f_alive < 1) sont celles que la correction doit modifier.

Usage:
    python check_gpu_results.py --out DOSSIER
"""

import argparse
import os

import numpy as np
import pandas as pd

GEOM_ROOT = r"C:\Users\maely\AMBER_geometries\AMBER_maelyne"
RES_ROOT = r"C:\Users\maely\AMBER_geometries\results_maelyne-nov2026"
OLD_GEOM = os.path.join(GEOM_ROOT, "lognorm_population_V5_optimisation")
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OLD_CSV_DIR = os.path.join(os.path.dirname(THIS_DIR), "data", "AMBER-opti-10-26")
OLD_CSVS = ["necrosis_LUT2_main_2026-10-04.csv",
            "necrosis_LUT2_sensitivity_kappa_alive_2026-10-04.csv",
            "necrosis_LUT2_sensitivity_kappa_alive_phenotype_2026-10-04.csv",
            "necrosis_LUT2_sensitivity_swelling_factor_2026-10-04.csv"]
CAMPAIGNS = {"validation": "lognorm_population_V5_validation",
             "necrosis_fix": "lognorm_population_V5_optimisation_necrosisfix"}
NPAR = 1e5
SIGMA_MC = np.sqrt(0.5 / NPAR)          # plancher MC par signal en S/S0


def txt(path):
    return np.loadtxt(path, ndmin=1)


def sequence(simdir):
    """(b en s/mm2, TD, n_bvec) depuis les fichiers de gradient (cf. lut_extraction_necrosis.m)."""
    bstab = txt(os.path.join(simdir, "gradient_bvalstab.txt"))
    _, first = np.unique(bstab, return_index=True)   # b croissants, n_bvec entrees chacun
    n_bvec = int(np.sort(first)[1] - np.sort(first)[0])
    TD = txt(os.path.join(simdir, "TD_array.txt"))
    return np.unique(bstab), TD, n_bvec


def geometry(simdir):
    r = txt(os.path.join(simdir, "phantom_rCir.txt"))
    res = float(txt(os.path.join(simdir, "phantom_res.txt"))[0])
    ct = txt(os.path.join(simdir, "phantom_cellType.txt"))
    pop = txt(os.path.join(simdir, "population_para.txt"))
    sw = float(pop[7]) if len(pop) > 7 else 1.0
    r0 = np.where(ct == 1, r / sw, r)
    rmean = r0.mean() * res
    rsd = r0.std(ddof=1) * res
    return dict(f_meas=float(np.sum(4 / 3 * np.pi * r ** 3)), rmean_meas=rmean,
                cv_meas=rsd / rmean, f_alive_meas=float(np.mean(ct == 0)),
                f_req=float(pop[3]), rmean_req=float(pop[0]), cv_req=float(pop[1] / pop[0]),
                f_alive_req=float(pop[6]) if len(pop) > 6 else 1.0, r_hash=hash(r.tobytes()))


def check_campaign(name, label, log):
    gdir, rdir = os.path.join(GEOM_ROOT, label), os.path.join(RES_ROOT, label)
    spheres = sorted(d for d in os.listdir(gdir) if d.startswith("sphere_"))
    b, TD, n_bvec = sequence(os.path.join(gdir, spheres[0]))
    n_sig = n_bvec * len(b) * len(TD)
    log(f"\n=== {name} : {label}")
    log(f"  sequence : {len(b)} b (dont b0) x {len(TD)} TD {TD.astype(int).tolist()} x {n_bvec} directions"
        f" = {n_sig} signaux par sphere")
    rows, problems = [], {"sig manquant": [], "longueur": [], "param diff": [], "non fini": [], "b0 != NPar": []}
    sig_all = {}
    for s in spheres:
        f_sig = os.path.join(rdir, s, "sig_diffusion.txt")
        if not os.path.exists(f_sig):
            problems["sig manquant"].append(s)
            continue
        sig = txt(f_sig)
        if sig.size != n_sig:
            problems["longueur"].append(s)
            continue
        p_in = txt(os.path.join(gdir, s, "simParamInput.txt"))
        p_out = txt(os.path.join(rdir, s, "sim_para.txt"))
        # memes 9 premiers champs (dt, TN, NPar, Din, Dex, kappa_alive, kappa_dead, f_alive, pinit) ;
        # le 10e est la resolution (ecrite par RMS) dans la sortie, autre chose dans l'entree.
        if not np.allclose(p_in[:9], p_out[:9], rtol=1e-5):
            problems["param diff"].append(s)
        if not np.isfinite(sig).all():
            problems["non fini"].append(s)
        # ordre MATLAB [n_bvec, n_bval, n_TD] colonne-majeur -> numpy (TD, b, bvec)
        S = sig.reshape(len(TD), len(b), n_bvec)
        if not np.allclose(S[:, 0, :], NPAR):
            problems["b0 != NPar"].append(s)
        Sn = S.mean(axis=2) / NPAR                       # moyenne directions, S/S0 (TD, b)
        sig_all[s] = Sn
        g = geometry(os.path.join(gdir, s))
        g.update(sphere=s, Dex=float(p_in[4]), kappa_dead=float(p_in[6]),
                 n_neg=int((S < 0).sum()), neg_any=bool((Sn < 0).any()),
                 min_SS0=float(Sn.min()))
        rows.append(g)
    df = pd.DataFrame(rows)
    log(f"  spheres de geometrie : {len(spheres)} ; avec signal complet : {len(df)}")
    for k, v in problems.items():
        log(f"  {'OK   ' if not v else 'ECHEC'} {k}" + (f" : {len(v)} ({', '.join(v[:5])}...)" if v else ""))
    log(f"  valeurs negatives (par direction) : {int(df.n_neg.sum())} sur {len(df) * n_sig} ;"
        f" spheres a moyenne negative (retirees a la construction) : {int(df.neg_any.sum())}")
    if df.neg_any.any():
        d = df[df.neg_any]
        log(f"    -> f_meas <= {d.f_meas.max():.3f}, Dex >= {d.Dex.min():.2f}, "
            f"min S/S0 = {d.min_SS0.min():.4f} (plancher MC {SIGMA_MC:.4f})")
    log("  geometrie mesuree (min - max) [demande min - max] :")
    for q, lab in (("f", "f"), ("rmean", "rmean (um)"), ("cv", "cv"), ("f_alive", "f_alive")):
        m, r = df[f"{q}_meas"], df[f"{q}_req"]
        rel = ((m - r).abs() / r.abs().clip(lower=1e-9))
        log(f"    {lab:10s} {m.min():.3f} - {m.max():.3f}   [{r.min():.3f} - {r.max():.3f}]"
            f"   ecart relatif med {100 * rel.median():.1f} %  p90 {100 * rel.quantile(.9):.1f} %")
    return df, sig_all, b, TD


def compare_old(df, sig_new, b, TD, log):
    """necrosis_fix contre les signaux CSV d'octobre, memes numeros de sphere."""
    old = pd.concat([pd.read_csv(os.path.join(OLD_CSV_DIR, f)) for f in OLD_CSVS]).set_index("sphere_id")
    cols = [f"sig_b{int(round(bb))}_TD{int(t)}" for t in TD for bb in b]
    log("\n=== necrosis_fix contre les signaux d'octobre (moyenne directions, S/S0)")
    out = []
    for _, r in df.iterrows():
        s = r.sphere
        if s not in old.index:
            continue
        So = old.loc[s, cols].to_numpy(float).reshape(len(TD), len(b)) / NPAR
        Sn = sig_new[s]
        same_geom = None
        og = os.path.join(OLD_GEOM, s, "phantom_rCir.txt")
        if os.path.exists(og):
            same_geom = hash(txt(og).tobytes()) == r.r_hash
        d = np.abs(Sn - So)[:, 1:]
        out.append(dict(sphere=s, f_alive=r.f_alive_meas, same_geom=same_geom,
                        dmax=d.max(), dmed=np.median(d)))
    c = pd.DataFrame(out)
    log(f"  spheres comparees : {len(c)} / {len(df)}")
    if c.same_geom.notna().any():
        log(f"  geometrie identique a l'ancienne (rayons a l'octet) : "
            f"{int(c.same_geom.sum())} / {int(c.same_geom.notna().sum())}")
    for lab, m in (("f_alive = 0 (non touchees par le defaut)", c.f_alive <= 1e-6),
                   ("0 < f_alive < 1 (corrigees)", c.f_alive > 1e-6)):
        g = c[m]
        if len(g):
            log(f"  {lab:42s} n={len(g):4d}  |dS| max par sphere : med {g.dmax.median():.4f}"
                f"  p95 {g.dmax.quantile(.95):.4f}  max {g.dmax.max():.4f}"
                f"   (plancher MC par direction {SIGMA_MC:.4f})")
    return c


def main(out):
    os.makedirs(out, exist_ok=True)
    lines = []

    def log(s):
        print(s)
        lines.append(s)

    res = {}
    for name, label in CAMPAIGNS.items():
        res[name] = check_campaign(name, label, log)
        res[name][0].drop(columns="r_hash").to_csv(os.path.join(out, f"check_{name}.csv"), index=False)
    df, sig, b, TD = res["necrosis_fix"]
    c = compare_old(df, sig, b, TD, log)
    c.to_csv(os.path.join(out, "check_necrosis_fix_vs_old.csv"), index=False)
    with open(os.path.join(out, "check_gpu_results_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    main(ap.parse_args().out)
