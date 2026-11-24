"""
Sensibilite des resultats du niveau 2 au SNR0 (R3 du plan).

SNR0 = 40 est mesure sur les cartes de SNR des DWI de validation (25e percentile,
masque tumeur ; opt_engine). Un 3 T clinique ne differe du Connectom, a TE egal,
que par l'antenne et la taille des voxels (la perte liee au Gmax passe deja par
le TE : masque de faisabilite + penalite T2). On balaie SNR0 = 20, 30, 40, 60, plus
le niveau 1 (sans bruit) comme limite, a T2 = 100 ms et Gmax = 80 mT/m.

Pour chaque paire : protocole optimal (b*, plage de TD*), CNR* et gain sur le
protocole standard (BTIP : b = 1 ms/um^2, TD minimal faisable), memes definitions
que standard_protocol.py.

Sortie :
  results/snr0_sweep.csv

Usage:
    python snr0_sweep.py
"""

import os

import numpy as np
import pandas as pd

from hardware import feasibility_mask
from opt_engine import T2_MS, SNR0
from gmax_analysis import RES, LABEL, CNR_MIN
from standard_protocol import optimum, GMAX, B_STD

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(THIS_DIR, "results", "snr0_sweep.csv")

SNR0_LIST = (20.0, 30.0, 40.0, 60.0, np.inf)     # inf = niveau 1 (sans bruit)


def cnr_map(sA, sB, TD, snr0):
    """Carte de CNR [TD, b] du niveau 2 (opt_engine) pour un SNR0 donne."""
    sn = (1.0 / snr0) * np.exp((TD - TD[0]) / T2_MS)[:, None]
    return np.abs(sA.mean(0) - sB.mean(0)) / np.sqrt(sA.var(0) + sB.var(0) + 2 * sn ** 2)


def main():
    R = np.load(RES)
    bval, TD, delta = R["bval_use"], R["TD"], float(R["delta"][0])
    names = [str(n) for n in R["pheno_names"]]
    bi_std = int(np.where(np.isclose(bval, B_STD))[0][0])
    ti_std = int(np.where(feasibility_mask(GMAX, TD, bval, delta)[:, bi_std])[0][0])

    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            key = f"{a}_vs_{b}"
            sA, sB = R[f"{key}__sigs_A"], R[f"{key}__sigs_B"]
            for snr0 in SNR0_LIST:
                cnr = cnr_map(sA, sB, TD, snr0)
                ti, bi, td_rng = optimum(cnr, TD, bval, delta)
                rows.append(dict(pair=f"{LABEL[a]} / {LABEL[b]}", key=key, SNR0=snr0,
                                 b_star=bval[bi], TD_range=td_rng, CNR_star=cnr[ti, bi],
                                 gain=cnr[ti, bi] / cnr[ti_std, bi_std]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, float_format="%.3f")

    ref = df[df.SNR0 == SNR0].set_index("key")
    sep = ref[ref.CNR_star >= CNR_MIN].index
    print(f"T2 = {T2_MS:g} ms, {GMAX} mT/m ; standard b = {B_STD:g}, TD = {TD[ti_std]:.0f} ms ; "
          f"inf = niveau 1\n")
    for col, fmt in (("protocol", "{:>14s}"), ("CNR_star", "{:>14.2f}"), ("gain", "{:>14.2f}")):
        print(f"{col} :")
        print(f"{'':40s}" + "".join(f"{s:>14g}" for s in SNR0_LIST))
        for key in ref.index:
            g = df[df.key == key].set_index("SNR0")
            vals = ([f"b {r.b_star:g} TD {r.TD_range}" for _, r in g.iterrows()]
                    if col == "protocol" else g[col])
            mark = "" if key in sep else "  (non separable a 40)"
            print(f"{ref.loc[key, 'pair']:40s}" + "".join(fmt.format(v) for v in vals) + mark)
        print()

    print("Resume (paires separables a SNR0 = 40) :")
    for snr0 in SNR0_LIST:
        s = df[(df.SNR0 == snr0) & df.key.isin(sep)].set_index("key")
        same = sum((s.loc[k, "b_star"], s.loc[k, "TD_range"]) ==
                   (ref.loc[k, "b_star"], ref.loc[k, "TD_range"]) for k in sep)
        same_b = sum(s.loc[k, "b_star"] == ref.loc[k, "b_star"] for k in sep)
        n_sep = (df[(df.SNR0 == snr0)].CNR_star >= CNR_MIN).sum()
        print(f"  SNR0 {snr0:>4g} : protocole identique {same}/{len(sep)}, b* identique "
              f"{same_b}/{len(sep)} ; gain median {s.gain.median():.2f} (max {s.gain.max():.2f}) ; "
              f"paires separables {n_sep}/{len(ref)}")
    print(f"-> {OUT_CSV}")


if __name__ == "__main__":
    main()
