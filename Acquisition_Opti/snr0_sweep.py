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

Sorties :
  results/snr0_sweep.csv
  Figures/snr_sensitivity/fig_snr0_protocols.png   (supplément S6 : b* et TD* selon SNR0)

Usage:
    python snr0_sweep.py
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

from hardware import feasibility_mask
from opt_engine import T2_MS, SNR0
from gmax_analysis import RES, LABEL, CNR_MIN, CMAP_WARM as CMAP, FIG_W, INK, MUTED   # style des figures (16 cm, serif 9 pt)
from standard_protocol import optimum, GMAX, B_STD

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(THIS_DIR, "results", "snr0_sweep.csv")
FIG_DIR = os.path.join(THIS_DIR, "Figures", "snr_sensitivity")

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
    fig_snr0_protocols(df, list(ref.index), bval)
    print(f"-> {OUT_CSV}\n-> {FIG_DIR}")


def fig_snr0_protocols(df, keys, bval):
    """S6 : protocole optimal (b*, plage de TD*) de chaque paire selon SNR0, au niveau 2,
    80 mT/m, T2 = 100 ms ; dernière colonne : niveau 1 (sans bruit ni T2). Couleur = b* ;
    texte = b* et plage de TD* ; gris clair = paire non séparable (CNR* < 1)."""
    os.makedirs(FIG_DIR, exist_ok=True)
    ref = df[df.SNR0 == SNR0].set_index("key")
    # paires séparables à SNR0 = 40 d'abord, puis par CNR* décroissant
    keys = sorted(keys, key=lambda k: (ref.loc[k, "CNR_star"] < CNR_MIN, -ref.loc[k, "CNR_star"]))
    b_levels = np.unique(bval[bval > 0])
    mids = (b_levels[1:] + b_levels[:-1]) / 2                 # une case de couleur par b de la grille
    edges = np.concatenate([[b_levels[0] - (mids[0] - b_levels[0])], mids,
                            [b_levels[-1] + (b_levels[-1] - mids[-1])]])
    norm = BoundaryNorm(edges, CMAP.N)
    short = lambda p: p.replace("Treatment-related changes", "TRC")   # abréviation du Tableau 4
    fig, ax = plt.subplots(figsize=(FIG_W, 0.78 * FIG_W), constrained_layout=True)
    for i, k in enumerate(keys):
        g = df[df.key == k].set_index("SNR0")
        for j, snr0 in enumerate(SNR0_LIST):
            r = g.loc[snr0]
            sep = r.CNR_star >= CNR_MIN
            color = CMAP(norm(r.b_star)) if sep else "#e4e3df"
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", lw=1.5))
            dark = sep and norm(r.b_star) > CMAP.N * 0.55
            ax.text(j + 0.5, i + 0.5, f"{r.b_star:g}\n{r.TD_range.replace('-', '–')}", ha="center",
                    va="center", fontsize=8, linespacing=1.1,
                    color="white" if dark else (INK if sep else MUTED))
    ax.set_xlim(0, len(SNR0_LIST))
    ax.set_ylim(len(keys), 0)
    ax.set_xticks(np.arange(len(SNR0_LIST)) + 0.5,
                  [("40 (ref.)" if s == SNR0 else ("∞ (Level 1)" if np.isinf(s) else f"{s:g}"))
                   for s in SNR0_LIST])
    ax.xaxis.tick_top()
    ax.set_xlabel("SNR₀")
    ax.xaxis.set_label_position("top")
    ax.set_yticks(np.arange(len(keys)) + 0.5, [short(ref.loc[k, "pair"]) for k in keys])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, ticks=b_levels, spacing="uniform")
    cb.ax.set_yticklabels([f"{b:g}" for b in b_levels])
    cb.set_label("b* (ms/µm²)")
    cb.outline.set_visible(False)
    fig.savefig(os.path.join(FIG_DIR, "fig_snr0_protocols.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
