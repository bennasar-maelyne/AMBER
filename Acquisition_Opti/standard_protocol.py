"""
Gain de l'optimisation sur le protocole clinique standard (P3.7 / R6, Fig 4 de la v6).

Pour chaque paire de phenotypes, au niveau 2 (bruit + T2) et a Gmax = 80 mT/m
(scanners cliniques haut de gamme) :
    gain = CNR(b*, TD*) / CNR(protocole standard)
ou (b*, TD*) est l'optimum faisable et le protocole standard celui du Brain
Tumor Imaging Protocol (Ellingson et al., Neuro-Oncol 2015;17(9):1188-1198,
Tables 2-3) : b = 1000 s/mm^2 (= 1 ms/um^2) et TE minimal, c.-a-d. le TD le
plus court qui atteint b = 1 avec Gmax (Delta n'est pas regle par l'utilisateur ;
la sequence minimise TE).

Balayage de T2, comme la Fig 7 de la v5 : la penalite T2 ne frappe que les TD
longs, donc T2 = 100 ms (D0.5, scenario principal) defavorise les optimums a TD
long face au standard a TD minimal. La figure se limite a 100, 150 et 200 ms,
plage realiste du tissu tumoral solide et de l'oedeme a 3 T (gliome de haut grade
124-146 ms, ref 45) : le modele applique un seul T2 aux deux tissus de la paire,
donc 500 et 1000 ms n'ont de sens que pour des paires riches en liquide. Ces deux
valeurs restent calculees dans le CSV (supplement S12). Le CNR est
recalcule pour chaque T2 a partir des tirages LHS (meme modele qu'opt_engine ;
verifie egal aux cartes d'opt_engine a T2 = 100 ms).

Paires retenues : CNR* >= CNR_MIN a T2 = 100 ms. Les autres ne sont separees
par aucun protocole ; elles sont nommees dans la legende, pas dans la figure.

Controle : gain a T2 = 100 ms avec un TD clinique de 45 ms (delta clinique de
20-30 ms au lieu des 10 ms de la LUT, d'ou un Delta plus long qu'ici).

Incertitude : IC 95 % du gain par bootstrap des tirages LHS, les deux cases
(optimum et standard) etant evaluees sur les memes reechantillons.

Sorties :
  results/standard_protocol.csv
  Figures/standard_protocol/fig_standard_gain.png   (Fig 4 de la v6)

Usage:
    python standard_protocol.py
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hardware import feasibility_mask, apply_mask
from opt_engine import T2_MS, SNR0
from gmax_analysis import (RES, LABEL, CNR_MIN, N_BOOT, NEAR_OPT, FIG_W, INK, CMAP_WARM)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(THIS_DIR, "results", "standard_protocol.csv")
FIG_DIR = os.path.join(THIS_DIR, "Figures", "standard_protocol")
os.makedirs(FIG_DIR, exist_ok=True)

GMAX = 80
B_STD = 1.0                      # ms/um^2 = 1000 s/mm^2 (BTIP)
TD_CLINICAL = 45.0               # ms, controle
T2_LIST = (100.0, 150.0, 200.0)               # Fig 4 : plage realiste du tissu solide a 3 T
T2_ALL = T2_LIST + (500.0, 1000.0)              # CSV et S12 : bornes hautes (tissus liquides)


def sigma_noise(TD, t2):
    """Bruit du niveau 2 (opt_engine) : SNR0 au TD minimal, decroissance T2 avec TD."""
    return (1.0 / SNR0) * np.exp((TD - TD[0]) / t2)


def cnr_map(sA, sB, TD, t2):
    """Carte de CNR [TD, b] du niveau 2 pour un T2 donne."""
    sn = sigma_noise(TD, t2)[:, None]
    return np.abs(sA.mean(0) - sB.mean(0)) / np.sqrt(sA.var(0) + sB.var(0) + 2 * sn ** 2)


def optimum(cnr, TD, bval, delta):
    """(ti, bi) de l'optimum faisable et plage quasi optimale de TD*."""
    m = apply_mask(cnr, GMAX, TD, bval, delta)
    ti, bi = np.unravel_index(np.nanargmax(m), m.shape)
    near = np.where(np.nanmax(m, axis=1) >= NEAR_OPT * m[ti, bi])[0]
    rng = f"{TD[near].min():.0f}-{TD[near].max():.0f}" if len(near) > 1 else f"{TD[near][0]:.0f}"
    return ti, bi, rng


def boot_gain(sA, sB, cells, TD, t2, rng):
    """IC 95 % du rapport CNR(cells[0]) / CNR(cells[1]) sur les memes reechantillons."""
    ia = rng.integers(0, len(sA), (N_BOOT, len(sA)))
    ib = rng.integers(0, len(sB), (N_BOOT, len(sB)))
    c = []
    for ti, bi in cells:
        a, b = sA[:, ti, bi][ia], sB[:, ti, bi][ib]
        sn = sigma_noise(TD, t2)[ti]
        c.append(np.abs(a.mean(1) - b.mean(1)) / np.sqrt(a.var(1) + b.var(1) + 2 * sn ** 2))
    return np.percentile(c[0] / c[1], [2.5, 97.5])


def main():
    R = np.load(RES)
    bval, TD, delta = R["bval_use"], R["TD"], float(R["delta"][0])
    names = [str(n) for n in R["pheno_names"]]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    rng = np.random.default_rng(0)

    bi_std = int(np.where(np.isclose(bval, B_STD))[0][0])
    ti_std = int(np.where(feasibility_mask(GMAX, TD, bval, delta)[:, bi_std])[0][0])
    ti_cli = int(np.where(np.isclose(TD, TD_CLINICAL))[0][0])
    print(f"Protocole standard a {GMAX} mT/m : b = {B_STD:g} ms/um^2, TD = {TD[ti_std]:.0f} ms "
          f"(TD minimal faisable) ; SNR0 = {SNR0:g}")

    rows = []
    for a, b in pairs:
        key = f"{a}_vs_{b}"
        sA, sB = R[f"{key}__sigs_A"], R[f"{key}__sigs_B"]
        assert np.allclose(cnr_map(sA, sB, TD, T2_MS), R[f"snr__{key}__CNR"]), key
        for t2 in T2_ALL:
            cnr = cnr_map(sA, sB, TD, t2)
            ti, bi, td_rng = optimum(cnr, TD, bval, delta)
            lo, hi = boot_gain(sA, sB, [(ti, bi), (ti_std, bi_std)], TD, t2, rng)
            rows.append(dict(
                pair=f"{LABEL[a]} / {LABEL[b]}", key=key, T2=t2,
                b_star=bval[bi], TD_star=TD[ti], TD_range=td_rng,
                CNR_star=cnr[ti, bi], CNR_std=cnr[ti_std, bi_std],
                gain=cnr[ti, bi] / cnr[ti_std, bi_std], gain_lo=lo, gain_hi=hi,
                gain_TD45=cnr[ti, bi] / cnr[ti_cli, bi_std]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, float_format="%.3f")

    ref = df[df.T2 == T2_MS].set_index("key")
    sep = ref[ref.CNR_star >= CNR_MIN].sort_values("gain", ascending=False)
    W = df.pivot(index="key", columns="T2", values="gain").loc[sep.index]
    print(f"\nGain par T2 (ms), paires separables a T2 = {T2_MS:g} ms :")
    print(f"{'paire':42s}" + "".join(f"{t:>8.0f}" for t in T2_ALL) +
          f"   IC 95 % (T2 = {T2_MS:g})   TD 45 ms")
    for key, r in sep.iterrows():
        print(f"{r.pair:42s}" + "".join(f"{g:8.2f}" for g in W.loc[key]) +
              f"   [{r.gain_lo:.2f}-{r.gain_hi:.2f}]       {r.gain_TD45:.2f}")
    print("\nNon separables (CNR* max sur les T2) :")
    for key, r in ref[ref.CNR_star < CNR_MIN].iterrows():
        print(f"  {r.pair:42s} {df[df.key == key].CNR_star.max():.2f}")
    print(f"-> {OUT_CSV}")

    fig_gain(df, sep.index, TD[ti_std])


def fig_gain(df, keys, td_std):
    """Fig 4 : gain (%) par paire (lignes) et par T2 realiste (colonnes, T2_LIST).

    Meme forme que la Fig 7 de la v5 (perte a TD fixe par scenario de T2) ; la
    grandeur est ici le gain de l'optimum faisable sur le protocole standard.
    Lignes triees par gain decroissant a T2 = 100 ms (scenario principal).
    Gain seul : b* et TD* a T2 = 100 ms sont dans la matrice des paires (Fig 4),
    ceux des autres T2 dans results/standard_protocol.csv.
    """
    sub = df.set_index(["key", "T2"])
    G = np.array([[100 * (sub.loc[(k, t), "gain"] - 1) for t in T2_LIST] for k in keys])
    # Noms longs coupes apres le " / ", jamais au milieu d'un nom de phenotype
    labels = [p.replace(" / ", " /\n") if len(p) > 26 else p
              for p in (sub.loc[(k, T2_LIST[0]), "pair"] for k in keys)]
    n = len(keys)

    fig, ax = plt.subplots(figsize=(FIG_W, 0.80 * FIG_W))
    fig.subplots_adjust(left=0.30, right=0.84, top=0.98, bottom=0.09)
    vmax = G.max()
    im = ax.imshow(G, cmap=CMAP_WARM, vmin=0, vmax=vmax, aspect="auto")
    for i in range(n):
        for j in range(len(T2_LIST)):
            dark = G[i, j] > 0.55 * vmax
            ax.text(j, i, f"+{G[i, j]:.0f} %", ha="center", va="center",
                    fontweight="bold", color="white" if dark else INK)
    for k in range(n + 1):                             # liseres blancs entre les cases
        ax.axhline(k - .5, color="white", lw=2)
    for k in range(len(T2_LIST) + 1):
        ax.axvline(k - .5, color="white", lw=2)
    ax.set_xticks(range(len(T2_LIST)), [f"{t:.0f}" for t in T2_LIST])
    ax.set_xlabel("T2 (ms)")
    ax.set_yticks(range(n), labels, linespacing=1.0)
    ax.tick_params(length=0, labelcolor=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, cax=ax.inset_axes([1.03, 0, 0.035, 1]))
    cb.set_label(f"CNR gain over standard protocol (%)\n(b = 1 ms/µm², TD = {td_std:.0f} ms)")
    cb.outline.set_visible(False)
    fig.savefig(os.path.join(FIG_DIR, "fig_standard_gain.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
