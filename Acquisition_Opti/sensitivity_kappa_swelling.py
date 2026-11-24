"""
Sensibilite du signal aux deux hypotheses fixes de la LUT V5 (plan, tache 1 du
plan a 2 jours) : permeabilite des cellules vivantes kappa_alive (0.01 um/ms) et
facteur de gonflement des cellules mortes (1.2).

Donnees : bras 'kappa_alive' (kappa_alive = 0.02, 0.04, 0.06) et 'swelling_factor'
(1.09, 1.26) de lookup_table_V5_sensitivity.mat, sur 64 coins + 60 points LHS du
domaine 6D. Chaque sphere est comparee a sa reference (kappa_alive = 0.01,
gonflement = 1.2, meme point nominal), prise dans la LUT principale (coins) ou dans
le bras kappa_alive (points LHS). Meme geometrie : f et f_alive mesures identiques
(verifie), donc DeltaS ne contient que l'effet de l'hypothese et le bruit MC.

Critere : |DeltaS| (S/S0) en unites du bruit du niveau 2, (1/SNR0) exp((TD - TD_min)/T2).
|DeltaS| / sigma < 1 : l'ecart ne se voit pas dans une mesure, l'hypothese ne peut
pas deplacer l'optimisation. Verdict sur les couples (b, TD) faisables a 80 mT/m.

Sous-ensembles :
  kappa_alive : f_alive > 0, tailles du catalogue (rmean >= plus petit rmean des
                phenotypes) ou toute la LUT ; controle f_alive = 0 (pas de cellule
                vivante, kappa_alive sans effet)
  gonflement  : f_alive < 1 ; controle f_alive = 1 (pas de cellule morte)
  + strates f_alive = 1 / 0 < f_alive < 1 / f_alive = 0 dans le CSV
Le |DeltaS| des controles donne le plancher de bruit MC de la comparaison.

Plage plausible de kappa_alive pour des cellules de gliome viables : ~0.001-0.03 um/ms
(conversion kappa = k_io r / 3, r = 5-8 um ; FEXI, Lampinen et al. MRM 2017 ; DCE a
echange d'eau, Theranostics 2025;15:4693 ; Li et al. MRM 2016). Voir le plan.

Sorties :
  results/sensitivity_kappa_swelling.csv   stats de |DeltaS| et |DeltaS|/sigma par
                                           (etude, valeur, sous-ensemble, TD, b)
  Figures/sensitivity/fig_sensitivity_kappa_swelling.png   (supplement S13)

Usage:
    python sensitivity_kappa_swelling.py
"""

import os

import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from opt_engine import T2_MS, SNR0
from tumor_catalog import LUT_PATH, CATALOG
from hardware import feasibility_mask

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SENS_PATH = os.path.join(THIS_DIR, "lookup_table_V5_sensitivity.mat")
COORD_CSV = os.path.join(THIS_DIR, "lut_V5_coordinates.csv")
OUT_CSV = os.path.join(THIS_DIR, "results", "sensitivity_kappa_swelling.csv")
FIG_DIR = os.path.join(THIS_DIR, "Figures", "sensitivity")
os.makedirs(FIG_DIR, exist_ok=True)

KAPPA_REF, SWELL_REF = 0.01, 1.2
RMEAN_CAT_MIN = min(p["bounds"]["rmean"][0] for p in CATALOG)
NOMINAL = ["f_nom", "Dex_um2_per_ms", "rmean_nom", "rsd_nom", "kappa_dead", "f_alive_nom"]
STUDIES = {"kappa_alive": "kappa_alive", "swelling_factor": "swelling_factor"}
GMAX = 80

ALIVE = lambda p: p["f_alive"] >= 1 - 1e-6
DEAD = lambda p: p["f_alive"] <= 1e-6
SUBSETS = {
    "kappa_alive": {
        "catalog_sizes": lambda p: not DEAD(p) and p["rmean"] >= RMEAN_CAT_MIN,
        "all": lambda p: not DEAD(p),
        "control": DEAD,
    },
    "swelling_factor": {
        "all": lambda p: not ALIVE(p),
        "control": ALIVE,
    },
}
STRATA = {"f_alive = 1": ALIVE, "0 < f_alive < 1": lambda p: not ALIVE(p) and not DEAD(p),
          "f_alive = 0": DEAD}

# Protocole des figures : 16 cm, serif 9 pt, pas de bbox_inches="tight"
FIG_W = 16.0 / 2.54
INK, MUTED, CONTROL = "#1f1f1d", "#6b6a66", "#b4b2a9"
VALUE_COLORS = {0.02: "#fdae6b", 0.04: "#e6550d", 0.06: "#7f2704",
                1.09: "#6baed6", 1.26: "#08519c"}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.8,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def load_signals():
    """Signaux S/S0 (sphere, TD, b) des deux .mat, indexes par sphere_id."""
    sig, seq = {}, None
    for path in (LUT_PATH, SENS_PATH):
        L = sio.loadmat(path, squeeze_me=True)
        S = L["signals_4D"].astype(float)
        S = S / S[:, :, :1]
        sig.update(zip([str(s) for s in L["sphere_id"]], S))
        seq = L["sequence"]
    bval = np.asarray(seq["bval"].item(), float)
    TD = np.asarray(seq["TD"].item(), float)
    delta = float(np.atleast_1d(seq["delta"].item())[0])
    return sig, bval, TD, delta


def paired_differences(sig):
    """|DeltaS| de chaque sphere modifiee contre la moyenne de ses references.

    Les references manquantes (signal negatif retire) font sauter la paire.
    """
    d = pd.read_csv(COORD_CSV)
    d = d[~d.dropped_negative].copy()
    d["key"] = d[NOMINAL].round(6).astype(str).agg("|".join, axis=1)
    is_ref = np.isclose(d.kappa_alive, KAPPA_REF) & np.isclose(d.swelling_factor, SWELL_REF)
    ref = d[is_ref & d.arm.isin(["main", "kappa_alive"])]
    ref_sig = {k: np.mean([sig[s] for s in g.sphere_id], axis=0)
               for k, g in ref.groupby("key")}

    out = []
    for study, col in STUDIES.items():
        g = d[(d.arm == study) & ~is_ref]
        n_miss = 0
        for _, r in g.iterrows():
            if r.key not in ref_sig:
                n_miss += 1
                continue
            out.append(dict(study=study, value=round(float(r[col]), 2),
                            f_alive=r.f_alive_meas, rmean=r.rmean_meas,
                            dS=np.abs(sig[r.sphere_id] - ref_sig[r.key])))
        print(f"  {study:16s} : {len(g) - n_miss} paires, {n_miss} sans reference "
              f"(retiree pour signal negatif)")
    return out


def summarise(pairs, bval, TD, sigma):
    rows = []
    for study in STUDIES:
        groups = {**SUBSETS[study], **STRATA}
        for value in sorted({p["value"] for p in pairs if p["study"] == study}):
            for name, keep in groups.items():
                sel = [p["dS"] for p in pairs
                       if p["study"] == study and p["value"] == value and keep(p)]
                if not sel:
                    continue
                D = np.stack(sel)
                R = D / sigma[None, :, None]
                for ti, td in enumerate(TD):
                    for bi, b in enumerate(bval):
                        if b == 0:
                            continue
                        rows.append(dict(study=study, value=value, subset=name, n=len(D),
                                         TD=td, b=b,
                                         dS_median=np.median(D[:, ti, bi]),
                                         dS_p95=np.percentile(D[:, ti, bi], 95),
                                         ratio_median=np.median(R[:, ti, bi]),
                                         ratio_p95=np.percentile(R[:, ti, bi], 95),
                                         ratio_max=R[:, ti, bi].max()))
    return pd.DataFrame(rows)


def feasible_only(summ, mask, TD, bval):
    ok = {(td, b): bool(mask[i, j]) for i, td in enumerate(TD) for j, b in enumerate(bval)}
    return summ[[ok[(td, b)] for td, b in zip(summ.TD, summ.b)]]


def report(summ, summ_f):
    """Verdict console : pire p95 de |DeltaS|/sigma, sur toute la grille et a 80 mT/m."""
    print(f"\n|DeltaS| / sigma_bruit (niveau 2) : pire p95 sur la grille | sur les couples "
          f"faisables a {GMAX} mT/m   (catalogue : rmean >= {RMEAN_CAT_MIN:g} um)")
    for (study, value, sub), g in summ.groupby(["study", "value", "subset"], sort=False):
        w = g.loc[g.ratio_p95.idxmax()]
        gf = summ_f[(summ_f.study == study) & (summ_f.value == value) & (summ_f.subset == sub)]
        wf = gf.loc[gf.ratio_p95.idxmax()]
        flag = "  > 1" if wf.ratio_p95 >= 1 else ""
        print(f"  {study:16s} {value:5.2f}  {sub:16s} n={int(w.n):3d}  "
              f"{w.ratio_p95:5.2f} (TD {w.TD:.0f}, b {w.b:g}) | "
              f"{wf.ratio_p95:5.2f} (TD {wf.TD:.0f}, b {wf.b:g}){flag}")


def _curves(ax, s, subset, label_fmt):
    """p95 (plein) et mediane (tirets) du pire TD faisable pour chaque b ; etiquettes
    directes au bout des courbes plutot qu'une legende, ecartees d'un facteur 1.5 au
    moins (echelle log) pour ne pas se chevaucher."""
    labels = []
    for value, g in s[s.subset == subset].groupby("value"):
        w = g.groupby("b")[["ratio_p95", "ratio_median"]].max()
        c = VALUE_COLORS[value]
        ax.plot(w.index, w.ratio_p95, color=c, lw=1.6)
        ax.plot(w.index, w.ratio_median, color=c, lw=1.0, ls="--")
        labels.append([w.ratio_p95.iloc[-1], label_fmt.format(value), c])
    wc = s[s.subset == "control"].groupby("b").ratio_p95.max()
    ax.plot(wc.index, wc.values, color=CONTROL, lw=1.2)
    labels.append([wc.values[-1], "control", MUTED])
    labels.sort(key=lambda t: t[0])
    for lo, hi in zip(labels, labels[1:]):
        hi[0] = max(hi[0], 1.5 * lo[0])
    for y, txt, c in labels:
        ax.text(3.6, y, txt, color=c, va="center", fontsize=8)
    ax.axhline(1.0, color=INK, lw=0.9, ls="-.")
    ax.set_yscale("log")
    ax.set_xlim(0, 4.6)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("b (ms/µm²)")


def fig_sensitivity(summ_f):
    """S13 : (A) kappa_alive, tailles du catalogue ; (B) gonflement. Couples faisables a
    80 mT/m uniquement, pire TD pour chaque b. (L'ancien panneau C, pire cas selon
    kappa_alive, est retire : redondant avec A ; la plage de la litterature et la
    restriction rmean >= 4 um passent dans la legende.)"""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 0.42 * FIG_W), constrained_layout=True)
    ka = summ_f[summ_f.study == "kappa_alive"]
    sw = summ_f[summ_f.study == "swelling_factor"]

    ax = axes[0]
    _curves(ax, ka, "catalog_sizes", "κ {:g}")
    ax.set_ylabel("|ΔS| / σ_noise")
    ax.text(0.03, 0.97, f"κ_alive, f_alive > 0\nrmean ≥ {RMEAN_CAT_MIN:g} µm",
            transform=ax.transAxes, va="top", color=INK)

    ax = axes[1]
    _curves(ax, sw, "all", "× {:g}")
    ax.text(0.03, 0.97, "Swelling, f_alive < 1", transform=ax.transAxes, va="top", color=INK)
    ax.text(0.03, 0.86, "solid: p95, dashed: median\ndash-dot: σ_noise",
            transform=ax.transAxes, va="top", color=MUTED, fontsize=8)
    lo = min(a.get_ylim()[0] for a in axes)
    for a in axes:
        a.set_ylim(lo, 12)                            # place pour le titre au-dessus des courbes

    for a, letter in zip(axes, "AB"):
        a.set_title(f"({letter})", loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.savefig(os.path.join(FIG_DIR, "fig_sensitivity_kappa_swelling.png"), dpi=300)
    plt.close(fig)


def main():
    sig, bval, TD, delta = load_signals()
    sigma = (1.0 / SNR0) * np.exp((TD - TD[0]) / T2_MS)
    pairs = paired_differences(sig)
    summ = summarise(pairs, bval, TD, sigma)
    summ.to_csv(OUT_CSV, index=False, float_format="%.5f")

    summ_f = feasible_only(summ, feasibility_mask(GMAX, TD, bval, delta), TD, bval)
    report(summ, summ_f)
    fig_sensitivity(summ_f)
    print(f"\n-> {OUT_CSV}\n-> {FIG_DIR}")


if __name__ == "__main__":
    main()
