"""
Erreur d'interpolation de Delaunay de la LUT V5 (tache P1.2 du plan).

Deux estimations :
  1. Leave-one-out (LOO) sur la LUT principale, methode principale : chaque point
     est retire, interpole a partir des autres et compare a son signal simule.
     Couvre tout le domaine ; legerement pessimiste (retirer un point cree un
     trou local). Fait sur les deux blocs d'opt_engine : bloc S (4D, f_alive = 1,
     cinq phenotypes) et bloc N (6D, Necrosis).
  2. Verification sur 79 simulations independantes : les references
     kappa_alive = 0.01 / swelling = 1.2 du bloc de sensibilite, meme physique que
     la LUT principale mais hors de celle-ci. Disent de combien le LOO surestime.

LOO exact sans reconstruire la triangulation complete : retirer un sommet ne
modifie que son etoile, re-triangulee par la triangulation de Delaunay de ses
seuls voisins (le simplexe qui contient le point retire y est le meme que dans
la triangulation complete sans ce point). Une reconstruction 6D complete prend
~80 s, soit ~48 h pour 2100 points ; la triangulation des voisins prend une
fraction de seconde. Equivalence verifiee sur le bloc S (reconstruction complete
rapide en 4D) avant le calcul.

Les sommets de l'enveloppe convexe ne peuvent pas etre predits (hors enveloppe
une fois retires) : ils sont exclus et comptes.

References de comparaison :
  - plancher MC : sigma_MC <= sqrt(0.5 / NPar) = 0.0022 (NPar = 1e5) ;
  - bruit du niveau 2 : (1/SNR0) exp((TD - TD_min)/T2), T2 = 100 ms ;
  - test au niveau de la decision : sigma_interp^2 (RMS du LOO par (b, TD))
    ajoute a la variance de chaque phenotype dans le CNR de niveau 2, optimums
    refaits a 80 mT/m.

Sorties :
  results/interp_error_summary.csv     erreur par (bloc, methode, TD, b)
  results/interp_error_cnr_check.csv   optimums L2 a 80 mT/m sans / avec sigma_interp
  Figures/interp_error/fig_interp_error.png   (supplement S6 : mediane du LOO,
                                               4D domaines du catalogue / 6D bloc entier)

Usage:
    python interp_error.py
"""

import os
import time

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.spatial import Delaunay, QhullError
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from opt_engine import load_lut, build_blocks, interpolate_batch, T2_MS, SNR0
from tumor_catalog import LUT_PATH, CATALOG
from hardware import apply_mask

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SENS_PATH = os.path.join(THIS_DIR, "lookup_table_V5_sensitivity.mat")
RES_NPZ = os.path.join(THIS_DIR, "results", "opt_results.npz")
OUT_SUM = os.path.join(THIS_DIR, "results", "interp_error_summary.csv")
OUT_CNR = os.path.join(THIS_DIR, "results", "interp_error_cnr_check.csv")
OUT_POOL = os.path.join(THIS_DIR, "results", "interp_error_pooled_median.csv")   # chiffres du §2.3
FIG_DIR = os.path.join(THIS_DIR, "Figures", "interp_error")
os.makedirs(FIG_DIR, exist_ok=True)

NPAR = 1e5
SIGMA_MC_MAX = np.sqrt(0.5 / NPAR)
NEAR_OPT = 0.95
GMAX = 80

# Protocole des figures : 16 cm, serif 9 pt, pas de bbox_inches="tight"
FIG_W = 16.0 / 2.54
INK, MUTED = "#1f1f1d", "#6b6a66"
TD_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.8,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def _interp_at(tri, S, x):
    """Interpolation barycentrique en un point ; None hors enveloppe."""
    s = int(tri.find_simplex(x))
    if s < 0:
        return None
    T = tri.transform[s]
    d = x.shape[0]
    w = T[:d].dot(x - T[d])
    w = np.append(w, 1.0 - w.sum())
    return np.einsum("v,v...->...", w, S[tri.simplices[s]])


def loo_local(P, S, tri):
    """LOO exact par re-triangulation des seuls voisins de chaque point."""
    indptr, nbr = tri.vertex_neighbor_vertices
    out = np.full(S.shape, np.nan)
    # Sommets de l'enveloppe convexe : imprevisibles une fois retires (hors enveloppe).
    # Ce sont aussi les points aux etoiles les plus grandes (jusqu'a ~700 voisins en
    # 6D) : les ecarter d'emblee evite l'essentiel du temps de calcul.
    hull = np.zeros(len(P), bool)
    hull[np.unique(tri.convex_hull)] = True
    todo = np.where(~hull)[0]
    t0 = time.time()
    for n_done, i in enumerate(todo, 1):
        if n_done % 200 == 0:
            print(f"    {n_done}/{len(todo)} points ({time.time() - t0:.0f} s)", flush=True)
        link = nbr[indptr[i]:indptr[i + 1]]
        # Point absent de la triangulation : doublon exact d'un autre point
        # (13 coins de l'hypercube simules deux fois dans le bloc N), ecarte par qhull
        if len(link) <= P.shape[1]:
            continue
        try:
            sub = Delaunay(P[link])
        except QhullError:
            sub = Delaunay(P[link], qhull_options="QJ")
        v = _interp_at(sub, S[link], P[i])
        if v is not None:
            out[i] = v
    return out


def check_local_equals_full(P, S, n=40, seed=0):
    """Verifie sur des points tires au hasard que LOO local == reconstruction complete."""
    rng = np.random.default_rng(seed)
    tri = Delaunay(P)
    loc = loo_local(P, S, tri)
    worst = 0.0
    for i in rng.choice(len(P), n, replace=False):
        keep = np.delete(np.arange(len(P)), i)
        v = _interp_at(Delaunay(P[keep]), S[keep], P[i])
        if v is None:
            assert np.isnan(loc[i]).all()
            continue
        worst = max(worst, float(np.nanmax(np.abs(v - loc[i]))))
    return worst


def in_phenotype_domain(P, block):
    """Masque des points dans les bornes d'au moins un phenotype du bloc (cv = rsd/rmean)."""
    cv = P[:, 3] / P[:, 2]
    X = {"f": P[:, 0], "Dex": P[:, 1], "rmean": P[:, 2], "cv": cv}
    if P.shape[1] == 6:
        X.update(kappa_dead=P[:, 4], f_alive=P[:, 5])
    m = np.zeros(len(P), bool)
    for ph in CATALOG:
        if ph.get("block", "S") != block:
            continue
        mi = np.ones(len(P), bool)
        for k, (lo, hi) in ph["bounds"].items():
            mi &= (X[k] >= lo) & (X[k] <= hi)
        m |= mi
    return m


def summarise(err, label, block, TD, bval):
    """err : (n, TD, b) erreurs absolues ; une ligne par (TD, b)."""
    rows = []
    for ti, td in enumerate(TD):
        for bi, b in enumerate(bval):
            e = err[:, ti, bi]
            e = e[np.isfinite(e)]
            rows.append(dict(block=block, method=label, TD=td, b=b, n=len(e),
                             median=np.median(e), p95=np.percentile(e, 95),
                             rms=np.sqrt(np.mean(e ** 2))))
    return rows


def sigma_noise(TD):
    return (1.0 / SNR0) * np.exp((TD - TD[0]) / T2_MS)


def optimum(cnr, TD, bval, delta):
    m = apply_mask(cnr, GMAX, TD, bval, delta)
    ti, bi = np.unravel_index(np.nanargmax(m), m.shape)
    near = np.where(np.nanmax(m, axis=1) >= NEAR_OPT * m[ti, bi])[0]
    rng = f"{TD[near].min():.0f}-{TD[near].max():.0f}" if len(near) > 1 else f"{TD[near][0]:.0f}"
    return bval[bi], rng, m[ti, bi]


def cnr_l2(sA, sB, TD, extra_A=0.0, extra_B=0.0):
    """CNR de niveau 2 (meme modele qu'opt_engine), variances supplementaires optionnelles."""
    sn = sigma_noise(TD)[:, None]
    num = np.abs(sA.mean(0) - sB.mean(0))
    return num / np.sqrt(sA.var(0) + sB.var(0) + 2 * sn ** 2 + extra_A + extra_B)


def main():
    params, sig_norm, bval_all, TD, delta = load_lut(LUT_PATH)
    blocks = build_blocks(params, sig_norm)
    keep_b = bval_all > 0
    bval = bval_all[keep_b]

    # ── 1. LOO sur la LUT principale ─────────────────────────────────────
    print("\nVerification LOO local == reconstruction complete (bloc S, 40 points)...")
    worst = check_local_equals_full(blocks["S"]["params"], blocks["S"]["sig"])
    print(f"  ecart max {worst:.2e}")
    assert worst < 1e-8, "LOO local different de la reconstruction complete"

    rows, loo = [], {}
    for k in "SN":
        P, S, tri = blocks[k]["params"], blocks[k]["sig"], blocks[k]["tri"]
        t0 = time.time()
        pred = loo_local(P, S, tri)
        err = np.abs(pred - S)[:, :, keep_b]
        ok = np.isfinite(err).all(axis=(1, 2))
        dom = in_phenotype_domain(P, k) & ok
        loo[k] = dict(err=err[ok], err_dom=err[dom], n_hull=int((~ok).sum()))
        print(f"  bloc {k} ({P.shape[1]}D) : {ok.sum()} points predits, {(~ok).sum()} sommets "
              f"d'enveloppe exclus, {dom.sum()} dans les phenotypes  [{time.time() - t0:.0f} s]")
        rows += summarise(err[ok], "LOO", k, TD, bval)
        rows += summarise(err[dom], "LOO_phenotypes", k, TD, bval)

    # ── 2. 79 simulations independantes ─────────────────────────────────
    L = sio.loadmat(SENS_PATH, squeeze_me=True)
    sel = np.isclose(L["kappa_alive"], 0.01) & np.isclose(L["swelling_factor"], 1.2)
    Pc = L["params"][sel]
    Sc = L["signals_4D"][sel]
    Sc = Sc / Sc[:, :, :1]                                   # S/S0 par TD
    isS = Pc[:, 5] >= 1 - 1e-9
    ctrl = {}
    for k, m in (("S", isS), ("N", ~isS)):
        X = Pc[m][:, :4] if k == "S" else Pc[m]
        pred = interpolate_batch(X, blocks[k], f_min=0.0)
        err = np.abs(pred - Sc[m])[:, :, keep_b]
        ok = np.isfinite(err).all(axis=(1, 2))
        ctrl[k] = dict(err=err[ok], pred=pred[ok][:, :, keep_b], sim=Sc[m][ok][:, :, keep_b])
        print(f"  controles bloc {k} : {ok.sum()}/{m.sum()} dans l'enveloppe")
        rows += summarise(err[ok], "controls", k, TD, bval)

    summ = pd.DataFrame(rows)
    summ.to_csv(OUT_SUM, index=False, float_format="%.5f")

    # ── Resume console ───────────────────────────────────────────────────
    print("\nErreur absolue (S/S0), toutes (b, TD) confondues : mediane | p95")
    for k in "SN":
        for name, e in (("LOO", loo[k]["err"]), ("LOO phenotypes", loo[k]["err_dom"]),
                        ("controles", ctrl[k]["err"])):
            if e.size:
                print(f"  bloc {k} {name:15s} n={len(e):4d}  {np.median(e):.4f} | "
                      f"{np.percentile(e, 95):.4f}")
    sn = sigma_noise(TD)
    for k in "SN":
        r = summ[(summ.block == k) & (summ.method == "LOO")]
        ratio = r.p95.values / sn[np.searchsorted(TD, r.TD.values)]
        print(f"  bloc {k} : p95 LOO / bruit niveau 2 -> max {ratio.max():.2f} "
              f"(TD={r.TD.values[ratio.argmax()]:.0f}, b={r.b.values[ratio.argmax()]:g})")
    print(f"  plancher MC : <= {SIGMA_MC_MAX:.4f}")
    # Chiffres de la legende de S6 : ce que la figure trace (mediane par (b, TD))
    print("\nLegende S6 (mediane par (b, TD), meme selection que la figure) :")
    pooled = []
    for k in "SN":
        method = FIG_METHOD[k]
        r = summ[(summ.block == k) & (summ.method == method)]
        ratio = r["median"].values / sn[np.searchsorted(TD, r.TD.values)]
        e = loo[k]["err_dom"] if method == "LOO_phenotypes" else loo[k]["err"]
        pooled.append(dict(block=k, method=method, n=len(e), pooled_median=float(np.median(e))))
        print(f"  bloc {k} [{method}] n={len(e)} : mediane globale {np.median(e):.4f} ; "
              f"mediane / bruit niveau 2 <= {ratio.max():.2f}")
    pd.DataFrame(pooled).to_csv(OUT_POOL, index=False, float_format="%.5f")

    # ── 3. Test au niveau de la decision ────────────────────────────────
    R = np.load(RES_NPZ)
    names = [str(n) for n in R["pheno_names"]]
    block_of = {p["name"]: p.get("block", "S") for p in CATALOG}
    s_int = {}
    for k in "SN":
        r = summ[(summ.block == k) & (summ.method == "LOO")]
        s_int[k] = r.pivot(index="TD", columns="b", values="rms").loc[TD, bval].to_numpy()
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            key = f"{a}_vs_{b}"
            sA, sB = R[f"{key}__sigs_A"], R[f"{key}__sigs_B"]
            c0 = cnr_l2(sA, sB, TD)
            c1 = cnr_l2(sA, sB, TD, s_int[block_of[a]] ** 2, s_int[block_of[b]] ** 2)
            o0, o1 = optimum(c0, TD, bval, delta), optimum(c1, TD, bval, delta)
            out.append(dict(pair=key, b_star=o0[0], TD_range=o0[1], CNR=o0[2],
                            b_star_interp=o1[0], TD_range_interp=o1[1], CNR_interp=o1[2],
                            CNR_change_pct=100 * (o1[2] / o0[2] - 1),
                            same_protocol=(o0[0], o0[1]) == (o1[0], o1[1])))
    cc = pd.DataFrame(out)
    cc.to_csv(OUT_CNR, index=False, float_format="%.3f")
    print(f"\nNiveau 2, {GMAX} mT/m, avec sigma_interp : protocole inchange pour "
          f"{cc.same_protocol.sum()}/{len(cc)} paires ; variation du CNR* "
          f"{cc.CNR_change_pct.min():+.1f} a {cc.CNR_change_pct.max():+.1f} %")
    for _, r in cc[~cc.same_protocol].iterrows():
        print(f"  {r.pair:30s} b {r.b_star:g} TD {r.TD_range} -> b {r.b_star_interp:g} "
              f"TD {r.TD_range_interp}  (CNR {r.CNR:.2f} -> {r.CNR_interp:.2f})")

    fig_interp_error(summ, TD, pd.read_csv(OUT_POOL))
    print(f"\n-> {OUT_SUM}\n-> {OUT_CNR}\n-> {OUT_POOL}\n-> {FIG_DIR}")


# Selection tracee par panneau de S6 : le bloc 4D est restreint aux domaines du
# catalogue, comme la phrase du §2.3 ; le bloc 6D est pris en entier, car seuls
# quelques points de la LUT tombent dans le domaine Necrosis (petit volume en 6D).
FIG_METHOD = {"S": "LOO_phenotypes", "N": "LOO"}


def fig_interp_error(summ, TD, pooled):
    """Supplement S2 : mediane du LOO par (b, TD). (A) bloc 4D, domaines du catalogue ;
    (B) bloc 6D entier. Tirets gris : mediane globale (toutes b, TD) citee au §2.3.
    Les p95 et les controles independants restent dans le CSV."""
    pooled = pooled.set_index("block")["pooled_median"]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 0.42 * FIG_W), constrained_layout=True,
                             sharey=True)
    sn = sigma_noise(TD)
    # Contenu des panneaux (4D domaines / 6D bloc entier) : décrit dans la légende de S2
    for ax, k, letter in ((axes[0], "S", "A"), (axes[1], "N", "B")):
        r = summ[(summ.block == k) & (summ.method == FIG_METHOD[k])]
        for ti, td in enumerate(TD):
            rr = r[r.TD == td]
            ax.plot(rr.b, rr["median"], color=TD_COLORS[ti], lw=1.4, label=f"TD {td:.0f} ms")
        # Mediane globale (toutes b, TD) : 0,004 (4D) et ~2,5 fois plus (6D), §2.3
        ax.axhline(pooled[k], color=MUTED, lw=1.2, ls="--", label="median over all (b, TD)")
        ax.axhline(sn[0], color=INK, lw=1, ls="-.")
        ax.axhline(SIGMA_MC_MAX, color=MUTED, lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(5e-4, 6e-2)
        ax.set_xlim(0, 3.6)
        ax.set_xlabel("b (ms/µm²)")
        ax.set_title(f"({letter})", loc="left", fontsize=12, fontweight="bold", color=INK)
    axes[0].set_ylabel("Median absolute error (S/S₀)")
    # Etiquettes des lignes de reference, la ou aucune courbe ne passe
    axes[0].text(0.03, sn[0] * 1.12, "level-2 noise (lowest, TD 20 ms)", color=INK, fontsize=8,
                 transform=axes[0].get_yaxis_transform(), va="bottom")
    axes[1].text(0.97, SIGMA_MC_MAX * 0.88, "MC floor", color=MUTED, fontsize=8,
                 transform=axes[1].get_yaxis_transform(), va="top", ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.savefig(os.path.join(FIG_DIR, "fig_interp_error.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
