"""
Optimums sous contrainte materielle (P3.2) et plage quasi optimale de TD* (P3.8).

Lit results/opt_results.npz (produit par opt_engine.py) et, pour chaque paire de
phenotypes, chaque niveau (1 : diffusion seule ; 2 : bruit + T2 fixe) et chaque
classe de Gmax (80, 300 mT/m) :
  - masque les couples (b, TD) infaisables (hardware.py), puis cherche l'optimum ;
  - plage quasi optimale de TD* : TD faisables dont le meilleur CNR (sur b)
    atteint >= 95 % du maximum. Avec T2 fixe, le CNR forme un plateau en TD sur
    lequel l'argmax est instable : on rapporte une plage, et b* en valeur unique ;
  - verifie si le meilleur b change le long de cette plage (b_stable) ;
  - incertitude du CNR* par bootstrap des tirages LHS, pour juger si le seuil
    de 95 % est du meme ordre que le bruit d'echantillonnage.

Sorties :
  results/gmax_summary.csv
  Figures/gmax/fig_feasibility.png          gradient requis sur la grille (S8)
  Figures/gmax/fig_pair_matrix_L2.png       CNR* par paire, 80 vs 300 mT/m (Fig 4A)
  Figures/gmax/fig_cnr_landscapes_L{1,2}.png  paysages de CNR des 15 paires (S11)

Usage:
    python gmax_analysis.py
"""

import os
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from hardware import required_gradient, feasibility_mask, apply_mask, GMAX_CLASSES
from opt_engine import T2_MS, SNR0
from tumor_catalog import CATALOG

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(THIS_DIR, "results", "opt_results.npz")
OUT_CSV = os.path.join(THIS_DIR, "results", "gmax_summary.csv")
FIG_DIR = os.path.join(THIS_DIR, "Figures", "gmax")
os.makedirs(FIG_DIR, exist_ok=True)

NEAR_OPT = 0.95      # seuil de la plage quasi optimale
N_BOOT = 300
LEVELS = {1: "", 2: "snr__"}

# Rampe sequentielle bleue (une teinte, clair -> fonce) ; gris neutre pour l'infaisable.
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
INFEASIBLE = "#e4e3df"
DIAG_FILL = "#4a4a48"   # cases des noms de phenotypes (diagonale de la matrice des paires)
# Rampe sequentielle chaude (orange, une teinte) pour les figures du papier.
WARM = ["#fdeee3", "#fbd3b6", "#f6ad80", "#eb6834", "#c94d1d", "#963511", "#5e1f07"]
CMAP_WARM = LinearSegmentedColormap.from_list("seq_orange", WARM)
CNR_MIN = 1.0        # sous ce CNR, l'optimum n'est pas determine (incertitude bootstrap 7-12 %)
INK, MUTED = "#1f1f1d", "#6b6a66"
FIG_W = 16.0 / 2.54          # largeur de texte du document Word (cm -> pouces)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.8,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})

LABEL = {p["name"]: p["label"] for p in CATALOG}
# Etiquettes des figures : les noms longs passent sur deux lignes (16 cm, 9 pt).
FIG_LABEL = {k: textwrap.fill(v, 18) for k, v in LABEL.items()}


def cnr_cell(a, b, sigma_noise=0.0):
    """CNR en une case, sur les axes des tirages (vectorise pour le bootstrap)."""
    num = np.abs(a.mean(-1) - b.mean(-1))
    return num / np.sqrt(a.var(-1) + b.var(-1) + 2 * sigma_noise ** 2 + 1e-24)


def noise_sigma(level, TD, delta, ti):
    """sigma_bruit au TD d'indice ti, meme modele que opt_engine (niveau 2)."""
    if level == 1:
        return 0.0
    return (1.0 / SNR0) * np.exp((TD[ti] - TD[0]) / T2_MS)


def boot_rel_se(sA, sB, level, TD, delta, ti, bi, rng):
    """Ecart-type relatif (%) du CNR en (ti, bi) par bootstrap des tirages LHS."""
    a, b = sA[:, ti, bi], sB[:, ti, bi]
    ia = rng.integers(0, len(a), (N_BOOT, len(a)))
    ib = rng.integers(0, len(b), (N_BOOT, len(b)))
    c = cnr_cell(a[ia], b[ib], noise_sigma(level, TD, delta, ti))
    return 100 * c.std() / cnr_cell(a, b, noise_sigma(level, TD, delta, ti))


def analyse(cnr, sA, sB, level, Gmax, TD, bval, delta, rng):
    m = apply_mask(cnr, Gmax, TD, bval, delta)
    ti, bi = np.unravel_index(np.nanargmax(m), m.shape)
    cmax = m[ti, bi]
    best_td = np.nanmax(m, axis=1)                    # meilleur CNR a chaque TD
    near = np.where(best_td >= NEAR_OPT * cmax)[0]
    b_on_plateau = [bval[np.nanargmax(m[t])] for t in near]
    return dict(
        b_star=bval[bi], TD_star=TD[ti], CNR_star=cmax,
        TD_range=f"{TD[near].min():.0f}-{TD[near].max():.0f}" if len(near) > 1 else f"{TD[near][0]:.0f}",
        TD_near=" ".join(f"{t:.0f}" for t in TD[near]),
        b_on_plateau=" ".join(f"{b:g}" for b in b_on_plateau),
        b_stable=len(set(b_on_plateau)) == 1,
        CNR_rel_se_pct=boot_rel_se(sA, sB, level, TD, delta, ti, bi, rng),
        masked=m,
    )


def main():
    R = np.load(RES)
    bval, TD, delta = R["bval_use"], R["TD"], float(R["delta"][0])
    names = [str(n) for n in R["pheno_names"]]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    rng = np.random.default_rng(0)

    # Non-regression : a 300 mT/m toute la grille est faisable, le masque ne change rien.
    assert feasibility_mask(300, TD, bval, delta).all()

    rows, maps = [], {}
    for a, b in pairs:
        key = f"{a}_vs_{b}"
        sA, sB = R[f"{key}__sigs_A"], R[f"{key}__sigs_B"]
        for level, pre in LEVELS.items():
            cnr = R[f"{pre}{key}__CNR"]
            for G in GMAX_CLASSES:
                r = analyse(cnr, sA, sB, level, G, TD, bval, delta, rng)
                maps[(key, level, G)] = r.pop("masked")
                rows.append(dict(pair=f"{LABEL[a]} / {LABEL[b]}", key=key, level=level,
                                 Gmax=G, **r))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, float_format="%.3f")

    # ── Resume console ───────────────────────────────────────────────────
    for level in LEVELS:
        print(f"\n=== Niveau {level} ===")
        sub = df[df.level == level]
        w = sub.pivot(index="pair", columns="Gmax")
        for pair in sub.pair.unique():
            r8, r3 = w.loc[pair].xs(80, level=1), w.loc[pair].xs(300, level=1)
            moved = "  <- optimum deplace" if (r8.b_star, r8.TD_star) != (r3.b_star, r3.TD_star) else ""
            print(f"  {pair:32s} 300: b*={r3.b_star:<4g} TD {r3.TD_range:>6s} CNR {r3.CNR_star:5.2f}"
                  f" | 80: b*={r8.b_star:<4g} TD {r8.TD_range:>6s} CNR {r8.CNR_star:5.2f}"
                  f" ({100 * (r8.CNR_star / r3.CNR_star - 1):+.0f} %){moved}")
    unstable = df[~df.b_stable]
    print(f"\nb* change le long de la plage de TD* : {len(unstable)}/{len(df)} cas")
    for _, r in unstable.iterrows():
        print(f"  L{r.level} {r.Gmax} mT/m {r.pair:32s} TD {r.TD_near} -> b {r.b_on_plateau}")
    print(f"\nIncertitude bootstrap du CNR* : mediane {df.CNR_rel_se_pct.median():.1f} %, "
          f"max {df.CNR_rel_se_pct.max():.1f} % (a comparer au seuil de {100 * (1 - NEAR_OPT):.0f} %)")
    print(f"\n-> {OUT_CSV}")

    fig_feasibility(TD, bval, delta)
    fig_pair_matrix(df, names, level=2)
    for level in LEVELS:
        fig_landscapes(maps, df, pairs, level, TD, bval, delta)


# ── Figures ───────────────────────────────────────────────────────────────────
# Protocole des figures de l'article : largeur = largeur de texte du document
# Word (16.0 cm, Paper_v5.docx, A4, marges 2.5 cm), police serif 9 pt, et PAS
# de bbox_inches="tight" au savefig, pour que la taille exportee soit la taille
# physique et que le texte de la figure ait la taille du texte du document.
# Pas de titre dans les figures : conditions et unites vont dans la legende.

def _grid_axes(ax, TD, bval, every_b=1):
    ax.set_xticks(range(len(bval)))
    ax.set_xticklabels([f"{b:g}" if k % every_b == 0 else "" for k, b in enumerate(bval)])
    ax.set_yticks(range(len(TD)), [f"{t:.0f}" for t in TD])
    ax.tick_params(length=0, labelcolor=INK)
    for s in ax.spines.values():
        s.set_visible(False)


def _hatch_infeasible(ax, mask):
    for ti, bi in zip(*np.where(~mask)):
        ax.add_patch(Rectangle((bi - .5, ti - .5), 1, 1, facecolor=INFEASIBLE,
                               edgecolor="#bdbcb7", hatch="////", lw=0))


def fig_feasibility(TD, bval, delta):
    """Supplement S8 : gradient requis sur la grille, hachures = > 80 mT/m."""
    T, B = np.meshgrid(TD, bval, indexing="ij")
    G = required_gradient(B, T, delta)
    fig, ax = plt.subplots(figsize=(FIG_W, 0.40 * FIG_W), constrained_layout=True)
    im = ax.imshow(G, cmap=CMAP_WARM, origin="lower", aspect="auto", vmin=0, vmax=G.max())
    for ti in range(len(TD)):
        for bi in range(len(bval)):
            ax.text(bi, ti, f"{G[ti, bi]:.0f}", ha="center", va="center",
                    color="white" if G[ti, bi] > 0.55 * G.max() else INK)
    m80 = feasibility_mask(80, TD, bval, delta)
    for ti, bi in zip(*np.where(~m80)):
        ax.add_patch(Rectangle((bi - .5, ti - .5), 1, 1, fill=False, edgecolor=INK,
                               hatch="////", lw=0, alpha=0.35))
    _grid_axes(ax, TD, bval)
    ax.set_xlabel("b (ms/µm²)")
    ax.set_ylabel("TD (ms)")
    fig.colorbar(im, ax=ax, label="Required gradient (mT/m)", shrink=0.9)
    fig.savefig(os.path.join(FIG_DIR, "fig_feasibility.png"), dpi=300)
    plt.close(fig)


def _pair_matrix_panel(ax, sub, names, G, vmax, wrap=11):
    """Matrice des paires a Gmax = G : grille n x n, triangle inferieur.

    Diagonale : nom de chaque phenotype, dans une case gris fonce (hors de la
    rampe chaude du CNR, pour qu'elle ne se lise pas comme une valeur). Une paire
    se lit en croisant la ligne d'un phenotype et la colonne d'un autre.
    Cases de paires : protocole (b*, plage de TD*) en gras, CNR* dessous ; les
    paires sous CNR_MIN sont grisees sans protocole (optimum non determine).
    Tailles de police du protocole des figures : 9 pt (8 pt pour le CNR,
    information secondaire deja portee par la couleur). wrap : largeur de coupure
    des noms de la diagonale, a reduire quand les cases sont plus petites.
    """
    n = len(names)
    M = np.full((n, n), np.nan)
    for k, name in enumerate(names):
        ax.add_patch(Rectangle((k - .5, k - .5), 1, 1, facecolor=DIAG_FILL,
                               edgecolor="white", lw=2))
        # Coupure entre les mots ou apres un trait d'union, jamais au milieu d'un mot
        txt = textwrap.fill(LABEL[name], wrap, break_long_words=False)
        # Petites cases (wrap < 11) : graisse normale, plus etroite, pour rester a 9 pt
        ax.text(k, k, txt, ha="center", va="center", color="white",
                fontweight="bold" if wrap >= 11 else "normal")
    for i in range(1, n):
        for j in range(i):
            r = sub.loc[(f"{names[j]}_vs_{names[i]}", G)]
            if r.CNR_star < CNR_MIN:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=INFEASIBLE,
                                       edgecolor="white", lw=2))
                ax.text(j, i, f"CNR < 1\n({r.CNR_star:.2f})", ha="center", va="center",
                        fontsize=8, color=MUTED)
                continue
            M[i, j] = r.CNR_star
            dark = r.CNR_star > 0.55 * vmax
            ink, sub_ink = ("white", "#f6dccb") if dark else (INK, "#5a3a2a")
            ax.text(j, i - 0.10, f"b = {r.b_star:g}\nTD {r.TD_range}", ha="center",
                    va="center", fontweight="bold", linespacing=1.2, color=ink)
            ax.text(j, i + 0.34, f"CNR {r.CNR_star:.2f}", ha="center", va="center",
                    fontsize=8, color=sub_ink)
    im = ax.imshow(M, cmap=CMAP_WARM, vmin=CNR_MIN, vmax=vmax)
    for k in range(n + 1):                             # liseres blancs entre les cases
        ax.axhline(k - .5, color="white", lw=2)
        ax.axvline(k - .5, color="white", lw=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-.5, n - .5)
    ax.set_ylim(n - .5, -.5)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def fig_pair_matrix(df, names, level):
    """Fig 4A : 80 mT/m seul. Supplement : 80 et 300 mT/m empiles.

    Le supplement empile les deux matrices : cote a cote sur 16 cm, les cases
    feraient ~1.1 cm et le texte devrait descendre a 5-6 pt, hors protocole.
    Hauteur 24 cm = hauteur de texte d'une page A4 a marges de 2.5 cm.
    """
    sub = df[df.level == level].set_index(["key", "Gmax"])
    vmax = sub.CNR_star.max()

    fig, ax = plt.subplots(figsize=(FIG_W, 0.86 * FIG_W), constrained_layout=True)
    im = _pair_matrix_panel(ax, sub, names, 80, vmax)
    # Barre de couleur de la hauteur exacte de la matrice (coordonnees relatives a l'axe)
    fig.colorbar(im, cax=ax.inset_axes([1.03, 0, 0.035, 1]), label="CNR*")
    fig.savefig(os.path.join(FIG_DIR, f"fig_pair_matrix_L{level}.png"), dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(FIG_W, 24.0 / 2.54), constrained_layout=True)
    # Marge basse pour le dernier chiffre de la barre de couleur, alignee sur la matrice B
    fig.get_layout_engine().set(rect=(0, 0.012, 1, 0.988))
    for ax, G, letter in zip(axes, (80, 300), "AB"):
        im = _pair_matrix_panel(ax, sub, names, G, vmax, wrap=7)
        ax.set_title(f"({letter})  Gmax = {G} mT/m", loc="left", fontsize=12,
                     fontweight="bold", color=INK)
    # Une seule barre (meme echelle pour les deux), du haut de la matrice A au bas de
    # la matrice B : positions lues apres la mise en page, puis mise en page figee.
    fig.canvas.draw()
    p0, p1 = axes[0].get_position(), axes[1].get_position()
    fig.set_layout_engine("none")
    cax = fig.add_axes([p0.x1 + 0.03, p1.y0, 0.03, p0.y1 - p1.y0])
    fig.colorbar(im, cax=cax, label="CNR*")
    fig.savefig(os.path.join(FIG_DIR, f"fig_pair_matrix_L{level}_80vs300.png"), dpi=300)
    plt.close(fig)


def fig_landscapes(maps, df, pairs, level, TD, bval, delta):
    """Supplement S11 : paysages de CNR des 15 paires (3 colonnes x 5 lignes)."""
    m80 = feasibility_mask(80, TD, bval, delta)
    fig, axes = plt.subplots(5, 3, figsize=(FIG_W, 1.45 * FIG_W), constrained_layout=True,
                             sharex=True, sharey=True)
    sub = df[df.level == level].set_index(["key", "Gmax"])
    for ax, (a, b) in zip(axes.flat, pairs):
        key = f"{a}_vs_{b}"
        full = maps[(key, level, 300)]
        r3, r8 = sub.loc[(key, 300)], sub.loc[(key, 80)]
        im = ax.imshow(full / r3.CNR_star, cmap=CMAP_WARM, origin="lower", aspect="auto",
                       vmin=0, vmax=1)
        _hatch_infeasible(ax, m80)
        bi3, ti3 = list(bval).index(r3.b_star), list(TD).index(r3.TD_star)
        bi8, ti8 = list(bval).index(r8.b_star), list(TD).index(r8.TD_star)
        ax.plot(bi3, ti3, "o", ms=7, mfc="none", mec="white", mew=2)
        ax.plot(bi3, ti3, "o", ms=7, mfc="none", mec=INK, mew=1)
        ax.plot(bi8, ti8, "*", ms=10, mfc="white", mec=INK, mew=0.8)
        _grid_axes(ax, TD, bval, every_b=2)
        # CNR* a droite de la ligne TD = 30 ms : zone infaisable a 80 mT/m sur tous les
        # panneaux, ou ne tombe aucun optimum (TD = 20 ms en porte un, Treatment/Necrosis)
        ax.text(len(bval) - 0.6, 1.0, f"CNR* {r8.CNR_star:.2f}", ha="right", va="center",
                color=INK, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        ax.set_title(f"{FIG_LABEL[a]} /\n{FIG_LABEL[b]}",
                     loc="left", color=INK, linespacing=1.1)
    for ax in axes[-1]:
        ax.set_xlabel("b (ms/µm²)")
    for ax in axes[:, 0]:
        ax.set_ylabel("TD (ms)")
    fig.colorbar(im, ax=axes, label="CNR / CNR* at 300 mT/m", orientation="horizontal",
                 shrink=0.5, aspect=35)
    fig.savefig(os.path.join(FIG_DIR, f"fig_cnr_landscapes_L{level}.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
