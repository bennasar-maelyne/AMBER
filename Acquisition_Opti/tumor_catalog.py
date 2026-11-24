"""
Catalogue des phenotypes tumoraux pour l'optimisation de l'acquisition DWI (v2).

Chaque entree donne les bornes du tirage LHS de opt_engine.py. Justification
complete, sources et iterations : Paper-revision/catalogue_v2_justification.md
(base du supplement S1). Les plages de Dex ont ete calees pour que l'ADC simule
(b = 1 ms/um^2, TD = 20 ms) tombe dans les plages publiees (debut de P2.2).

Parametres tires : [f, Dex, rmean, cv] (+ kappa_dead, f_alive pour Necrosis).
La dispersion est donnee en cv = rsd / rmean, convertie en rsd au tirage
(opt_engine.sample_phenotype) : le bord de la LUT est en cv.

Contraintes de la LUT V5 : f <= 0.60 (plafond d'empaquetage), cv <= 0.58,
rmean dans [2, 20] um, Dex dans [0.5, 3] um^2/ms.

Ancrage commun : TRACED (Marchant et al. 2026, ref 8) et notre Section 3.2
(gliome IDH-mute : f_eff 0.08-0.16, Dex 1.69-1.97, cv 0.11-0.14).
T2 n'est plus un attribut de phenotype : T2 = 100 ms fixe (decision D0.5).
"""

import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT     = os.path.abspath(os.path.join(THIS_DIR, ".."))

# Une seule LUT depuis la campagne de 09/2026, avec deux blocs a l'interieur
# (voir l'en-tete d'opt_engine.py) :
#   bloc "S" -- entrees a f_alive == 1, triangulees en 4D, pour les cinq
#               phenotypes non necrotiques ;
#   bloc "N" -- toutes les entrees, triangulees en 6D, pour Necrosis.
# Les deux anciens fichiers (lookup_table_optim.mat, lookup_table_two_pop.mat de
# 2026) ne sont PLUS utilisables : leur empaquetage n'a jamais tourne, f y etait
# ecrete a 0.2697 et rsd fige (Paper-revision/p1_1_findings.md).
LUT_PATH = os.path.join(ROOT, "Acquisition_Opti", "lookup_table_V5_optimisation.mat")

# ── Catalog ────────────────────────────────────────────────────────────────────
# Chaque entree :
#   name   : identifiant (noms de fichiers) ; label : nom affiche
#   block  : "S" (mono-population, 4D) ou "N" (deux populations, 6D)
#   bounds : {param: (min, max)} sur f, Dex, rmean, cv (+ kappa_dead, f_alive)
#   ref    : sources principales (detail dans catalogue_v2_justification.md)

CATALOG = [
    {
        "name":  "edema",
        "block": "S",
        "label": "Edema",
        "bounds": {
            "f":     (0.05, 0.20),   # tissu infiltre peu dense (TRACED f_c 0.10-0.18 ; Sec. 3.2 f_eff 0.08-0.16)
            "Dex":   (1.6,  2.4),    # effectif ; eau extracellulaire accrue -> ADC 1.24-1.84 (lit. 1.30-1.75)
            "rmean": (5.0,  10.0),   # TRACED mu_r 5.7-7.7 um
            "cv":    (0.10, 0.30),   # TRACED sigma_r/mu_r ~0.15-0.20 ; Sec. 3.2 0.11-0.14
        },
        "color": "#4878d0",
        "ref": "TRACED 2026; Sec. 3.2; Guzman et al. 2008; Lee et al. 2011",
    },
    {
        "name":  "cyst",
        "block": "S",
        "label": "Cyst",
        "bounds": {
            "f":     (0.002, 0.03),  # quelques cellules en suspension ; borne basse = LUT
            "Dex":   (2.2,   3.0),   # liquide proteique -> eau libre a 37 C
            "rmean": (5.0,  10.0),   # quasi inertes a f <= 0.03 ; alignes sur Edema
            "cv":    (0.10,  0.30),
        },
        "color": "#6acc65",
        "ref": "Hakyemez et al. 2005 (ADC kysto-necrotique 2.36 +- 0.46); ADC kystes tumoraux > 2.6",
    },
    {
        "name":  "large_cells",
        "block": "S",
        "label": "Large cells",
        "bounds": {
            "f":     (0.30, 0.60),   # coeur de GBM 0.5-0.6 (TRACED) ; Josh 0.30-0.65 ; plafond LUT
            "Dex":   (1.3,  2.3),    # TRACED D_ec 1.3-2.0
            "rmean": (8.0,  16.0),   # zones a grosses cellules TRACED 6-10 ; Josh 5-16 ; disjoint de Small cells
            "cv":    (0.30, 0.55),   # pleomorphisme (Josh 0.35-0.70), plafonne par la LUT
        },
        "color": "#d65f5f",
        # Limite : les cellules geantes du GBM a cellules geantes (50-81 um) sont hors LUT.
        "ref": "TRACED 2026; van den Elshout et al. 2023 (ADC TP 1.32 +- 0.31)",
    },
    {
        "name":  "small_cells",
        "block": "S",
        "label": "Small cells",
        "bounds": {
            "f":     (0.45, 0.60),   # tumeur dense ; Josh 0.4-0.7, plafond LUT
            "Dex":   (1.2,  2.0),    # entrave portee par la geometrie -> ADC 0.48-0.77 (lit. ~0.6-0.7)
            "rmean": (4.0,  7.0),    # Josh 4-8 ; TRACED rayon reduit pres du coeur a f eleve
            "cv":    (0.10, 0.30),   # monomorphe (Josh)
        },
        "color": "#ee854a",
        "ref": "TRACED 2026; Barajas et al. 2010; Schob et al. 2016 (PCNSL); medulloblastome",
    },
    {
        # Cadrage : changements lies au traitement (necrose radique, gliose,
        # fibrose), question clinique progression vs effet du traitement.
        "name":  "fibrosis",
        "block": "S",
        "label": "Treatment-related changes",
        "bounds": {
            "f":     (0.05, 0.30),   # faible cellularite (Josh ligne 4)
            "Dex":   (1.6,  2.2),    # effectif ; ADC 1.21-1.76 vs TRA 1.53 +- 0.28
            "rmean": (8.0,  12.0),   # cellules reactives (Josh ligne 4)
            "cv":    (0.40, 0.55),   # population mixte (Josh 0.40-0.90), plafond LUT
        },
        "color": "#956cb4",
        "ref": "van den Elshout et al. 2023 (Cancers 15:4990, PMC10605800); histologie necrose radique PMC7410592",
    },
    {
        "name":  "necrosis",
        "block": "N",
        "label": "Necrosis",
        "bounds": {
            "f":     (0.20, 0.45),   # densite en zone necrotique ~72-77 % du tissu viable (Eidel 2017)
                                      # appliquee a des f tumoraux de 0.3-0.6
            "Dex":   (1.5,  2.8),    # ADC du noyau necrotique 1.3-2.4 (tres disperse)
            "rmean": (5.0,  10.0),   # rayon des cellules vivantes ; mortes = 1.2 x (choix du modele)
            "cv":    (0.15, 0.40),
            "kappa_dead": (0.15, 0.30),  # um/ms ; membranes tres permeables, tau = r/3k ~ 7-20 ms
            "f_alive":    (0.20, 0.40),  # ordre de grandeur : 30 % des biopsies de la zone
                                          # necrotique contiennent du tissu viable (Eidel 2017)
        },
        "color": "#8c564b",
        "ref": "Eidel et al. 2017 (PMC5245878); Hakyemez et al. 2005; refs 26-27 (gonflement)",
    },
]

# ── Controle de couverture ────────────────────────────────────────────────────

def check_coverage(params=None, verbose=True):
    """Verifie que les bornes du catalogue tiennent dans ce que la LUT couvre.

    Prend les params REELS de la LUT plutot qu'une table de constantes ecrite a
    la main : celle-ci annonçait f jusqu'a 1.0 alors que l'empaquetage plafonne
    physiquement vers 0.63-0.69 selon la polydispersite. Un phenotype qui deborde
    ne produit pas d'erreur visible -- ses echantillons tombent hors de
    l'enveloppe convexe et sont silencieusement ecartes.
    """
    if params is None:
        from opt_engine import load_lut
        params = load_lut(LUT_PATH)[0]
    noms = ["f", "Dex", "rmean", "rsd", "kappa_dead", "f_alive"]
    lut = {n: (float(params[:, k].min()), float(params[:, k].max()))
           for k, n in enumerate(noms)}
    cv = params[:, 3] / params[:, 2]
    lut["cv"] = (float(cv.min()), float(cv.max()))
    ok = True
    for p in CATALOG:
        for param, (lo, hi) in p["bounds"].items():
            llo, lhi = lut[param]
            if lo < llo - 1e-9 or hi > lhi + 1e-9:
                ok = False
                if verbose:
                    print(f"  [DEBORDE] {p['name']}.{param} : [{lo}, {hi}] sort de "
                          f"la couverture LUT [{llo:.4f}, {lhi:.4f}] -- les "
                          f"echantillons concernes seront ecartes")
    if verbose and ok:
        print("  Couverture : toutes les bornes du catalogue sont dans la LUT.")
    return ok


def get_phenotype(name):
    """Return catalog entry by name."""
    for p in CATALOG:
        if p["name"] == name:
            return p
    raise KeyError(f"Phenotype '{name}' not found in catalog.")


if __name__ == "__main__":
    print(f"Catalog: {len(CATALOG)} phenotypes\n")
    for p in CATALOG:
        print(f"  {p['label']}")
        for param, (lo, hi) in p["bounds"].items():
            print(f"    {param:6s} : [{lo}, {hi}]")
        for param, val in p.get("fixed", {}).items():
            print(f"    {param:6s} : {val}  (fixed)")
        print(f"    ref    : {p['ref']}")
        print()
    print("-" * 50)
    check_coverage()
