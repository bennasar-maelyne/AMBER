"""
Faisabilite materielle des couples (b, TD) pour une sequence PGSE (tache P3.2).

Unites : b en ms/um^2, TD = Delta et delta en ms, G en mT/m.

Stejskal-Tanner avec impulsions rectangulaires :
    b = gamma^2 G^2 delta^2 (Delta - delta/3)
Les rampes sont ignorees : le gradient calcule est une borne BASSE du gradient
reellement necessaire, donc le masque est optimiste (un couple juge faisable
peut ne pas l'etre sur une machine reelle). Limite a ecrire dans les Methodes.

Orientation : les cartes de CNR d'opt_engine sont en [TD, b], les masques aussi.
"""

import numpy as np

GAMMA = 2.675e8          # rapport gyromagnetique du proton, rad s^-1 T^-1
GMAX_CLASSES = {80: "High-end clinical 3 T (Gmax = 80 mT/m)",
                300: "Connectom (Gmax = 300 mT/m)"}


def required_gradient(b, TD, delta):
    """Gradient (mT/m) necessaire pour atteindre b a (TD, delta) donnes."""
    b_si = np.asarray(b, dtype=float) * 1e9            # ms/um^2 -> s/m^2
    Delta_s = np.asarray(TD, dtype=float) * 1e-3
    delta_s = float(delta) * 1e-3
    if np.any(Delta_s <= delta_s / 3):
        raise ValueError("Delta doit depasser delta/3.")
    G = np.sqrt(b_si / (GAMMA ** 2 * delta_s ** 2 * (Delta_s - delta_s / 3)))
    return G * 1e3


def feasibility_mask(Gmax, TD, bval, delta):
    """Booleen [n_TD, n_b] : True ou le couple (b, TD) est atteignable avec Gmax."""
    T, B = np.meshgrid(TD, bval, indexing="ij")
    return required_gradient(B, T, delta) <= Gmax


def apply_mask(cnr_map, Gmax, TD, bval, delta):
    """Copie d'une carte de CNR [n_TD, n_b] avec les couples infaisables a NaN."""
    out = np.array(cnr_map, dtype=float, copy=True)
    out[~feasibility_mask(Gmax, TD, bval, delta)] = np.nan
    return out
