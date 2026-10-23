"""
Optimization engine for DWI acquisition parameters.

For each pair of tumor phenotypes (from tumor_catalog.py), computes CNR on the
full (b-value, TD) grid, using Latin Hypercube Sampling to cover each
phenotype's parameter space.

Un seul fichier de LUT, deux triangulations (tache P3.1 du plan)
----------------------------------------------------------------
La campagne regeneree en 09/2026 produit UN fichier a deux blocs, la ou il y
avait auparavant deux fichiers (lookup_table_optim.mat en 4D et
lookup_table_two_pop.mat en 6D) :

  bloc S : les entrees a f_alive == 1 exactement. Pas de cellules mortes, donc
           kappa_dead et swelling sont inertes : ce sont de vraies geometries
           mono-population. Triangulees en 4D sur [f, Dex, rmean, rsd], ce qui
           sert les cinq phenotypes non necrotiques.
  bloc N : toutes les entrees, triangulees en 6D sur
           [f, Dex, rmean, rsd, kappa_dead, f_alive], pour Necrosis.

Pourquoi garder le bloc S en 4D plutot que tout interroger en 6D : la densite
d'interpolation vaut N^(1/d), soit 5.7 points par dimension en 4D contre 3.2 en
6D. Mesure sur une fonction test lisse (Paper-revision/check_blockS_value.py) :
erreur mediane 0.006 via le bloc S contre 0.081 via le 6D a f_alive = 1, un
facteur 14. La cause est geometrique -- f_alive = 1 est une FACE du bord de
l'hypercube 6D, et les simplexes qui la touchent plongent vers l'interieur ou le
signal est tres different. On ne la compense pas en densifiant : il faudrait
5.7^6 ~ 34 000 simulations pour egaler la densite du bloc S.

Consequence : la tache P1.4 du plan (coherence entre les deux LUT) devient sans
objet, les deux blocs venant du meme fichier et de la meme campagne.

Necrosis echantillonne desormais kappa_dead et f_alive au lieu de les fixer
(decision D0.4) : ce sont des dimensions libres de la LUT, les echantillonner ne
coute rien et represente l'incertitude au lieu de la masquer.

Usage:
    python opt_engine.py

Output:
    Acquisition_Opti/results/opt_results.npz
"""

import os
import itertools
import numpy as np
import scipy.io as sio
from scipy.spatial import Delaunay
from scipy.stats.qmc import LatinHypercube

from tumor_catalog import CATALOG

# ── Config — Level 1 (diffusion only) ──────────────────────────────
N_SAMPLES = 500       # LHS samples per phenotype

# Ordre des colonnes de `params` dans la LUT, et donc des bornes du catalogue.
PARAMS_4D = ["f", "Dex", "rmean", "rsd"]
PARAMS_6D = PARAMS_4D + ["kappa_dead", "f_alive"]

THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(THIS_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Config — Level 2 (T2 attenuation + thermal noise) ─────────────────────────
# Set ENABLE_T2_SNR = True to compute SNR-corrected metrics alongside Level 1.
#
# Physical model:
#   S_measured(b, TD) = S_LUT(b, TD) × exp(−TE / T2)   with TE = TD + delta
#   Noise floor: σ_noise = 1 / SNR0  (normalised to S0 at b=0)
#
# T2_MS calibration
#   The validation acquisitions use a fixed TE (independent of TD): the ratio
#   S0(TD=19 ms) / S0(TD=49 ms) ≈ 1.00–1.01 across both patients and both
#   b-shells, whereas T2=100 ms would predict a ratio of 1.35.  T2 cannot
#   therefore be estimated from these data.  T2=100 ms is a round literature
#   value for glioma at 3T — VERIFY and add proper citation before publication.
#   Level 2 models the scenario where the recommended protocol is implemented
#   with a standard PGSE sequence (TE = TD + delta), i.e. longer TD incurs a
#   real T2 penalty.  If a STEAM sequence is used (TE << TD), Level 1 applies.
#
# SNR0 calibration (measured from validation SNR maps, tumour mask)
#   Computed over both patients (P1, P2), both protocols (qb32, qb64) and both
#   TDs (D19, D49), weighted by number of directions (32 or 64):
#     P1 qb32 D19=47.7 | P1 qb32 D49=47.8 | P1 qb64 D19=54.4 | P1 qb64 D49=59.7
#     P2 qb32 D19=36.9 | P2 qb32 D49=36.0 | P2 qb64 D19=41.1 | P2 qb64 D49=46.6
#   Weighted mean (by N_dir): P1=53.9 | P2=41.4 | global=47.7
#   Range: 36–60  |  Weighted mean: 47.7  |  Conservative (25th pct): ~39
ENABLE_T2_SNR = True
T2_MS         = 100.0   # ms — literature value, glioma at 3T (VERIFY: Gu 2021 HGG=127ms, LGG=164ms)
SNR0          = 40.0    # conservative (25th percentile over both patients, both TDs, both protocols)



# ── LUT loading ────────────────────────────────────────────

def _is_hdf5(lut_path):
    # MATLAB -v7.3 files are HDF5 underneath, but they lead with a 128-byte
    # plain-text descriptor before any HDF5-specific bytes -- checking for the
    # raw HDF5 magic number at a fixed offset is not reliable, this text marker
    # is.
    with open(lut_path, "rb") as f:
        return b"MATLAB 7.3" in f.read(128)


def load_lut(lut_path):
    """Charge la LUT et renvoie (params, sig_norm, bval, TD, delta).

    params   : (N, 6) -- [f, Dex, rmean, rsd, kappa_dead, f_alive]
    sig_norm : (N, N_TD, N_BVAL) -- S/S0, moyenne sur les directions
    """
    if _is_hdf5(lut_path):
        import h5py
        with h5py.File(lut_path, "r") as f:
            params = np.array(f["params"]).T
            sig4   = np.transpose(np.array(f["signals_4D"]), (3, 2, 1, 0))
            bval   = np.array(f["sequence"]["bval"]).flatten()
            TD     = np.array(f["sequence"]["TD"]).flatten()
            delta  = float(np.array(f["sequence"]["delta"]).flatten()[0])
    else:
        lut    = sio.loadmat(lut_path, squeeze_me=True)
        params = np.atleast_2d(lut["params"])
        sig4   = np.array(lut["signals_4D"])
        seq    = lut["sequence"]
        bval   = np.asarray(seq["bval"].item()).flatten()
        TD     = np.asarray(seq["TD"].item()).flatten()
        delta  = float(np.asarray(seq["delta"].item()).flatten()[0])

    if params.shape[1] != 6:
        raise ValueError(
            f"{os.path.basename(lut_path)} a {params.shape[1]} colonnes de params, "
            "6 attendues [f, Dex, rmean, rsd, kappa_dead, f_alive]. Une LUT "
            "d'avant la campagne de 09/2026 ? Elles ne sont plus utilisables : "
            "leur empaquetage n'a jamais tourne (voir Paper-revision/p1_1_findings.md).")

    # Moyenne sur les directions. La LUT V5 (build_lut_V5.py) est construite
    # depuis des CSV deja moyennes : son axe des directions vaut 1 et
    # squeeze_me l'a retire.
    sig_avg = sig4.mean(axis=-1) if sig4.ndim == 4 else sig4
    b0 = int(np.where(bval == 0)[0][0])
    sig_norm = sig_avg / sig_avg[:, :, b0][:, :, np.newaxis]
    return params, sig_norm, bval, TD, delta


def build_blocks(params, sig_norm, tol=1e-9):
    """Construit les deux blocs et leurs triangulations.

    Le bloc S regroupe les entrees a f_alive == 1. Parmi elles, plusieurs
    peuvent partager exactement (f, Dex, rmean, rsd) en ne differant que par
    kappa_dead -- qui est inerte quand il n'y a aucune cellule morte. Ce sont
    donc des realisations Monte Carlo de la MEME physique : on les moyenne, ce
    qui reduit le bruit MC au lieu de le propager, et surtout evite des points
    dupliques dans la triangulation, ou Delaunay est mal defini.
    """
    mask_S = params[:, 5] >= 1.0 - tol
    if mask_S.sum() < 50:
        raise ValueError(
            f"Seules {mask_S.sum()} entrees ont f_alive == 1 : le bloc S est "
            "absent ou trop maigre. La LUT vient-elle bien de la campagne "
            "'optimisation' (design hypercube), qui l'inclut ?")

    P4 = params[mask_S][:, :4]
    S4 = sig_norm[mask_S]
    uniq, inv = np.unique(np.round(P4, 9), axis=0, return_inverse=True)
    inv = inv.ravel()
    counts = np.bincount(inv, minlength=len(uniq))
    S4_avg = np.zeros((len(uniq),) + S4.shape[1:])
    np.add.at(S4_avg, inv, S4)
    S4_avg /= counts.reshape((-1,) + (1,) * (S4.ndim - 1))

    print(f"  bloc S : {int(mask_S.sum())} entrees a f_alive = 1 -> "
          f"{len(uniq)} points distincts en 4D "
          f"({int((counts > 1).sum())} groupes moyennes)")
    print(f"  bloc N : {len(params)} entrees en 6D")

    return {
        "S": dict(params=uniq, sig=S4_avg, tri=Delaunay(uniq), dim=4),
        "N": dict(params=params, sig=sig_norm, tri=Delaunay(params), dim=6),
    }


# ── Delaunay interpolation ─────────────────────────────────────

def interpolate_batch(params_samples, block, f_min=0.0):
    """Interpolation barycentrique d'un lot de points, en 4D ou en 6D.

    NaN hors enveloppe convexe et pour f < f_min, qu'opt_engine ecarte ensuite.
    f_min valait 0.007, garde-fou des anciennes LUT qui echouaient a f = 0. La
    LUT V5 descend proprement a f = 0.002 : le seuil vidait le bas de Cyst
    (18 % des tirages) et biaisait ses f vers le haut. C'est desormais
    l'enveloppe convexe seule qui borne le domaine.
    """
    P, S, tri = block["params"], block["sig"], block["tri"]
    n = params_samples.shape[0]
    out = np.full((n,) + S.shape[1:], np.nan)

    keep = params_samples[:, 0] >= f_min
    idx  = np.where(keep)[0]
    if idx.size == 0:
        return out

    pts = params_samples[idx]
    si  = tri.find_simplex(pts)
    inside = si != -1
    n_out = int((~inside).sum())
    if n_out:
        print(f"  [WARNING] {n_out}/{n} samples outside LUT convex hull -> NaN")

    ok = idx[inside]
    if ok.size:
        verts  = tri.simplices[si[inside]]
        coords = P[verts]
        T = np.transpose(coords[:, 1:] - coords[:, :1], (0, 2, 1))
        v = pts[inside] - coords[:, 0]
        try:
            tail = np.linalg.solve(T, v[..., None])[..., 0]
        except np.linalg.LinAlgError:
            tail = np.stack([np.linalg.lstsq(T[k], v[k], rcond=None)[0]
                             for k in range(len(v))])
        bc = np.concatenate([1.0 - tail.sum(axis=1, keepdims=True), tail], axis=1)
        out[ok] = np.einsum("nv,nv...->n...", bc, S[verts])
    return out


# ── Latin Hypercube Sampling ──────────────────────────────────

def phenotype_params(phenotype):
    """Les noms de parametres d'un phenotype, dans l'ordre des colonnes."""
    return PARAMS_6D if phenotype.get("block", "S") == "N" else PARAMS_4D


def sample_phenotype(phenotype, n=N_SAMPLES, seed=42):
    """Tirage LHS dans les bornes du phenotype.

    4 dimensions pour les phenotypes non necrotiques, 6 pour Necrosis, dont
    kappa_dead et f_alive sont desormais ECHANTILLONNES et non plus fixes
    (decision D0.4 du plan) : ce sont des axes libres de la LUT, les
    echantillonner represente l'incertitude au lieu de la masquer.

    La dispersion des rayons est tiree en cv = rsd/rmean (catalogue v2) puis
    convertie en rsd, colonne attendue par la LUT : le bord de la LUT est en cv
    (0.05 - 0.58), alors qu'un tirage independant de rsd et rmean peut produire
    des cv hors LUT (rmean = 3, rsd = 3 -> cv = 1).
    """
    names  = ["cv" if p == "rsd" else p for p in phenotype_params(phenotype)]
    bounds = phenotype["bounds"]
    manquant = [p for p in names if p not in bounds]
    if manquant:
        raise KeyError(f"{phenotype['name']} : bornes manquantes pour {manquant}")
    lows  = np.array([bounds[p][0] for p in names])
    highs = np.array([bounds[p][1] for p in names])
    unit  = LatinHypercube(d=len(names), seed=seed).random(n=n)
    samples = lows + unit * (highs - lows)
    samples[:, 3] *= samples[:, 2]                    # cv -> rsd = cv * rmean
    return samples

# ── Discrimination metrics ─────────────────────────────────────────────────────

def discrimination_metrics(sigs_A, sigs_B):
    """
    Compute CNR at every (TD, bval) grid point.

    Parameters
    ----------
    sigs_A, sigs_B : (N_samples, N_TD, N_BVAL) — NaN-free expected

    Returns
    -------
    CNR : (N_TD, N_BVAL)
    """
    N_TD, N_BVAL = sigs_A.shape[1], sigs_A.shape[2]
    CNR = np.full((N_TD, N_BVAL), np.nan)

    for ti in range(N_TD):
        for bi in range(N_BVAL):
            a = sigs_A[:, ti, bi]
            b = sigs_B[:, ti, bi]
            if np.isnan(a).any() or np.isnan(b).any():
                continue

            mu_a, mu_b = a.mean(), b.mean()
            std_a, std_b = a.std(), b.std()

            denom = np.sqrt(std_a**2 + std_b**2 + 1e-12)
            if denom < 1e-10:
                continue

            CNR[ti, bi] = abs(mu_a - mu_b) / denom

    return CNR


# ── Level 2: T2 + SNR correction ──────────────────────────────────────────────

def discrimination_metrics_snr(sigs_A, sigs_B, TD_arr, delta_ms, t2_ms, snr0):
    """
    Level 2: CNR / Cohen's d / AUC corrected for T2 attenuation and thermal noise.

    Physical model
    --------------
    LUT signals are S(b,TD)/S0(b=0,TD): pure diffusion ratios, T2-independent
    (T2 cancels in the ratio since numerator and denominator share the same TE).

    Thermal noise σ_thermal is constant in absolute MRI units.  Relative to
    S0(TD) ∝ exp(−TE/T2), it grows with TD:

        σ_noise(TD) = (1/snr0) × exp((TE(TD) − TE_ref) / T2)
                      with TE = TD + delta,  TE_ref = TD_arr[0] + delta

    Biological variance σ_bio is T2-independent (it reflects microstructural
    spread, not T2).  Total variance:

        σ_total_X(TD)² = σ_bio_X² + σ_noise(TD)²

    This is algebraically equivalent to the "T2 on signal" formulation
    S_meas = S_LUT × exp(−TE/T2) with σ_noise_abs = exp(−TE_ref/T2)/snr0,
    but more natural given the per-TD normalisation of the LUT.

    Two usage modes (controlled externally via t2_ms):
      - Single T2: one value for all phenotypes → isolates the TE penalty
      - Per-pathology T2: pass the phenotype-specific T2 to account for
        differences in T2 between tissue types

    Parameters
    ----------
    sigs_A, sigs_B : (N_samples, N_TD, N_BVAL)  — Level 1 signals (S/S0)
    TD_arr         : (N_TD,)                     — diffusion times (ms)
    delta_ms       : float                       — gradient pulse width (ms)
    t2_ms          : float                       — tissue T2 (ms); single value
                                                   or the mean T2 for this pair
    snr0           : float                       — SNR at b=0, shortest TD

    Returns
    -------
    CNR : (N_TD, N_BVAL)
    """
    N_TD, N_BVAL = sigs_A.shape[1], sigs_A.shape[2]
    CNR = np.full((N_TD, N_BVAL), np.nan)

    # Reference TE: shortest TD in the grid (SNR0 is calibrated here)
    te_ref = TD_arr[0] + delta_ms

    for ti in range(N_TD):
        te = TD_arr[ti] + delta_ms
        # Thermal noise in per-TD normalised units grows with TD because
        # S0(TD) ∝ exp(−TE/T2) while σ_thermal stays constant.
        sigma_noise = (1.0 / snr0) * np.exp((te - te_ref) / t2_ms)

        for bi in range(N_BVAL):
            a = sigs_A[:, ti, bi]
            b = sigs_B[:, ti, bi]
            if np.isnan(a).any() or np.isnan(b).any():
                continue

            mu_a, mu_b = a.mean(), b.mean()

            # Total variance: biological variability (T2-independent) + TD-dependent noise
            var_a = a.std() ** 2 + sigma_noise ** 2
            var_b = b.std() ** 2 + sigma_noise ** 2

            denom = np.sqrt(var_a + var_b)
            if denom < 1e-10:
                continue

            CNR[ti, bi] = abs(mu_a - mu_b) / denom

    return CNR


# ── Level 3: per-phenotype T2 ──────────────────────────────────────────────────

def discrimination_metrics_snr_t2(sigs_A, sigs_B, TD_arr, delta_ms,
                                   t2_A, t2_B, snr0):
    """
    Level 3: CNR with phenotype-specific T2 values (Option B).

    Each tissue type has its own T2, so the T2/TE noise penalty differs
    between phenotype A and phenotype B.

        σ_noise_X(TD) = (1/snr0) × exp((TE(TD) − TE_ref) / T2_X)

    This reflects a scenario where phenotype-specific T2 priors are assumed
    (e.g. from a T2 map or literature values) to optimise the acquisition.
    T2-dependent noise is otherwise identical to Level 2.

    Parameters
    ----------
    sigs_A, sigs_B : (N_samples, N_TD, N_BVAL)  — Level 1 signals (S/S0)
    TD_arr         : (N_TD,)
    delta_ms       : float
    t2_A, t2_B    : float  — T2 (ms) for phenotype A and B respectively
    snr0           : float

    Returns
    -------
    CNR : (N_TD, N_BVAL)
    """
    N_TD, N_BVAL = sigs_A.shape[1], sigs_A.shape[2]
    CNR   = np.full((N_TD, N_BVAL), np.nan)
    te_ref = TD_arr[0] + delta_ms

    for ti in range(N_TD):
        te = TD_arr[ti] + delta_ms
        sigma_A = (1.0 / snr0) * np.exp((te - te_ref) / t2_A)
        sigma_B = (1.0 / snr0) * np.exp((te - te_ref) / t2_B)

        for bi in range(N_BVAL):
            a = sigs_A[:, ti, bi]
            b = sigs_B[:, ti, bi]
            if np.isnan(a).any() or np.isnan(b).any():
                continue
            mu_a, mu_b = a.mean(), b.mean()
            var_a = a.std() ** 2 + sigma_A ** 2
            var_b = b.std() ** 2 + sigma_B ** 2
            denom = np.sqrt(var_a + var_b)
            if denom < 1e-10:
                continue
            CNR[ti, bi] = abs(mu_a - mu_b) / denom

    return CNR



# ── Main ──────────────────────────────────────────────────

def run():
    from tumor_catalog import LUT_PATH

    if not os.path.exists(LUT_PATH):
        raise FileNotFoundError(
            f"LUT introuvable : {LUT_PATH}\n"
            "Elle est produite par lut_extraction_necrosis.m a la fin de la "
            "campagne d'optimisation. Copier le .mat dans le depot avant de "
            "supprimer le dossier des geometries.")

    print(f"Chargement de la LUT : {os.path.basename(LUT_PATH)}")
    params, sig_norm, bval, TD, delta = load_lut(LUT_PATH)
    print(f"  {params.shape[0]} entrees | b-values: {bval} | TD: {TD} ms | delta: {delta} ms")
    blocks = build_blocks(params, sig_norm)

    # b = 0 exclu de la grille de discrimination (signal ~ 1 partout)
    b0_idx    = int(np.where(bval == 0)[0][0])
    bval_use  = np.delete(bval, b0_idx)
    b_use_idx = [i for i in range(len(bval)) if i != b0_idx]

    print(f"\nTirage de {N_SAMPLES} points LHS par phenotype...")
    pheno_signals, pheno_samples = {}, {}
    for pheno in CATALOG:
        name  = pheno["name"]
        block = blocks[pheno.get("block", "S")]
        samples = sample_phenotype(pheno, n=N_SAMPLES)
        pheno_samples[name] = samples

        sigs = interpolate_batch(samples, block)[:, :, b_use_idx]
        valid = ~np.isnan(sigs).any(axis=(1, 2))
        if not valid.all():
            print(f"  {name}: {int((~valid).sum())} echantillons hors enveloppe, ecartes "
                  f"({100*(~valid).mean():.1f} %)")
        pheno_signals[name] = sigs[valid]
        print(f"  {name}: {int(valid.sum())} echantillons valides "
              f"(bloc {pheno.get('block', 'S')}, {block['dim']}D)")

    print("\nMetriques de discrimination, toutes paires...")
    pairs   = list(itertools.combinations([p["name"] for p in CATALOG], 2))
    results = {}
    for a, b in pairs:
        CNR = discrimination_metrics(pheno_signals[a], pheno_signals[b])
        results[f"{a}_vs_{b}"] = dict(CNR=CNR, sigs_A=pheno_signals[a],
                                      sigs_B=pheno_signals[b])
        td, bi = np.unravel_index(np.nanargmax(CNR), CNR.shape)
        print(f"  {a} vs {b}: CNR max {CNR[td, bi]:.3f} "
              f"@ b={bval_use[bi]:.2f} ms/um2, TD={TD[td]:.0f} ms")

    results_snr = {}
    if ENABLE_T2_SNR:
        print(f"\n-- Niveau 2 : T2={T2_MS} ms, SNR0={SNR0}, delta={delta} ms --")
        for a, b in pairs:
            CNR = discrimination_metrics_snr(pheno_signals[a], pheno_signals[b],
                                             TD, delta, T2_MS, SNR0)
            results_snr[f"{a}_vs_{b}"] = dict(CNR=CNR)
            td, bi = np.unravel_index(np.nanargmax(CNR), CNR.shape)
            print(f"  {a} vs {b}: CNR max {CNR[td, bi]:.3f} "
                  f"@ b={bval_use[bi]:.2f} ms/um2, TD={TD[td]:.0f} ms")

    out_path = os.path.join(RESULTS_DIR, "opt_results.npz")
    save = dict(bval_use=bval_use, TD=TD, delta=np.array([delta]),
                pheno_names=np.array([p["name"] for p in CATALOG]),
                snr__enabled=np.array([ENABLE_T2_SNR]),
                snr__T2_MS=np.array([T2_MS]), snr__SNR0=np.array([SNR0]))
    for key, val in results.items():
        save[f"{key}__CNR"]    = val["CNR"]
        save[f"{key}__sigs_A"] = val["sigs_A"]
        save[f"{key}__sigs_B"] = val["sigs_B"]
    for key, val in results_snr.items():
        save[f"snr__{key}__CNR"] = val["CNR"]
    np.savez(out_path, **save)
    print(f"\nResultats -> {out_path}")
    return results, results_snr, bval_use, TD


if __name__ == "__main__":
    run()
