#!/usr/bin/env python3
"""Generation des geometries pour le code CUDA, portage Python de
`cellsize_sphere_PGSE_geometry_generation_V4.m` + `lib/packing/packsph_necrosis.m`.

Deux campagnes, qui ne different QUE par les parametres et la sequence d'acquisition :

  validation    LUT de validation (LUT1). Bloc a une seule population (f_alive = 1) :
                1024 points Sobol 4D + 16 coins = 1040 spheres. Bornes de validation
                (Dex >= 1.0). Sequence CLINIQUE : TD = 19 / 49 ms, delta = 8 ms,
                b = 0 + les 13 b-values cliniques, 64 directions.
                -> AMBER_maelyne/lognorm_population_V5_validation

  necrosis_fix  Regeneration des 1576 spheres a cellules mortes de la campagne
                d'optimisation V5 (bloc necrose + bras kappa_alive et swelling_factor),
                touchees par le defaut d'alignement des etiquettes (voir plus bas).
                Memes parametres que l'original, memes numeros de sphere. Sequence
                d'OPTIMISATION : TD = 20 / 30 / 45 / 60 / 80 ms, delta = 10 ms,
                11 b-values, 6 directions.
                -> AMBER_maelyne/lognorm_population_V5_optimisation_necrosisfix

Pourquoi ce portage (2026-11-18)
--------------------------------
Licence MATLAB indisponible (erreur -15) et Octave ~50x plus lent sur la table de
voxels. Le packer (code C de Donev, lib/packing/spheres_poly/spheres.exe) est appele
tel quel ; seul le code MATLAB est porte. Fidelite verifiee a l'octet par
test_regression_matlab.py contre les sorties MATLAB. Seuls les tirages aleatoires
(rayons, positions initiales) different de MATLAB ; comme dans MATLAB, le generateur
est re-initialise avec la graine 4 a chaque sphere.

Correctif cellules mortes (2026-11-18)
--------------------------------------
Les rayons sont tries par ordre decroissant avant l'empilement et le packer les rend
dans cet ordre : la sphere i de phantom_rCir.txt est le i-eme plus grand rayon. Le
code MATLAB ecrivait cellType / kappa dans l'ordre NON trie, et le code CUDA applique
cellType(i) a la sphere i : kappa_dead tombait sur des spheres au hasard, pas sur les
spheres gonflees. Ici les etiquettes sont reordonnees avec la meme permutation que les
rayons, et l'alignement est verifie apres empilement (rayons de sortie proportionnels
aux rayons d'entree tries). Meme correctif dans packsph_necrosis.m.

Usage :
    python generate_geometries.py validation
    python generate_geometries.py necrosis_fix
    python generate_geometries.py validation --only 1 2 3 --root <dossier_de_test>
"""
import argparse
import glob
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import scipy.io

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT0 = os.path.dirname(HERE)                                   # monte-carlo-simulation-sphere-PGSE-main
HELPER = os.path.join(ROOT0, 'helper_functions')
PACKER_SRC = os.path.join(ROOT0, 'lib', 'packing', 'spheres_poly')
sys.path.insert(0, HELPER)
import create_sobol_array  # noqa: E402  (meme echantillonneur que la campagne MATLAB)

DATA_ROOT = r'C:\Users\maely\AMBER_geometries'                  # hors OneDrive, comme le .m
PROJNAME = 'AMBER_maelyne'
OPT_LABEL = 'lognorm_population_V5_optimisation'                # campagne MATLAB d'origine

PARAM_ORDER = ['Dex', 'rmean', 'cv', 'f', 'kappa_dead', 'f_alive']
NCOMBOS = 2 ** 10

# --- constantes communes aux deux campagnes (identiques au .m) -----------------------------
KAPPA_ALIVE = 0.01
DIN = 1.0
SWELLING = 1.2
N_SPHERES = 980
DT = 2e-4
NPAR = 1e5
PINIT = 3
THREADPB = 256
NPIX = 200
# Grilles de repli (2026-11-18, decision Maelyne) : si un voxel de la grille 200^3 touche
# plus de 2 spheres (le code CUDA n'en code que 2 par voxel), la MEME geometrie est
# re-indexee sur une grille plus fine, comme le demande le message d'erreur du code
# d'origine (« augmenter n »). La grille n'est qu'un index de recherche des cellules
# voisines : le RMS la lit dans phantom_NPix.txt et la physique n'en depend pas.
NPIX_FALLBACK = (250, 300, 400)
# Le RMS ne cherche les membranes que dans les voxels de depart et d'arrivee d'un pas :
# le voxel doit rester nettement plus grand que le pas des marcheurs.
MIN_VOXEL_OVER_STEP = 10.0
GAP = 0

# --- bornes ----------------------------------------------------------------------------------
BOUNDS_OPT = dict(Dex=(0.5, 3.0), rmean=(2.0, 20.0), cv=(0.05, 0.60), f=(0.002, 0.60),
                  kappa_dead=(0.04, 1.0), f_alive=(0.0, 1.0))
BOUNDS_VALIDATION = dict(BOUNDS_OPT, Dex=(1.0, 3.0))           # seule difference : Dex >= 1.0

# --- sequences d'acquisition -----------------------------------------------------------------
SEQ_VALIDATION = dict(
    name='clinique (cohorte de validation)', TD=[19, 49], pulse_width=8,
    # b = 0 ajoute le 2026-11-18 (decision Maelyne) : inutile a la normalisation
    # (S(b=0) = NPar exactement), mais sert de controle "S(b=0) = NPar" comme pour la
    # LUT d'optimisation. A retirer a la construction du .mat de validation :
    # Average_signal.py attend les 13 b-values cliniques.
    bval=[0, 0.1, 0.2, 0.5, 0.7, 1.3, 1.4, 2.6, 3.8, 4.2, 6.0, 7.3, 12.0, 17.8],
    bvec_file='bvecs_validation_64.txt')
SEQ_OPT = dict(
    name='optimisation', TD=[20, 30, 45, 60, 80], pulse_width=10,
    bval=[0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
    bvec=(np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, 1, -1], [1, 1, 0], [-1, 1, 0]])
          / np.sqrt(2)))

CAMPAIGNS = {
    'validation': dict(label='lognorm_population_V5_validation', bounds=BOUNDS_VALIDATION,
                       seq=SEQ_VALIDATION),
    'necrosis_fix': dict(label='lognorm_population_V5_optimisation_necrosisfix',
                         bounds=BOUNDS_OPT, seq=SEQ_OPT),
}


def seq_bvec(seq):
    if 'bvec' in seq:
        return np.asarray(seq['bvec'], dtype=float)
    b = np.loadtxt(os.path.join(HELPER, seq['bvec_file']), ndmin=2)
    if b.shape != (64, 3):
        raise RuntimeError('%s devrait etre 64x3, lu %s.' % (seq['bvec_file'], b.shape))
    return b


# =========================================================================================
# Formats MATLAB
# =========================================================================================
def m_int(x):
    """%u / %d de MATLAB : entier si la valeur est entiere, sinon MATLAB bascule en %e."""
    x = float(x)
    if math.isfinite(x) and x == math.floor(x):
        return '%d' % int(x)
    return m_e(x)


def m_e(x):
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Inf' if x > 0 else '-Inf'
    return '%e' % x


def m_g(x):
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    if math.isinf(x):
        return 'Inf' if x > 0 else '-Inf'
    return '%g' % x


def m_f(x, prec=6):
    x = float(x)
    if math.isnan(x):
        return 'NaN'
    return '%.*f' % (prec, x)


def m_num2str(x):
    """num2str d'un scalaire : entier tel quel, sinon max(floor(log10|x|)+5, 5) chiffres
    significatifs (%.*g)."""
    x = float(x)
    if x == math.floor(x) and abs(x) < 1e15:
        return '%d' % int(x)
    d = math.floor(math.log10(abs(x))) if x != 0 else 0
    return '%.*g' % (max(d + 5, 5), x)


def m_round(x):
    """round de MATLAB (demi-entiers arrondis en s'eloignant de zero)."""
    return int(math.floor(abs(x) + 0.5)) * (1 if x >= 0 else -1)


def m_sum(v):
    """Somme sequentielle (ordre de MATLAB pour ces petits vecteurs)."""
    s = 0.0
    for a in np.asarray(v, dtype=float).ravel():
        s += a
    return s


def m_mean(v):
    v = np.asarray(v, dtype=float).ravel()
    return m_sum(v) / v.size if v.size else float('nan')


def m_std(v):
    v = np.asarray(v, dtype=float).ravel()
    if v.size == 0:
        return float('nan')
    if v.size == 1:
        return 0.0
    mu = m_mean(v)
    return math.sqrt(m_sum((v - mu) ** 2) / (v.size - 1))


def write(path, text):
    with open(path, 'w', newline='\n') as f:
        f.write(text)


# =========================================================================================
# Plans d'experience
# =========================================================================================
def sobol_design(projectpath, bounds, ncombos):
    """Ecrit sobol_params.txt / sobol_array.txt comme MATLAB + create_sobol_array.py,
    puis relit le tableau (arrondi a 8 decimales, comme readmatrix)."""
    params_path = os.path.join(projectpath, 'sobol_params.txt')
    array_path = os.path.join(projectpath, 'sobol_array.txt')
    lines = ['%s %s' % (m_int(bounds[k][0]), m_int(bounds[k][1])) for k in PARAM_ORDER]
    expected = '\n'.join(lines) + '\n' + m_int(ncombos)
    if os.path.exists(array_path):
        with open(params_path) as f:
            if f.read() != expected:
                raise RuntimeError('%s a ete genere pour d\'autres bornes.' % array_path)
    else:
        write(params_path, expected)
        b, n = create_sobol_array.read_bounds(params_path)
        arr = create_sobol_array.create_samples(b, n)
        np.savetxt(array_path, arr, fmt='%.8f', delimiter=' ')
    return np.loadtxt(array_path, ndmin=2)


def corners(bounds, keys):
    """Plan factoriel complet sur les bornes, dans l'ordre des boucles imbriquees du .m."""
    out = [[]]
    for k in keys:
        out = [c + [v] for c in out for v in bounds[k]]
    return np.array(out, dtype=float)


def block_s(params_sobol, bounds):
    """Bloc S : projection 4D du Sobol + 16 coins, cv -> rsd, kappa_dead = lb, f_alive = 1."""
    p = params_sobol[:, :4].copy()
    p[:, 2] = p[:, 2] * p[:, 1]                                  # cv -> rsd (um)
    c = corners(bounds, PARAM_ORDER[:4])
    c[:, 2] = c[:, 2] * c[:, 1]
    blk = np.vstack([p, c])
    n = blk.shape[0]
    return np.hstack([blk, bounds['kappa_dead'][0] * np.ones((n, 1)), np.ones((n, 1))])


def optimisation_main_rows(ref_dir):
    """Lignes 1..2128 du plan d'optimisation MATLAB : [Sobol 6D ; coins 6D ; bloc S],
    colonnes Dex, rmean, rsd, f, kappa_dead, f_alive (valeurs exactes)."""
    sob = np.loadtxt(os.path.join(ref_dir, 'sobol_array.txt'), ndmin=2)
    p6 = sob.copy()
    p6[:, 2] = p6[:, 2] * p6[:, 1]
    c6 = corners(BOUNDS_OPT, PARAM_ORDER)
    c6[:, 2] = c6[:, 2] * c6[:, 1]
    return np.vstack([p6, c6, block_s(sob, BOUNDS_OPT)])


def read_sphere_params(d):
    """Parametres d'une sphere MATLAB, tels qu'ecrits (6 chiffres significatifs)."""
    pp = [l.strip() for l in open(os.path.join(d, 'population_para.txt')) if l.strip()]
    sp = [l.strip() for l in open(os.path.join(d, 'simParamInput.txt')) if l.strip()]
    return dict(text_pp=pp, text_Dex=sp[4], text_kappa_alive=sp[5], text_Din=sp[3],
                ri=float(pp[0]), rsd=float(pp[1]), f=float(pp[3]), kappa_alive=float(pp[4]),
                kappa_dead=float(pp[5]), f_alive=float(pp[6]), swelling=float(pp[7]),
                Dex=float(sp[4]), Din=float(sp[3]),
                is_sens=open(os.path.join(d, 'is_sensitivity.txt')).read().strip(),
                sens_dim=open(os.path.join(d, 'sensitivity_dim.txt')).read().strip(),
                phenotype=open(os.path.join(d, 'phenotype_label.txt')).read().strip())


def necrosis_fix_design():
    """Spheres a cellules mortes de la campagne d'optimisation : numero d'origine et
    parametres. Valeurs EXACTES quand le point est un point Sobol ou un coin du plan
    principal (reconnu a ses valeurs ecrites) ; sinon (points interieurs LHS des bras de
    sensibilite, tirage MATLAB non reproductible) valeurs ecrites a 6 chiffres, communes a
    tous les bras qui partagent ce point. La campagne d'origine est toujours lue dans
    DATA_ROOT, quelle que soit la racine de sortie."""
    ref = os.path.join(DATA_ROOT, PROJNAME, OPT_LABEL)
    exact = optimisation_main_rows(ref)[:1088]                   # Sobol 6D + coins 6D
    key = lambda Dex, ri, rsd, f, kd, fa: (m_g(Dex), m_g(ri), m_g(rsd), m_g(f), m_g(kd), m_g(fa))
    lookup = {}
    for row in exact:
        lookup.setdefault(key(*row), row)
    rows = []
    n_exact = 0
    for d in sorted(glob.glob(os.path.join(ref, 'sphere_*'))):
        p = read_sphere_params(d)
        if not p['f_alive'] < 1:
            continue
        k = (p['text_Dex'], p['text_pp'][0], p['text_pp'][1], p['text_pp'][3], p['text_pp'][5],
             p['text_pp'][6])
        if k in lookup:
            Dex, ri, rsd, f, kd, fa = lookup[k]
            n_exact += 1
        else:
            Dex, ri, rsd, f, kd, fa = p['Dex'], p['ri'], p['rsd'], p['f'], p['kappa_dead'], p['f_alive']
        rows.append(dict(index=int(os.path.basename(d).split('_')[1]), Dex=Dex, ri=ri, rsd=rsd,
                         f=f, kappa_dead=kd, f_alive=fa, kappa_alive=p['kappa_alive'],
                         swelling=p['swelling'], Din=p['Din'], is_sens=p['is_sens'],
                         sens_dim=p['sens_dim'], phenotype=p['phenotype']))
    return rows, n_exact


def validation_design(projectpath):
    params = block_s(sobol_design(projectpath, BOUNDS_VALIDATION, NCOMBOS), BOUNDS_VALIDATION)
    return [dict(index=i + 1, Dex=r[0], ri=r[1], rsd=r[2], f=r[3], kappa_dead=r[4], f_alive=r[5],
                 kappa_alive=KAPPA_ALIVE, swelling=SWELLING, Din=DIN, is_sens='0',
                 sens_dim='none', phenotype='NA') for i, r in enumerate(params)]


def check_bounds(rows, bounds):
    for r in rows:
        cv = r['rsd'] / r['ri']
        vals = dict(Dex=r['Dex'], rmean=r['ri'], cv=cv, f=r['f'], kappa_dead=r['kappa_dead'],
                    f_alive=r['f_alive'])
        for k, (lo, hi) in bounds.items():
            tol = 1e-6 * max(1.0, abs(hi))
            if not (lo - tol <= vals[k] <= hi + tol):
                raise RuntimeError('Sphere %d : %s = %g hors des bornes [%g, %g].'
                                   % (r['index'], k, vals[k], lo, hi))


# =========================================================================================
# create_cell_distribution_V2.m
# =========================================================================================
def cell_distribution(target_rad, std_rad, nspheres, f_alive, kappa_alive, kappa_dead, swelling):
    rng = np.random.default_rng(4)                              # rng(4) de MATLAB, a chaque sphere
    var_in = std_rad ** 2
    mu_log = math.log(target_rad ** 2 / math.sqrt(var_in + target_rad ** 2))
    sigma_log = math.sqrt(math.log(var_in / target_rad ** 2 + 1))
    radii = rng.lognormal(mu_log, sigma_log, nspheres)
    rinit = radii[rng.permutation(nspheres)]
    cell_type = np.zeros(nspheres, dtype=int)
    n_dead = m_round(nspheres * (1 - f_alive))
    if n_dead > 0:
        cell_type[rng.permutation(nspheres)[:n_dead]] = 1
    rinit[cell_type == 1] = rinit[cell_type == 1] * swelling    # gonflement des cellules mortes
    kappa_init = kappa_alive * np.ones(nspheres)
    kappa_init[cell_type == 1] = kappa_dead
    return rinit, kappa_init, cell_type, rng


# =========================================================================================
# packsph_necrosis.m
# =========================================================================================
def sort_order(rinit_adj):
    """Permutation du tri decroissant STABLE (celle de sort(...,'descend') de MATLAB)."""
    return np.argsort(-np.asarray(rinit_adj, dtype=float), kind='stable')


def initposition(rinit_sorted, workdir, rng):
    """Positions initiales sans recouvrement + read.dat (rayons deja tries)."""
    n = len(rinit_sorted)
    rmax = float(np.max(rinit_sorted))
    dens0 = 0.01
    rscale = rmax * (n / dens0) ** (1 / 3)
    rs = np.asarray(rinit_sorted, dtype=float) / rscale
    x = np.zeros(n); y = np.zeros(n); z = np.zeros(n)
    for c in range(n):
        while True:
            xc, yc, zc = rng.random(), rng.random(), rng.random()
            if c == 0:
                break
            dx = np.abs(xc - x[:c]); dy = np.abs(yc - y[:c]); dz = np.abs(zc - z[:c])
            d2 = (np.minimum(dx, 1 - dx) ** 2 + np.minimum(dy, 1 - dy) ** 2
                  + np.minimum(dz, 1 - dz) ** 2)
            if not np.any(d2 <= ((rs[c] + rs[:c]) * 1.001) ** 2):
                break
        x[c], y[c], z[c] = xc, yc, zc
    out = ['3', '%d' % n, '%d' % n, m_e(2 * rs.max()), '10 01', 'T T']
    out += ['%.17g %.17g %.17g %.17g %.17g %.17g' % (rs[k], rs[k], 1.0, x[k], y[k], z[k])
            for k in range(n)]
    write(os.path.join(workdir, 'read.dat'), '\n'.join(out) + '\n')
    return rs


def run_packer(workdir, n, maxdensity_adj, hardwall_bc=0):
    with open(os.path.join(PACKER_SRC, 'input')) as f:
        c = f.read().split('\n')[:15]
    c[1] = 'int N = ' + m_num2str(n) + ';                        // number of spheres'
    c[3] = 'double maxpf = ' + m_num2str(maxdensity_adj) + ';                  // max packing fraction'
    c[11] = 'int hardwallBC = ' + m_num2str(hardwall_bc) + ';                   // 0 for periodic, 1 for hard wall BC'
    write(os.path.join(workdir, 'inputN'), ''.join(s + '\n' for s in c))
    out = os.path.join(workdir, 'write.dat')
    if os.path.exists(out):
        os.remove(out)
    r = subprocess.run([os.path.join(workdir, 'spheres.exe'), 'inputN'], cwd=workdir,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('Le packer a renvoye le statut %d.\n%s' % (r.returncode, r.stdout[-2000:]))
    if not os.path.exists(out):
        raise RuntimeError("Le packer n'a pas ecrit write.dat.")
    m = np.loadtxt(out, skiprows=6, ndmin=2)
    return m[:, 0], m[:, 1], m[:, 2], m[:, 3] / 2


def rescale(rinit, xc, yc, zc, rc, maxdensity, gap=GAP):
    rinit_adj = np.asarray(rinit, dtype=float) + gap / 2
    maxdensity_adj = maxdensity * m_sum(rinit_adj ** 3) / m_sum(np.asarray(rinit, float) ** 3)
    density = m_sum(4 / 3 * math.pi * rc ** 3)
    if density > maxdensity:
        rc = (maxdensity_adj / density) ** (1 / 3) * rc
    res = m_mean(rinit_adj) / m_mean(rc)
    rc = rc - gap / res / 2
    f_achieved = m_sum(4 / 3 * math.pi * rc ** 3)
    return rc, res, f_achieved


def check_alignment(rc, res, rinit_sorted, gap=GAP):
    """rc doit etre proportionnel aux rayons d'entree tries, sphere par sphere (croissance
    proportionnelle dans le packer + recalage homothetique). Sinon, les etiquettes ne
    sont pas alignees : on s'arrete."""
    ratio = (rc + gap / res / 2) / np.asarray(rinit_sorted, dtype=float)
    dev = float(np.max(np.abs(ratio / ratio.mean() - 1)))
    if dev > 1e-6:
        raise RuntimeError('Rayons empaquetes non proportionnels aux rayons tries (ecart %.3g) : '
                           'alignement des etiquettes non garanti.' % dev)
    return dev


class VoxelOverfull(RuntimeError):
    """Un voxel touche plus de 2 spheres : la grille est trop grossiere."""


def lookup_table(n, xc, yc, zc, r):
    """createlookuptable_mixed : meme parcours sphere par sphere, vectorise dans la boite
    englobante de chaque sphere."""
    nsph = len(r)
    nmax = 10 ** math.ceil(math.log10(nsph + 1))
    A = np.zeros((n, n, n), dtype=np.int64)
    B = np.zeros((n, n, n), dtype=np.int64)
    for i in range(nsph):
        lab = i + 1
        xn, yn, zn, rn = xc[i] * n, yc[i] * n, zc[i] * n, r[i] * n
        ii = np.arange(math.ceil((xc[i] - r[i]) * n), math.ceil((xc[i] + r[i]) * n) + 1 + 1)
        jj = np.arange(math.ceil((yc[i] - r[i]) * n), math.ceil((yc[i] + r[i]) * n) + 1 + 1)
        kk = np.arange(math.ceil((zc[i] - r[i]) * n), math.ceil((zc[i] + r[i]) * n) + 1 + 1)
        # inside_sphere, axe par axe (memes operations flottantes que le .m)
        px = np.maximum(ii - 1, np.minimum(xn, ii)).astype(float)
        py = np.maximum(jj - 1, np.minimum(yn, jj)).astype(float)
        pz = np.maximum(kk - 1, np.minimum(zn, kk)).astype(float)
        dx2 = (px - xn) ** 2
        dy2 = (py - yn) ** 2
        dz2 = (pz - zn) ** 2
        d2 = (dx2[:, None, None] + dy2[None, :, None]) + dz2[None, None, :]
        inside = d2 < rn ** 2
        wrap = lambda v: np.where(v > n, v - n, np.where(v < 1, v + n, v)) - 1
        ti, tj, tk = wrap(ii), wrap(jj), wrap(kk)
        if len(set(ti)) != len(ti) or len(set(tj)) != len(tj) or len(set(tk)) != len(tk):
            raise RuntimeError('Boite englobante plus large que la grille (sphere %d).' % lab)
        I, J, K = np.nonzero(inside)
        gi, gj, gk = ti[I], tj[J], tk[K]
        a0 = A[gi, gj, gk]
        if np.any(a0 >= nmax):
            raise VoxelOverfull('Plus de 2 spheres dans un voxel : augmenter n (%d).' % n)
        A[gi, gj, gk] = np.where(a0 == 0, lab, a0 * nmax + lab)
        B[gi, gj, gk] = np.where(a0 == 0, 1, 2)
    return A.astype(np.uint32), B.astype(np.uint16), nmax


# =========================================================================================
# Ecriture des fichiers d'une sphere
# =========================================================================================
def write_packing_files(target, xc, yc, zc, rc, res, A, nmax, n, cell_type, kappa):
    """cell_type et kappa doivent etre dans l'ordre des spheres de phantom_rCir.txt."""
    write(os.path.join(target, 'phantom_res.txt'), m_f(res))
    write(os.path.join(target, 'phantom_NPix.txt'), m_int(n))
    write(os.path.join(target, 'phantom_APix.txt'), '\n'.join(map(str, A.ravel(order='C').tolist())) + '\n')
    write(os.path.join(target, 'phantom_NAx.txt'), m_int(len(rc)))
    for name, v in (('xCir', xc), ('yCir', yc), ('zCir', zc), ('rCir', rc)):
        write(os.path.join(target, 'phantom_%s.txt' % name), ''.join(m_f(a) + '\n' for a in v))
    write(os.path.join(target, 'phantom_Nmax.txt'), m_int(nmax))
    write(os.path.join(target, 'phantom_cellType.txt'), ''.join('%d\n' % a for a in cell_type))
    write(os.path.join(target, 'phantom_kappa.txt'), ''.join(m_f(a) + '\n' for a in kappa))
    n_alive = int(np.sum(cell_type == 0)); n_dead = int(np.sum(cell_type == 1)); tot = len(cell_type)
    s = 'Total spheres: %d\n' % tot
    s += 'Alive cells: %d (%.1f%%)\n' % (n_alive, 100 * n_alive / tot)
    s += 'Dead cells: %d (%.1f%%)\n' % (n_dead, 100 * n_dead / tot)
    if n_alive > 0:
        s += 'Mean radius alive: %s um\n' % m_f(m_mean(rc[cell_type == 0]), 4)
        s += 'Std radius alive: %s um\n' % m_f(m_std(rc[cell_type == 0]), 4)
        s += 'Mean kappa alive: %s um/ms\n' % m_f(m_mean(kappa[cell_type == 0]), 6)
    if n_dead > 0:
        s += 'Mean radius dead: %s um\n' % m_f(m_mean(rc[cell_type == 1]), 4)
        s += 'Std radius dead: %s um\n' % m_f(m_std(rc[cell_type == 1]), 4)
        s += 'Mean kappa dead: %s um/ms\n' % m_f(m_mean(kappa[cell_type == 1]), 6)
    write(os.path.join(target, 'phantom_population_stats.txt'), s)
    scipy.io.savemat(os.path.join(target, 'packing_parameter_mixed.mat'),
                     dict(xc=xc[:, None], yc=yc[:, None], zc=zc[:, None], rc=rc[:, None], res=res,
                          cellType=cell_type[:, None].astype(float), kappa_values=kappa[:, None]))


def write_sequence_files(target, Dex, kappa_alive, kappa_dead, f_alive, din, TD, Td, bval, bvec):
    TN = math.ceil((max(TD) + min(TD)) / DT)
    write(os.path.join(target, 'simParamInput.txt'),
          '\n'.join([m_g(DT), m_int(TN), m_int(NPAR), m_g(din), m_g(Dex), m_g(kappa_alive),
                     m_g(kappa_dead), m_g(f_alive), m_int(PINIT), m_int(THREADPB)]) + '\n')
    write(os.path.join(target, 'diff_time.txt'), ''.join(m_int(t) + '\n' for t in TD))
    write(os.path.join(target, 'TD_array.txt'), ''.join(m_int(t) + '\n' for t in TD))
    write(os.path.join(target, 'gradient_NDelta.txt'), m_int(len(TD)) + '\n')
    deldel = [v for t, d in zip(TD, Td) for v in (t, d)]
    write(os.path.join(target, 'gradient_DELdel.txt'), ''.join(m_f(v, 8) + '\n' for v in deldel))
    btab, bvals = [], []
    for b in bval:
        for g in bvec:
            btab += [b, g[0], g[1], g[2]]
            bvals.append(b * 1000)
    write(os.path.join(target, 'gradient_Nbtab.txt'), m_int(len(bval) * len(bvec)) + '\n')
    write(os.path.join(target, 'gradient_btab.txt'), ''.join(m_f(v, 8) + '\n' for v in btab))
    write(os.path.join(target, 'gradient_bvalstab.txt'), ''.join(m_int(v) + '\n' for v in bvals))


def write_param_files(target, ri, ri_sd, fi, kappa_alive, kappa_dead, f_alive, swelling,
                      is_sens='0', sens_dim='none', phenotype='NA'):
    write(os.path.join(target, 'population_para.txt'),
          ''.join(m_g(v) + '\n' for v in (ri, ri_sd, 1, fi, kappa_alive, kappa_dead, f_alive, swelling)))
    write(os.path.join(target, 'is_sensitivity.txt'), is_sens + '\n')
    write(os.path.join(target, 'sensitivity_dim.txt'), sens_dim + '\n')
    write(os.path.join(target, 'phenotype_label.txt'), phenotype + '\n')


def write_population_stats(target, rinit, cell_type, kappa_alive, kappa_dead, swelling):
    """rinit et cell_type dans le meme ordre (n'importe lequel : statistiques par type)."""
    n = len(rinit); n_alive = int(np.sum(cell_type == 0)); n_dead = n - n_alive
    s = 'Total cells: %d\n' % n
    s += 'Alive cells: %d (%.1f%%)\n' % (n_alive, 100 * n_alive / n)
    s += 'Dead cells: %d (%.1f%%)\n' % (n_dead, 100 * n_dead / n)
    s += 'Alive permeability: %s um/ms\n' % m_g(kappa_alive)
    s += 'Dead permeability: %s um/ms\n' % m_g(kappa_dead)
    s += 'Swelling factor (dead:alive radius ratio): %s\n' % m_g(swelling)
    s += 'Mean radius alive: %s um\n' % m_g(m_mean(rinit[cell_type == 0]))
    s += 'Mean radius dead: %s um\n' % m_g(m_mean(rinit[cell_type == 1]))
    s += 'Std radius alive: %s um\n' % m_g(m_std(rinit[cell_type == 0]))
    s += 'Std radius dead: %s um\n' % m_g(m_std(rinit[cell_type == 1]))
    write(os.path.join(target, 'population_stats.txt'), s)   # ecrit en dernier : marqueur de reprise


def check_sequence_files(target, seq, nbvec):
    """Garde-fou : la sphere porte bien la sequence de SA campagne."""
    nbtab = int(open(os.path.join(target, 'gradient_Nbtab.txt')).read())
    deldel = np.loadtxt(os.path.join(target, 'gradient_DELdel.txt'))
    exp = np.array([v for t in seq['TD'] for v in (t, seq['pulse_width'])], dtype=float)
    if nbtab != len(seq['bval']) * nbvec or not np.array_equal(deldel, exp):
        raise RuntimeError('%s : sequence differente de la sequence %s.' % (target, seq['name']))


# =========================================================================================
# Boucle principale
# =========================================================================================
def make_workdir(root):
    w = os.path.join(root, PROJNAME, '_packer_work_python')
    os.makedirs(w, exist_ok=True)
    src = os.path.join(PACKER_SRC, 'spheres.exe')
    dst = os.path.join(w, 'spheres.exe')
    if not os.path.exists(dst) or open(src, 'rb').read() != open(dst, 'rb').read():
        shutil.copy2(src, dst)
    return w


def make_sphere(row, target, workdir, seq, bvec):
    """Une geometrie complete. Renvoie (f obtenu, ecart d'alignement, rapport des rayons
    moyens morts/vivants ou NaN)."""
    rinit, kappa_init, cell_type, rng = cell_distribution(
        row['ri'], row['rsd'], N_SPHERES, row['f_alive'], row['kappa_alive'],
        row['kappa_dead'], row['swelling'])
    write_param_files(target, row['ri'], row['rsd'], row['f'], row['kappa_alive'],
                      row['kappa_dead'], row['f_alive'], row['swelling'],
                      row['is_sens'], row['sens_dim'], row['phenotype'])
    rinit_adj = rinit + GAP / 2
    order = sort_order(rinit_adj)                   # ordre des spheres en sortie du packer
    rinit_sorted = rinit_adj[order]
    ct_sorted, kappa_sorted = cell_type[order], kappa_init[order]
    initposition(rinit_sorted, workdir, rng)
    maxdensity_adj = row['f'] * m_sum(rinit_adj ** 3) / m_sum(rinit ** 3)
    xc, yc, zc, rc = run_packer(workdir, N_SPHERES, maxdensity_adj)
    rc, res, f_ach = rescale(rinit, xc, yc, zc, rc, row['f'])
    dev = check_alignment(rc, res, rinit_sorted)
    write(os.path.join(target, 'phantom_f_achieved.txt'), m_f(f_ach) + '\n')
    npix, A, nmax = choose_grid(xc, yc, zc, rc, res, row)
    write_packing_files(target, xc, yc, zc, rc, res, A, nmax, npix, ct_sorted, kappa_sorted)
    TD = list(seq['TD'])
    write_sequence_files(target, row['Dex'], row['kappa_alive'], row['kappa_dead'], row['f_alive'],
                         row['Din'], TD, [seq['pulse_width']] * len(TD), seq['bval'], bvec)
    check_sequence_files(target, seq, len(bvec))
    write_population_stats(target, rinit, cell_type, row['kappa_alive'], row['kappa_dead'],
                           row['swelling'])
    ratio = (m_mean(rc[ct_sorted == 1]) / m_mean(rc[ct_sorted == 0])
             if 0 < ct_sorted.sum() < len(ct_sorted) else float('nan'))
    return f_ach, dev, ratio, npix


def choose_grid(xc, yc, zc, rc, res, row):
    """NPIX si possible ; sinon la premiere grille de repli ou aucun voxel ne touche plus
    de 2 spheres, a condition que le voxel reste >= MIN_VOXEL_OVER_STEP pas de marcheur."""
    step = math.sqrt(6 * DT * max(row['Dex'], row['Din']))          # pas maximal (um)
    for n in (NPIX,) + NPIX_FALLBACK:
        voxel = res / n                                             # res = cote de la boite (um)
        if n != NPIX and voxel < MIN_VOXEL_OVER_STEP * step:
            raise RuntimeError('Grille %d^3 : voxel %.3f um < %g x pas (%.3f um). Geometrie '
                               'non indexable sans risque, on s\'arrete.'
                               % (n, voxel, MIN_VOXEL_OVER_STEP, step))
        try:
            A, _, nmax = lookup_table(n, xc, yc, zc, rc)
            return n, A, nmax
        except VoxelOverfull:
            continue
    raise RuntimeError('Plus de 2 spheres par voxel meme a %d^3.' % NPIX_FALLBACK[-1])


def generate(campaign, only=None, root=DATA_ROOT, resume=True):
    cfg = CAMPAIGNS[campaign]
    seq = cfg['seq']
    projectpath = os.path.join(root, PROJNAME, cfg['label'])
    os.makedirs(projectpath, exist_ok=True)
    if campaign == 'validation':
        rows = validation_design(projectpath)
    else:
        rows, n_exact = necrosis_fix_design()
        print('Spheres a cellules mortes reprises de %s : %d (%d a valeurs exactes, %d a 6 '
              'chiffres significatifs)' % (OPT_LABEL, len(rows), n_exact, len(rows) - n_exact))
    check_bounds(rows, cfg['bounds'])
    bvec = seq_bvec(seq)
    write(os.path.join(projectpath, 'campaign.txt'),
          'campagne : %s\nsequence : %s\nTD (ms) : %s\ndelta (ms) : %g\nb (ms/um2) : %s\n'
          'directions : %d\nbornes : %s\nspheres : %d\ngenere par : python_generation/generate_geometries.py\n'
          % (campaign, seq['name'], seq['TD'], seq['pulse_width'], seq['bval'], len(bvec),
             cfg['bounds'], len(rows)))
    print('Campagne %s : %d spheres, sequence %s (TD %s ms, delta %g ms, %d b x %d directions)'
          % (campaign, len(rows), seq['name'], seq['TD'], seq['pulse_width'], len(seq['bval']), len(bvec)))
    free = shutil.disk_usage(root).free
    need = len(only if only else rows) * 24e6 * 1.1        # spheres reellement generees
    print('Place : %.1f Go estimes | %.1f Go disponibles' % (need / 2 ** 30, free / 2 ** 30))
    if free < need:
        raise RuntimeError('Place insuffisante.')
    workdir = make_workdir(root)
    by_index = {r['index']: r for r in rows}
    todo = [r['index'] for r in rows] if not only else only
    t0 = time.time()
    for k, ii in enumerate(todo):
        row = by_index[ii]
        if row['rsd'] > row['ri']:
            raise RuntimeError('Sphere %d : rsd > rmean.' % ii)
        target = os.path.join(projectpath, 'sphere_%04u' % ii)
        if resume and os.path.isfile(os.path.join(target, 'population_stats.txt')):
            continue
        os.makedirs(target, exist_ok=True)
        ts = time.time()
        f_ach, dev, ratio, npix = make_sphere(row, target, workdir, seq, bvec)
        print('Sphere %d (%d/%d) : f cible %.4f, obtenu %.4f | alignement %.1e | rayons morts/vivants '
              '%s | grille %d^3%s | %.1f s'
              % (ii, k + 1, len(todo), row['f'], f_ach, dev,
                 '%.3f' % ratio if ratio == ratio else '-', npix,
                 ' (REPLI)' if npix != NPIX else '', time.time() - ts), flush=True)
    print('Termine en %.0f s. Dossier : %s' % (time.time() - t0, projectpath))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('campaign', choices=sorted(CAMPAIGNS))
    ap.add_argument('--only', type=int, nargs='*')
    ap.add_argument('--root', default=DATA_ROOT,
                    help='racine de sortie (la campagne MATLAB de reference est toujours lue '
                         'dans DATA_ROOT pour necrosis_fix)')
    a = ap.parse_args()
    generate(a.campaign, a.only, a.root)
