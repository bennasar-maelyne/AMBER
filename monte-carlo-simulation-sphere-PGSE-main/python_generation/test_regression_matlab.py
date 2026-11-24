#!/usr/bin/env python3
"""Verification de generate_geometries.py.

References MATLAB (lues sans etre modifiees) :
  - la campagne d'optimisation V5 : C:/Users/maely/AMBER_geometries/.../lognorm_population_V5_optimisation
  - les fichiers du dernier run du packer laisses par MATLAB dans lib/packing/spheres_poly.
Tout ce que le test ecrit va dans le dossier temporaire passe en argument.

Partie A -- fidelite au code MATLAB (parties deterministes, comparaison a l'octet)
  T1  packer : relance sur read.dat + inputN de MATLAB -> write.dat identique
  T2  num2str : ligne maxpf de inputN reproduite
  T3  recalage des rayons : positions identiques, rayons a l'identique (ou 1e-14 pres)
  T4  plan d'experience : sobol_params / sobol_array identiques ; population_para des
      2128 spheres du plan principal identiques
  T5  table de voxels et fichiers GPU : a partir des positions/rayons du .mat MATLAB,
      les 24 fichiers deterministes identiques (phantom_APix.txt compris)
Partie B -- campagne necrosis_fix (parametres et sequence de l'optimisation)
  T6  les 1576 spheres a cellules mortes sont retrouvees ; leurs population_para,
      simParamInput, fichiers de sequence et etiquettes de bras sont identiques aux
      originaux (meme point, meme sequence d'optimisation)
Partie C -- bout en bout dans le dossier temporaire (geometrie seulement, pas de GPU)
  T7  quelques spheres de chaque campagne : alignement des etiquettes verifie, cellules
      mortes = cellules gonflees (rapport des rayons ~ facteur de gonflement), sequence de
      la bonne campagne, puis check_campaign.py
Usage : python test_regression_matlab.py <dossier_temporaire>
"""
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import scipy.io

import generate_geometries as G

REF = os.path.join(G.DATA_ROOT, G.PROJNAME, G.OPT_LABEL)
CHECK_CAMPAIGN = os.path.join(os.path.dirname(G.ROOT0), 'Paper-revision',
                              'check_campaign.py')
SEQ_FILES = ['simParamInput.txt', 'diff_time.txt', 'TD_array.txt', 'gradient_NDelta.txt',
             'gradient_DELdel.txt', 'gradient_Nbtab.txt', 'gradient_btab.txt',
             'gradient_bvalstab.txt']
results = []


def check(name, ok, detail=''):
    results.append((name, bool(ok)))
    print('%-4s %s %s' % ('OK' if ok else 'FAIL', name, detail), flush=True)


def same_bytes(a, b):
    with open(a, 'rb') as fa, open(b, 'rb') as fb:
        return fa.read() == fb.read()


def part_a(tmp, params):
    # ---- T1 -------------------------------------------------------------------------------
    w = os.path.join(tmp, 'packer_T1')
    os.makedirs(w, exist_ok=True)
    for fn in ('read.dat', 'inputN', 'write.dat'):
        shutil.copy2(os.path.join(G.PACKER_SRC, fn), os.path.join(w, fn + '.matlab'))
    shutil.copy2(os.path.join(G.PACKER_SRC, 'spheres.exe'), w)
    shutil.copy2(os.path.join(w, 'read.dat.matlab'), os.path.join(w, 'read.dat'))
    shutil.copy2(os.path.join(w, 'inputN.matlab'), os.path.join(w, 'inputN'))
    r = subprocess.run([os.path.join(w, 'spheres.exe'), 'inputN'], cwd=w, capture_output=True, text=True)
    check('T1 packer : write.dat identique a MATLAB', r.returncode == 0 and
          same_bytes(os.path.join(w, 'write.dat'), os.path.join(w, 'write.dat.matlab')))
    m = np.loadtxt(os.path.join(w, 'write.dat.matlab'), skiprows=6, ndmin=2)
    rs = np.loadtxt(os.path.join(w, 'read.dat.matlab'), skiprows=6, ndmin=2)[:, 0]
    q = (m[:, 3] / 2) / rs
    check('T1c packer : rayons de sortie proportionnels aux rayons d\'entree (meme ordre)',
          np.max(np.abs(q / q.mean() - 1)) < 1e-12, 'ecart %.1e' % np.max(np.abs(q / q.mean() - 1)))
    last = None
    for d in sorted(glob.glob(os.path.join(REF, 'sphere_*')), key=os.path.getmtime, reverse=True)[:400]:
        mat = scipy.io.loadmat(os.path.join(d, 'packing_parameter_mixed.mat'))
        if mat['xc'].size == len(m) and np.array_equal(mat['xc'].ravel(), m[:, 0]):
            last = (d, mat)
            break
    check('T1b sphere du dernier run retrouvee', last is not None, last[0] if last else '')
    if last:
        d, mat = last
        ii = int(os.path.basename(d).split('_')[1])
        fi = params[ii - 1, 3] if ii <= len(params) else G.m_sum(4 / 3 * np.pi * mat['rc'].ravel() ** 3)
        # ---- T2 ---------------------------------------------------------------------------
        line = open(os.path.join(w, 'inputN.matlab')).read().split('\n')[3]
        check('T2 num2str (maxpf de inputN)',
              line == 'double maxpf = ' + G.m_num2str(fi) + ';                  // max packing fraction')
        # ---- T3 ---------------------------------------------------------------------------
        rc0 = m[:, 3] / 2
        density = G.m_sum(4 / 3 * np.pi * rc0 ** 3)
        rc = (fi / density) ** (1 / 3) * rc0 if density > fi else rc0
        ok_pos = all(np.array_equal(mat[k].ravel(), m[:, j]) for j, k in enumerate(('xc', 'yc', 'zc')))
        rel = np.max(np.abs(mat['rc'].ravel() - rc) / mat['rc'].ravel())
        check('T3 recalage : positions identiques, rayons a 1e-14 pres', ok_pos and rel < 1e-14,
              'ecart relatif max = %.2g' % rel)
    # ---- T4 -------------------------------------------------------------------------------
    p4 = os.path.join(tmp, 'design_T4')
    if os.path.isdir(p4):
        shutil.rmtree(p4)
    os.makedirs(p4)
    G.sobol_design(p4, G.BOUNDS_OPT, G.NCOMBOS)
    for fn in ('sobol_params.txt', 'sobol_array.txt'):
        check('T4 %s identique' % fn, same_bytes(os.path.join(p4, fn), os.path.join(REF, fn)))
    bad = 0
    tgt = os.path.join(tmp, 'pp')
    os.makedirs(tgt, exist_ok=True)
    for ii in range(1, 2129):
        Dex, ri, rsd, f, kd, fa = params[ii - 1]
        G.write_param_files(tgt, ri, rsd, f, G.KAPPA_ALIVE, kd, fa, G.SWELLING)
        bad += not same_bytes(os.path.join(tgt, 'population_para.txt'),
                              os.path.join(REF, 'sphere_%04u' % ii, 'population_para.txt'))
    check('T4 population_para.txt du plan principal (2128 spheres)', bad == 0, '%d differences' % bad)
    # ---- T5 -------------------------------------------------------------------------------
    files = ['phantom_APix.txt', 'phantom_Nmax.txt', 'phantom_NPix.txt', 'phantom_NAx.txt',
             'phantom_res.txt', 'phantom_xCir.txt', 'phantom_yCir.txt', 'phantom_zCir.txt',
             'phantom_rCir.txt', 'phantom_cellType.txt', 'phantom_kappa.txt',
             'phantom_population_stats.txt', 'population_para.txt', 'is_sensitivity.txt',
             'sensitivity_dim.txt', 'phenotype_label.txt'] + SEQ_FILES
    fS = params[1088:2128, 3]
    order = 1089 + np.argsort(fS)
    pick = list(order[np.linspace(0, len(order) - 1, 16).astype(int)]) + [1100, 5, 500]
    for ii in pick:
        ref = os.path.join(REF, 'sphere_%04u' % ii)
        mat = scipy.io.loadmat(os.path.join(ref, 'packing_parameter_mixed.mat'))
        xc, yc, zc, rc = (mat[k].ravel() for k in ('xc', 'yc', 'zc', 'rc'))
        res = float(mat['res'].ravel()[0])
        ct = np.loadtxt(os.path.join(ref, 'phantom_cellType.txt')).astype(int)
        kp = np.loadtxt(os.path.join(ref, 'phantom_kappa.txt'))
        Dex, ri, rsd, f, kd, fa = params[ii - 1]
        out = os.path.join(tmp, 'T5', 'sphere_%04u' % ii)
        os.makedirs(out, exist_ok=True)
        G.write_param_files(out, ri, rsd, f, G.KAPPA_ALIVE, kd, fa, G.SWELLING)
        A, _, nmax = G.lookup_table(G.NPIX, xc, yc, zc, rc)
        G.write_packing_files(out, xc, yc, zc, rc, res, A, nmax, G.NPIX, ct, kp)
        s = G.SEQ_OPT
        G.write_sequence_files(out, Dex, G.KAPPA_ALIVE, kd, fa, G.DIN, s['TD'],
                               [s['pulse_width']] * len(s['TD']), s['bval'], G.seq_bvec(s))
        diff = [fn for fn in files if not same_bytes(os.path.join(out, fn), os.path.join(ref, fn))]
        check('T5 sphere_%04u (f = %.3f, f_alive = %.2f) : %d fichiers identiques' % (ii, f, fa, len(files)),
              not diff, ('differents : %s' % diff) if diff else '')


def part_b(tmp):
    rows, n_exact = G.necrosis_fix_design()
    by_dim = {}
    for r in rows:
        by_dim[r['sens_dim']] = by_dim.get(r['sens_dim'], 0) + 1
    check('T6 spheres a cellules mortes retrouvees : %d' % len(rows), len(rows) == 1576,
          '%s ; %d a valeurs exactes' % (by_dim, n_exact))
    G.check_bounds(rows, G.BOUNDS_OPT)
    s = G.SEQ_OPT
    bvec = G.seq_bvec(s)
    tgt = os.path.join(tmp, 'T6')
    os.makedirs(tgt, exist_ok=True)
    bad = []
    files = ['population_para.txt', 'is_sensitivity.txt', 'sensitivity_dim.txt',
             'phenotype_label.txt'] + SEQ_FILES
    for r in rows:
        G.write_param_files(tgt, r['ri'], r['rsd'], r['f'], r['kappa_alive'], r['kappa_dead'],
                            r['f_alive'], r['swelling'], r['is_sens'], r['sens_dim'], r['phenotype'])
        G.write_sequence_files(tgt, r['Dex'], r['kappa_alive'], r['kappa_dead'], r['f_alive'],
                               r['Din'], s['TD'], [s['pulse_width']] * len(s['TD']), s['bval'], bvec)
        ref = os.path.join(REF, 'sphere_%04u' % r['index'])
        d = [fn for fn in files if not same_bytes(os.path.join(tgt, fn), os.path.join(ref, fn))]
        if d:
            bad.append((r['index'], d))
    check('T6 parametres, etiquettes de bras et sequence d\'optimisation identiques aux originaux '
          '(1576 spheres x %d fichiers)' % len(files), not bad, str(bad[:5]))


def part_c(tmp):
    root = os.path.join(tmp, 'e2e')
    if os.path.isdir(root):
        shutil.rmtree(root)
    rows, _ = G.necrosis_fix_design()
    pick = {}
    for r in rows:                         # une sphere par bras, f_alive intermediaire
        if 0.2 < r['f_alive'] < 0.8 and r['sens_dim'] not in pick:
            pick[r['sens_dim']] = r
    nec = [r['index'] for r in pick.values()]
    G.generate('necrosis_fix', nec, root)
    G.generate('validation', [1, 1040], root)
    for camp, seq, nb in (('necrosis_fix', G.SEQ_OPT, 6), ('validation', G.SEQ_VALIDATION, 64)):
        P = os.path.join(root, G.PROJNAME, G.CAMPAIGNS[camp]['label'])
        for d in sorted(glob.glob(os.path.join(P, 'sphere_*'))):
            ct = np.loadtxt(os.path.join(d, 'phantom_cellType.txt')).astype(int)
            rc = np.loadtxt(os.path.join(d, 'phantom_rCir.txt'))
            pp = np.loadtxt(os.path.join(d, 'population_para.txt'))
            nbtab = int(open(os.path.join(d, 'gradient_Nbtab.txt')).read())
            dd = np.loadtxt(os.path.join(d, 'gradient_DELdel.txt'))
            seq_ok = nbtab == len(seq['bval']) * nb and np.array_equal(
                dd, [v for t in seq['TD'] for v in (t, seq['pulse_width'])])
            if 0 < ct.sum() < len(ct):
                ratio = rc[ct == 1].mean() / rc[ct == 0].mean()
                ok = seq_ok and abs(ratio / pp[7] - 1) < 0.08
                detail = 'rayons morts/vivants = %.3f (gonflement %.2f)' % (ratio, pp[7])
            else:
                ok, detail = seq_ok, 'une seule population'
            check('T7 %s %s : sequence %s, %s' % (camp, os.path.basename(d), seq['name'], detail), ok)
        r = subprocess.run([sys.executable, CHECK_CAMPAIGN, P], capture_output=True, text=True)
        verdict = [l for l in r.stdout.splitlines() if 'VERDICT' in l]
        check('T7 check_campaign.py (%s)' % camp, verdict and 'SAIN' in verdict[0],
              verdict[0].strip() if verdict else r.stdout[-300:])


def part_d(tmp):
    """T8 : repli sur une grille plus fine (sphere 366 de la validation : cv 0.59, f 0.58,
    echoue a 200^3) ; une sphere ordinaire reste a 200^3 ; NPix ecrit = taille de la table."""
    root = os.path.join(tmp, 'e2e_grid')
    if os.path.isdir(root):
        shutil.rmtree(root)
    G.generate('validation', [365, 366], root)
    P = os.path.join(root, G.PROJNAME, G.CAMPAIGNS['validation']['label'])
    for ii, expect_fallback in ((365, False), (366, True)):
        d = os.path.join(P, 'sphere_%04u' % ii)
        n = int(open(os.path.join(d, 'phantom_NPix.txt')).read())
        with open(os.path.join(d, 'phantom_APix.txt')) as f:
            nlines = sum(1 for _ in f)
        a = np.loadtxt(os.path.join(d, 'phantom_APix.txt'), dtype=np.int64)
        nmax = int(open(os.path.join(d, 'phantom_Nmax.txt')).read())
        ok = (nlines == n ** 3 and (n > G.NPIX) == expect_fallback and int(a.max()) < nmax * nmax
              and int(a.max() // nmax) < nmax)
        check('T8 sphere_%04u : grille %d^3 (%s), table de %d lignes = NPix^3, au plus 2 spheres par voxel'
              % (ii, n, 'repli attendu' if expect_fallback else '200 attendu', nlines), ok)


def main(tmp):
    os.makedirs(tmp, exist_ok=True)
    params = G.optimisation_main_rows(REF)
    print('=== A. Fidelite au code MATLAB ===')
    part_a(tmp, params)
    print('\n=== B. Campagne necrosis_fix : parametres et sequence ===')
    part_b(tmp)
    print('\n=== C. Bout en bout (dossier temporaire) ===')
    part_c(tmp)
    print('\n=== D. Repli sur une grille plus fine ===')
    part_d(tmp)
    print('\n%d/%d tests OK' % (sum(ok for _, ok in results), len(results)))
    return all(ok for _, ok in results)


if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1]) else 1)
