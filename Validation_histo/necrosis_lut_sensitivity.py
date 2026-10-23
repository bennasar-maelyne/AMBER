"""
Necrosis LUT — the 3 sensitivity sub-studies (robustness of the fixed
kappa_alive=0.01 / swelling_factor=1.2 assumptions in lookup_table_two_pop.mat).

Source: lookup_table_two_pop_sensitivity.mat (main block: lookup_table_two_pop.mat),
built by monte-carlo-simulation-sphere-PGSE-main/lut_extraction_necrosis.m from the
sphere_XXXX outputs flagged is_sensitivity=1 (see cellsize_sphere_PGSE_geometry_
generation_V4.m for the sub-study design).

Sub-studies:
  A. kappa_alive   : swept to {0.02, 0.04, 0.06} vs fixed 0.01, at the 64 corner
                      geometries + 60 interior LHS geometries of the main LUT's
                      parameter box.
  B. swelling_factor: swept to {1.09, 1.26} vs fixed 1.2, same geometries as A.
  C. kappa_alive_phenotype: kappa_alive swept at points drawn from each of the 5
                      non-necrotic catalog phenotypes (Edema, Cyst, Large cells,
                      Small cells, Fibrosis; f_alive=1 fixed) -- tests whether
                      kappa_alive=0.01 is also safe to assume for those 5
                      phenotypes, motivated by TD*=80ms being the Level-1 optimum
                      found in Section 3.3 (Paper_v5), above the ~55ms diffusion
                      time where permeability effects become non-negligible
                      (Ye et al., cited in the geometry-generation script).

Metric: paired relative signal deviation
    dS/S(b,TD) = |S_test(b,TD) - S_baseline(b,TD)| / S_baseline(b,TD)
computed at IDENTICAL geometry (same f, Dex, rmean, rsd, kappa_dead, f_alive),
so the only thing that differs between S_test and S_baseline is the swept
parameter. Baseline signals come from wherever they were actually simulated:
the main LUT for the 64-corner sub-block (not re-simulated in the sensitivity
batch, see MATLAB script comments), or embedded directly in the sensitivity
block for the interior/phenotype sub-blocks (which include the kappa_alive=0.01,
swelling=1.2 replicate at each of their own geometries).

No single "acceptable" threshold is assumed -- dS/S is reported as an exceedance
curve against a continuous threshold sweep, with a few reference thresholds
(1%, 2.5%, 5%, 10%) marked for discussion with the team before deciding what
goes in the paper. Exceedance and dose-response are shown per swept value
(0.02/0.04/0.06, 1.09/1.26), not pooled, since the dose-dependence is itself
part of the story.

Study C (kappa_alive_phenotype) is intentionally NOT plotted here: a raw
dS/S view of it would just repeat, at different geometries, the same
kappa_alive dose-dependence already shown for study A. What matters for C is
whether the *optimal acquisition parameters* (b*, TD*) shift when kappa_alive
deviates from 0.01 -- a decision-relevant question, not a signal-magnitude
one -- which needs opt_engine.py's CNR machinery and the necrosis phenotype
in the catalog (both pending). C's paired data is still computed and written
to the summary CSV for reference. Likewise, the raw dS/S-vs-TD view is
dropped for study A too: the baseline (kappa_alive=0.01) is a modelling
choice, not ground truth, so "does it degrade beyond 50ms" is answered later
by the same (b*, TD*)-shift analysis, not by comparing signal magnitudes to
an arbitrary reference.

Outputs:
  Paper/Figures/figS_necrosis_sensitivity_exceedance.png    (A vs B, per swept value)
  Paper/Figures/figS_necrosis_sensitivity_dose_response.png (median/p95 dS/S vs swept value --
                                                              same underlying data as the
                                                              exceedance curve, just two fixed
                                                              percentiles re-plotted against the
                                                              parameter's own physical units)
  Validation_histo/results/necrosis_sensitivity_summary.csv
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import h5py

os.chdir(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join('..', 'Paper', 'Figures')
RESULTS_DIR = 'results'
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

NEC_DIR = os.path.join(
    '..', 'monte-carlo-simulation-sphere-PGSE-main', 'data', 'AMBER_maelyne',
    'lognorm_population_RealisticTests2_V3_necrosis')
MAIN_LUT = os.path.join(NEC_DIR, 'lookup_table_two_pop.mat')
SENS_LUT = os.path.join(NEC_DIR, 'lookup_table_two_pop_sensitivity.mat')

THRESHOLDS = [0.01, 0.025, 0.05, 0.10]   # reference lines only, not a hard cutoff
GEOM_DECIMALS = 6                         # rounding tolerance for geometry matching

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.linewidth': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
})


# ── HDF5 (-v7.3) helpers ─────────────────────────────────────────────────────

def _read_cellstr(f, dataset):
    """Decode a MATLAB cell array of char row vectors (saved -v7.3) into a
    list of Python strings. Each cell is stored as an HDF5 object reference
    to its own uint16 dataset of UTF-16 code units."""
    refs = f[dataset][:].flatten()
    out = []
    for ref in refs:
        arr = np.array(f[ref]).flatten()
        out.append(''.join(chr(c) for c in arr))
    return out


def load_lut(path):
    with h5py.File(path, 'r') as f:
        params = np.array(f['params']).T                 # (N, 6): f,Dex,rmean,rsd,kappa_dead,f_alive
        signals = np.transpose(np.array(f['signals_4D']), (3, 2, 1, 0))  # (N, n_del, n_bval, n_bvec)
        bval = np.array(f['sequence']['bval']).flatten()
        TD = np.array(f['sequence']['TD']).flatten()
        out = dict(params=params, signals=signals, bval=bval, TD=TD)
        if 'kappa_alive' in f:
            out['kappa_alive'] = np.array(f['kappa_alive']).flatten()
        if 'swelling_factor' in f:
            out['swelling_factor'] = np.array(f['swelling_factor']).flatten()
        if 'sens_dim' in f:
            out['sens_dim'] = np.array(_read_cellstr(f, 'sens_dim'))
        if 'sens_phenotype' in f:
            out['sens_phenotype'] = np.array(_read_cellstr(f, 'sens_phenotype'))
        if 'kappa_alive_fixed' in f['sequence']:
            out['kappa_alive_fixed'] = float(np.array(f['sequence']['kappa_alive_fixed']).flatten()[0])
            out['swelling_factor_fixed'] = float(np.array(f['sequence']['swelling_factor_fixed']).flatten()[0])
    return out


def normalize(signals, bval):
    """(N, n_del, n_bval, n_bvec) raw counts -> (N, n_del, n_bval) S/S0, dir-averaged."""
    sig_avg = signals.mean(axis=-1)
    b0_idx = int(np.argmin(np.abs(bval)))
    S0 = sig_avg[:, :, b0_idx]
    return sig_avg / S0[:, :, np.newaxis], b0_idx


def geom_key(row):
    return tuple(np.round(row, GEOM_DECIMALS))


# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading main LUT...")
main = load_lut(MAIN_LUT)
print(f"  main: {main['params'].shape[0]} points  "
      f"kappa_alive_fixed={main['kappa_alive_fixed']}  swelling_factor_fixed={main['swelling_factor_fixed']}")

print("Loading sensitivity LUT...")
sens = load_lut(SENS_LUT)
print(f"  sensitivity: {sens['params'].shape[0]} points")
for dim in ['kappa_alive', 'swelling_factor', 'kappa_alive_phenotype']:
    print(f"    {dim}: {(sens['sens_dim'] == dim).sum()} points")

assert np.allclose(main['bval'], sens['bval']) and np.allclose(main['TD'], sens['TD']), \
    "Main and sensitivity LUTs must share the same acquisition grid."
bval, TD = main['bval'], main['TD']
b_nonzero = bval != 0   # drop b=0 (S/S0 = 1 by construction, uninformative)

KAPPA_FIXED = main['kappa_alive_fixed']
SWELL_FIXED = main['swelling_factor_fixed']

sig_main_norm, _ = normalize(main['signals'], bval)
sig_sens_norm, _ = normalize(sens['signals'], bval)

# ── Baseline lookup: geometry -> S/S0(b,TD) at kappa_alive=0.01, swelling=1.2 ──
# Wherever the baseline was actually simulated for a given geometry: the main
# LUT for the 64-corner sub-block, or embedded in the sensitivity block itself
# for the interior/phenotype sub-blocks (see module docstring).
baseline = {}
for i in range(main['params'].shape[0]):
    baseline[geom_key(main['params'][i])] = sig_main_norm[i]

is_baseline_in_sens = (
    np.isclose(sens['kappa_alive'], KAPPA_FIXED, atol=1e-9) &
    np.isclose(sens['swelling_factor'], SWELL_FIXED, atol=1e-9)
)
for i in np.where(is_baseline_in_sens)[0]:
    baseline.setdefault(geom_key(sens['params'][i]), sig_sens_norm[i])

print(f"\nBaseline geometries available: {len(baseline)} "
      f"({int(is_baseline_in_sens.sum())} embedded in the sensitivity block)")


# ── Pair each test point with its baseline, compute dS/S ──────────────────────
records = []
dS_grid = []   # (dim, swept_label, phenotype, dS/S array over b_nonzero x n_del)

for i in range(sens['params'].shape[0]):
    if is_baseline_in_sens[i]:
        continue   # this row IS a baseline replicate, not a test point
    key = geom_key(sens['params'][i])
    if key not in baseline:
        continue   # corner geometry whose main-LUT baseline failed (f=0) -- unpaired, skip
    S_base = baseline[key]                      # (n_del, n_bval)
    S_test = sig_sens_norm[i]                    # (n_del, n_bval)
    dS = np.abs(S_test - S_base) / S_base
    dS = dS[:, b_nonzero]                         # (n_del, n_bval_nonzero)

    dim = sens['sens_dim'][i]
    if dim == 'kappa_alive':
        swept_label = f"kappa_alive={sens['kappa_alive'][i]:g}"
    elif dim == 'swelling_factor':
        swept_label = f"swelling={sens['swelling_factor'][i]:g}"
    elif dim == 'kappa_alive_phenotype':
        swept_label = f"kappa_alive={sens['kappa_alive'][i]:g}"
    else:
        swept_label = 'unknown'

    dS_grid.append(dict(dim=dim, swept_label=swept_label,
                         swept_value=sens['kappa_alive'][i] if dim.startswith('kappa_alive')
                                     else sens['swelling_factor'][i],
                         phenotype=sens['sens_phenotype'][i],
                         f_alive=sens['params'][i, 5], dS=dS))

n_unpaired = int((~is_baseline_in_sens).sum()) - len(dS_grid)
print(f"Paired test points: {len(dS_grid)}  (unpaired / no matching baseline: {n_unpaired})")


# ── Summary table ──────────────────────────────────────────────────────────────
def summarize(mask_fn, label):
    all_dS = np.concatenate([r['dS'].ravel() for r in dS_grid if mask_fn(r)])
    if all_dS.size == 0:
        return None
    row = dict(group=label, n_points=all_dS.size,
               median_dS=np.median(all_dS), p95_dS=np.percentile(all_dS, 95),
               max_dS=all_dS.max())
    for t in THRESHOLDS:
        row[f'pct_exceed_{int(t*1000)}pm'] = 100 * (all_dS > t).mean()
    return row


summary_rows = []
for dim in ['kappa_alive', 'swelling_factor', 'kappa_alive_phenotype']:
    r = summarize(lambda r, d=dim: r['dim'] == d, dim)
    if r: summary_rows.append(r)
    for label in sorted(set(r2['swept_label'] for r2 in dS_grid if r2['dim'] == dim)):
        r = summarize(lambda r, d=dim, l=label: r['dim'] == d and r['swept_label'] == l, f"{dim} / {label}")
        if r: summary_rows.append(r)

# Phenotype arm: also break down by the 5 catalog phenotypes
for pheno in sorted(set(r['phenotype'] for r in dS_grid if r['dim'] == 'kappa_alive_phenotype')):
    r = summarize(lambda r, p=pheno: r['dim'] == 'kappa_alive_phenotype' and r['phenotype'] == p,
                   f"kappa_alive_phenotype / {pheno}")
    if r: summary_rows.append(r)

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv(os.path.join(RESULTS_DIR, 'necrosis_sensitivity_summary.csv'), index=False)
print(f"\nSaved -> {os.path.join(RESULTS_DIR, 'necrosis_sensitivity_summary.csv')}")
print(df_summary.to_string(index=False))


# ── Shared style ────────────────────────────────────────────────────────────
STUDIES = [
    ('kappa_alive', r'A. $\kappa_{alive}$ sweep', KAPPA_FIXED,
     ['#9ecae1', '#4292c6', '#08519c']),          # light -> dark blue, low -> high dose
    ('swelling_factor', 'B. swelling sweep', SWELL_FIXED,
     ['#fdae6b', '#a63603']),                      # light -> dark orange
]


def rows_for(dim, value=None):
    rows = [r for r in dS_grid if r['dim'] == dim]
    if value is not None:
        rows = [r for r in rows if np.isclose(r['swept_value'], value, atol=1e-6)]
    return rows


# ── Figure A: exceedance curves, one line per swept value (not pooled) ────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
t_grid = np.linspace(0, 0.20, 200)

for ax, (dim, title, fixed_val, colors) in zip(axes, STUDIES):
    values = sorted(set(r['swept_value'] for r in dS_grid if r['dim'] == dim))
    for val, color in zip(values, colors):
        all_dS = np.concatenate([r['dS'].ravel() for r in rows_for(dim, val)])
        exceed = [100 * (all_dS > t).mean() for t in t_grid]
        param_name = r'$\kappa_{alive}$' if dim == 'kappa_alive' else 'swelling'
        ax.plot(100 * t_grid, exceed, color=color, lw=1.8,
                label=f"{param_name}={val:g} (n={all_dS.size})")
    for t in THRESHOLDS:
        ax.axvline(100 * t, color='grey', ls=':', lw=0.8)
    ax.set_xlabel('Threshold on |dS/S| (%)')
    ax.set_xlim(0, 20); ax.set_ylim(0, 105)
    ax.set_title(f"{title}  (baseline: fixed value = {fixed_val:g})")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
axes[0].set_ylabel('% of (geometry, b, TD) points exceeding threshold')
fig.suptitle('Necrosis LUT sensitivity — exceedance by swept value (dose-dependence)')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'figS_necrosis_sensitivity_exceedance.png'), dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Saved -> {os.path.join(FIG_DIR, 'figS_necrosis_sensitivity_exceedance.png')}")


# ── Figure B: dose-response — summary stat vs swept parameter value ───────────
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, (dim, title, fixed_val, colors) in zip(axes, STUDIES):
    values = sorted(set(r['swept_value'] for r in dS_grid if r['dim'] == dim))
    x = [fixed_val] + list(values)   # baseline point: dS/S = 0 by construction
    med = [0.0]; p95 = [0.0]
    for val in values:
        all_dS = np.concatenate([r['dS'].ravel() for r in rows_for(dim, val)])
        med.append(100 * np.median(all_dS))
        p95.append(100 * np.percentile(all_dS, 95))
    order = np.argsort(x)   # fixed_val isn't necessarily the min (e.g. swelling: 1.09 < 1.2 < 1.26)
    x = np.array(x)[order]; med = np.array(med)[order]; p95 = np.array(p95)[order]
    ax.plot(x, med, '-o', color=colors[-1], label='median')
    ax.plot(x, p95, '--s', color=colors[-1], alpha=0.6, label='95th percentile')
    ax.axvline(fixed_val, color='grey', ls=':', lw=1, label='baseline (fixed value)')
    for t in THRESHOLDS:
        ax.axhline(100 * t, color='grey', ls=':', lw=0.5)
    param_name = r'$\kappa_{alive}$ (\mum/ms)' if dim == 'kappa_alive' else 'swelling factor'
    ax.set_xlabel(f"Tested {param_name} value")
    ax.set_title(title)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)
axes[0].set_ylabel('|dS/S| (%) vs baseline, pooled over geometries/b/TD')
fig.suptitle('Necrosis LUT sensitivity — dose-response (influence of the swept parameter)')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'figS_necrosis_sensitivity_dose_response.png'), dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Saved -> {os.path.join(FIG_DIR, 'figS_necrosis_sensitivity_dose_response.png')}")


print("\nDone.")
