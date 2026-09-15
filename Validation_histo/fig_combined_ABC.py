"""
Combined figure — LUT sensitivity summary (panels A, B, C)

  (A) Pearson correlation matrix (all params + b-value + TD vs signal)
  (B) Pearson r(parameter, signal) vs b-value
  (C) Signal decay S/S0(b) for TD = 19 ms and TD = 49 ms
      (median Dex curve, error bars = Dex extremes)

Reuses the exact computations from lut_sensitivity.py (figs 3, 5, 6) so the
combined panel is numerically identical to the individual figures, just
laid out together with (A)/(B)/(C) labels for the paper.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import h5py

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join('..', 'Paper', 'Figures')
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.linewidth': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
})

# Match the Word draft: full text width = 16.0 cm (Paper_v5.docx, A4, 2.5 cm margins).
# No bbox_inches="tight" on savefig below, so this figsize is exactly the
# exported physical size (tight_layout still avoids clipping).
FIG_WIDTH_IN = 16.0 / 2.54

# ── Load LUT ──────────────────────────────────────────────────────────────────
with h5py.File('lookup_table_val.mat', 'r') as _f:
    params_lut  = np.array(_f['params']).T                   # (N, 4): f, Dex, rmean, rsd
    signals_lut = np.transpose(np.array(_f['signals_4D']),
                                (3, 2, 1, 0))                # (N, 2, 13, 64)
    bvals_lut   = np.array(_f['sequence']['bval']).flatten() # ms/µm²
    TDs_lut     = np.array(_f['sequence']['TD']).flatten()   # [19., 49.] ms

b_mask      = bvals_lut < 7.5
bvals_use   = bvals_lut[b_mask]
signals_use = signals_lut[:, :, b_mask, :]                  # (N, 2, 11, 64)
N           = params_lut.shape[0]

TD_LABELS = {19: '19 ms', 49: '49 ms'}
TDs_show  = [19, 49]
TD_COLORS = {19: '#1f77b4', 49: '#ff7f0e'}

fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 1.12), constrained_layout=True)
fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.0)
gs   = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.0])
# Matrix + colorbar block occupies >= 2/3 of the total width (0.63 matrix + 0.045 colorbar = 0.675).
gs_A = gs[0, :].subgridspec(1, 4, width_ratios=[0.1625, 0.63, 0.045, 0.1625], wspace=0.03)
axA = fig.add_subplot(gs_A[0, 1])
cax = fig.add_subplot(gs_A[0, 2])
axB = fig.add_subplot(gs[1, 0])
axC = fig.add_subplot(gs[1, 1])
axB.set_box_aspect(1)
axC.set_box_aspect(1)

# =============================================================================
# (A) Pearson correlation matrix
# =============================================================================
rows = []
for td_i, TD_val in enumerate(TDs_lut):
    for b_i, bv in enumerate(bvals_use):
        s = np.mean(signals_use[:, td_i, b_i, :], axis=-1)
        rows.append(np.column_stack([params_lut, np.full(N, bv), np.full(N, TD_val), s]))
data_all = np.vstack(rows)
labels   = ['f', '$D_{ex}$', '$r_{mean}$', '$r_{sd}$', 'b-value', 'TD', 'Signal']
corr     = np.corrcoef(data_all.T)

im = axA.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
axA.set_xticks(range(len(labels))); axA.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
axA.set_yticks(range(len(labels))); axA.set_yticklabels(labels, fontsize=9)
# No in-cell numeric annotations: at this panel width (~1/3 of 16 cm) a 7x7
# grid of text labels overlaps illegibly. Values are read from the colorbar;
# the notable ones (|r| <= 0.16 for all parameter pairs) are given in the text.
cb = fig.colorbar(im, cax=cax, label='Pearson $r$')
cb.ax.tick_params(labelsize=9)
axA.set_title('(A)', loc='left', fontsize=12, fontweight='bold')

# =============================================================================
# (B) Pearson r(parameter, signal) vs b-value
# =============================================================================
param_names  = ['f', '$D_{ex}$', '$r_{mean}$', '$r_{sd}$']
param_colors = ['#2ca02c', '#1f77b4', '#d62728', '#9467bd']

corr_vs_b = np.zeros((len(bvals_use), 4))
for b_i in range(len(bvals_use)):
    s_TD     = np.mean(signals_use[:, :, b_i, :], axis=-1)   # (N, 2) over gradient dirs
    s_pooled = s_TD.T.flatten()                               # (2N,) TD-major
    p_pooled = np.tile(params_lut, (2, 1))                    # (2N, 4)
    for p_i in range(4):
        corr_vs_b[b_i, p_i] = np.corrcoef(p_pooled[:, p_i], s_pooled)[0, 1]

for p_i, (name, col) in enumerate(zip(param_names, param_colors)):
    axB.plot(bvals_use, corr_vs_b[:, p_i], 'o-', color=col, label=name,
             markersize=4, lw=1.5)
axB.axhline(0, color='gray', lw=0.8, ls=':')
axB.set_xlabel('$b$-value (ms/µm²)')
axB.set_ylabel('Pearson $r$ (parameter, $S/S_0$)')
axB.set_xlim(0, bvals_use[-1])
axB.set_ylim(-1, 1)
axB.grid(True, alpha=0.2, lw=0.6)
axB.legend(frameon=False, fontsize=9, loc='upper right')
for spine in ('top', 'right'):
    axB.spines[spine].set_visible(False)
axB.set_title('(B)', loc='left', fontsize=12, fontweight='bold')

# =============================================================================
# (C) Signal decay — median Dex curve + Dex extremes as error bars, both TDs
# =============================================================================
dex_vals     = params_lut[:, 1]
dex_lo_mask  = dex_vals <= np.percentile(dex_vals, 20)   # Dex ≈ 1 µm²/ms
dex_mid_mask = (dex_vals >= np.percentile(dex_vals, 40)) & \
               (dex_vals <= np.percentile(dex_vals, 60)) # Dex ≈ 2 µm²/ms
dex_hi_mask  = dex_vals >= np.percentile(dex_vals, 80)   # Dex ≈ 3 µm²/ms

for TD in TDs_show:
    TD_idx = int(np.argmin(np.abs(TDs_lut - TD)))
    col = TD_COLORS[TD]

    def mean_sig(mask, _TD_idx=TD_idx):
        return np.mean(signals_use[mask, _TD_idx, :, :], axis=(0, -1))

    s_lo  = mean_sig(dex_lo_mask)
    s_mid = mean_sig(dex_mid_mask)
    s_hi  = mean_sig(dex_hi_mask)

    ye_lo = np.maximum(0, s_mid - s_hi)
    ye_hi = np.maximum(0, s_lo  - s_mid)

    axC.errorbar(bvals_use, s_mid, yerr=[ye_lo, ye_hi],
                 fmt='o-', color=col, label=TD_LABELS[TD],
                 capsize=3.5, elinewidth=1.0, markersize=4, lw=1.5)

axC.set_xlabel('$b$-value (ms/µm²)')
axC.set_ylabel('$S/S_0$')
axC.set_xlim(0, bvals_use[-1])
axC.set_ylim(0, 1.05)
axC.grid(True, alpha=0.2, lw=0.6)
axC.legend(frameon=False, fontsize=9, loc='upper right')
for spine in ('top', 'right'):
    axC.spines[spine].set_visible(False)
axC.set_title('(C)', loc='left', fontsize=12, fontweight='bold')

out_path = os.path.join(OUT_DIR, 'fig_combined_corr_decay_ABC.png')
fig.savefig(out_path, dpi=300)
plt.close(fig)
print(f'Combined figure saved: {os.path.abspath(out_path)}')
