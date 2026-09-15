"""
Graphical-abstract-style workflow diagram — histology-informed DWI optimization
framework.

Three stages, top to bottom:
  1. Biological measurements : histology -> biological parameters
  2. Forward model           : RMS Monte Carlo simulator -> LUT -> synthetic signal
  3. Applications            : Validation (supporting gate, muted) feeding into
                               Optimization (the paper's actual objective, emphasised)

Validation and Optimization are drawn asymmetrically on purpose: validation is a
prerequisite check ("can we trust the LUT?"), optimization is the terminal,
emphasised deliverable.
"""

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join('..', 'Paper', 'Figures')
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10.5,
})

COL_BACKBONE_EDGE = '#333333'
COL_BACKBONE_FACE = '#f2f2f2'
COL_VALID_EDGE    = '#5b7fa6'
COL_VALID_FACE    = '#eef3f8'
COL_OPT_EDGE      = '#b5560c'
COL_OPT_FACE      = '#fde3cc'
COL_OPT_FACE_FINAL= '#f8a15c'
COL_HEADER        = '#555555'


def draw_box(ax, cx, cy, w, h, text, edgecolor='black', facecolor='white',
             lw=1.3, ls='-', fontsize=10.5, fontweight='normal', textcolor='black'):
    box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                          boxstyle='round,pad=0.06,rounding_size=0.12',
                          linewidth=lw, linestyle=ls,
                          edgecolor=edgecolor, facecolor=facecolor,
                          mutation_aspect=1, zorder=3)
    ax.add_patch(box)
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fontsize,
             fontweight=fontweight, color=textcolor, zorder=4, linespacing=1.4)


def arrow(ax, x0, y0, x1, y1, lw=1.3, color='black', ls='-', connectionstyle=None):
    style = dict(arrowstyle='-|>', mutation_scale=14, lw=lw, color=color, ls=ls, zorder=2)
    if connectionstyle:
        style['connectionstyle'] = connectionstyle
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), **style))


def section_header(ax, y, label):
    ax.plot([0.4, 9.6], [y, y], color='#bbbbbb', lw=0.8, zorder=1)
    ax.text(5, y - 0.42, label, ha='center', va='center', fontsize=9.5,
             color=COL_HEADER, fontweight='bold',
             fontfamily='serif')


fig, ax = plt.subplots(figsize=(7.2, 11.5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 15.2)
ax.axis('off')

# ── Section 1 — Biological measurements ─────────────────────────────────────
section_header(ax, 15.0, 'BIOLOGICAL MEASUREMENTS')

draw_box(ax, 5, 13.6, 4.4, 1.0, 'Histology\n(cell segmentation)',
         edgecolor=COL_BACKBONE_EDGE, facecolor=COL_BACKBONE_FACE)
arrow(ax, 5, 13.1, 5, 12.35)
draw_box(ax, 5, 11.85, 4.6, 1.0, 'Biological parameters\n$(f, D_{ex}, r_{mean}, r_{sd})$',
         edgecolor=COL_BACKBONE_EDGE, facecolor=COL_BACKBONE_FACE)

arrow(ax, 5, 11.35, 5, 10.6)

# ── Section 2 — Forward model ───────────────────────────────────────────────
section_header(ax, 10.35, 'FORWARD MODEL')

draw_box(ax, 5, 9.55, 4.6, 1.0, 'RMS Monte Carlo simulator',
         edgecolor=COL_BACKBONE_EDGE, facecolor=COL_BACKBONE_FACE)
arrow(ax, 5, 9.05, 5, 8.3)
draw_box(ax, 5, 7.8, 4.6, 1.0, 'Lookup Table (LUT)',
         edgecolor=COL_BACKBONE_EDGE, facecolor=COL_BACKBONE_FACE, fontweight='bold')
ax.text(5.95, 7.05, 'Delaunay\ninterpolation', ha='left', va='center',
        fontsize=8, style='italic', color='#666666')
arrow(ax, 5, 7.3, 5, 6.55)
draw_box(ax, 5, 6.05, 4.8, 1.0, 'Synthetic DWI signal\n$S(b, TD)$',
         edgecolor=COL_BACKBONE_EDGE, facecolor=COL_BACKBONE_FACE)

# split arrows into applications (cross the section divider, same idiom as
# the section-1/section-2 transition above)
arrow(ax, 5, 5.55, 2.9, 4.05, connectionstyle='arc3,rad=0.15')
arrow(ax, 5, 5.55, 7.1, 4.05, connectionstyle='arc3,rad=-0.15')

# ── Section 3 — Applications ─────────────────────────────────────────────────
section_header(ax, 4.75, 'APPLICATIONS')

# --- Validation branch (muted, supporting / gating role) ---
ax.text(2.9, 3.85, 'Validation', ha='center', va='center', fontsize=10,
        color=COL_VALID_EDGE, fontweight='bold')
draw_box(ax, 2.9, 3.15, 3.7, 1.05, 'Compare vs. measured\nin vivo DWI signal',
         edgecolor=COL_VALID_EDGE, facecolor=COL_VALID_FACE, lw=1.1, ls='--',
         fontsize=9.5)
arrow(ax, 2.9, 2.625, 2.9, 1.95, lw=1.1, color=COL_VALID_EDGE, ls='--')
draw_box(ax, 2.9, 1.5, 3.7, 0.85, 'Agreement check',
         edgecolor=COL_VALID_EDGE, facecolor=COL_VALID_FACE, lw=1.1, ls='--',
         fontsize=9.5)

# --- Optimization branch (emphasised, terminal objective) ---
ax.text(7.1, 3.85, 'Optimization', ha='center', va='center', fontsize=11.5,
        color=COL_OPT_EDGE, fontweight='bold')
draw_box(ax, 7.1, 3.15, 3.9, 1.05, 'Phenotype catalogue',
         edgecolor=COL_OPT_EDGE, facecolor=COL_OPT_FACE, lw=1.5, fontsize=10)

# gate arrow: validation confidence feeds into the optimization branch
arrow(ax, 4.75, 1.925, 5.15, 2.625, lw=1.1, color=COL_VALID_EDGE, ls='--',
      connectionstyle='arc3,rad=-0.3')
ax.text(4.55, 2.35, 'confidence\ngate', ha='center', va='center', fontsize=7.5,
        style='italic', color=COL_VALID_EDGE, rotation=35)

arrow(ax, 7.1, 2.625, 7.1, 1.95, lw=1.5, color=COL_OPT_EDGE)
draw_box(ax, 7.1, 1.5, 3.9, 0.85, 'Grid search over\n$(b\\text{-value}, TD)$',
         edgecolor=COL_OPT_EDGE, facecolor=COL_OPT_FACE, lw=1.5, fontsize=9.5)
arrow(ax, 7.1, 1.075, 7.1, 0.58, lw=1.7, color=COL_OPT_EDGE)
draw_box(ax, 7.1, 0.1, 4.1, 0.9, 'Optimal acquisition\nprotocol',
         edgecolor=COL_OPT_EDGE, facecolor=COL_OPT_FACE_FINAL, lw=2.0,
         fontsize=10.5, fontweight='bold')

ax.set_ylim(-0.6, 15.2)
fig.tight_layout()
out_path = os.path.join(OUT_DIR, 'fig_workflow_framework.png')
fig.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f'Workflow diagram saved: {os.path.abspath(out_path)}')
