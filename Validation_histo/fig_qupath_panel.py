"""
Combined figure — QuPath histology + ROI segmentation, 3 slides (panels A, B, C)

  (A) Patient 1, H&E slide 1
  (B) Patient 1, H&E slide 2
  (C) Patient 2, H&E slide 1

Simply assembles the three existing whole-slide QuPath screenshots
(with ROI segmentation boxes already drawn) into one side-by-side figure.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

os.chdir(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join('..', 'Paper', 'Figures')

plt.rcParams.update({'font.family': 'serif', 'font.size': 9})

# Match the Word draft: full text width = 16.0 cm (Paper_v5.docx, A4, 2.5 cm margins).
# No bbox_inches="tight" on savefig below, so this figsize is exactly the
# exported physical size (tight_layout still avoids clipping).
FIG_WIDTH_IN = 16.0 / 2.54

panels = [
    ('QuPath_H&E1.png',      'Patient 1 — H&E 1'),
    ('QuPath_H&E2_pat1.png', 'Patient 1 — H&E 2'),
    ('QuPath_H&E1_pat3.png', 'Patient 2 — H&E 1'),
]
labels = ['A', 'B', 'C']

fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 5.5 / 15))
for ax, (fname, title), lab in zip(axes, panels, labels):
    img = mpimg.imread(os.path.join(FIG_DIR, fname))
    ax.imshow(img)
    ax.axis('off')
    ax.text(0.02, 0.98, f'({lab})', transform=ax.transAxes,
            va='top', ha='left', fontsize=12, fontweight='bold', color='black')

fig.tight_layout(w_pad=1.0)
out_path = os.path.join(FIG_DIR, 'fig_qupath_panel_ABC.png')
fig.savefig(out_path, dpi=450)
plt.close(fig)
print(f'Combined QuPath panel saved: {os.path.abspath(out_path)}')
