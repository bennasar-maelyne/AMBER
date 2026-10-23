"""
Reduced CNR heatmap figure for the manuscript (2 representative pairs
instead of all 15), to replace the full fig2_cnr_heatmaps grid in the
main text. Full grid stays available as Supplementary (fig2_cnr_heatmaps.png).

Pairs chosen from summary_table.csv ranking, RE-CHECKED after adding the
necrosis phenotype (previous 5-phenotype extremes were Cyst/Fibrosis and
Small cells/Fibrosis -- necrosis changes the low end):
  - Cyst / Fibrosis   -> highest CNR overall (most discriminable pair), 12.46 -- unchanged
  - Edema / Necrosis  -> lowest CNR overall (least discriminable pair), 0.65 -- NEW low
    extreme (previously Small cells/Fibrosis at 1.36, now 2nd-lowest)

Run after opt_engine.py / opt_figures.py (reads results/opt_results.npz).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tumor_catalog import CATALOG

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
NPZ_PATH = os.path.join(THIS_DIR, "results", "opt_results.npz")
OUT_DIR  = os.path.join(THIS_DIR, "Figures", "opt_results")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9})

# Match the Word draft: full text width = 16.0 cm (Paper_v5.docx, A4, 2.5 cm margins).
# No bbox_inches="tight" on savefig below, so this figsize is exactly the
# exported physical size (tight_layout still avoids clipping).
FIG_WIDTH_IN = 16.0 / 2.54

# Pairs to keep, as (phenotype_A, phenotype_B) matching CATALOG "name" keys
PAIRS_TO_SHOW = [
    ("cyst", "fibrosis"),   # most discriminable overall
    ("edema", "necrosis"),  # least discriminable overall (was small_cells/fibrosis
                             # pre-necrosis; necrosis becomes the new low extreme)
]

data     = np.load(NPZ_PATH, allow_pickle=True)
bval_use = data["bval_use"]
TD       = data["TD"]

label_map = {p["name"]: p["label"] for p in CATALOG}


def cell_edges(centers):
    c = np.asarray(centers, dtype=float)
    edges = np.empty(len(c) + 1)
    edges[1:-1] = (c[:-1] + c[1:]) / 2
    edges[0]    = c[0]  - (c[1]  - c[0])  / 2
    edges[-1]   = c[-1] + (c[-1] - c[-2]) / 2
    return edges


def draw_heatmap(ax, CNR, bval_arr, TD_arr, vmax, cmap="hot"):
    b_edges  = cell_edges(bval_arr)
    td_edges = cell_edges(TD_arr)
    im = ax.pcolormesh(b_edges, td_edges, CNR, cmap=cmap, vmin=0, vmax=vmax)

    ax.set_xticks(bval_arr)
    # Vertical labels, and skip every other label in the low-b region (0.1-1.0
    # ms/um2 packed into a small x-range): even at 90deg, adjacent labels
    # there are closer together than one character's width at this panel size.
    _skip = {0.25, 0.75}
    ax.set_xticklabels([("" if b in _skip else f"{b:.2f}") for b in bval_arr],
                        rotation=90, ha="center")
    ax.set_yticks(TD_arr)
    ax.set_yticklabels([f"{t:.0f}" for t in TD_arr])
    return im


def load_cnr(pA, pB):
    key = f"{pA}_vs_{pB}"
    if f"{key}__CNR" in data.files:
        return data[f"{key}__CNR"]
    key_rev = f"{pB}_vs_{pA}"
    return data[f"{key_rev}__CNR"]


vmax_cnr = max(np.nanmax(load_cnr(pA, pB)) for pA, pB in PAIRS_TO_SHOW)

_orig_w = 6 * len(PAIRS_TO_SHOW) + 1
fig, axes = plt.subplots(1, len(PAIRS_TO_SHOW), figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 5 / _orig_w))
if len(PAIRS_TO_SHOW) == 1:
    axes = [axes]

for ax, (pA, pB) in zip(axes, PAIRS_TO_SHOW):
    CNR = load_cnr(pA, pB)
    im = draw_heatmap(ax, CNR, bval_use, TD, vmax_cnr)

    best_ti, best_bi = np.unravel_index(np.nanargmax(CNR), CNR.shape)
    ax.plot(bval_use[best_bi], TD[best_ti], marker="*", color="cyan", ms=8, zorder=5)

    ax.set_title(f"{label_map[pA]} vs {label_map[pB]}", fontsize=9)
    ax.set_xlabel("b (ms/µm²)")
    ax.set_ylabel("TD (ms)")
    plt.colorbar(im, ax=ax, shrink=0.85, label="CNR")

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_cnr_heatmaps_2pairs.png"), dpi=300)
plt.close(fig)
print(f"Saved -> {os.path.join(OUT_DIR, 'fig2_cnr_heatmaps_2pairs.png')}")
