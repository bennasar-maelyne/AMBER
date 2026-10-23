# Necrosis LUT — sensitivity sub-studies (κ_alive, swelling_factor)

**Context.** The necrosis extension of the LUT (two-population, alive/dead cells) fixes two
parameters instead of leaving them free: living-cell permeability κ_alive = 0.01 µm/ms and the
necrotic:viable radius ratio (swelling_factor) = 1.2. Both choices are backed by literature
(Stanisz et al. 1997 for κ_alive; 30–100% oncotic volume increase, refs 26–27, for swelling), but
Josh flagged that reviewers are likely to ask whether the model's conclusions are sensitive to
these fixed values — permeability in particular "can vary wildly in vivo, especially in
pathology." Three targeted sub-studies were run to answer this directly, by re-simulating a
representative subset of geometries at several alternative values and comparing the predicted
signal to what the fixed-value assumption predicts. This document describes the method, reports
the results, and gives a verdict on whether each simplification is justified.

Source data: `lookup_table_two_pop_sensitivity.mat` (600 points, `is_sensitivity=1` in the raw
sphere outputs), analysed by `necrosis_lut_sensitivity.py`.

---

## Method (shared across all three studies)

Each swept parameter value is compared to the fixed baseline (κ_alive=0.01, swelling=1.2) **at
the identical geometry** (same f, Dex, rmean, rsd, kappa_dead, f_alive) — the only thing that
differs between the test and baseline signal is the swept parameter itself. The metric is the
relative signal deviation

```
dS/S(b, TD) = |S_test(b, TD) − S_baseline(b, TD)| / S_baseline(b, TD)
```

computed on the full acquisition grid (10 non-zero b-values × 5 TD = 50 points per geometry).
This is a model-vs-model comparison, not a comparison against measured DWI (no patient in this
study had necrotic tissue) — so it is reported as a descriptive exceedance curve against a
continuous threshold, not a formal statistical test with a single p-value.

Baseline signals are taken from wherever they were actually simulated: `lookup_table_two_pop.mat`
(main LUT) for the 64-corner sub-block, or embedded directly in the sensitivity batch for the
interior-LHS and phenotype sub-blocks (each of which includes its own κ_alive=0.01 replicate at
the same geometry). All 520 test points found a matching baseline (0 unpaired), which was checked
against the expected counts derived independently from the MATLAB generation script.

192 of the original 1848 simulated spheres (across all blocks) failed upstream at the CPU-packing
stage — deterministically, whenever the total cell fraction f=0 exactly (an empty phantom is a
degenerate/trivial case, S/S0=1 by construction; `lookup_table_optim.mat` already excludes this
exact corner via f ∈ [0.001, 1.0]). This reduces coverage of the 64-corner sub-block by about a
third in the two geometry-space studies below but does not affect the interior-LHS or phenotype
sub-blocks, whose geometries never land exactly on f=0.

---

## A. κ_alive sweep

### Principle

κ_alive tested at {0.02, 0.04, 0.06} µm/ms (0.01 baseline already covered by the main LUT block),
at 92 geometries spanning the necrosis LUT's own parameter space: 32 of the 64 hypercube corners
(the other 32 failed at f=0, see above) + 60 interior points drawn by LHS (n ≈ 10× the 6 free
dimensions, Loeppky, Sacks & Welch 2009 rule-of-thumb). 276 test points × 50 (b, TD) = 13 800
samples.

### What it captures

Whether κ_alive=0.01 is a safe assumption **across the necrosis LUT's own operating range** — the
full spectrum of necrotic tissue it is used to simulate (f_alive from fully necrotic to fully
viable), not any one specific tissue type.

### Results

![Exceedance curves](../Paper/Figures/figS_necrosis_sensitivity_exceedance.png)

![Dose-response](../Paper/Figures/figS_necrosis_sensitivity_dose_response.png)

| κ_alive tested | median dS/S | p95 dS/S | % > 2.5% | % > 5% |
|---|---|---|---|---|
| 0.02 | 1.0% | 17.2% | 33.7% | 21.6% |
| 0.04 | 2.3% | 34.7% | 48.5% | 36.6% |
| 0.06 | 3.2% | 46.6% | 54.2% | 42.3% |

Clear dose-dependence (both figures): the median grows roughly linearly with κ_alive, and the tail
grows much faster than the median — the distribution is strongly right-skewed. A **low median
does not contradict a high exceedance fraction**: at κ_alive=0.04, half of all (geometry, b, TD)
points deviate by less than 2.3%, but over a third still exceed 5%, because the sensitivity is
highly non-uniform across the grid — most points (typically low b, or low f_alive) are barely
affected, while a minority (high b, high f_alive) deviate strongly. This is confirmed by the
f_alive-stratified check we ran during development (not kept as a final figure, but reproducible
from `dS_grid` in the script): median dS/S rises from ~0.4% at f_alive≈0.1 to ~4.2% at
f_alive≈0.9 — physically consistent, since κ_alive can only act on the *alive* fraction of the
tissue.

### Verdict

**Partially justified, with a caveat that favours our specific use case.** The effect is real and
dose-dependent, not negligible in the tail. But it concentrates where f_alive is high (little
necrosis). The Necrosis catalog phenotype we defined uses f_alive=0.30 (literature-anchored,
mostly-necrotic tissue) — on the safer side of this gradient. The assumption is more fragile for
lightly-necrotic geometries than for the heavily-necrotic ones this catalog entry actually
represents.

---

## B. swelling_factor sweep

### Principle

Same 92 geometries as study A (corners + interior points shared by design, for a strictly paired
comparison), swelling_factor tested at {1.09, 1.26} — the radius-ratio equivalents of the 30% and
100% oncotic volume-increase bounds already cited for the fixed value of 1.2 (refs 26–27). 184
test points × 50 = 9200 samples.

### What it captures

Whether swelling_factor=1.2 is a safe assumption across the same operating range as study A.

### Results

(Same two figures as above, right-hand panel / orange-brown curves.)

| swelling tested | median dS/S | p95 dS/S | % > 2.5% | % > 5% |
|---|---|---|---|---|
| 1.09 | 0.5% | 7.9% | 18.3% | 9.1% |
| 1.26 | 0.4% | 5.7% | 14.0% | 6.0% |

An order of magnitude smaller than study A at every summary statistic. The dose-response figure
shows a shallow, roughly symmetric V-shape around the baseline (1.2) — expected, since swelling
can deviate in either direction from the fixed value, unlike κ_alive which was only tested above
its baseline.

### Verdict

**Justified.** Deviations are small in both the typical case and the tail; no dose-dependence
concern comparable to study A.

---

## C. κ_alive × phenotype sweep

### Principle

κ_alive tested at {0.02, 0.04, 0.06} (0.01 baseline embedded at the same geometries) at 4 LHS
points drawn from within each of the 5 non-necrotic catalog phenotypes' own bounds (Edema, Cyst,
Large cells, Small cells, Fibrosis), f_alive=1 fixed (no dead cells — these are not necrotic
tissue, so κ_dead is inert). 80 combinations total, 3000 samples.

### What it captures

This is a different question from A and B: not "does κ_alive matter for the necrosis LUT", but
**"does κ_alive=0.01 remain safe for the *other five* catalog phenotypes"**, at the TD they are
actually optimized over. Motivation: TD*=80 ms is the Level-1 optimum found for every phenotype
pair in Section 3.3, above the ~55 ms threshold (ref 32, water residency time ref 31) beyond which
permeability effects become non-negligible. Study A's corners only reach f_alive=1 at extreme,
non-representative combinations of the other 5 parameters — it cannot answer this question for
the actual phenotype ranges used in the optimization. Study C targets it directly.

### Results (computed, not yet plotted as a standalone figure — see below)

| κ_alive tested | median dS/S | p95 dS/S |
|---|---|---|
| 0.02 | 2.6% | 17.6% |
| 0.04 | 6.6% | 34.6% |
| 0.06 | 9.9% | 46.3% |

By phenotype (pooled over the 3 tested κ_alive values): median dS/S ranges from 3.9% (Cyst) to
7.2% (Small cells); Cyst has the heaviest tail (p95 = 48.5%) despite the lowest median.

This is **the largest effect of the three studies** — larger than study A at every κ_alive value
tested, despite using the same parameter sweep, because f_alive=1 is fixed here (maximal exposure
to κ_alive) rather than spanning the full [0,1] range.

### Why this isn't plotted as a raw dS/S figure

A signal-magnitude view here would mostly repeat, at different geometries, the same κ_alive
dose-dependence already shown in study A. The question that actually matters is **decision-level,
not signal-level**: does this deviation change the *recommended acquisition protocol* (b*, TD*)
for phenotype pairs, or the CNR loss if the co-optimized protocol at κ_alive=0.01 is kept anyway?
That requires re-running the CNR/discrimination machinery from `opt_engine.py` on these paired
points — deferred until the necrosis phenotype is added to the catalog and `opt_engine.py` is
adapted for multi-LUT phenotypes (both in progress), so the same refactored functions can be
reused rather than duplicating CNR logic here. This section will be updated with that result.

### Verdict (provisional, pending the decision-level analysis above)

**Not yet justified without qualification.** Signal-level deviations here are the largest of the
three studies and grow with TD (see the vs-TD check run during development: mean |dS/S| rises
from ~5-11% at TD=20ms to ~7-20% at TD=80ms depending on κ_alive). This is consistent with, rather
than contradicting, the ref-32 hypothesis that motivated the study: permeability effects do become
non-negligible at the TD actually used for the optimization. Whether this changes the *recommended*
protocol is the open question the (b*, TD*) analysis will settle.

---

## Are the fixed-value simplifications justified? — Summary

| Assumption | Where it's used | Verdict | Basis |
|---|---|---|---|
| swelling_factor = 1.2 | Necrosis LUT (all uses) | ✅ Justified | Study B: median ≤0.5%, no TD trend, order of magnitude smaller than κ_alive |
| κ_alive = 0.01 | Necrosis LUT's own geometry space | ⚠️ Partially justified | Study A: real, dose-dependent tail effect, but concentrated at high f_alive — favourable for our f_alive=0.30 catalog choice |
| κ_alive = 0.01 | The other 5 catalog phenotypes, at TD up to 80 ms | ❌ Open question | Study C: largest effect of the three, grows with TD; decision-level impact (does b*/TD* shift?) not yet quantified |

The swelling assumption can be defended as-is. The κ_alive assumption for the necrosis LUT itself
is defensible with the caveat above, and worth one sentence acknowledging the tail behaviour. The
κ_alive assumption as used for the other five phenotypes is the one genuinely open item — it
should not be presented as settled until the (b*, TD*) shift analysis is done; the current
Methods-section text ("previous study showed negligible influence... at TD used in the
histological validation... the extension to longer TD... is assessed directly via a targeted
sensitivity analysis") already flags this as a separate, TD-extended question rather than claiming
it's resolved by the original validation-TD argument, which stays accurate.

---

## Next steps

1. Add the `necrosis` phenotype to `tumor_catalog.py` (done — f∈[0.10,0.35], Dex∈[2.0,3.0] µm²/ms,
   rmean∈[5,12] µm, rsd∈[1,4] µm, κ_dead=0.2 µm/ms fixed, f_alive=0.30 fixed; literature candidates,
   not yet validated with Josh).
2. Adapt `opt_engine.py` for multi-LUT phenotypes (per-phenotype LUT loading/triangulation,
   6D query for necrosis with 2 fixed dims appended to the 4 free ones).
3. Re-run the (b*, TD*) shift analysis for study C (and, time permitting, study A) using the
   refactored `opt_engine.py` CNR machinery on the paired sensitivity-batch geometries — this
   closes the open item in the summary table above.
4. Fold the final verdicts into the paper's Discussion / Supplementary Material once (3) is done.
