"""
ADC simule de chaque phenotype du catalogue v2 (test predictif P2.2, colonnes
« ADC simule » du Tableau 2).

ADC = -ln S(b = 1 ms/um^2) / b, au TD du protocole standard faisable a 80 mT/m
(TD = 30 ms, comme standard_protocol.py) ; TD = 20 ms rappele pour comparaison avec
la premiere version du tableau (couple infaisable a 80 mT/m). Mediane [p5 - p95] sur
2000 tirages LHS par phenotype (meme tirage qu'opt_engine.sample_phenotype).

Sortie :
  results/adc_catalog.csv

Usage:
    python adc_catalog.py
"""
import os

import numpy as np
import pandas as pd

from opt_engine import load_lut, build_blocks, interpolate_batch, sample_phenotype
from tumor_catalog import LUT_PATH, CATALOG

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(THIS_DIR, "results", "adc_catalog.csv")

N = 2000
B_ADC = 1.0                                     # ms/um^2 = 1000 s/mm^2
TD_LIST = (30.0, 20.0)                          # standard faisable a 80 mT/m, puis ancien


def main():
    params, sig_norm, bval, TD, _ = load_lut(LUT_PATH)
    blocks = build_blocks(params, sig_norm)
    bi = int(np.where(np.isclose(bval, B_ADC))[0][0])
    rows = []
    for p in CATALOG:
        X = sample_phenotype(p, n=N)
        S = interpolate_batch(X, blocks[p.get("block", "S")], f_min=0.0)
        for td in TD_LIST:
            ti = int(np.where(np.isclose(TD, td))[0][0])
            adc = -np.log(S[:, ti, bi]) / B_ADC
            adc = adc[np.isfinite(adc)]
            rows.append(dict(phenotype=p["label"], TD=td, n=len(adc), median=np.median(adc),
                             p5=np.percentile(adc, 5), p95=np.percentile(adc, 95)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, float_format="%.3f")
    w = df.pivot(index="phenotype", columns="TD")
    print(f"ADC simule (um^2/ms) a b = {B_ADC:g} ms/um^2, mediane [p5-p95] sur {N} tirages\n")
    for name in [p["label"] for p in CATALOG]:
        cells = [f"{w.loc[name, ('median', td)]:.2f} [{w.loc[name, ('p5', td)]:.2f}-"
                 f"{w.loc[name, ('p95', td)]:.2f}]" for td in TD_LIST]
        print(f"  {name:28s} TD 30 : {cells[0]:20s}   (TD 20 : {cells[1]})")
    print(f"\n-> {OUT_CSV}")


if __name__ == "__main__":
    main()
