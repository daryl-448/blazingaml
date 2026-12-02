# E18: TransXion, classifier selected on validation (SPEC v3 §6.4, §8)

git 7b6e81b. fit rows [0, 1,817,503) with 2,960 positives, val rows [1,817,503, 2,423,336) with 779 positives.

Ladder fixed before any fit (bench/e18.py): V2 D-19's rule, adopt at +2.0 F1, ties within 0.1 to fewer columns; 8 of 12 fits; RSS cap 6,144 MiB.

| Source | Profile | Wall | Peak RSS | Size |
|---|---|---:|---:|---:|
| D | clean_default | 0.8 s | 456 MiB | 0.37 GiB |
| W | clean_wc_hi_small | 0.9 s | 457 MiB | 0.37 GiB |
| A | clean_all | 3.4 s | 1,640 MiB | 1.78 GiB |

| Rung | Features | XGBoost | Columns | Val F1 | Precision | Recall | PR-AUC | Δ | Decision | Fit s | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | base | R0 | 7 | 6.58 | 0.064 | 0.068 | 0.021 | — | adopted (first incumbent) | 3 | 533 MiB |
| 2 | D | R0 | 40 | 31.43 | 0.359 | 0.280 | 0.192 | 24.85 | adopted (+24.85 >= 2.0) | 8 | 714 MiB |
| 3 | W | R0 | 40 | 31.58 | 0.348 | 0.289 | 0.195 | 0.14 | kept incumbent (+0.14 < 2.0) | 9 | 808 MiB |
| 4 | A | R0 | 61 | 31.48 | 0.344 | 0.290 | 0.221 | 0.04 | kept incumbent (+0.04 < 2.0) | 12 | 1,006 MiB |
| 5 | WX | R0 | 61 | 29.29 | 0.319 | 0.271 | 0.180 | -2.15 | kept incumbent (-2.15 < 2.0) | 11 | 1,041 MiB |
| 6 | D+vs | R0 | 92 | 32.98 | 0.283 | 0.394 | 0.166 | 1.54 | kept incumbent (+1.54 < 2.0) | 21 | 1,609 MiB |
| 7 | D | S5 | 40 | 44.20 | 0.345 | 0.616 | 0.300 | 12.76 | adopted (+12.76 >= 2.0) | 9 | 1,241 MiB |
| 8 | D | X7 | 40 | 25.33 | 0.246 | 0.261 | 0.166 | -18.87 | kept incumbent (-18.87 < 2.0) | 37 | 1,248 MiB |

Incumbent: rung 7 (D/S5), validation F1 44.20. Gain share: D:fan_in 35%, D:deg_out 19%, D:tcyc 14%, base 14%, D:deg_in 14%, D:fan_out 3%.
Frozen in `configs/e18_transxion_frozen.yaml` on 2026-12-02.

**Test (scored once, rung 7):** F1 39.66, precision 0.314, recall 0.539, PR-AUC 0.248 on rows [2,423,336, 3,029,170) with 902 positives.
