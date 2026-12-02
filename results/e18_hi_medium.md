# E18: HI-Medium, classifier selected on validation (SPEC v3 §6.4, §8)

git dacf5bc. fit rows [0, 19,139,453) with 15,536 positives, val rows [19,139,453, 25,519,347) with 9,054 positives.

Ladder fixed before any fit (bench/e18.py): V2 D-19's rule, adopt at +2.0 F1, ties within 0.1 to fewer columns; 7 of 12 fits; RSS cap 6,144 MiB.

| Source | Profile | Wall | Peak RSS | Size |
|---|---|---:|---:|---:|
| D | clean_default | 8.6 s | 2,650 MiB | 3.92 GiB |
| W | clean_wc_hi_medium | 13.7 s | 2,528 MiB | 3.92 GiB |
| A | clean_all | 283.8 s | 4,353 MiB | 18.78 GiB |

| Rung | Features | XGBoost | Columns | Val F1 | Precision | Recall | PR-AUC | Δ | Decision | Fit s | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | base | R0 | 7 | 3.42 | 0.105 | 0.020 | 0.025 | — | adopted (first incumbent) | 50 | 3,014 MiB |
| 2 | D | R0 | 40 | 15.02 | 0.825 | 0.083 | 0.302 | 11.6 | adopted (+11.60 >= 2.0) | 107 | 4,355 MiB |
| 3 | W | R0 | 40 | 31.06 | 0.809 | 0.192 | 0.365 | 16.04 | adopted (+16.04 >= 2.0) | 103 | 4,327 MiB |
| 4 | A | R0 | 61 | 15.74 | 0.851 | 0.087 | 0.300 | -15.32 | kept incumbent (-15.32 < 2.0) | 148 | 5,178 MiB |
| 5 | WX | R0 | 61 | 31.98 | 0.817 | 0.199 | 0.377 | 0.92 | kept incumbent (+0.92 < 2.0) | 136 | 5,178 MiB |
| 6 | W+vs | R0 | 92 | — | — | — | — | — | capacity: estimated peak RSS 6,465 MiB > cap 6,144 MiB | — | — |
| 7 | W | S5 | 40 | 44.20 | 0.679 | 0.328 | 0.420 | 13.14 | adopted (+13.14 >= 2.0) | 106 | 4,362 MiB |
| 8 | W | X7 | 40 | 43.10 | 0.716 | 0.308 | 0.405 | -1.1 | kept incumbent (-1.10 < 2.0) | 481 | 4,374 MiB |

Incumbent: rung 7 (W/S5), validation F1 44.20. Gain share: base 58%, W:fan_out 13%, W:fan_in 10%, W:deg_out 7%, W:deg_in 6%, W:tcyc 3%.
Frozen in `configs/e18_hi_medium_frozen.yaml` on 2026-12-02.

**Test (scored once, rung 7):** F1 48.73, precision 0.638, recall 0.394, PR-AUC 0.488 on rows [25,519,347, 31,898,238) with 10,640 positives.
The paper's Table 2: XGB only 10.4, Fan+Degree+Cycle+SG 51.1.
