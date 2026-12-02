# E18: LI-Small, classifier selected on validation (SPEC v3 §6.4, §8)

git 7b6e81b. fit rows [0, 4,154,859) with 1,813 positives, val rows [4,154,859, 5,539,449) with 827 positives.

Ladder fixed before any fit (bench/e18.py): V2 D-19's rule, adopt at +2.0 F1, ties within 0.1 to fewer columns; 8 of 12 fits; RSS cap 6,144 MiB.

| Source | Profile | Wall | Peak RSS | Size |
|---|---|---:|---:|---:|
| D | clean_default | 2.3 s | 698 MiB | 0.85 GiB |
| W | clean_wc_li_small | 2.5 s | 675 MiB | 0.85 GiB |
| A | clean_all | 21.2 s | 1,912 MiB | 4.08 GiB |

| Rung | Features | XGBoost | Columns | Val F1 | Precision | Recall | PR-AUC | Δ | Decision | Fit s | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | base | R0 | 7 | 0.48 | 1.000 | 0.002 | 0.020 | — | adopted (first incumbent) | 10 | 878 MiB |
| 2 | D | R0 | 40 | 2.38 | 0.714 | 0.012 | 0.053 | 1.9 | kept incumbent (+1.90 < 2.0) | 22 | 1,203 MiB |
| 3 | W | R0 | 40 | 3.08 | 0.812 | 0.016 | 0.075 | 2.6 | adopted (+2.60 >= 2.0) | 22 | 1,259 MiB |
| 4 | A | R0 | 61 | 3.10 | 1.000 | 0.016 | 0.071 | 0.01 | kept incumbent (+0.01 < 2.0) | 30 | 1,483 MiB |
| 5 | WX | R0 | 61 | 4.49 | 0.950 | 0.023 | 0.099 | 1.4 | kept incumbent (+1.40 < 2.0) | 29 | 1,490 MiB |
| 6 | W+vs | R0 | 92 | 6.98 | 0.938 | 0.036 | 0.099 | 3.9 | adopted (+3.90 >= 2.0) | 50 | 2,281 MiB |
| 7 | W+vs | S5 | 92 | 8.88 | 0.541 | 0.048 | 0.088 | 1.89 | kept incumbent (+1.89 < 2.0) | 49 | 2,284 MiB |
| 8 | W+vs | X7 | 92 | 4.46 | 0.760 | 0.023 | 0.081 | -2.52 | kept incumbent (-2.52 < 2.0) | 188 | 2,273 MiB |

Incumbent: rung 6 (W+vs/R0), validation F1 6.98. Gain share: A:vstats 62%, base 24%, W:fan_out 9%, W:fan_in 2%, W:deg_in 2%, W:deg_out 1%.
Frozen in `configs/e18_li_small_frozen.yaml` on 2026-12-02.

**Test (scored once, rung 6):** F1 10.36, precision 0.850, recall 0.055, PR-AUC 0.126 on rows [5,539,449, 6,924,049) with 925 positives.
The paper's Table 2: XGB only 10.1, Fan+Degree+Cycle+SG 18.4.
