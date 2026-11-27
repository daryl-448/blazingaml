# E19: hillclimb, baseline and incumbent M per workload (SPEC v3 §5, §8)

Incumbent `h1b` at 7413686; 2 attempts, 1 kept. Baseline: `results/p15_baseline_local.json`. M is §5.1's (median of 5; min and max).

| Workload | Baseline M | Incumbent M | min | max | × baseline | From |
|---|---:|---:|---:|---:|---:|---|
| hi_medium/clean_default/cpu | 35.023 s | 18.299 s | 18.194 | 18.342 | 1.91 | h1b |
| hi_medium/clean_wc_hi_medium/cpu | 124.759 s | 74.845 s | 73.945 | 74.998 | 1.67 | h1b |
| hi_small/clean_default/cpu | 1.498 s | 1.256 s | 1.225 | 1.280 | 1.19 | h1b |
| hi_small/clean_wc_hi_small/cpu | 3.709 s | 2.977 s | 2.962 | 3.016 | 1.25 | h1b |
| transxion/clean_default/cpu | 0.450 s | 0.472 s | 0.447 | 0.501 | 0.95 | h1b |
| hi_small/clean_default/cuda | 1.136 s | 1.152 s | 1.138 | 1.160 | 0.99 | h1b |
| hi_small/clean_wc_hi_small/cuda | 2.087 s | 2.114 s | 2.106 | 2.132 | 0.99 | h1b |
| hi_medium/clean_default/cuda | 14.338 s | 14.129 s | 14.067 | 14.323 | 1.01 | h1b |
| hi_medium/clean_wc_hi_medium/cuda | 48.973 s | 50.396 s | 50.205 | 50.558 | 0.97 | h1b |

## Stop predicate (§5.2)

- 4x_on_both_primary: False
- H1_H4_attempted_or_ruled_out: False
- no_guard_regressed: True
- every_kept_change_verified: check by hand: the verification column of each kept row

## Decision log

| id | hypothesis | change | before | after | delta | verification | verdict | note |
|---|---|---|---|---|---|---|---|---|
| h1a | H1: slab SCC filter (W=delta) for clean tcyc on CPU, per-slab OpenMP dispatch | include/blz/slab_scc.hpp, src/ir/plan.cpp, src/codegen/cpu_emitter.cpp, src/runtime/chunk_driver.cpp | 35.023 / 124.759 | 23.983 / 89.911 | -31.5 % / -27.9 % | V-proof 39/39 + 55/55 mutants; codegen --smoke rel; ctest rel 215/215 | reverted | SCREEN-FASTER; primary faster (-31.5% / -27.9%), superseded by h1b: per-slab OpenMP dispatch across 365 slabs slowed transxion +8.4% (0.488s vs 0.450s) and per-batch scratch realloc inflated build time |
| h1b | H1: slab SCC filter (W=delta) for clean tcyc on CPU, batch-level OpenMP dispatch and reused scratch | 7413686: include/blz/slab_scc.hpp, src/ir/plan.cpp, src/codegen/cpu_emitter.cpp, src/runtime/chunk_driver.cpp | 35.023 / 124.759 | 18.299 / 74.845 | -47.8 % / -40.0 % | V-proof 39/39 + 55/55; V-cert unit test (planted split component); stale-clear mutant caught by T4 (V-mut); V-code 26/26 CPU+ASan+noopt + 3/3 hybrid + l3_random + ctest rel-cuda 246/246; V-diff 10k dense (clean_default) + 10k sparse (clean_all) + 4200 metamorphic; V-mut 5/5 | kept | KEEP; primary -47.8% (1.91x) and -40.0% (1.67x); zero guard regressions; all 9 row hashes match baseline |
