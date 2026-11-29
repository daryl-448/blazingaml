# E19: hillclimb, baseline and incumbent M per workload (SPEC v3 §5, §8)

Incumbent `h2a` at 655a96e; 3 attempts, 2 kept. Baseline: `results/p15_baseline_local.json`. M is §5.1's (median of 5; min and max).

| Workload | Baseline M | Incumbent M | min | max | × baseline | From |
|---|---:|---:|---:|---:|---:|---|
| hi_medium/clean_default/cpu | 35.023 s | 8.727 s | 8.695 | 9.128 | 4.01 | h2a |
| hi_medium/clean_wc_hi_medium/cpu | 124.759 s | 18.391 s | 18.287 | 18.628 | 6.78 | h2a |
| hi_small/clean_default/cpu | 1.498 s | 0.945 s | 0.937 | 0.962 | 1.59 | h2a |
| hi_small/clean_wc_hi_small/cpu | 3.709 s | 1.630 s | 1.625 | 1.646 | 2.28 | h2a |
| transxion/clean_default/cpu | 0.450 s | 0.437 s | 0.423 | 0.463 | 1.03 | h2a |
| hi_small/clean_default/cuda | 1.136 s | 1.141 s | 1.139 | 1.143 | 1.0 | h2a |
| hi_small/clean_wc_hi_small/cuda | 2.087 s | 2.086 s | 2.071 | 2.095 | 1.0 | h2a |
| hi_medium/clean_default/cuda | 14.338 s | 13.915 s | 13.868 | 14.003 | 1.03 | h2a |
| hi_medium/clean_wc_hi_medium/cuda | 48.973 s | 49.543 s | 49.474 | 49.572 | 0.99 | h2a |

## Stop predicate (§5.2)

- 4x_on_both_primary: True
- H1_H4_attempted_or_ruled_out: False
- no_guard_regressed: True
- every_kept_change_verified: check by hand: the verification column of each kept row

## Decision log

| id | hypothesis | change | before | after | delta | verification | verdict | note |
|---|---|---|---|---|---|---|---|---|
| h1a | H1: slab SCC filter (W=delta) for clean tcyc on CPU, per-slab OpenMP dispatch | include/blz/slab_scc.hpp, src/ir/plan.cpp, src/codegen/cpu_emitter.cpp, src/runtime/chunk_driver.cpp | 35.023 / 124.759 | 23.983 / 89.911 | -31.5 % / -27.9 % | V-proof 39/39 + 55/55 mutants; codegen --smoke rel; ctest rel 215/215 | reverted | SCREEN-FASTER; primary faster (-31.5% / -27.9%), superseded by h1b: per-slab OpenMP dispatch across 365 slabs slowed transxion +8.4% (0.488s vs 0.450s) and per-batch scratch realloc inflated build time |
| h1b | H1: slab SCC filter (W=delta) for clean tcyc on CPU, batch-level OpenMP dispatch and reused scratch | 7413686: include/blz/slab_scc.hpp, src/ir/plan.cpp, src/codegen/cpu_emitter.cpp, src/runtime/chunk_driver.cpp | 35.023 / 124.759 | 18.299 / 74.845 | -47.8 % / -40.0 % | V-proof 39/39 + 55/55; V-cert unit test (planted split component); stale-clear mutant caught by T4 (V-mut); V-code 26/26 CPU+ASan+noopt + 3/3 hybrid + l3_random + ctest rel-cuda 246/246; V-diff 10k dense (clean_default) + 10k sparse (clean_all) + 4200 metamorphic; V-mut 5/5 | kept | KEEP; primary -47.8% (1.91x) and -40.0% (1.67x); zero guard regressions; all 9 row hashes match baseline |
| h2a | H2: fallback degree-2 filter (PCsrView::degree + TCsrView::has_two_distinct + hoisted fixed range) for clean sg and sg_ord on CPU | 655a96e: include/blz/primitives.hpp, src/ir/plan.cpp, src/codegen/cpu_emitter.cpp | 18.299 / 74.845 | 8.727 / 18.391 | -52.3 % / -75.4 % | V-proof 46/46 + 61/61 mutants (SgFilter.lean); V-cert local verified primitives (T4 sg_deg2); V-code 26/26 CPU+ASan+noopt + 3/3 hybrid + l3_random + ctest rel-cuda 246/246; V-diff 10k dense (clean_default, per proposed D-97) + 10k sparse (clean_all) + 4200 metamorphic + HI-Small/TransXion exact hashes; V-mut 5/5 | kept | KEEP; KEEP; primary -52.3% (4.01x baseline) and -75.4% (6.78x baseline); zero guard regressions (TransXion -7.5%); zero extra RSS; all 9 row hashes match baseline; h2b skipped per Amdahl budget |
