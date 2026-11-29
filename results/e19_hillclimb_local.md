# E19: hillclimb, baseline and incumbent M per workload (SPEC v3 §5, §8)

Incumbent `h3c` at 67d980c; 6 attempts, 3 kept. Baseline: `results/p15_baseline_local.json`. M is §5.1's (median of 5; min and max).

| Workload | Baseline M | Incumbent M | min | max | × baseline | From |
|---|---:|---:|---:|---:|---:|---|
| hi_medium/clean_default/cpu | 35.023 s | 7.858 s | 7.821 | 7.888 | 4.46 | h3c |
| hi_medium/clean_wc_hi_medium/cpu | 124.759 s | 17.749 s | 17.609 | 17.870 | 7.03 | h3c |
| hi_small/clean_default/cpu | 1.498 s | 0.784 s | 0.771 | 0.801 | 1.91 | h3c |
| hi_small/clean_wc_hi_small/cpu | 3.709 s | 1.496 s | 1.490 | 1.547 | 2.48 | h3c |
| transxion/clean_default/cpu | 0.450 s | 0.347 s | 0.342 | 0.362 | 1.3 | h3c |
| hi_small/clean_default/cuda | 1.136 s | 1.155 s | 1.146 | 1.166 | 0.98 | h3c |
| hi_small/clean_wc_hi_small/cuda | 2.087 s | 2.113 s | 2.105 | 2.115 | 0.99 | h3c |
| hi_medium/clean_default/cuda | 14.338 s | 14.048 s | 14.030 | 14.100 | 1.02 | h3c |
| hi_medium/clean_wc_hi_medium/cuda | 48.973 s | 50.152 s | 50.093 | 50.228 | 0.98 | h3c |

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
| h2a | H2: fallback degree-2 filter (PCsrView::degree + TCsrView::has_two_distinct + hoisted fixed range) for clean sg and sg_ord on CPU | 655a96e: include/blz/primitives.hpp, src/ir/plan.cpp, src/codegen/cpu_emitter.cpp | 18.299 / 74.845 | 8.727 / 18.391 | -52.3 % / -75.4 % | V-proof 46/46 + 61/61 mutants (SgFilter.lean); V-cert local verified primitives (T4 sg_deg2); V-code 26/26 CPU+ASan+noopt + 3/3 hybrid + l3_random + ctest rel-cuda 246/246; V-diff 10k dense (clean_default, per proposed D-97) + 10k sparse (clean_all) + 4200 metamorphic + HI-Small/TransXion exact hashes; V-mut 5/5 | kept | KEEP; primary -52.3% (4.01x baseline) and -75.4% (6.78x baseline); zero guard regressions (TransXion -7.5%); zero extra RSS; all 9 row hashes match baseline; h2b skipped per Amdahl budget |
| h3a | H3: CPU sweep direct count writes, sequential endpoints, tie-skip, range-rank and dead triggers skip | include/blz/{primitives,registry,sweep}.hpp, src/codegen/cpu_emitter.cpp, src/runtime/{cpu_backend,chunk_driver}.* | 8.727 / 18.391 | 8.543 / 19.147 | -2.1 % / +4.1 % | ctest rel -L fast 216/216; dev 3/3 faster (-16.6%, -8.2%, -20.0%); all row hashes match | reverted | SCREEN-FASTER; superseded by h3b: count blocks dropped 1.850s->0.767s (-58.5%), but primary run overlapped post-build thermal/THP drift (index 3.663s vs 3.082s); h3b hoists whole-range check and per-node counter updates |
| h3b | H3: CPU sweep fast paths with whole-range hoist | include/blz/sweep.hpp (same code as h3c) | 8.727 / 18.391 | 9.021 / 21.135 | +3.4 % / +14.9 % | 26/26 verify/codegen.sh rel dev rel-noopt; V-proof 48/48 + 64/64 mutants | reverted | SCREEN-NOISE; superseded by h3c: primary run collided with vivaldi-bin foreign load (93% and 96%, max 192%, load avg 8.4) |
| h3c | H3: CPU count-block sweep fast paths (sequential endpoints, zeroed direct store, tie-skip, range-rank, heavy-first schedule, skip dead triggers alloc) | 67d980c: include/blz/{primitives,registry,sweep}.hpp, src/codegen/cpu_emitter.cpp, src/runtime/{cpu_backend,chunk_driver}.* | 8.727 / 18.391 | 7.858 / 17.749 | -10.0 % / -3.5 % | V-proof 48/48 + 64/64 mutants (Sweep.lean range_rank_count + tie_group_same_count); V-cert local verified T-CSR (T4 list); V-code 26/26 CPU+ASan+noopt + 3/3 hybrid + ctest rel-cuda 247/247 + l3_random (BLZ_L3_SCALE=10); V-diff 10k dense clean_counts (direct + chunks) + 10k sparse clean_all + 4200 metamorphic clean_default + HI-Small/TransXion/HI-Medium exact hashes; V-mut 5/5 | kept | KEEP; primary -10.0% (4.46x baseline) and -3.5% (7.03x baseline); all 5 CPU workloads faster (HI-Small -17.1%/-8.2%, TransXion -20.6%); 4 count blocks 1.850s->0.767s (-58.5%); zero guard regressions; all 9 row hashes match baseline |
