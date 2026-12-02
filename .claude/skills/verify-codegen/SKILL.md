---
name: verify-codegen
description: "L2, L3 and T4 of SPEC_V3 §4.3 (targets T1, T2, T4): the real compiled code that blzc generates, and every optimised path, against the profile's oracle on every graph within a bound (blz fuzz-diff --bound, verify/codegen.sh), RapidCheck properties past that bound (tests/unit/test_l3.cpp, l3_random), the index primitives' contracts (blz index-contracts), and the code-mutant runner (verify/mutants.py). Use when a change touches a pattern spec (patterns/, patterns/clean/), blzc (src/dsl, src/ir, src/codegen), include/blz, the index builder, a backend or driver (CPU, CUDA, fusion, packing, vstats, the chunk driver and its sinks), an oracle, a profile that the checks use, or the checks themselves; at P14, P16 and P17 phase exits; and for every speed change (SPEC_V3 §4.4 V-code, V-diff, V-mut)."
---

# verify-codegen: L2, L3 and T4 (T1, T2, T4)

**Properties.**
- T1: every generated `<pattern>_trigger`, as compiled, gives the clean oracle's rows.
- T2: every optimised path gives the plain path's rows. The paths are the sweep lowering and its
  fast paths, H1's slab SCC filter, H2's sg filter, H10's CPU sg fusion, H11's sg trigger marks, H12's batched sweep rows, scan fusion, packed D2H, CUDA's light and heavy
  kernels, the `blzc --disable` build, and range mining through the chunk driver (H7): each
  backend's rows, vstats and row hash, mined in chunks of any size, equal the oracle's for the
  whole selection.
- T4: the index primitives meet their contracts.

**Harm if broken.** A wrong row changes a feature silently. A hash on one dataset shows it only if
the bug fires there, and the classifier then trains on it.

**Tools.** Exhaustive enumeration in compiled C++ (L2), which runs the real, unmodified generated
code on every graph within a bound. RapidCheck at commit 2c3c436 inside Catch2 v3 (L3). CBMC
needed five lowerings of the real headers and ESBMC ran out of memory at m = 3. Enumeration covered
CBMC's m = 5 domain about 60× faster, on the code as it ships (SPEC_V3 §4.2).

## 1. Does my change touch covered code?

Sync commit: `4d56755`. At it, after P16's H9 … H15 (SPEC_V3 D-111 … D-117) and P17's pin of
`order_keep_lt` to the unfused order test (D-125), the whole suite in section 2 passed in E20
(results/e20_verification.{json,md}, logs in build/e20/): 17 of 17 L2 and T4 checks on rel,
rel-cuda, dev and rel-noopt, `l3_random` on rel and rel-cuda, and 57 of 57 mutants of
`verify/mutants.py` caught where recorded, with `--escape`. Every path in the table below ran in
that pass: the chunk driver and its sinks with H15's worker (P15, P16), and P16's H1 and H14 slab
SCC filter, H2 sg filter, H3 sweep fast paths, H8 parallel index builder, H10 fused pass, H11
marks, H12 batched rows and H13 binding bits. Run:

```
git diff --stat 4d56755 -- patterns include/blz src/dsl src/ir src/codegen \
  src/graph/index.cpp src/graph/index.hpp src/graph/exhaustive.cpp src/graph/index_contracts.cpp \
  src/runtime/{cpu_backend,cuda_backend,fusion,widen,triggers,profile,fuzz_diff}.* \
  src/runtime/{chunk_driver,block_sink}.* \
  src/runtime/*vstats* src/oracle tests/snapshots tests/profiles configs/profiles/clean_all.yaml \
  tests/unit/test_l3.cpp verify/codegen.sh verify/mutants.py CMakeLists.txt tests/CMakeLists.txt
```

This compares the sync commit with the working tree, so it lists uncommitted edits too. Don't
write `4d56755..HEAD`: that compares commits only and misses a change that isn't committed yet.
If it lists nothing, the verification still describes the code. If it lists files, find them in
the record:

| Code | Covered by |
|---|---|
| The 13 clean specs, patterns/clean/clean_*.yaml, and R8's vertex statistics | configs/profiles/clean_all.yaml (every clean pattern and vstats), against src/oracle/clean_oracle.cpp; vstats compared bit for bit |
| blzc: src/dsl/*, src/ir/{lower,plan,compile}.cpp, src/codegen/{cpu,cuda,registry}_emitter.cpp | T1 through what they generate, build/<preset>/generated/, which must equal tests/snapshots/ (ctest `blzc_snapshots`, `blzc_snapshots_disable_*`) |
| include/blz/primitives.hpp: `TCsrView::range`, `head_range`, `distinct_first`, `distinct_first_ts`, `first_ts_at_least`, `has_two_distinct`; `PCsrView::pair_exists`, `pair_latest`, `degree`; `count_distinct` | T4 (`blz index-contracts`: `range`, `head_range`, `distinct_first`, `distinct_first_ts`, `pair_exists`, `pair_latest`, `sg_deg2`), and T1 end to end |
| `clean_sg_{gather,scatter,ord}_trigger_sg_filter` (SPEC_V3 §5.3 H2) | T4 contract `sg_deg2`; L2 cpu, cpu-alone and cpu-chunks on `clean_all` (`sg-filter rows`, filtered triggers and bindings); L3 random; 5 code mutants (`sg_has_two_distinct_ge3`, `sg_has_two_distinct_eq`, `sg_pcsr_degree_minus1`, `sg_filter_trig_inverted`, `sg_filter_bind_inverted`); Lean model `verify/lean/Blz/SgFilter.lean` |
| CPU SG+sg_ord single-pass fusion: `plan_cpu_fusions`, `emit_fused_cpu`, `fused_clean_sg_gather__clean_sg_ord_*` (`tests/snapshots/fused_cpu.cpp`), `cpu_units` / `MiningUnit` (`src/runtime/fusion.*`), `mine_cpu_fused` (`src/runtime/cpu_backend.*`), `ChunkDriver::run_fused` CPU path, `--no-cpu-fuse` (SPEC_V3 D-112, H10) | L2 cpu, cpu-alone and cpu-chunks on `clean_all` (`cpu-fused rows`, fused triggers and bindings, equal-window fused and different-window fallback); `L3 H10`, `L3 random` and `L3 chunks` (equal-window parity, independent saturation, fallback; the mirror `pair_latest` mutant is caught at 7 edges by `L3 position`); `tests/unit/test_fusion.cpp` and `test_chunk_driver.cpp`; 5 code mutants (`cpu_fuse_ord_takes_unord`, `cpu_fuse_sinks_swapped`, `cpu_fuse_diff_window`, `cpu_fuse_mirror_pair_exists`, `cpu_fuse_order_keep_lt`); Lean model `verify/lean/Blz/SgFuse.lean` |
| SG trigger marks: `sg_mark_sweep` (include/blz/sg_marks.hpp), the generated `clean_sg_{gather,scatter,ord}_sg_marks` and the `marks` skip of the sg_filter drivers (single and fused), `PatternInfo::cpu_sg_marks`, `SgMarkCache` and `mine_cpu`/`mine_cpu_fused` (`src/runtime/cpu_backend.*`), `ChunkDriver` `sg_mark_cache`, `--no-sg-marks` (SPEC_V3 D-113, H11) | T4 contract `sg_marks` (all four trigger/window direction pairs, both tests, windows 1..t, three eid ranges, against a naive per-trigger test); L2 cpu, cpu-alone and cpu-chunks on `clean_all` (`sg-marks rows`, skipped triggers; marks off and on in each run); `L3 random` (`sg_marks` hits and skips); 6 code mutants (`sg_marks_hi_strict`, `sg_marks_evict_le`, `sg_marks_d_any`, `sg_marks_skip_inverted`, `sg_marks_trigger_lists_swapped`, `sg_marks_cache_any_pattern`); Lean model `verify/lean/Blz/SgMarks.lean` |
| Batched sweep rows: `RowScatter` (include/blz/row_scatter.hpp), `sweep_count`'s `kBatch` path (include/blz/sweep.hpp), `BlockOut::batch` set by `mine_cpu` from `BlockParams::sweep_batch_rows` (`kSweepBatchRows`, 2^23), `MineOptions::sweep_batch_rows`, `--no-sweep-batch` (SPEC_V3 D-114, H12) | T4 contract `row_scatter` (both list directions, three eid ranges, against one store per entry); L2 cpu-chunks on `clean_all` (`sweep_batched_rows`: fuzz-diff's chunked runs batch at every other chunk size, from the first); `tests/unit/test_sweep.cpp` (batched drivers equal the per-trigger plan, a 4-thread hub list, RowScatter on 4 threads and a row put twice); 5 code mutants (`row_scatter_no_partial_flush`, `row_scatter_cap_full`, `row_scatter_value_bits`, `sweep_batch_drops_ones`, `sweep_batch_no_flush`); no Lean model (a store order, not a count) |
| SG binding bits: `GraphView::in_src_deg2` built by `GraphIndex` (src/graph/index.cpp), `next_set_bit` (include/blz/sg_marks.hpp), the generated `next_set_bit` loop of the X.in binding scan in `clean_sg_{gather,ord}_trigger_sg_filter` and the fused sg_filter driver, `PatternInfo::cpu_sg_bits`, `Params`/`BlockParams`/`MineOptions::sg_bits`, `--no-sg-bits` (SPEC_V3 D-115, H13) | T4 contract `sg_bits` (every bit of every graph from both index builders against a naive out-degree count, padding included; `next_set_bit` against a naive scan over every [j, hi] of every in-list, and on fixed and random 4-word patterns for every 0 ≤ j ≤ hi ≤ 256; the null case); L2 cpu, cpu-alone and cpu-chunks on `clean_all` (`sg-bits rows`, skipped positions; bits off and on in each run); `L3 random` (`sg_bits` hits and skips); unit test "index: SG binding bits are the in-list sources' out-degree test, from both builders (H13)"; 5 code mutants (`sg_bits_deg3`, `sg_bits_word_step`, `sg_bits_null_hi`, `sg_bits_skip_first`, `sg_bits_out_scans`); Lean model `verify/lean/Blz/SgBits.lean` |
| src/graph/index.cpp: `GraphIndex`, `build_tcsr_serial`, `build_pcsr_serial`, `build_dir_parallel`, `SelfLoops::drop` (SPEC_V3 §5.5 H8) | T4 contracts `list`, `prev_same` and `parallel_build` (byte-identical parallel vs serial), both self-loop modes (bound A `rel` and ASan+UBSan `dev`); `tests/unit/test_index.cpp`; `L3 H8` (multi-threaded dense, sparse and radix-hub `>= 2048` identity); dataset array FNV-1a hashes (HI-Small, TransXion, HI-Medium); 3 code mutants (`h8_parallel_dedup_dropped`, `h8_parallel_prev_same_off1`, `h8_radix_skip_byte0`) |
| include/blz/slab_scc.hpp: `slab_floor_div`, `build_slab_runs`, `slab_edge_range`, `SlabSccScratch`, `SlabSccCache` (trigger slab width `default_width`, 2 * delta since SPEC_V3 D-116, H14), `verify_slab_scc_cert`, `for_each_slab_batch`; `clean_tcyc_trigger_slab` | T4 contract `slab_scc` at widths delta and `default_width(delta)`; L2 cpu, cpu-alone and cpu-chunks on `clean_all` (`slab-scc rows`, rows of runs that built 2+ trigger slabs, filtered triggers and bindings); L3 random and L3 arithmetic (negative/INT32-extreme timestamps, both widths); unit tests in `tests/unit/test_slab_scc.cpp` (including H1's ranges and labels byte for byte at width delta, the naive ts filter at 2 to 4 delta, rows at every width, planted V-cert failure and multi-slab/multi-thread schedule byte-identity); 6 code mutants (`slab_range_no_prev`, `slab_halo_short`, `slab_cache_stale_clear`, `slab_root_inverted`, `slab_binding_inverted`, `slab_floor_div_trunc`); Lean model `verify/lean/Blz/SlabScc.lean` |
| include/blz/sweep.hpp `sweep_count`, the generated `*_cpu` sweep drivers (and H3 fast paths: sequential endpoints, zeroed direct store, tie-skip, range-rank, heavy-first schedule) | L2 cpu, cpu-alone and cpu-chunks (`sweep rows`, `sweep_direct_writes`, `sweep_tie_skipped`, `sweep_range_rank_rows`); L3 chunks and random; `tests/unit/test_sweep.cpp` (heavy nodes `>= kHeavySweepLen` and direct zeroed writes); 5 code mutants (`sweep_evict_le`, `sweep_range_rank_off1`, `sweep_tie_skip_overstep`, `sweep_direct_wrong_val`, `sweep_direct_offset`); Lean model `verify/lean/Blz/Sweep.lean` |
| include/blz/registry.hpp: `RowSink::emit`, `RowSink::over`, `BlockOut` | L2 rows and the limit-1 stop eids; L3's R10 properties (saturation at UINT32_MAX) |
| src/runtime/cpu_backend.cpp, triggers.cpp, profile.cpp | L2 cpu, both schedules (`cpu dynamic`, `cpu sorted`) |
| src/runtime/cuda_backend.cu (light and heavy kernels, `pack_kernel`, staging), include/blz/cuda_kernels.cuh, fusion.cpp, widen.cpp, generated `*_cuda.cu` and `fused_*_cuda.cu` | L2 on rel-cuda: cuda at H = 0, 4, all; `--fuse --pack`; limit 1. L3's packing properties (2 and 4 bytes, the tail cells) |
| src/runtime/clean_vstats.cpp, clean_vstats_cuda.cu | L2 clean_all, bit for bit |
| `BLZ_DISABLE_OPTS=find_start,distinct_first,degree_order,count_only,sweep` (build/rel-noopt) | L2 rel-noopt: the unoptimised generated code against the oracle |
| Memory and overflow | L2 dev (ASan + UBSan): cpu with each graph alone, and T4 |
| src/runtime/chunk_driver.cpp: `ChunkDriver::run`, `run_block` (the chunked path and D-79's sweep path), `run_fused`, `run_vstats`, `rows_buffer`, `next_set`, the sink worker `SinkPipe` (`kSinkWorkerRows`, 2^16, `MineOptions::sink_worker_rows`, `--no-sink-worker`; SPEC_V3 D-117, H15); triggers.cpp `slice`; block_sink.cpp: `BlockStream::put`, `put_clear`, `finish`, `fnv1a_cells`, `fnv1a_cells_clear`, `MemorySink`, `HashSink` (`blz measure`'s hash path: the same streams, writing nothing) | L2 through the chunk driver (`blz fuzz-diff --chunk-rows`): `cpu-chunks`, `cuda-chunks`, `cuda-fuse-pack-chunks` in verify/codegen.sh and ctest `l2_smoke_chunks_*`, each stream's rows, vstats and tally (rows, puts, FNV-1a, instances) against the oracle's at every selection, the last chunk size through the sink worker (`worker_puts`, required); L3 chunks; the unit tests in test_chunk_driver.cpp (H15: a worker's rows and tallies equal inline's at chunk sizes 1, 2 and 2^20 on every backend, a sink's throw, R11, on_block's order) and test_block_sink.cpp; a TSan build of the chunk driver tests at `OMP_NUM_THREADS=1` (D-117); the model in verify/lean/Blz/Chunks.lean (`/verify-algorithms`) |

The harness is trusted code too. src/graph/exhaustive.{hpp,cpp} defines the domain. src/runtime/
fuzz_diff.{hpp,cpp} does the comparison, the path hits and the counterexamples. Then come
src/graph/index_contracts.{hpp,cpp}, the `fuzz-diff` and `index-contracts` commands in
src/apps/blz.cpp, tests/unit/test_l3.cpp, verify/codegen.sh and verify/mutants.py. A change there
needs the mutant run (section 2), which shows the checks can still fail.

## 2. Run it

Build first: `cmake --build build/<preset>` for each build you run. `nvcc` is /opt/cuda/bin/nvcc,
which the rel-cuda preset already names. Check `uptime` and `free -g` before a timed run: the
desktop is shared, and other jobs move the seconds but not the verdicts.

**Quick, on every change that touches covered code** (the times are E20's, at the sync commit):

```
ctest --preset rel-cuda       # 630 s at 3a02e81 (E20), 787 s for 190 tests at 4d56755 (E20)
```

The 3a02e81 times in this section are from before D-108 deleted the legacy profiles and the hybrid.
`ctest --preset rel-cuda -L fast` ran 191 tests in 183 s at 48b7e0e.

Without a GPU, or for a CPU-only change, `ctest --preset rel` (130 s at 3a02e81, 661 s for 205
tests at 4d56755) runs the same checks
without the CUDA ones. Label `fast` holds the L2 smoke checks: every graph of m=4,n=4,t=3 (29,119 graphs; every block has
nonzero rows) on clean_all, plain and at a work limit of 1, plus cuda and `--fuse --pack` in CUDA
builds. The `l2_smoke_chunks_*` tests run the backends through the chunk driver in chunks of 1, 2
and 3 triggers: cpu at that bound, and in CUDA builds cuda and `--fuse --pack` at m=3,n=4,t=3 and
H = 2, all on clean_all. It also holds T4 at that bound, every L3 property at its fixed seed, and
the snapshot tests.

Run the quick check first on every change, an edit to an existing algorithm's code included. If it
fails, the change is wrong, and the full run can't reverse that verdict. To confirm that a failure
comes from your change and was not there before: at the sync commit the whole suite passed
(E20 at 4d56755). If `git diff --stat 4d56755 HEAD` lists no covered code, your edit
is the only code that changed since.

**Full, before you commit a new algorithm, lowering, optimised path or check, and at phase exits**
(about 108 min at 3a02e81 in E20; 81 min at de899c3, after D-108; 106 min at 4d56755 in E20):

```
verify/codegen.sh && ctest --test-dir build/rel-cuda -L verify -R l3_random && verify/mutants.py --escape
```

It stops at the first part that fails. The parts are L2 on every build present (51 min at
3a02e81, 31 min at de899c3, 35 min at 4d56755), L3 at fresh seeds with ten times the cases (26 s
on rel, 90 s on rel-cuda at 3a02e81; 80 s on rel-cuda at de899c3; 18 s and 85 s at 4d56755), and
V-mut, where every code mutant must be caught (53 min with --escape at 3a02e81, 47 min at de899c3,
68 min for 57 mutants at 4d56755). `bench/e20.py run` runs the same parts with L1, the fixed seeds on each build
and a load sampler, and `bench/e20.py report` writes results/e20_verification.{json,md}.

- `verify/codegen.sh [--smoke] [rel] [rel-cuda] [dev] [rel-noopt]` runs the checks of each build
  present, at bounds A = m=5,n=5,t=4 (3,105,502 graphs, 61,785,528 trigger checks) and B =
  m=6,n=4,t=3, and prints one table. Its reports go to build/verify/codegen.{json,log}, and it exits
  1 if any check fails. `ctest -L verify` in a preset build runs it for that build.
- Its `*-chunks` checks run a backend through the chunk driver (`fuzz-diff --chunk-rows`, D-83),
  over every trigger, the range [m/4, m − m/5) of each union and, on cpu, a 40 % sample. They
  compare every stream's rows, vstats and tally (rows, ⌈rows / k⌉ puts, FNV-1a, instances) with the
  oracle's at those triggers. Every check runs on clean_all. rel runs `cpu-chunks` in chunks of 1,
  2 and 3 at SMOKE and of 3 and 1000 at A. The last chunk size of each runs through the sink worker
  (H15, D-117), at about 0.5 us a put: it took the SMOKE check from 3.3 to 4.8 s. rel-cuda runs `cuda-chunks` and `cuda-fuse-pack-chunks`
  at H = 4: in chunks of 1000 at A, and in chunks of 1, 2 and 3 at CHUNKS_GPU = m=4,n=4,t=3
  (--smoke: m=3,n=4,t=3 at H = 2). They added 5.5 min to rel and 28 min to rel-cuda at 024be12,
  with the legacy profiles and the hybrid (the GPU's chunks of 1 to 3 at CHUNKS_GPU took 322 to
  452 s each, as a put costs the GPU about 25 us).
  `--only=GLOB` runs the checks whose name matches, for example `verify/codegen.sh
  --only='*-chunks/*' rel rel-cuda`.
- `verify/mutants.py` plants each one-line mutant of its list in a scratch worktree
  (build/mutants/src, never the main tree) and walks its build's ladder of checks, cheapest first.
  It records the check and layer that caught it, the counterexample's size and the seconds in
  build/mutants/report.json. `verify/mutants.py NAME` runs one mutant, and `--list` prints them all.
  `--escape` also confirms that each L3-only mutant passes the full-bound L2 checks that run its
  path. `--keep` keeps the scratch builds for a faster rerun. The chunk driver's 9 mutants are
  caught by `l2-smoke-cpu-chunks` and `l2-chunks-cuda-fuse-pack`, rungs that come after the direct
  smoke rungs. `whole_offset_rows` needed `l2-smoke-q8-chunks` (clean_e16_q8's histogram sweep
  blocks are the only sweep rows of more than one cell) until H15's review made a part one sink
  job whose chunk size every block's put uses; `l2-smoke-cpu-chunks` now catches it first. Those 8 (all but H15's
  `sink_jobs_lifo`), the 5 mutants then caught by `l3` and the baseline took 952 s with builds at
  b5b70af. The sink worker's ordering bug `sink_jobs_lifo` is caught by `l2-smoke-cpu-chunks`; its
  race (the driver reusing a set the worker still reads) is left to TSan, as L2 sees it only by chance.
- One check by hand: `build/rel/blz fuzz-diff --bound m=5,n=5,t=4 --profile <profile>
  [--batch-edges 1 --work-limit 1] [--chunk-rows 1,2,3]` (CUDA: `build/rel-cuda/blz fuzz-diff ...
  --backend cuda [--fuse --pack]`), or `build/rel/blz index-contracts --bound m=5,n=5,t=4`. Exit 2
  means a mismatch or a violation.
- One L3 property: `build/rel/tests/blz_unit_tests "L3 k_max: cycles and chains of K_MAX - 1 to
  K_MAX + 1 edges on every profile and path"`. `blz_unit_tests "[l3]" --list-tests` lists them.

## 3. Read a counterexample

All three print the graph in the code's terms: `eid: u->v@t`, in stream order, with node ids
renumbered by first appearance and the first timestamp 0.

**fuzz-diff** (L2, and L3 through the same text):

```
counterexample: graph 12269 of the bound (batch 5), m = 4, n = 4
  block sg_ord, window 1, path cpu dynamic
  edges (eid: u->v@t): 0: 0->1@0  1: 0->2@0  2: 1->3@0  3: 2->3@0
  trigger eid 2 (1->3@0): got [0 0 0 0 0 0 0 0 0 0], want [1 0 0 0 0 0 0 0 0 0]
```

Read it as: under clean_all, at window 1, the CPU's dynamic schedule gave trigger 2 no sg_ord
instance, and the clean oracle gave one in the first bin. `got` is the backend and `want` the
oracle, one cell per bin of the profile. A count block has one cell. This came from the mutant
`order_keep_lt`, which wrote clean sg_ord's order test `<=` as `<` (`verify/mutants.py
order_keep_lt`, at 48b7e0e). Every edge is at time 0, so the pairs through nodes 1 and 2 are in
order under R6b's `<=` and out of order under `<`.

- `path` names the run: `cpu dynamic` or `cpu sorted`, with `slab_scc` or `sg_filter` appended
  when H1's or H2's filter is on, or `cuda H=<h>`, then `fused at windows a,b` and `packed`. A path
  that fails alone points at its optimisation. All paths failing together points at the
  per-trigger code or a primitive.
- `work limit: got 0, want completed (stop eids)` is R11. The backend stopped the lcyc search, and
  the oracle finished. Rows are not compared then, only the stop eids. "Inconclusive" counts in the
  summary are not failures.
- vstats prints the columns that differ with 17 digits. Any bit counts (AC-V3-1).
- A chunked run's `path` adds the chunk size and the selection: `cpu dynamic chunks of 2, all`,
  or `range:a:b` or `sample:40:<case>`. Its trigger eid is the selection's eid of the row. A
  mismatch that is not a row prints as a note in place of got and want, at the selection's first
  trigger. `stream tally: fnv1a 362932690540399283, want 10211252084931458275` means the stream's
  hash, rows, puts or instances differ from the oracle's rows at those triggers (the mutant
  `hash_restarts`). `the chunk driver threw: row stream lcyc: 0 of 1 rows` is a `BlockStream`
  guard or `slice`'s precondition (`chunk_last_dropped`). A note is the driver's or a sink's bug,
  not a backend's.
- `(fails only inside its batch: no graph of the batch fails alone)`: see section 4.

**index-contracts** (T4):

```
graph 0 (n = 1; edges, eid: u->v@t: 0: 0->0@0), self-loops kept, out-lists: pair_latest:
  pair_latest(0, 0, 0, 0, 0) = kNoTs, want 0
```

It is a primitive call with its arguments `(x, y, lo, hi, max_eid)` and the naive answer.

**L3** (RapidCheck), here from the mutant `first_ts_int32`, which narrows `range`'s int64 time
bound to int32 (its log of 2026-11-26, less the hybrid's field that the case no longer prints):

```
Falsifiable after 1 tests and 36 shrinks
(anonymous namespace)::Case:
  n 2, m 1, windows 4, bins (each block's own), cuda H 1 (runs 11), work limit 200000
  edges (eid: u->v@t): 0: 0->1@-2147483646
  amounts: 29.65
profile clean_all
    counterexample: case 0, m = 1, n = 2
      block vstats, window 4, path cpu
      edges (eid: u->v@t): 0: 0->1@-2147483646
      trigger eid 0 (0->1@-2147483646), the columns that differ:
        vs_u_out_fan: got 0, want 1
        ...
177 shrinks tried
rerun: BLZ_L3_SEED=2260170643808183124 BLZ_L3_SCALE=1 blz_unit_tests "L3 arithmetic: ..."
```

The shrunk case comes first, then the profile and the fuzz-diff text above. Here the window's
lower bound t − δ + 1 = −2147483649 wraps in int32, so the CPU finds no edge in range. Shrinking
stops 60 s after it starts, at the smallest failing
case so far, and the failure says so. Run the rerun line from build/<preset>/tests.

## 4. Real bug, or a modelling or bound error?

Each counterexample is a handful of edges. Work the rule of SPEC_V3 §3.2 out by hand on it
first.

- **The rule agrees with `want`**: the generated code, a primitive or a driver is wrong. That is a
  real bug. The path, and any T4 violation at the same time, says where. Report it in the code's
  terms, and do not change the oracle or the bound to make it pass.
- **The rule agrees with `got`**: the oracle is wrong, which is a transcription bug in
  src/oracle/clean_oracle.cpp. Fix it from the rule's text.
- **`fails only inside its batch`**: no member fails alone. L2 packs graphs into disjoint unions
  (src/graph/exhaustive.hpp, `GraphUnion`). That is valid because every row depends only on the
  trigger's weakly connected component. Either the bug needs a graph's position in the arrays (node
  0, the arrays' ends), or a change broke locality: a row now reads beyond the component, such as a
  global count. Rerun with `--batch-edges 1` to tell them apart. Broken locality is a harness
  question, not a code bug, until you show a single graph that fails. A chunked run is the
  exception: a driver bug that needs two chunks or more (a hash restarted per put, vstats sliced
  from the start) cannot fail on a graph of one trigger, so it fails only inside its batch. That
  is a real bug in the driver, at the path's chunk size.
- **The domain's assumptions.** Canonical graphs start at ts 0 and list each node relabelling once.
  That is sound only while rows depend on timestamps through t − t' alone, and on node ids only
  through ties and P-CSR order inside a component. A rule that reads absolute time or ids breaks
  the domain: change src/graph/exhaustive.cpp first.
- **A T4 violation** compares a primitive with the naive definition in
  src/graph/index_contracts.cpp. If the primitive's contract changed on purpose, change the naive
  definition and the L1 contract (`/verify-algorithms`) together.
- **Path hits.** A pass only covers what ran. Each fuzz-diff summary prints the reference's nonzero
  rows per block and the rows each optimised path computed: `sweep rows` (with the direct,
  tie-skipped and range-rank counts), `slab-scc rows` and `sg-filter rows` (with the triggers and
  bindings they filtered), fused and packed rows, the light and heavy triggers. T4 prints the
  queries per contract and `slab_scc: N triggers filtered`. A chunked run prints `chunk
  driver:` streams, puts, the streams of more than one put (with the block that has fewest), the
  sweep streams mined once and put in chunks, the fused streams, and the runs over a range and a
  sample. Its `sweep rows` are the sweep streams' rows; the CPU's chunked runs are dynamic.
  Some zeros are expected. Packed rows at 2 and 4 bytes are 0 in L2, because no cell passes 255
  at m ≤ 6. Chunked: sample runs are 0 on cuda (it takes an eid range) and sweep streams 0 on
  cuda. Any other zero means the check did not run that path, and verify/codegen.sh
  fails it as `FAIL (<what is missing>)`: a block with no rows or stop eids compared, a limit-1 run
  where no graph reached the limit, a zero on a path the check asks for, or a chunked check with a
  block or vstats that never got a stream of more than one put.
- **Bound errors.** L2's bound cannot reach k_max-length cycles and chains (10 edges), R10's
  saturation, packing at 2 and 4 bytes, int32 extremes or batch positions. Those are L3's, and its
  generators take their ranges from the spec constants (K_MAX, the bins). A mutant that escapes L2
  and L3 means a missing generator, not a bigger number in verify/codegen.sh. Add the property.
- **An L3 failure at a random seed** is real unless the generator built an input that breaks the
  stream's invariants (ts non-decreasing in eid order, node ids < n). Check the shrunk case against
  them. Then rerun with the printed seed.
- **verify/mutants.py**: `ESCAPED` means no check sees that bug, which is a coverage gap: add or
  widen a check. `MOVED` means another rung caught it first. It is a record update once you know
  why, for example a new cheaper check. `NOT ESCAPED` means a full-bound L2 check caught an
  L3-only mutant: drop that check from its `escapes`. `BAD` means the mutant's `old` text is gone,
  it does not build, or a check failed without a mismatch (a crash, a timeout, a setup error): read
  its log in build/mutants/logs before you count it as caught.
  Find the same line in the new code and update the entry; deleting it is not the fix.

## 5. Update the verification for an intended change

- **A new clean pattern.**
  - Write the spec in patterns/clean/ and implement its rule in src/oracle/clean_oracle.cpp from
    SPEC_V3's text.
  - Add the block to configs/profiles/clean_all.yaml, the clean test profile (every pattern, §4.4).
  - Update the snapshots with the command in tests/CMakeLists.txt, after reviewing the diff.
  - Run `verify/codegen.sh --smoke rel`, then confirm that the new block has nonzero rows at bound
    A. Its smallest instance plus one edge must fit in A (m ≤ 5); if not, raise A in
    verify/codegen.sh, which mutants.py reads.
  - If the pattern has k_max-long instances, extend L3's k_max generator.
  - Add a mutant of its new code path to `MUTANTS` in verify/mutants.py with the rung that catches
    it, run `verify/mutants.py <name>`, and add a row to section 1.
- **A new optimised path** (a hillclimb change under SPEC_V3 §4.4):
  - Make fuzz-diff run it next to the plain path (src/runtime/fuzz_diff.cpp) and count the rows it
    computes in a `FuzzDiff` path-hit field that blz.cpp prints.
  - Add its check to verify/codegen.sh if it needs another build or flag, and a rung to `LADDERS`
    in verify/mutants.py.
  - Plant at least one mutant in it and record what catches it. If L2's bound cannot reach its
    edge cases, add an L3 property.
  - CUDA-only paths are checked on a CUDA build. Planner-gated paths are checked with the profile
    that enables them.
- **A changed rule.** Change SPEC_V3.md first, with the user's approval. Then change the oracle and
  the generator, and the L1 theorem if a shortcut depends on the rule.
- **A new index primitive.** Add a `Contract` with a naive definition to
  src/graph/index_contracts.{hpp,cpp}, and a mutant of it.
- **A new bound.** Edit the variables at the top of verify/codegen.sh, and `BLZ_L2_SMOKE` in
  tests/CMakeLists.txt for the smoke tests. mutants.py reads codegen.sh's values.
- **Moving the sync commit.** Move it only after the full run in section 2 passes at the new
  commit, every mutant is caught where recorded, and section 1's record matches the code. Then edit
  the hash in section 1. Until then, leave the old hash. It tells the next agent where to start.
