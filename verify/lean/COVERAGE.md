# L1 coverage: what the proofs justify, under which contracts, checked by what

L1 (SPEC v3 §4.3) proves T3 (§4.1) for all sizes: each algorithmic shortcut the generated code takes
over the literal rule of §3.2 gives the rule's answer. `verify/algorithms.sh` builds this project
from scratch and fails on `sorryAx`; `verify/algorithms.sh --mutants` also runs the 73 proof
mutants in `mutants.py` (ctest `verify_algorithms`, label `verify`). Toolchain: Lean 4.36.0, core
only.

Each theorem names the C++ it justifies three ways: the generator (`src/ir/plan.cpp` and
`src/codegen/cpu_emitter.cpp`), the generated function, and the snapshot of that function in
`tests/snapshots/`. The `blzc_snapshots` test (label fast) fails when the generated text changes, and
that is the signal to revisit this file. Each contract the proofs assume is a hypothesis of the
theorem, and the last section names the executable check that verifies it on the real code.

## The model and what it leaves out

- Timestamps, windows and bounds are unbounded integers (`Int`). The code's int64 bound arithmetic
  and int32 timestamps are L3's (`L3 arithmetic: timestamps at the int32 limits and windows from 1
  to INT32_MAX`).
- One node sequence at a time. A hop is its timestamp list, the times of the visible edges between
  two consecutive nodes in list order. The DFS that enumerates simple node sequences (distinct
  nodes, U and V excluded) is T1's: L2 (`verify/codegen.sh`) and L3 cover it, L1 does not.
- A primitive's answer is a function with its contract as a hypothesis (`IsEarliest`, `IsLatest`).
  It is not a model of the binary searches. `Scan.lean` derives the hop contracts from
  the T4 contracts of `range`, `distinct_first` and `list`. `IsEarliest.unique` and
  `IsLatest.unique` show that any answer meeting a contract equals the reference answer.
- CUDA's heavy-kernel lane stride and the work estimate and schedule change only who runs a
  binding, not which bindings exist. L2 covers them (rel-cuda, both schedules), L1 does not.

## The shortcuts, and where each is proved

| Shortcut over the literal rule | Code | Proved by |
|---|---|---|
| One greedy binding per hop, not every witness | tcyc hops (`for_all`, distinct) | `earliest_witness` and its clean form |
| The closing hop is a `pair_exists` probe | tcyc `close_k` stages | `earliest_witness` (its `first` is pair_exists's contract) |
| R2's open lower bound as `ts >= t - delta + 1`, R4's `<=` as `max_ts(lo, ts_h)` | clean tcyc and tchain bounds | `clean_tcyc_earliest_witness`, `clean_tchain_latest_witness` |
| R3's `ts <= t` folded into each range's `hi` (`vis_t`) | every clean range | the clean forms (hi = t) |
| The redundant `max` with lo and `min` with vis_t | `max_ts(t - delta + 1, ts_h)`, `min_ts(ts_h, vis_t)` | modelled literally (`greedy`, `latestGreedy`), so no separate lemma is needed |
| Backward search with the latest witness per hop | tchain (`pair_latest`) | `latest_witness` and its clean form |
| tchain never tests `pair_latest` for kNoTs | `ts_h = pair_latest(...)` after a scanned entry | `tchain_hop_isLatest` |
| A distinct-first scan binds each neighbour once, at its earliest time in range | every distinct scan | `scanBinding_isEarliest`, `scanBinding_eq_earliestIn` |
| `count_distinct` counts distinct neighbours | gs, fan and degree counts | `countDistinct_eq` |
| sg_ord compares one earliest and one latest witness, not every pair, in both scan branches | `intermediates` stage | `order_test` and its clean form (R6b) |
| No `y ∉ {s, w}` filter on sg_ord's intermediates under R1 | clean_sg_ord | out of L1: R1 (no self-loops in the clean index) means y ≠ s, w on any kept path. Checked by L2 clean_all |
| gs: `count_distinct` twice, the a = 0 and b = 0 gate, A's `ts <= t` folded into the range, no `!= x` filters under R1 | clean_gs | `gsRow_eq`, `clean_gs_row` |
| One forward sweep per list instead of a count per trigger, with incremental `count` and `seen`, H3 range-rank `hi - lo` (`TrivialKeep`), and timestamp tie-group reuse | fan and degree drivers (`include/blz/sweep.hpp`, `CpuEmitter::sweep_driver`) | `Sweep.sweep_correct`, `Sweep.range_rank_count`, `Sweep.tie_group_same_count` |
| Clearing `seen` over the last window only | `sweep_count`'s clearing loop | `Sweep.clear_zero` |
| The sweep's zeroed direct stores batched by eid range, not one store per row, from `sweep_batch_rows` selected rows (H12) | `RowScatter` (include/blz/row_scatter.hpp), `sweep_count`'s `kBatch` path (include/blz/sweep.hpp), `mine_cpu`'s `BlockOut::batch` | T4 and tests, not L1: it changes the order of the stores, not a count. `blz index-contracts` contract `row_scatter`; `test_sweep` (batched drivers equal the per-trigger plan on 1 and 3 threads, 4 writers, a row put twice); L2 `cpu-chunks` (`sweep_batched_rows`) |
| `range`'s binary searches, `pair_exists`'s first-entry visibility, `prev_same` | include/blz/primitives.hpp | T4, not L1: `blz index-contracts` |
| Mining a selection in chunks of `chunk_rows` triggers, not in one call (H7) | `ChunkDriver::run_block`, `run_fused`, `run_vstats` (src/runtime/chunk_driver.cpp) | `Chunks.chunks_cover`, `Chunks.mem_chunks`, `Chunks.runChunked_flatten`, `Chunks.runBlock_flatten` |
| A sweep block mined once over the selection and put on its stream in chunks (D-79) | `run_block` when `r.whole` | `Chunks.runBlock_flatten` (any part size P ≥ 1) |
| A chunk's rows as `slice(sel, a, b)`: a sub-range, or a sample's eids a … b − 1 | `slice` (src/runtime/triggers.cpp) | `Chunks.slice_eids` |
| The block's FNV-1a continued across puts, not taken over the whole block | `BlockStream::put`, and `put_clear`, which hashes as `put` does and then zeroes the cells (H15) (src/runtime/block_sink.cpp) | `Chunks.stream_hash`, `Chunks.runBlock_hash` |
| Slab SCC root and binding filter for clean tcyc (H1; trigger slab width, H14) | `clean_tcyc_trigger_slab`, `clean_tcyc_cpu` (tests/snapshots/clean_tcyc_cpu.cpp), `include/blz/slab_scc.hpp` | `SlabScc.cppFloorDiv_bounds`, `SlabScc.slab_contains_window`, `SlabScc.slab_contains_trigger`, `SlabScc.closed_walk_same_label`, `SlabScc.slab_scc_keeps_cycle`, `SlabScc.slab_scc_greedy_keeps_cycle`, `SlabScc.filter_rows_unchanged` |
| SG fallback degree-2 root and binding filter for clean sg and sg_ord (H2) | `clean_sg_{gather,scatter,ord}_trigger_sg_filter`, `clean_sg_{gather,scatter,ord}_cpu` (tests/snapshots/clean_sg_{gather,scatter,ord}_cpu.cpp), `include/blz/primitives.hpp` | `SgFilter.hasTwoDistinct_iff`, `SgFilter.pcsrDegree_ge2_of_two`, `SgFilter.ordInter_subset_unord`, `SgFilter.sg_filter_keeps_unordered`, `SgFilter.sg_filter_keeps_ordered`, `SgFilter.sg_filter_emits_unchanged`, `SgFilter.sg_trigger_filter_unchanged` |
| CPU SG + sg_ord one-pass fusion (H10) | `fused_clean_sg_gather__clean_sg_ord_trigger{,_sg_filter}`, `fused_clean_sg_gather__clean_sg_ord_cpu` (tests/snapshots/fused_cpu.cpp), `plan_cpu_fusions` (src/codegen/cpu_emitter.cpp), `mining_units` (src/runtime/fusion.cpp) | `SgFuse.sameSupport_of_earliest_latest`, `SgFuse.fused_inter_counts_eq`, `SgFuse.fused_binding_loop_eq` |
| SG trigger marks: one forward pass per node gives every trigger's sg_filter tests, and the driver skips a trigger whose mark is 0 (H11) | `clean_sg_{gather,scatter,ord}_sg_marks` and the `marks` skip in `clean_sg_{gather,scatter,ord}_cpu` (tests/snapshots/clean_sg_{gather,scatter,ord}_cpu.cpp) and `fused_clean_sg_gather__clean_sg_ord_cpu` (tests/snapshots/fused_cpu.cpp), `sg_mark_sweep` (include/blz/sg_marks.hpp), `SgMarkCache` (src/runtime/cpu_backend.cpp) | `SgMarks.marks_nonempty`, `SgMarks.marks_two_distinct`, `SgMarks.marks_two_distinct_eq`, `SgMarks.marks_store_zero`, `SgMarks.marks_skip_unchanged` |
| SG binding bits: the binding scan of X.in visits only the positions whose source has pout.degree >= 2 (H13) | the `next_set_bit` loop in `clean_sg_{gather,ord}_trigger_sg_filter` (tests/snapshots/clean_sg_{gather,ord}_cpu.cpp) and `fused_clean_sg_gather__clean_sg_ord_trigger_sg_filter` (tests/snapshots/fused_cpu.cpp), `next_set_bit` (include/blz/sg_marks.hpp), `GraphView::in_src_deg2` (src/graph/index.cpp) | `SgBits.loop_visits_set`, `SgBits.loop_terminates`, `SgBits.guarded_skips_unset`, `SgBits.body_skips_unset`, `SgBits.bits_rows_unchanged`, `SgBits.hashed_filter`, `SgBits.bits_rows_unchanged_hashed` |

## Theorems

Names are in namespace `Blz`. Each module's docstring gives the statement in full.

### Hops.lean: the rule

`Witness o lo t hops ts` is the rule for one node sequence: ts picks one time per hop, lo ≤ t₁, and
t₁ R t₂ R … R t_k R t. R is ≤ for R4 (o = `le`, every clean spec's) and < for a strict order (o
= `lt`, which the emitter can still lower; no spec uses it now). The witness theorems hold for
both. The module has no main theorem. Its lemmas are about `Chain`.

### EarliestWitness.lean: tcyc

- **`earliest_witness`**: for either order, any bounds and any number of hops, a witness exists iff
  the greedy binds every hop. The greedy takes the earliest time at least the previous hop's
  (strictly later under <), and at most hi.
  - Contracts: `hfirst` (each hop's answer is the earliest in [b, hi]), and `hhi` (x R t iff x ≤ hi).
- **`clean_tcyc_earliest_witness`**: window edges with t − δ < t₁ ≤ … ≤ t_k ≤ t exist iff the loop
  nest binds every hop from `t − δ + 1`, each later one from `max(t − δ + 1, h)`, all at most t.
  - Justifies the generator's `plan_stage` (for_all and exists stages), `inclusive` (src/ir/plan.cpp),
    and `CpuEmitter::binding` and `CpuEmitter::check` (src/codegen/cpu_emitter.cpp).
  - Generated function: `clean_tcyc_trigger`. Snapshot: tests/snapshots/clean_tcyc.hpp.
  - Contract: `hfirst`.

### LatestWitness.lean: tchain, the mirror

- **`latest_witness`**: for either order, a witness exists iff the backward greedy binds every hop.
  The greedy walks the hops from the trigger back and takes the latest time at most the next hop's
  (strictly earlier under <), capped at vis.
  - Contracts: `hlast` (each hop's answer is the latest in [lo, c]), `hc` and `hcv`.
- **`clean_tchain_latest_witness`**: R4's chain exists iff the loop nest, from the trigger back,
  binds hop 1 at most t and each earlier hop at most `min(h, t)`, all from `t − δ + 1`.
  - Generated function: `clean_tchain_trigger`. Snapshot: tests/snapshots/clean_tchain.hpp.
  - Generator: `plan_stage` (`latest_witness`) and `CpuEmitter::binding`.
  - Contract: `hlast`.

### OrderTest.lean: sg_ord

- **`order_test`**: comparing the earliest s → y time with the latest y → w time decides whether
  some pair of edges in [lo, hi] is in order.
  - Covers both scan branches. Scanning S.out, `sw` is the scanned entry and `pw` is pair_latest.
    Scanning W.in, `sw` is pair_latest and `pw` is pair_exists.
  - Contracts: `hA : IsEarliest` and `hB : IsLatest`.
- **`clean_sg_ord_order_test`**: R6b, with the window t − δ < t' ≤ t and t₂ ≤ t₃.
  - Generated function: `clean_sg_ord_trigger`. Snapshot: tests/snapshots/clean_sg_ord.hpp.
  - Generator: `plan_stage` (intersection with order) and `CpuEmitter::intersection_loop`.

### Scan.lean: the hop contracts from T4's

- **`countDistinct_eq`**: `count_distinct` over a range is the number of distinct neighbours that
  pass keep.
  - Justifies `count_distinct` in include/blz/primitives.hpp and `CpuEmitter::check` (count stages).
  - Contract: `distinct_first`, the model `firsts`.
- **`scanBinding_isEarliest`**: a distinct-first scan of `range(x, b, hi, me)` binds neighbour y at
  the earliest time of hop x → y in [b, hi]. That is `IsEarliest`, the `hfirst` of the tcyc
  theorems.
  - Contracts: `range` and `distinct_first` (the model), and `hs` (x's list sorted by ts).
- **`tchain_hop_isLatest`**: tchain's answer for a hop meets `IsLatest`. The answer is none when the
  scan does not visit y, otherwise pair_latest's.
  - Contract: `hpl` (pair_latest's).
- **`scanBinding_eq_earliestIn`** and **`tchainAnswer_eq_latestIn`**: those answers equal the
  reference answers `earliestIn` and `latestIn`.

### Gs.lean: R7

- **`gsRow_eq`**: the code's gate (0 when a = 0 or b = 0) changes nothing: the row is min(a, b).
- **`clean_gs_row`**: a self-loop trigger's row is 0 (R1). Otherwise the row is min(|A|, |B|).
  - A is the distinct sources s ∉ {x, w} of window edges s → x with ts ≤ t, and B is the distinct
    sinks of window edges x → d.
  - Generated function: `clean_gs_trigger`. Snapshot: tests/snapshots/clean_gs.hpp.
  - Contracts: `range`, `distinct_first`, `hin` and `hout` (no self-loop entries in x's lists, and
    eid ≤ kAnyEid).

### Sweep.lean: the sweep lowering

- **`Sweep.sweep_correct`**: for every trigger j of a node's list, the count `sweep_count` emits
  equals the per-trigger plan's count over `range(x, lower(t_j), vis_t, vis_e)`.
  - Covers the edge count and the distinct count, at timestamp visibility (vis_t = t_j,
    vis_e = kAnyEid, SPEC v3 R3).
  - Justifies `sweep_count<Distinct>` (include/blz/sweep.hpp) and `CpuEmitter::sweep_driver`.
  - Generated functions: the `*_cpu` drivers in tests/snapshots/clean_{fan,deg}_{in,out}_cpu.cpp.
  - Contracts: `hsorted` (ts sorted along the list) and `hlower` (lower is monotone).
- **`Sweep.clear_zero`**: the clearing loop leaves `seen` all zero, so the next list starts from the
  empty state.
  - Contract: none beyond the invariant `sweep_correct` establishes.
- **`Sweep.range_rank_count`** (H3): for a non-distinct sweep with `TrivialKeep` (`keep = true`:
  clean `deg_in`, `deg_out`), the window's count equals `hi - lo` directly.
- **`Sweep.tie_group_same_count`** (H3): every trigger `j'` in `[j, hi)`
  has the same timestamp as `j`, hence the same window and count, and `j < hi` so skipping to `hi`
  strictly advances.
  - Contracts: `hsorted`, `hlower` (and `list` for passing `(x, l.nbr[j], l.ts[j])` in place
    of `(g.src[e], g.dst[e], g.ts[e])`).

### Chunks.lean: range mining through the chunk driver (H7)

The model is the driver's loops, not a backend. A selection is a `Sel`: an eid range or a sample's
eids (`TriggerSel`). A backend's answer for a part is a function `mine`, and its contract `Local mine
row` says the part's cells are its triggers' rows in row order, `row e` for trigger e, whatever the
part (D-63's shape). That is H7's premise, "rows depend only on the trigger".

- **`chunks_cover`**: the chunks of `for (a = 0; a < n; a += k) { b = a + min(k, n - a); … }`,
  concatenated, are the rows 0 … n − 1: each once, in order, the last partial chunk kept.
  - Contract: `hk` (k ≥ 1). The driver's constructor throws on `chunk_rows == 0`, and a sweep
    block's part size is max(rows, 1).
- **`mem_chunks`**: each chunk [a, b) has a < b ≤ n and at most k rows, so `slice(sel, a, b)`'s
  precondition holds and it never throws.
- **`length_chunks`**: there are ⌈n / k⌉ chunks, the stream's `chunks` tally, which L2's chunked
  runs compare with the count they expect.
- **`slice_eids`**: `slice(sel, a, b)` is rows a … b − 1 of the selection: a range's
  [first + a, first + b), a sample's eids a … b − 1.
- **`runChunked_flatten`**: under `Local`, the puts of `run_fused` (each slot's stream, with that
  slot's answer) and of `run_vstats`, one backend call per chunk, concatenated, are what one call
  for the whole selection writes.
- **`runBlock_flatten`**: the same for `run_block`, for any part size P ≥ 1 and chunk size k ≥ 1.
  Each part [a, b) is mined into a buffer and queued as one sink job, which puts each chunk [c, e)
  of it from cell (c − a) · cols, (e − c) · cols cells (`SinkPipe::run`, steps of
  min(k, b − a) · cols cells). P = `chunk_rows` is the chunked path, one put per
  part. P = max(rows, 1) is D-79's sweep path, one call and ⌈rows / k⌉ puts.
  - Contracts: `Local`, and `hcols` (each row has `block_cols(params)` cells).
- **`stream_hash`**: `BlockStream::put` continues the stream's FNV-1a from its last value, so the
  stream's hash after its puts is FNV-1a over their concatenation.
  - Contract: `hcells` (`fnv1a_cells` is byte-wise FNV-1a over the cells' bytes in memory order,
    D-78).
- **`runBlock_hash`**: the two together. A block's `output_fnv1a`, which `blz mine` writes and
  `blz measure` prints, is the hash of the whole selection's cells, chunked or not.
- Generated functions: none. The driver and the sinks are hand-written. The backends' own range
  mining (`mine_cpu`, `CudaMiner::mine`, `mine_fused`, `CleanVstats::rows`, the oracle's `mine`)
  is the contract `Local`, not a model.
- Out of the model: `run_block`'s lost-emit count (`sat`, put with the part's first chunk), the
  sample's `first` and `last` (the backends read its eids), the order of the blocks (lcyc first,
  R11) and the abort path, the sinks' bytes (NpySink's file, MemorySink's map), and the pinned
  buffers' reuse. L2's chunked runs and the unit tests (tests/unit/test_chunk_driver.cpp,
  test_block_sink.cpp) cover them.
- Out of the model too: the sink worker (H15). A run of at least `sink_worker_rows` triggers hands
  its puts and finishes, in the order the model has them, to one thread that runs them first in,
  first out (`SinkPipe`), so each stream receives the model's puts. The driver mines into the other
  of two row buffer sets meanwhile, and takes a set back only after its last put ran, which re-zeroed
  the cells it read (`put_clear`). The unit tests (a worker's rows and tallies equal the inline
  path's at chunk sizes 1, 2 and 2^20 on every backend; on_block's order; a sink's throw; R11), a
  TSan run of them, and L2's chunked runs at their last chunk size cover it.

### SlabScc.lean: slab SCC filter for clean tcyc (H1, H14)

`clean_tcyc_trigger_slab` (tests/snapshots/clean_tcyc_cpu.cpp) and `include/blz/slab_scc.hpp` cut
time into trigger slabs of width `W` (`SlabSccCache::default_width`: `2 * δ` since H14; H1 used
`W = δ`) using floor division `slab_floor_div(t, W)`. Slab graph `G_k` (`slab_edge_range`) holds every
edge with `ts ∈ [k * W - δ, (k + 1) * W)`: its own slab and a halo of `δ` before it. Per-run V-cert
(`verify_slab_scc_cert`) checks label monotonicity `comp[dst] ≤ comp[src]` on every edge of `G_k`
and aborts on failure. The generated trigger skips `U → V` when `comp[V] ≠ comp[U]` and skips every
hop binding `c` when `comp[c] ≠ comp[U]`.

- **`SlabScc.cppFloorDiv_bounds`**: `cppFloorDiv` (the C++ `slab_floor_div` formula `t / w - (t % w < 0)`)
  satisfies `k * w ≤ t < (k + 1) * w` for every `t : Int` (positive, zero or negative) and `0 < w`.
- **`SlabScc.slab_contains_window`** and **`SlabScc.slab_contains_trigger`**: for any width `0 < W`
  (and `0 < δ` for the trigger), any edge in `[t - δ, t]` (so `(t - δ, t]` and `t` itself) lies in
  `[k * W - δ, (k + 1) * W)` where `k = cppFloorDiv t W`. The halo `k * W - δ` is the closed
  window's end; `k * W - δ + 1` would do for the open window `(t - δ, t]` and integer timestamps, so
  the code mutant at `+ 1` is equivalent for rows (T4 still flags it, as it checks the exact range).
- **`SlabScc.closed_walk_same_label`**: under V-cert's `Mono E label` (`∀ e ∈ E, label e.dst ≤ label e.src`),
  every vertex on a closed walk `U → V → ... → U` in `E` has `label x = label U`.
- **`SlabScc.slab_scc_keeps_cycle`** and **`SlabScc.slab_scc_greedy_keeps_cycle`**: every clean R4
  cycle witness (`Witness .le` and `greedy .le`) passes both the root check `label V = label U` and
  every binding check `label c = label U`.
- **`SlabScc.filter_rows_unchanged`**: filtering candidate instances by a predicate every valid
  instance satisfies leaves emitted rows unchanged.
- Generator: `slab_scc_cycle` (src/ir/plan.cpp), `CpuEmitter` (`slab_scc_`, src/codegen/cpu_emitter.cpp).
- Generated functions: `clean_tcyc_trigger_slab`, `clean_tcyc_cpu`. Snapshot: tests/snapshots/clean_tcyc_cpu.cpp.
- Contracts: `Mono` (checked on every run by `verify_slab_scc_cert`), `slab_edge_range` matching
  `[k * W - δ, (k + 1) * W)` (checked by `blz index-contracts` contract `slab_scc` at `W = δ` and
  `W = default_width(δ)`, `L3 arithmetic` at both, and `tests/unit/test_slab_scc.cpp` at `W = δ` to
  `4δ` against a naive scan and, at `W = δ`, against H1's run-based range), and `hfirst` as in
  `EarliestWitness.lean`.
- Out of the model: Tarjan's SCC producer (covered by per-run V-cert `verify_slab_scc_cert` and T4
  `slab_scc`), the rolling-batch slab cache and OpenMP grouping (`SlabSccCache`, `for_each_slab_batch`;
  covered by L2 `cpu` and `cpu-chunks` and L3).

### SgFilter.lean: SG fallback degree-2 filter for clean sg and sg_ord (H2)

`clean_sg_{gather,scatter,ord}_trigger_sg_filter` (tests/snapshots/clean_sg_{gather,scatter,ord}_cpu.cpp)
and `include/blz/primitives.hpp` (`PCsrView::degree`, `TCsrView::has_two_distinct`) skip a trigger
when its fixed intersection endpoint (`W.in` in gather/ord, `S.out` in scatter) has fewer than 2
distinct neighbours in the window, and skip a binding when its varying intersection endpoint
(`S.out` in gather/ord, `W.in` in scatter) has fewer than 2 distinct neighbours in the window.
The fixed-side window range is computed once per trigger and reused by every surviving binding's
intersection. Because the filters consume only verified window primitives (`TCsrView::range`,
`TCsrView::has_two_distinct`, `PCsrView::degree`), no runtime certificate is needed (§4.4 V-cert).

- **`SgFilter.hasTwoDistinct_iff`**: `hasTwoDistinct xs = true` iff `xs` contains two distinct
  elements (models `TCsrView::has_two_distinct`).
- **`SgFilter.pcsrDegree_ge2_of_two`**: if window neighbours `win ⊆ all` contain two distinct
  elements, then `all.eraseDups.length ≥ 2` (models `PCsrView::degree ≥ 2`).
- **`SgFilter.ordInter_subset_unord`**: every R6b ordered intermediate is an R6a unordered
  intermediate (`I_ord ⊆ I`).
- **`SgFilter.sg_filter_keeps_unordered`** and **`SgFilter.sg_filter_keeps_ordered`**: any pair
  `(S, W)` with `|I(S, W)| ≥ 2` (R6a) or `|I_ord(S, W)| ≥ 2` (R6b) passes both the trigger-level
  and binding-level `degree ≥ 2` and `has_two_distinct` checks.
- **`SgFilter.sg_filter_emits_unchanged`** and **`SgFilter.sg_trigger_filter_unchanged`**: skipping
  triggers or bindings that fail a necessary condition for `|I| ≥ 2` leaves all emitted
  `min_size = 2` histogram instances unchanged.
- Generator: `sg_deg2_plan` (src/ir/plan.cpp), `CpuEmitter` (`sg_filter_`, src/codegen/cpu_emitter.cpp).
- Generated functions: `clean_sg_{gather,scatter,ord}_trigger_sg_filter`, `clean_sg_{gather,scatter,ord}_cpu`.
  Snapshots: tests/snapshots/clean_sg_{gather,scatter,ord}_cpu.cpp.
- Contracts: `TCsrView::range`, `TCsrView::has_two_distinct` and `PCsrView::degree` (checked by
  `blz index-contracts` contracts `range`, `list` and `sg_deg2`).

### SgFuse.lean: CPU SG + sg_ord one-pass fusion (H10)

`fused_clean_sg_gather__clean_sg_ord_trigger`, `fused_clean_sg_gather__clean_sg_ord_trigger_sg_filter`
and `fused_clean_sg_gather__clean_sg_ord_cpu` (tests/snapshots/fused_cpu.cpp) count both `|I_sg|`
(`len_I_u`, emitted into `out0` for `sg`) and `|I_ord|` (`len_I_o`, emitted into `out1` for `sg_ord`)
in one trigger and binding pass when both blocks are selected on CPU with equal windows and equal
`sg_filter` settings. `clean_sg_scatter` still runs on its own into `sg`'s buffer.

- **`SgFuse.sameSupport_of_earliest_latest`**: any `IsEarliest` (`pair_exists`) and `IsLatest`
  (`pair_latest`) over the same edge list and `[lo, hi]` satisfy `e.isSome = l.isSome`.
- **`SgFuse.fused_inter_counts_eq`**: in either scan branch (`scanOut = true` scanning `S.out` and
  probing `W.in`, or `scanOut = false` scanning `W.in` and probing `S.out`), under
  `SameSupport pairLatestIn pairExistsIn`, the single fused intersection loop yields the exact pair
  `(unordCount, ordCount)` of the two separate intersection loops.
- **`SgFuse.fused_binding_loop_eq`**: when both passes share the same trigger guard (`trigKeepU =
  trigKeepO`) and binding guard (`bindKeepU = bindKeepO`), the single fused binding loop emits the
  exact same `(sg_gather, sg_ord)` size lists into the two sinks as the two separate binding loops.
- Generator: `plan_cpu_fusions`, `emit_fused_cpu`, `CpuEmitter::fused_pair_code`,
  `CpuEmitter::fused_intersection_loop` (src/codegen/cpu_emitter.cpp).
- Generated functions: `fused_clean_sg_gather__clean_sg_ord_trigger`,
  `fused_clean_sg_gather__clean_sg_ord_trigger_sg_filter`,
  `fused_clean_sg_gather__clean_sg_ord_cpu`. Snapshot: tests/snapshots/fused_cpu.cpp.
- Contracts: `SameSupport` (derived from `IsEarliest` and `IsLatest`, checked by `blz index-contracts`
  contracts `pair_exists` and `pair_latest`), shared trigger and binding guards (`plan_cpu_fusions`
  structural match in `src/codegen/cpu_emitter.cpp` + `mining_units` equal `window` and `sg_filter`
  in `src/runtime/fusion.cpp`, checked by L2 `cpu`, `cpu-alone` and `cpu-chunks`, L3 and `test_fusion.cpp`).

### SgMarks.lean: SG trigger marks (H11)

`clean_sg_{gather,scatter,ord}_sg_marks` (tests/snapshots/clean_sg_{gather,scatter,ord}_cpu.cpp)
fill the marks of an eid range [first, last) with 1, then call `sg_mark_sweep`
(include/blz/sg_marks.hpp) once per trigger-level test of the sg_filter driver: the binding scan's
window is non-empty, and the fixed intersection endpoint's window (`W.in` in gather and ord, `S.out`
in scatter) holds two distinct neighbours (H2's trigger filter). Each call walks every node's
trigger list in ts order with two pointers `lo` and `hi` into its window list and a third, `d`, the
last position below `hi − 1` whose neighbour differs from position `hi − 1`'s. A failing test stores
0. The sg_filter drivers, single-pattern and fused (H10), skip a trigger whose mark is 0.
`SgMarkCache` (src/runtime/cpu_backend.cpp) builds each pattern's marks once per selection, unsampled
CPU runs only.

- **`SgMarks.marks_nonempty`**: after trigger j's step, `lo < hi` iff trigger j's window has an
  entry (`inWindow`: `lower(t) ≤ ts ≤ t`).
- **`SgMarks.marks_two_distinct`** and **`SgMarks.marks_two_distinct_eq`**: after trigger j's step,
  `lo ≤ d` iff the window's neighbours contain two distinct ones, which is
  `SgFilter.hasTwoDistinct` of them (the model of `TCsrView::has_two_distinct`).
- **`SgMarks.marks_store_zero`**: starting from 1 and storing 0 on each failing test leaves the
  conjunction of the two tests.
- **`SgMarks.marks_skip_unchanged`**: skipping a trigger whose mark is 0 leaves the emitted
  `min_size = 2` instances unchanged (its scan binds nothing, or by
  `SgFilter.sg_trigger_filter_unchanged` no candidate reaches size 2).

- Generator: `window_only` and `plan` (`sg_marks`, src/ir/plan.cpp), `CpuEmitter::sg_marks_fn` and
  the `marks_skip` of the sg_filter loops (src/codegen/cpu_emitter.cpp).
- Generated functions: `clean_sg_{gather,scatter,ord}_sg_marks`, `clean_sg_{gather,scatter,ord}_cpu`,
  `fused_clean_sg_gather__clean_sg_ord_cpu`. Snapshots: tests/snapshots/clean_sg_{gather,scatter,ord}_cpu.cpp
  and tests/snapshots/fused_cpu.cpp.
- Contracts: `hsorted` and `htsorted` (a node's lists are sorted by ts; `blz index-contracts`
  contract `list`), `hlower` (lower(t) = t − δ + 1, the generated lambdas, `blzc_snapshots`).
- Out of the model: the eid-range clipping (uint32 wrap of `eid − first`), the trigger and window
  list each call takes, and OpenMP. T4's `sg_marks` contract checks `sg_mark_sweep` itself against a
  naive per-trigger test, every direction pair, both tests, windows 1..t and three eid ranges; L2
  `cpu`, `cpu-alone`, `cpu-chunks` and L3 check the lists the generated calls pass (`sg_marks`
  path hits).

### SgBits.lean: SG binding bits (H13)

GraphIndex keeps one bit per in-list position, `GraphView::in_src_deg2`: bit j is set iff
`pout.degree(in.nbr[j]) >= 2`, and the bits past `in.off[n]` are 0. For a pattern planned with
`sg_bits` (`plan`, the scan of X.in in gather and sg_ord; never an out-list scan), the sg_filter
driver's binding scan is `for (j = next_set_bit(bits, lo, hi); j < hi; j = next_set_bit(bits, j + 1,
hi))`, with `bits` null when `Params::sg_bits` is off, which makes `next_set_bit` return j. Its body
starts with distinct-first, `v_S == v_W` and H2's `pout.degree(v_S) < 2`, each a `continue`, before
anything that emits.

- **`SgBits.loop_visits_set`**: given `next_set_bit`'s contract (`NextSetBit`), every run of the loop
  (`Run`, the loop's semantics as an inductive relation) from `next_set_bit(bits, j, hi)` visits the
  positions of [j, hi) whose bit is set, in order. **`SgBits.loop_terminates`**: a run exists.
- **`SgBits.guarded_skips_unset`** and **`SgBits.body_skips_unset`**: the guards, and the body with
  the default distinct-first (a test of the position against lo through prev_same), emit nothing at
  an unset position.
- **`SgBits.bits_rows_unchanged`**: the loop emits the rows of `for (j = lo; j < hi; ++j) body(j)`.
- **`SgBits.hashed_filter`** and **`SgBits.bits_rows_unchanged_hashed`**: the same with distinct-first
  from a per-scan hash set (`blzc --disable distinct_first`, tests/snapshots_disable/distinct_first).
  The bit is a function of the node, so the scan drops all of a node's positions or none, and the set
  agrees on every node it visits.
- Generator: `plan` (`sg_bits`, src/ir/plan.cpp); `CpuEmitter::bits_scan`, `binding` and `level`
  (src/codegen/cpu_emitter.cpp); the bits from `GraphIndex` (src/graph/index.cpp).
- Generated functions: `clean_sg_{gather,ord}_trigger_sg_filter`,
  `fused_clean_sg_gather__clean_sg_ord_trigger_sg_filter`. Snapshots:
  tests/snapshots/clean_sg_{gather,ord}_cpu.cpp, tests/snapshots/fused_cpu.cpp, and
  tests/snapshots_disable/distinct_first/clean_sg_gather_cpu.cpp for the hashed form.
- Contracts: `NextSetBit`, `hbits` and `hbitsH` (`blz index-contracts` contract `sg_bits`).
- Out of the model: `next_set_bit`'s word arithmetic and the bits' construction, which T4's `sg_bits`
  contract checks on the real code, and the uint32 positions.

## Contracts and their executable checks

| Lean hypothesis | What it says of the C++ | Executable check |
|---|---|---|
| `hfirst` for a closing hop | `pair_exists(x, y, lo, hi, e)` is the earliest ts of an entry with neighbour y in those bounds, or kNoTs | `blz index-contracts`, contract `pair_exists`: ctest `l2_smoke_index_contracts` (fast), and `rel/index-contracts/m=5,n=5,t=4` and `dev/index-contracts/m=4,n=4,t=3` in verify/codegen.sh. Also the unit test "primitives: range, distinct_first, pair_exists, pair_latest and the counts equal naive scans" |
| `hfirst` for a scanned hop | derived in Scan.lean from `range`, `distinct_first` and `hs` | `blz index-contracts`, contracts `range`, `distinct_first` and `distinct_first_ts` (find_start disabled), with the checks above |
| `hlast`, `hpl` | `pair_latest(x, y, lo, hi, e)` is the latest such ts, or kNoTs | `blz index-contracts`, contract `pair_latest` |
| `hs`, `hsorted` | a node's list is sorted by ts | `blz index-contracts`, contract `list` (x's entries in eid order), together with GraphIndex rejecting an unsorted stream (src/graph/index.cpp:20; unit test "index: rejects an unsorted stream and out-of-range node ids") |
| `hin`, `hout` (R1) | the clean index has no self-loop entries; an eid fits in uint32 | `blz index-contracts`, contract `list` under SelfLoops::drop (it checks both modes); eid ≤ kAnyEid holds by the type `std::uint32_t` |
| `hhi`, `hc`, `hcv` | vis_t is t (timestamp visibility, SPEC v3 R3) | the generated prologue `vis_t = t` (`blzc_snapshots`); every profile pins visibility: timestamp (E403, src/runtime/profile.cpp; unit test "profiles: E403 at load, with the file, line and column (SPEC v3 §3.2, R3, R7)") |
| `hlower` | every driver's lower(t) is t − δ + 1 (the open window, R2) | the generated `lower` lambdas (`blzc_snapshots`) |
| `Local` (Chunks) | a backend's rows for a part are its triggers' rows, the same as for the whole selection: `mine_cpu`, `CudaMiner::mine` and `mine_fused`, and `CleanVstats::rows` for an eid range or a sample's eids | L2 through the chunk driver: `blz fuzz-diff --chunk-rows` runs each backend through `ChunkDriver` into a `MemorySink` over every selection kind it takes (all, a range, and on the CPU a sample) and compares every block's and vstats' rows with the oracle's at those triggers (ctest `l2_smoke_chunks_*`, label fast; the `*-chunks` checks of verify/codegen.sh); past L2's bound, the L3 property "L3 chunks: graphs past the bound through the chunk driver at chunk sizes 1 to m + 1" |
| `hcols` (Chunks) | a block's row has `block_cols(params)` cells | the stream's own guard: `BlockStream::put` throws on a partial row, and fuzz-diff's chunked runs report a throw as a mismatch |
| `hcells` (Chunks) | `fnv1a_cells` and `fnv1a_cells_clear` are byte-wise FNV-1a over the cells' bytes, from any value | the unit tests "fnv1a_cells: equals FNV-1a over the bytes, from any start and with any split" and "fnv1a_cells_clear: fnv1a_cells' hash and sum, and every cell zero after, at any split", and L2's chunked runs, which compare each stream's `fnv1a` with `fnv1a_bytes` over the oracle's rows |
| `hk` (Chunks) | `chunk_rows` ≥ 1 | `ChunkDriver`'s constructor throws `--chunk-rows must be > 0`; a sweep block's part is max(rows, 1) |
| `Mono` (SlabScc) | `comp[e.dst] <= comp[e.src]` on every edge `e` of slab graph `G_k` | V-cert: `verify_slab_scc_cert` runs on every built slab in every run and throws `SlabCertError` on any violation; also checked by `blz index-contracts` (`slab_scc`) and `tests/unit/test_slab_scc.cpp` |
| `slabEdges` (SlabScc) | `build_slab_runs(g, W)` + `slab_edge_range(g, runs, r, W, δ)` produce `{ e : k * W - δ <= ts[e] < (k + 1) * W }` for every run `r` with `k = slab_floor_div(ts, W)` | `blz index-contracts`, contract `slab_scc` (all canonical graphs of bound A and SMOKE, windows 1..t, at `W = δ` and `W = SlabSccCache::default_width(δ)`); `L3 arithmetic` in `tests/unit/test_l3.cpp` (negative and INT32_MIN/INT32_MAX timestamps, windows 1..INT32_MAX, both widths); `tests/unit/test_slab_scc.cpp` (fuzz graphs with negative timestamps and empty slabs, `W = δ..4δ`) |
| `hsubS`, `hsubW`, `hasTwoDistinct`, `distinctCount` (SgFilter) | `TCsrView::range` is a subset of the node's full list (`list`, `range`), `PCsrView::degree` is the count of distinct neighbours in the full list, and `TCsrView::has_two_distinct` is true iff the range has >= 2 distinct neighbours | `blz index-contracts`, contracts `list`, `range` and `sg_deg2` (every subrange of every node's list in every canonical graph of SMOKE and bound A); L2 `cpu`, `cpu-alone` and `cpu-chunks` on `clean_all` (with `sg_filter` path hits) |
| `SameSupport`, `htrig`, `hbind` (SgFuse) | `pair_latest != kNoTs` iff `pair_exists != kNoTs` (`sameSupport_of_earliest_latest` from `IsEarliest`/`IsLatest`), and both fused passes share identical trigger and binding guards (equal windows and `sg_filter`, structurally matched plans) | `blz index-contracts`, contracts `pair_exists` and `pair_latest`; `test_fusion.cpp` (`plan_cpu_fusions`, `cpu_units`); L2 `cpu`, `cpu-alone` and `cpu-chunks` (equal-window fused and different-window fallback, `cpu_fused` path hits); `L3 H10` and `L3 random` |
| `hsorted`, `htsorted`, `hlower` (SgMarks) | a node's trigger and window lists are sorted by ts, and the driver's lower(t) is t − δ + 1, non-decreasing; `sg_mark_sweep` with its eid clipping gives each listed trigger in [first, last) the test's value and leaves the others at 1 | `blz index-contracts`, contracts `list` and `sg_marks` (every canonical graph of SMOKE and bound A, all four direction pairs, both tests, windows 1..t, three eid ranges); the generated `lower` lambdas (`blzc_snapshots`); L2 `cpu`, `cpu-alone` and `cpu-chunks` on `clean_all` (`sg_marks` path hits); `L3 random` (`sg_marks` hits and skips) |
| `NextSetBit`, `hbits`, `hbitsH` (SgBits) | `next_set_bit(bits, j, hi)` for j ≤ hi is the first set position in [j, hi), or hi, and j for null bits; bit k of `in_src_deg2` is `pout.degree(in.nbr[k]) >= 2` from both index builders | `blz index-contracts`, contract `sg_bits`: every bit of every canonical graph of SMOKE and bound A (padding included) from the serial and parallel builders against a naive count of distinct out-neighbours, `next_set_bit` against a naive scan over every [j, hi] of every in-list, and on fixed and random 4-word patterns for every 0 ≤ j ≤ hi ≤ 256; the unit test "index: SG binding bits are the in-list sources' out-degree test, from both builders (H13)"; L2 `cpu`, `cpu-alone` and `cpu-chunks` on `clean_all` (`sg_bits` path hits); `L3 random` (`sg_bits` hits and skips) |

## Known gaps

- **The DFS over node sequences** (T1) and the CUDA-only lowering are L2's and L3's, not L1's.
- **Machine width**: L1's integers are unbounded. L3 arithmetic covers the int32 timestamps and int64
  bounds.
- **sg_ord's count `len_I`** is not one theorem. `order_test` decides each intermediate y, and
  Scan's `firsts_nodup` and `mem_nbr_firsts` say the distinct-first scan visits each neighbour
  in range once. Composing them into |{y | some pair in order}| is left to L2's clean_all check.
- **sg_ord's missing y ∉ {s, w} filter** rests on R1 through the clean index. L2 clean_all checks it,
  but L1 does not model the intersection's element set.
