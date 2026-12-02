---
name: verify-algorithms
description: "L1 of SPEC_V3 §4.3 (target T3): the Lean 4 proofs in verify/lean that the generated loop nests' shortcuts (greedy earliest/latest witness, sg_ord's order test, distinct-first scans, gs's counts, the sweep lowering, clean tcyc slab SCC filtering, clean sg and sg_ord fallback degree-2 filtering, CPU sg gather and sg_ord single-pass fusion, SG trigger marks, SG binding bits) give the literal rule's answer for all sizes, and that range mining in chunks gives the whole selection's rows and row hash (H7). Use when a change touches blzc's planner or CPU emitter (src/ir/plan.cpp, src/codegen/cpu_emitter.cpp), the snapshots in tests/snapshots that COVERAGE.md names, include/blz/{primitives,sweep,slab_scc,sg_marks}.hpp, the chunk driver and its sinks (src/runtime/chunk_driver.cpp, block_sink.cpp, triggers.cpp's slice), a rule of SPEC_V3 §3.2 (R2-R7), or verify/lean itself; at P14, P16 and P17 phase exits; and for any new algorithm a speed change brings (SPEC_V3 §4.4 V-proof)."
---

# verify-algorithms: the L1 proofs (T3)

**Property.** Each shortcut the generated code takes over the literal rule of SPEC_V3 §3.2 gives the
rule's answer, for every graph size, under contracts that the executable checks verify on the real
C++. Mining a selection in chunks, or once and put in chunks (D-79), gives the whole selection's
rows in order and their FNV-1a, for every chunk size (H7).

**Harm if broken.** A shortcut that drops one witness drops a row silently: tests on small or random
graphs see it only by chance, and the classifier's features change.

**Tool.** Lean 4.36.0, core only, no Mathlib (D-51). Proofs are kernel-checked, so there is no solver
timeout. The models are hand transcriptions of the generated code. Lean does not read C++, so the
coverage record below is how a proof stays tied to the code.

## 1. Does my change touch covered code?

Sync commit: `4d56755` (P17's exit, E20 in results/e20_verification.{json,md}). At it, COVERAGE.md
matched the code: `blzc_snapshots` passed on rel and rel-cuda, so the generated text is the text the
models describe; `verify/algorithms.sh` passed (55 main theorems) and `--mutants` passed (73 of 73
mutants; verify/lean is unchanged since `15c0312`; D-112 added `SgFuse.lean` and 3
proof mutants for H10's CPU SG+sg_ord fusion, D-113 `SgMarks.lean` and 6 for H11's SG trigger
marks, D-115 `SgBits.lean` and 7 for H13's SG binding bits, D-116 3 for H14's trigger slab width
W > 0 in `SlabScc.lean`); `blz index-contracts` checked every contract the proofs assume (including
`slab_scc`, `sg_deg2`, `sg_marks` and `sg_bits`); and L2's chunked runs (`fuzz-diff --chunk-rows`)
checked Chunks.lean's `Local`. D-117 (H15) left the chunk driver's loops and each stream's puts as
Chunks.lean has them: its sink worker runs the same puts in order on another thread, and is listed
out of the model, and `put_clear` hashes as `put` does; its review fix `0170c58` queues each part as
one sink job, which COVERAGE.md's `runBlock_flatten` row describes. Run:

```
git diff --stat 4d56755 -- src/ir/plan.cpp src/codegen/cpu_emitter.cpp include/blz/primitives.hpp \
  include/blz/sweep.hpp include/blz/slab_scc.hpp include/blz/sg_marks.hpp src/runtime/chunk_driver.cpp \
  src/runtime/block_sink.cpp src/runtime/triggers.cpp tests/snapshots verify/lean SPEC_V3.md patterns
```

This compares the sync commit with the working tree, so uncommitted edits are listed too. Don't
write `4d56755..HEAD`, which compares commits only and misses a change before it is committed.
If it lists nothing, the proofs still describe the code. If it lists files, read the matching rows
of `verify/lean/COVERAGE.md`. The record, in short:

| Theorem (namespace `Blz`) | Module | Generated function, snapshot | Generator |
|---|---|---|---|
| `clean_tcyc_earliest_witness` (on `earliest_witness`) | EarliestWitness.lean | `clean_tcyc_trigger`: tests/snapshots/clean_tcyc.hpp | `plan_stage`, `inclusive` (plan.cpp); `CpuEmitter::binding`, `check` |
| `clean_tchain_latest_witness` (on `latest_witness`) | LatestWitness.lean | `clean_tchain_trigger`: clean_tchain.hpp | `plan_stage` (`latest_witness`), `CpuEmitter::binding` |
| `clean_sg_ord_order_test` (on `order_test`) | OrderTest.lean | `clean_sg_ord_trigger`: clean_sg_ord.hpp | `CpuEmitter::intersection_loop` |
| `countDistinct_eq`, `scanBinding_isEarliest`, `tchain_hop_isLatest`, `scanBinding_eq_earliestIn`, `tchainAnswer_eq_latestIn` | Scan.lean | every distinct scan; `count_distinct` | include/blz/primitives.hpp; `CpuEmitter::check` |
| `gsRow_eq`, `clean_gs_row` | Gs.lean | `clean_gs_trigger`: clean_gs.hpp | count stages |
| `Sweep.sweep_correct`, `Sweep.clear_zero`, `Sweep.range_rank_count`, `Sweep.tie_group_same_count` | Sweep.lean | the `*_cpu` drivers in clean_{fan,deg}_{in,out}_cpu.cpp | `sweep_count` (include/blz/sweep.hpp), `CpuEmitter::sweep_driver` |
| `Chunks.chunks_cover`, `mem_chunks`, `length_chunks`, `slice_eids`, `runChunked_flatten`, `runBlock_flatten`, `stream_hash`, `runBlock_hash` | Chunks.lean | none: hand-written C++ | `ChunkDriver::run_block`, `run_fused`, `run_vstats` (src/runtime/chunk_driver.cpp); `slice` (triggers.cpp); `BlockStream::put` and `put_clear` (block_sink.cpp), the hash `blz mine` writes and `blz measure` prints |
| `SlabScc.cppFloorDiv_bounds`, `slab_contains_window`, `slab_contains_trigger`, `closed_walk_same_label`, `slab_scc_keeps_cycle`, `slab_scc_greedy_keeps_cycle`, `filter_rows_unchanged` | SlabScc.lean (clean R4 `≤` cycles) | `clean_tcyc_trigger_slab`: tests/snapshots/clean_tcyc_cpu.cpp | `slab_scc_cycle` (plan.cpp), `CpuEmitter` slab driver, `slab_floor_div` / `SlabSccCache` / `verify_slab_scc_cert` (include/blz/slab_scc.hpp) |
| `SgFilter.hasTwoDistinct_iff`, `pcsrDegree_ge2_of_two`, `ordInter_subset_unord`, `sg_filter_keeps_unordered`, `sg_filter_keeps_ordered`, `sg_filter_emits_unchanged`, `sg_trigger_filter_unchanged` | SgFilter.lean (clean R6a/R6b SG) | `clean_sg_{gather,scatter,ord}_trigger_sg_filter`: tests/snapshots/clean_sg_{gather,scatter,ord}_cpu.cpp | `sg_deg2_plan` (plan.cpp), `CpuEmitter` SG filter driver, `PCsrView::degree` / `TCsrView::has_two_distinct` (include/blz/primitives.hpp) |
| `SgFuse.sameSupport_of_earliest_latest`, `fused_inter_counts_eq`, `fused_binding_loop_eq` | SgFuse.lean (clean R6a/R6b CPU fusion) | `fused_clean_sg_gather__clean_sg_ord_trigger[_sg_filter]`: tests/snapshots/fused_cpu.cpp | `plan_cpu_fusions`, `emit_fused_cpu`, `CpuEmitter::fused_pair_code`, `fused_intersection_loop` (cpu_emitter.cpp) |
| `SgMarks.marks_nonempty`, `marks_two_distinct`, `marks_two_distinct_eq`, `marks_store_zero`, `marks_skip_unchanged` | SgMarks.lean (clean R6a/R6b SG trigger marks, H11) | `clean_sg_{gather,scatter,ord}_sg_marks` and the `marks` skip in `clean_sg_{gather,scatter,ord}_cpu` and `fused_clean_sg_gather__clean_sg_ord_cpu`: tests/snapshots/clean_sg_{gather,scatter,ord}_cpu.cpp, fused_cpu.cpp | `window_only`, `plan` (`sg_marks`, plan.cpp); `CpuEmitter::sg_marks_fn`, `marks_skip` (cpu_emitter.cpp); `sg_mark_sweep` (include/blz/sg_marks.hpp); `SgMarkCache` (cpu_backend.cpp) |
| `SgBits.loop_visits_set`, `loop_terminates`, `guarded_skips_unset`, `body_skips_unset`, `bits_rows_unchanged`, `hashed_filter`, `bits_rows_unchanged_hashed` | SgBits.lean (clean R6a/R6b SG binding bits, H13) | the `next_set_bit` loop of `clean_sg_{gather,ord}_trigger_sg_filter` and `fused_clean_sg_gather__clean_sg_ord_trigger_sg_filter`: tests/snapshots/clean_sg_{gather,ord}_cpu.cpp, fused_cpu.cpp (and tests/snapshots_disable/distinct_first for the hashed form) | `plan` (`sg_bits`, plan.cpp); `CpuEmitter::bits_scan`, `binding`, `level` (cpu_emitter.cpp); `next_set_bit` (include/blz/sg_marks.hpp); `GraphView::in_src_deg2` (src/graph/index.cpp) |

Every theorem takes its contracts on the code as hypotheses (`hfirst`, `hlast`, `hpl`, `hs`,
`hsorted`, `heid`, `hin`, `hout`, `hhi`, `hlower`; Chunks.lean's `Local`, `hcols`, `hcells`, `hk`).
COVERAGE.md's last table names the executable check of each: `blz index-contracts` (contracts
`range`, `distinct_first`, `distinct_first_ts`, `pair_exists`, `pair_latest`, `list`, `slab_scc`,
`sg_deg2`, `sg_marks`, `sg_bits`), `blzc_snapshots`, E403, and for the chunks L2 through the chunk driver (`blz fuzz-diff
--chunk-rows`) and the unit tests of `fnv1a_cells` and `fnv1a_cells_clear`. Those checks belong to `/verify-codegen`.

There are two ways a model goes stale, and `verify/algorithms.sh` notices neither, because Lean
does not read C++:
- **The generated text changed.** ctest `blzc_snapshots` fails (label fast). After a reviewed
  snapshot update, open COVERAGE.md for each changed snapshot and compare the generated bounds and
  loop order with the Lean definition that models them: `greedy` and `latestGreedy` with their bound
  arguments, `firsts`, `Sweep.advLo` and `advHi`.
- **Hand-written code changed**: include/blz/sweep.hpp, slab_scc.hpp or primitives.hpp, or the chunk
  driver's loops. No snapshot changes, and L1 passes whatever the C++ says. Compare the edited lines
  with their model by hand. The models' docstrings quote the C++ they transcribe: `Sweep.enter`,
  `leave` and `clear` for `sweep_count`, Scan.lean for the primitives, `chunksFrom` and `runBlock`
  for `run_block`'s two loops (`run_fused` and `run_vstats` are `runChunked`), `slice` for
  triggers.cpp's `slice`, and `fnvStep` and `streamHash` for `BlockStream::put` and `put_clear`. Then run
  `/verify-codegen`, which runs the real code.

A green `verify/algorithms.sh` after a C++ edit proves only that the proofs still check. It says
nothing about whether the C++ still matches them.

## 2. Run it

Quick, on every change that touches the files above (4 s):

```
verify/algorithms.sh
```

Full, at phase exits and after any change to verify/lean, once the quick form passes (30 s). It
stops at the build, so it runs no mutants while the build fails:

```
verify/algorithms.sh --mutants
```

It builds a fresh copy of verify/lean in a temporary directory from an empty `.lake`. It fails on
any build error, on `declaration uses sorry`, and on any main theorem whose axioms go beyond `propext`, `Classical.choice` and `Quot.sound` (Axioms.lean
lists the 55 main theorems). With `--mutants` it then runs the 73 proof mutants of
verify/lean/mutants.py. Each must fail to build at the declarations recorded for it. ctest runs the full form as `verify_algorithms` (label verify)
when lake is found at configure time.

The toolchain lives in `~/.cache/blz-fv/lean/elan`. When it is missing, the script prints the two
install commands (elan, then `elan toolchain install leanprover/lean4:v4.36.0`, about 3 GB).

## 3. Read a failure

- **A build error** prints `error: Blz/<Module>.lean:<line>:<col>: ...`. The declaration that
  contains the line is the one that no longer holds. Lean's message gives the unsolved goal: the
  hypotheses in scope, then `⊢` and what was left to prove. Read the goal as a claim about the code:
  for example `⊢ x < t` inside `greedy_sound` says the greedy took a time the rule forbids.
- **`Missing cases:`** under a line of a theorem: a `match` in the proof can no longer cover every
  input, because the model now gives another answer there. Each listed case is an input shape, and
  together they are the counterexample's shape. For example, `none, (some _), ...` in `order_test`
  means: no s → y witness, one y → w witness, and the model now answers true where no ordered pair
  exists.
- **`L1 FAILED: a declaration uses sorry`** or **`... depends on sorryAx`**: someone left a proof
  unfinished. That is never a pass.
- **The axioms check fails** when a theorem was renamed or removed without editing Axioms.lean, or
  when it now uses another axiom.
- **mutants.py** prints a line per mutant:
  - `KILLED` is the pass, with the declarations that failed and whether the first failure is the
    false claim itself (`claim`) or a brittle proof step before it (`step`).
  - `SURVIVED`: the mutant builds, so the proofs did not notice a wrong model, contract or claim.
  - `MOVED`: it fails, but at other declarations than recorded.
  - `BAD`: its `old` text is not in the module exactly once.

## 4. Real bug, or a modelling error?

The rule side of every theorem (`Witness`, `Chain` and `Picks` in Hops.lean, and R7's sets in Gs.lean)
is SPEC_V3 §3.2, written literally. The code side (`greedy`, `latestGreedy`, `scanBinding`,
`sweep`) is a hand model of the generated text. When a proof breaks after a change:

1. Find which side moved. Compare the code side's definition with the snapshot named in COVERAGE.md,
   bound by bound and loop by loop. If section 1's diff lists only verify/lean, the C++ is the
   code that passed at the sync commit, so the snapshot is the reference. An edited model that no
   longer matches it is a model error: restore the model. Don't re-prove a claim that has become
   false, and skip `/verify-codegen`, since its code did not change.
2. **The model no longer matches the code.** First find out whether the new code computes the same
   set. Run `/verify-codegen`'s quick check (L2 on the real code), or copy verify/lean to a scratch
   directory, transcribe the new line into the model, and run `lake build` there. If either shows a
   difference, the change is a bug, so go to step 3's report. Don't re-prove. Only a change that
   computes the same set (a renamed bound, a reordered loop, a new emitter idiom) is a modelling
   update. For that, change the definition to the new text, keep the theorem's rule side
   unchanged, and re-prove.
3. **The model matches the code and the proof cannot be repaired**: the new shortcut may be unsound.
   Look for a concrete case first, with `verify/codegen.sh --smoke` or a hand graph. A failed proof
   is not yet a counterexample. If the case exists, it is a real bug: report it in the code's terms.
4. **Never weaken the rule side or drop a contract to make a proof go through.** A theorem that
   proves less than the code needs is a silent gap. If the rule itself changed, change SPEC_V3.md
   first, with the user's approval (its §3.5 decisions are the user's).
5. A `MOVED` mutant after a proof refactor is a record update: check that it still fails at the
   claim it makes false, then edit `where` in mutants.py. A `SURVIVED` mutant means the proofs lost
   strength. Find which hypothesis or lemma now makes the false claim provable, and do not just
   delete the mutant.

The edges of the model are stated in COVERAGE.md and are not bugs. Integers are unbounded (machine
width is L3's). The DFS over node sequences and the CUDA lane schedule are L2's and L3's. The chunk
model leaves out the lost-emit count, the block order and the work-limit abort, the sinks' bytes and
the buffers' reuse, which L2's chunked runs and the unit tests check.

## 5. Update the verification for an intended change

- **A new shortcut or algorithm** (for example a hillclimb change under SPEC_V3 §4.4):
  - Add a module in verify/lean/Blz that states the literal rule, the code's model and the
    equivalence for all sizes, with every assumption on the C++ as a hypothesis. Import it in Blz.lean.
  - Add `#print axioms` lines for its main theorems to Axioms.lean.
  - Add at least one proof mutant per main theorem to mutants.py (a wrong bound, a dropped contract
    clause, or a swapped comparison), each with `where` and `claim`. Run `--mutants` and copy the
    printed declarations into the record.
  - Add rows to COVERAGE.md: the generated function, its snapshot, the generator function, and each
    new contract with the executable check that verifies it on the code. A contract without a check
    is a gap. Write it under Known gaps, or add the check to `blz index-contracts`
    (src/graph/index_contracts.cpp), as the `slab_scc` and `sg_deg2` contracts were for H1 and H2.
- **A changed rule**: change the rule side to the new text, then re-prove the code side.
- **Moving the sync commit.** Move it only after `blzc_snapshots` passes, `verify/algorithms.sh
  --mutants` passes, and COVERAGE.md's rows match the snapshots at the new commit. Then edit the
  hash in section 1 of this file. If you skipped the check, leave the old hash: it tells the next
  agent where to start.
