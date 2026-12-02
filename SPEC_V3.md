# BlazingAML — SPEC v3: clean semantics, formal verification, hillclimbing

Status: done on 2026-12-02: v3 core (P12–P17) is complete and AC-V3-0 … AC-V3-5 hold (§7 P17) ·
Date: 2026-11-22 · Scope: HI-Small, LI-Small, HI-Medium, TransXion;
C++20 (OpenMP + CUDA); `local` first, A30 campaigns with the user's approval.

This document plans v3. It builds on `SPEC.md` (v1) and `SPEC_V2.md` (v2), which stay the record
of what was built and measured. Section references without a prefix (§4.6, A28, D-8) point into
`SPEC.md`; references with a `V2` prefix (V2 §7.1, V2 D-43) point into `SPEC_V2.md`. Where they
disagree with this document, this document wins for v3 work. MUST / SHOULD / MAY carry their RFC
2119 meaning. The tags of v1 and v2 still apply ([P] paper, [G] GFP docs, [X] GFP probe, [D]
decision, [V1] measured, [W] web source, [R] recalled and unchecked), plus:

- **[M3]** measured during v3 planning (2026-11-22). The method is given inline.
- **[I]** inferred from measured counts or code, not measured itself.

---

## 0. This spec is malleable

**Agents working on v3 have full autonomy over data structures, module boundaries, optimisation
strategies and implementation sequencing.** Do not preserve a design merely because a previous
agent proposed it. That includes the designs in `SPEC.md`, `SPEC_V2.md` and this document. The
algorithm list (§5.3), the phase plan (§7) and every "how" in this spec are starting points. Replace
them when you find something better, and record the replacement as a decision (Appendix C‴) with
its evidence.

What is fixed, unless the user changes it:

1. The goals and acceptance criteria (§2).
2. The clean semantics of §3.2. They change only by a decision that names the quirk or the
   common-sense argument and the measured effect.
3. **No speed change lands without its verification (§4.4).** A faster path that is not verified
   equal to the reference is not done, whatever it measures.
4. The working rules (§2.5): no tuning on a test split, the shared-desktop timing hygiene, RAM
   limits, and A30 approval.

---

## 1. Where v2 ended

| # | Fact | Source |
|---|---|---|
| F14 | v2 core (P7–P11) and stretch S1–S7 are done. E8 closed DG-2 (verdict GAP by overshoot, frozen recipe 63.1 against the paper's 46.6). The HI-Small test split is spent. | V2 §4.6, memory of the run |
| F15 | Mining time, HI-Small `v1_default`. EPYC 7542 at 16 threads: 618 ms in all (tcyc 44 %, sg 35 %, fan and degree 21 %). 1650S T = 650 ms with fuse and pack; A30 T = 158 ms (D2H 33 %, tcyc 21 %, fan and degree 19 %, upload 18 %). | [V1] `results/e11_ablation_a30.md`, `results/e12_s7_{local,a30}.md` |
| F16 | Long windows (`dg2_wb`: fan and degree 12 h, sg 5 d, tcyc 20 d) move the weight to tcyc and sg: EPYC 16 threads sg 928 ms, tcyc 1.61 s; 1650S tcyc 1,687 ms of 2,379 ms of kernels. | [V1] `results/e12_gpu_a30.md`, `results/e12_s7_local.json` |
| F17 | The work is out of proportion to the output. HI-Small `v1_default` has 1,125 tcyc instances and 808 sg instances. Finding them costs 34.1 M range calls (tcyc) and 40.1 M range calls plus 15.8 M pair probes (sg). | [M3] operation-counting replica of the generated loop nests, which reproduces E10's instance counts and E5/E12's heavy-trigger counts exactly |
| F18 | Self-loops are about 11.6 % of HI-Small rows (591,212 under `blz prepare`'s (bank, account) key, `src/graph/prepare.cpp:134`), about 11.6 % of LI-Small, 8.0 % of HI-Medium and 39 rows of TransXion. The non-HI-Small figures are a raw `awk` survey; the prepare invariants of §6.1 use counts under the exact key. | [M3] |
| F19 | The IBM datasets have one-minute timestamps. Every row of HI-Small, LI-Small and HI-Medium shares its timestamp with another row (15,018 distinct timestamps in HI-Small). TransXion has one-second timestamps; 12.2 % of its rows share one. | [M3] |
| F20 | New datasets are in `dataset/`. LI-Small: 6,924,049 rows (Table 1 says 6,924,055 edges), 3,565 positives. HI-Medium: 31,898,238 rows (Table 1: 31,898,238), 35,230 positives. TransXion: `tx.csv` 3,029,170 rows over 2025, 47,526 accounts, 4,641 positives, 4 payment formats, 97 % CNY, plus `person.csv` (46,399) and `merchant.csv` (1,329) keyed by `bank_account_number`. | [M3] |
| F21 | v1 and v2 copy GFP behaviour that is not common sense (§3.1). The largest are file-order tie handling, per-pattern window bounds and self-loops in SG. | [M3] code sweep, Appendix A, V2 Appendix A′ |
| F22 | Four verification tools were prototyped on the same two targets before this spec was written (§4.2). | [M3] |

---

## 2. Goals, scope, acceptance

### 2.1 Goals

- **G12. Clean semantics.** A new semantic profile family, `clean`, that drops every GFP quirk in
  favour of the common-sense rule (§3). The clean profile becomes the default.
- **G13. Formal verification where it pays.** Verify the algorithms and the compiler's output where
  a bug would silently change features and tests rarely reach the case (§4). Not every module.
- **G14. Hillclimb mining speed** with new algorithms, each one verified equal to the reference
  semantics (§5).
- **G15. New datasets.** LI-Small, HI-Medium and TransXion load, mine and train (§6). HI-Medium is
  the hillclimb's target workload.

### 2.2 Out of scope

- **Streaming replay (V2 S8) is postponed.** v3 is offline mining only. The clean semantics are
  chosen so that a later replay can emit a timestamp's rows once that timestamp closes (§3.2 R3).
- FraudGT; LI-Large, HI-Large and the other Large and Medium sets; multi-GPU; GNN classifiers.
- Reopening DG-2 or rescoring the HI-Small test split.
- Unbounded verification of `blzc` itself. Section 4.3 says why.

### 2.3 Acceptance criteria

| ID | Criterion |
|---|---|
| AC-V3-0 | **No silent change to legacy outputs.** Retired with the legacy semantics (§3.4, D-105, D-108). `v1_default` gave the AC-V2-0 hashes and `v1_parity` the parity hashes of `results/ac1_cpu_p11_run.log` (fan_in 231040277472725923, fan_out 6330076044337963426, deg_in 6366489652548864147, deg_out 10227089942834718195, sg 2140027548842065401, tcyc 3161311333401399936). Those hashes stand in `results/`; the legacy profiles, their pattern specs and the legacy oracle were last runnable at `3f7b780`. |
| AC-V3-1 | **Clean semantics.** The clean reference (§3.2) exists as an oracle written straight from the rules. The oracle, the CPU backend and the CUDA backend give bit-identical clean rows on HI-Small, LI-Small, TransXion and 10,000 fuzz graphs, including a sparse-time fuzz setting (§4.4). HI-Medium matches between the oracle and the CPU backend, mined in trigger ranges. The metamorphic suite includes tie-permutation invariance (§3.2 R3). |
| AC-V3-2 | **Quirk ledger.** Every row of §3.1 is resolved: implemented, kept with a reason, or moved to `tools/gfp` (deleted at D-108; the rows moved there live in history at `3f7b780`). E16 reports each change's effect on instance counts, active rows and validation F1. |
| AC-V3-3 | **Verification stack.** The tools of §4.3 are pinned and run by one command each. Two kinds of planted break are recorded separately: **proof mutations** (a wrong lemma or model, which the proof checker must reject) and **code mutations** (a one-line change to the compiled C++, which L2 or L3 must catch; an unchanged proof cannot see these). Each project-local verify skill (§4.5) was run once on a mutation of the artifact it checks and caught it: a proof mutation for the proof skill, a code mutation in the real C++ for the code skill. Every target in §4.1 has a passing check, its stated bound or scope, evidence that the check exercised the path it covers (§4.4), and a coverage record. |
| AC-V3-4 | **Hillclimb.** §5's stop predicate is met, or the run stopped under §5.6 with the remaining ideas listed. Every kept change has its §4.4 evidence. `decision.tsv` lists every attempt, kept or reverted. |
| AC-V3-5 | **Datasets.** Each new dataset passes its `blz prepare` invariants and has E17 rows (mining time, peak RSS) and E18 rows (validation F1; test F1 once, after the freeze, §6.4). |

### 2.4 Tiers

- **v3 core** = P12–P17 (§7). v3 is done when AC-V3-0 … AC-V3-5 hold.
- Anything else an agent wants to add is a stretch item that needs the user's approval first.

### 2.5 Working rules

The v2 rules stand (V2 §2.5), with these changes and additions:

- **No tuning on test, per dataset.** Each new dataset gets its own validation split. Its test split
  is scored once, after a committed freeze (§6.4). The HI-Small test split stays spent.
- **Bit-exact backends; same-machine ratios only.**
- **Shared desktop.** Check `ps --sort=-pcpu` and `free -g` before a timing run and wait for an
  idle window. Never stop the user's jobs. Log foreign load during the run. Keep peak RSS under
  about 3 GB per process on `local` unless the preflight shows more is free.
- **A30.** A campaign runs whenever a phase needs one, with the user's approval (D-59).
- **Preflight before anything large** (V2 §2.5). HI-Medium always preflights.
- **Report the gap, then move on.** When a number disagrees with the paper or with an estimate in
  this spec, record it and continue.

---

## 3. Clean semantics

### 3.1 Quirk ledger

Each row is a behaviour that v1 or v2 copied from GFP (or kept for GFP's sake) and the clean rule
that replaces it. "Where" points at the code as of `1b5123d`.

| # | GFP / v2 behaviour | Where | Clean rule | Decision (clean rule replaces the quirk, or keep the current behaviour) |
|---|---|---|---|---|
| Q1 | **Self-loops in SG.** An endpoint joins the intermediate set through its own self-loop: s ∈ I via s→s in the gather role (A10), w ∈ I via w→w in the scatter role (A30). The exclusion depends on the role. | `patterns/sg_gather.yaml:22`, `sg_scatter.yaml:22`, `src/oracle/oracle.cpp:81-91`, `src/runtime/batch.cpp:186-191` | Self-loops take no part in any pattern (R1). | Clean rule (the user's example). |
| Q2 | **Self-loops elsewhere, inconsistently.** Fan and degree drop them (A14); vertex statistics count them on both sides (A43); self-loop triggers emit nothing for patterns (A13) but get vstats rows; in batch mode self-loop triggers do search SG (A41). | every `skip_if: "U == V"` and `Y != U` filter in `patterns/*.yaml`; `src/runtime/vstats.hpp:65-93`; `src/oracle/batch_oracle.cpp:57` | One rule (R1): the mining graph has no self-loops. | Clean rule. |
| Q3 | **Window bounds differ by pattern.** Open `t' > t − δ` for fan, degree, gs and the S4 set ops; closed `t' ≥ t − δ` for sg, tcyc, lcyc and tchain (A2, A3, A7, A20). The rule is written twice. | `src/runtime/features.hpp:32-34`; each spec's `window.lower`, lowered at `src/ir/lower.cpp:531-550`; `batch.cpp:68` | One half-open window `(t − δ, t]` for every pattern (R2). | Clean rule. |
| Q4 | **Stream visibility.** A trigger sees edges with eid ≤ e, so same-timestamp rows depend on file order (A4, A15). Every IBM row shares its minute (F19). | `oracle.cpp:34-36`, `features.hpp:36-39`, `src/ir/plan.cpp:63-70`; the order is D-4's stable sort | Timestamp visibility: a trigger sees every edge with ts ≤ t (R3). | Clean rule, confirmed by the user on 2026-11-22. |
| Q5 | **Strict time order in chains.** tcyc and tchain need t_1 < t_2 < … < t, so a cycle or chain with two hops in the same minute is lost (A19). | `patterns/tcyc.yaml`, `tchain.yaml`; `oracle.cpp:173-175, 270-271` | Non-decreasing order, t_1 ≤ … ≤ t (R4). | Clean rule, confirmed by the user on 2026-11-22. |
| Q6 | **lcyc ties.** GFP decides a tie edge by its node insertion rank (A49); `blz` drops every tie edge instead (D-38). | `patterns/lcyc.yaml:20-52` (`break_if: "*.t >= t"`), `oracle.cpp:200-210` | Every visible window edge counts, ties included (R5). | Clean rule. |
| Q7 | **Unordered SG.** An SG instance has no order inside the window (A6), so the scatter role counts money forwarded before it was received. | `sg_gather.yaml`, `sg_scatter.yaml`, `oracle.cpp:66-92` | Both variants, as two blocks: `sg` stays unordered (R6a) and `sg_ord` adds the order, each intermediate receiving from s no later than it sends to w (R6b). | Both kept, the user's choice on 2026-11-22. |
| Q8 | **Scalar counts as one-hot histograms.** Fan, degree, fan_total, fan_oneway_out and gs emit one instance per trigger into bins, so a block of 12 columns carries one number, and counts 0 and 1 give the same all-zero row (A1, min size 2). | `emit: {size: n}` in those specs; `oracle.cpp:63, 336-339` | A count block emits the count as one integer column (R7). | Clean rule. |
| Q9 | **Vertex statistics' window.** v2 copies GFP's window: the node's edges with ts ≥ ts[e − 1] − W, anchored at the previous edge, where W is GFP's time_window, the largest *pattern* window (A43). (GFP's running-sum drift after eviction, A45, was never copied: v2 already computes each window exactly, D-37.) | `src/runtime/vstats.hpp:7-11, 96-98`; `blz vstats --window` | The node's visible edges in `(t − W_vs, t]` with the block's own W_vs, computed exactly (R8). | Clean rule. |
| Q10 | **Vertex statistics' guards and time base.** A variance below 10⁻⁵·mean² is reported as 0 with its skew and kurtosis (A44). Time statistics use absolute timestamps (plus D-12's +1 in parity runs only), so with mean ts near 7.6·10⁵ s the guard zeroes ts variance on any side that spans under about 40 minutes, and the threshold grows with stream time. | `vstats.hpp:35-37, 54, 70, 78` | Time statistics are over ages t − ts'. No threshold guard; the only zeroing is R8's rule for equal values and a computed m2 of 0. | Clean rule. |
| Q11 | **GFP batch mode and `credit: participants`.** Rows depend on batch boundaries (A28, A34–A42, D-36), with `k_max: 33` to match GFP's uncapped cycles. | `src/runtime/batch.*`, `src/oracle/batch_oracle.cpp`, `src/runtime/profile.*` (batch fields), `configs/profiles/{dg2_g1,batch_b4,batch_b32}.yaml` | Not part of clean. Out of the default build and the clean path: deleted, or isolated behind legacy tooling (§3.4, P12). | Clean rule. Done in P12: deleted (D-55). |
| Q12 | **GFP harness leaks into the runtime.** `VstatsParams::ts_offset` and `blz vstats --ts-offset` (D-12's +1), `blz fuzz --vstats` hard-coding 1.0, the fuzz generator aimed at GFP's variance guard, batch-only fuzz and coverage plumbing. | `vstats.hpp:32`, `src/apps/blz.cpp:549, 605, 707-768, 1607-1692, 1788-1799`, `src/runtime/fuzz_gen.hpp:20-23` | GFP-only workarounds live in `tools/gfp` or are deleted with their feature. | Clean rule. Done in P12 (D-55, D-56). `fuzz_amounts` is kept, with its reason in D-56. |
| Q13 | **Input range fixed to HI-Small.** Epoch 2022-09-01 and `kMaxTimestamp = 1,527,480` are hard-coded. | `src/io/csv.cpp:18, 46`, `src/io/csv.hpp:29` | A dataset descriptor gives the schema; the epoch is the first row's day; the range is checked against int32 (§6.1). | Clean rule. |
| Q14 | **GFP's bin rule** (first bin with S ≤ b_i, A38). | `tools/gfp/gfp_common.py:27-41` | Harness only. `blz` keeps `[b_i, b_{i+1})`. | Keep as is. |
| Q15 | **Trigger credit re-reports unchanged instances.** A parallel or repeated trigger re-emits the same SG pair or cycle (A5, A8). | `oracle.cpp:87-91, 178-181` | Kept: a row counts the instances its edge completes, and a parallel edge completes them again. | Keep (R9). |
| Q16 | **Min size 2.** | `features.hpp:75-79`, `include/blz/registry.hpp:26`, `lower.cpp:565` | Kept for histogram blocks: an SG with one intermediate is not a scatter-gather, and a cycle has two or more edges. Count blocks (R7) have no minimum. | Keep for histograms. |
| Q17 | **Windows and `k_max` copied from GFP's setup** (D-8; `dg2_wb` uses GFP's library defaults, F7). | `configs/profiles/*.yaml` | Parameters, not semantics. The clean profiles take their windows from the data (§3.3). | Re-choose on validation. |

The ledger is a starting point. An agent who finds another quirk adds a row, with its effect
measured in E16.

### 3.2 The clean rules (normative)

These rules define every profile of the `clean` family. The clean oracle implements them literally,
with no optimisation, and is the reference for every check in §4.

- **R1. The mining graph has no self-loops.** An edge u→u is not inserted into any mining index and
  is never a hop, a neighbour, a witness or a vertex-statistics value. A self-loop trigger's pattern
  rows are all zero. Its vertex-statistics row is computed like any other trigger's, over u's
  non-loop edges. Its raw attributes stay classifier inputs.
- **R2. One window.** Pattern P with span δ_P sees `W_P(e) = { e' ∈ Vis(e) : t − δ_P < t' ≤ t }` for
  trigger e at time t. This holds for every pattern and every vertex-statistics block.
- **R3. Timestamp visibility.** `Vis(e) = { e' : t' ≤ t }`. Consequences, each a metamorphic test:
  (a) permuting the rows within one timestamp changes no feature row (a row moves with its edge);
  (b) two edges with the same (u, v, t) have the same pattern rows; (c) a replay can emit a
  timestamp's rows once the next timestamp arrives.
- **R4. Non-decreasing order.** Where a pattern orders its hops (tcyc, tchain, ordered sg), the
  order is `≤`, and the trigger is a latest edge of its instance. For tcyc, the node sequence
  `(c_0 = v, …, c_{k−1} = u)` of distinct nodes counts when there are window edges
  `c_{i−1} → c_i` at times `t − δ < t_1 ≤ t_2 ≤ … ≤ t_{k−1} ≤ t`. The earliest-witness rule holds
  with "earliest at or after the previous hop" (§4.2, proved for the strict version and to be
  re-proved for this one).
- **R5. lcyc.** The simple node cycles through the trigger edge, of length 2 to L, whose other
  edges are all in the window, in any time order. Ties count.
- **R6. Scatter-gather, two blocks.** An instance is a pair (s, w), s ≠ w, sized by its set of
  intermediates I(s, w), and reported when |I(s, w)| ≥ 2.
  - **R6a. `sg`, unordered.** `I(s, w) = (N_out(s) ∩ N_in(w)) \ {s, w}` over the window. With R1
    the two endpoints are excluded the same way in both roles, which removes Q1's role-dependent
    exclusion. Both of v1's roles report (§4.5): a trigger x → w reports (s, w) for each source
    s ∈ N_in(x) \ {x, w} (gather), and a trigger s → x reports (s, w) for each sink
    w ∈ N_out(x) \ {s, x} (scatter). The two roles never yield the same pair for one trigger, so
    the block is their sum, as in v1.
  - **R6b. `sg_ord`, ordered.** `I(s, w) = { y ∉ {s, w} : ∃ s→y at t_1, y→w at t_2 in the window,
    t_1 ≤ t_2 }`. A trigger e = (x → w) reports, for each source s with an edge s→x in the window,
    the instance (s, w) (x is always in I, through s→x and the trigger). Only gather edges report:
    under R4 a scatter edge s→y at t whose y→w is also at t has that gather edge as a co-latest
    edge, which reports it. This is V2's `sg_ordered` (D-27, D-28) under R2–R4.
  - Every R6b instance's I is a subset of its R6a I, so `sg_ord` never exceeds what `sg`'s gather
    role reports for the same trigger. Both blocks share their scans, so a backend MAY compute
    them in one pass.
- **R7. Count blocks.** These emit their count as one `uint32` column, 0 included, for every
  trigger (a self-loop trigger gets 0, R1). Each definition is the v1 or v2 one with R1–R3 applied:
  - fan_in = |N_in(v)|, fan_out = |N_out(u)| (distinct neighbours, the trigger's included; §4.3);
  - deg_in, deg_out = the window edges into v, out of u, parallel edges and the trigger included
    (§4.4);
  - fan_total = |N_in(v) ∪ N_out(v)|, fan_oneway_out = |N_out(u) \ N_in(u)| (V2 S4);
  - gs (V2 S5, D-42) for a trigger x → w: A = the distinct sources s ∉ {x, w} with s → x in the
    window and ts ≤ t (ties included, R4; v2 used ts < t); B = fan_out's set for the trigger;
    gs = min(|A|, |B|).
  Bins remain a profile option for anyone who wants a histogram of a count; the clean default emits
  counts.
- **R8. Vertex statistics.** For each of the four sides (u's out- and in-edges, v's out- and
  in-edges, D-57) in `W(e)` and each value
  column (Amount Received, as V2's F1 used, and the age t − ts' in seconds): fan, degree,
  ratio = degree / fan, and the sum, mean, population variance, skew = m3 / m2^1.5 and kurtosis =
  m4 / m2² (not excess) of the values. Outputs are float64.
  - **Order independence.** The values of a side are accumulated in ascending order of
    (value, ts), never in eid order, and in two passes (mean = sum / n, then central moments). Rows
    are then a function of the side's multiset of (value, ts) pairs, so R3's tie-permutation test
    holds bit for bit.
  - **One arithmetic.** The oracle, the CPU backend and the CUDA backend run the same sequence of
    IEEE-754 float64 operations in that order: round to nearest, no FMA contraction, no fast-math
    (CUDA builds this code with `-fmad=false`).
  - **Small sides.** n = 0: every column 0. n = 1: sum = mean = the value, variance = skew =
    kurtosis = 0, fan = degree = 1, ratio = 1. When every value of the side is equal (min = max,
    tested on the values, not on the computed variance, which rounding can leave positive),
    variance = skew = kurtosis = 0. Otherwise the variance is the computed m2, even when rounding
    makes it 0 (distinct values such as 10⁻²⁰⁰ and 2·10⁻²⁰⁰); whenever a computed denominator is
    0 (m2 is 0, or a positive m2 whose m2·√m2 or m2² underflows, D-58), skew and kurtosis are 0,
    never 0/0. No other guard.
- **R9. Credit.** A row holds the instances its trigger edge completes (D-5). Which edges complete
  an instance is part of each pattern's definition: every trigger for count blocks (R7); the
  trigger as a latest edge for tcyc and tchain (R4); the trigger as one of the cycle's edges for
  lcyc (R5); both roles for `sg` (R6a); gather edges only for `sg_ord` (R6b), so a scatter edge
  never reports an ordered instance even when it is a latest edge.
- **R10. Sizes and saturation.** Each histogram block's size is defined per pattern: SG = |I|
  (distinct intermediates); tcyc and lcyc = the number of cycle edges (= nodes); tchain = the
  number of chain edges (V2 S5, D-42: a simple node path ending in the trigger, each hop no later
  than the next under R4, one instance per node sequence, lengths 2 to `k_max`). Counts saturate at
  `UINT32_MAX` with a global saturation counter, as in v1.
- **R11. Work limits are resource guards.** In clean profiles, a per-trigger work limit (V2 D-39)
  is not semantics: reaching it aborts the run with an error and no rows. A pruning change may let
  a run complete that used to abort, but must never change a completed row. A case that hits a
  **work limit** on any side is **inconclusive**: it never counts toward a parity gate, a coverage
  claim or a mutant kill. (A certificate rejection, §4.4 V-cert, is different: it is the expected
  failure that kills a mutant.) Each gate states its case count and meets it with cases that every
  compared implementation completed on the same inputs; for AC-V3-1, fuzz graphs completed by the
  oracle, the CPU backend and the CUDA backend.

### 3.3 Clean profiles

- **`clean_default`.** R1–R11, the v1 windows (fan and degree 24 h, sg and sg_ord 6 h, tcyc 24 h),
  `k_max` 10, v1's histogram bins for sg, sg_ord and tcyc. The regression and hillclimb anchor.
- **`clean_wc`.** The same with W-C windows (V2 D-25: p90 of the fit split's complete attempt spans
  per pattern group, rounded up to the hour, capped at 20 days), computed per IBM dataset from its
  `Patterns.txt` join (V2 §3.5; P15 runs the joins for LI-Small and HI-Medium). A pattern group with
  no complete fit attempt keeps `clean_default`'s window for that group. TransXion has no attempt
  file, so it uses HI-Small's W-C windows, labelled as borrowed. This is the long-window workload of
  the hillclimb and the classifier's first candidate.
- An agent MAY add profiles. Each gets a content-derived id (V2 D-23).

### 3.4 Legacy profiles and what is deleted

- **Subtract first (P12):** GFP batch mode (Q11) and the GFP plumbing in the runtime (Q12) leave the
  default build and the clean path: deleted, or isolated behind legacy tooling where a parity
  helper still needs them, with every caller migrated or retired. The S1 results and E8's verdict
  stand in `results/`. If batch mode is deleted, the frozen DG-2 recipe can no longer be recomputed
  in C++; that is acceptable (DG-2 is closed, the test split is spent).
- **Retired, not frozen (D-105, D-108):** `v1_default`, `v1_parity` and the other non-batch v2
  profiles kept AC-V3-0's hashes and the GFP parity tooling working through P16, on the v2
  generated code and the legacy oracle. After P16 they were deleted with that oracle, the legacy
  pattern specs, V2 D-43's reachability pruning, `tools/gfp` and the bench scripts that ran only
  legacy profiles; the hybrid went in the same task (D-106). Their recorded results and
  `tests/golden/*.json` stay, and the code was last runnable at `3f7b780`. Every profile and every
  pattern spec is now `family: clean` (blzc rejects any other), and the generated code has
  timestamp visibility only.
- **Gate G-LEGACY (end of P16):** if keeping the legacy semantics costs complexity in the code that
  the hillclimb touches, propose retiring them (keeping the recorded hashes and golden files) and
  ask the user. Decided on 2026-11-29: retired (D-105).

### 3.5 Choices the user should confirm

Q4 (timestamp visibility), Q5 (non-decreasing order) and Q7 (SG order) change what a feature
means, not only how it is computed. On 2026-11-22 the user confirmed Q4 and Q5, and chose to keep
both SG variants for Q7 (R6a and R6b). E16 still measures each change separately on validation.

### 3.6 E16: what the clean semantics change

On HI-Small's fit and validation rows (§6.3), and on TransXion's once P15 loads it: each quirk that
changes values (Q1–Q10), turned on one at a time over the legacy profile that has the affected
block (`v1_default` for the six v1 blocks, `lcyc_f2` for Q6, a vertex-statistics profile with
V2 F1's windows for Q9 and Q10), and then all together in `clean_e16`, which is `clean_default`
plus lcyc and that vertex-statistics block, so every ablated block is present. Its legacy
comparison is `v1_e16`: `v1_default` plus `lcyc_f2`'s lcyc block and the same vertex-statistics
block under legacy semantics, with the same windows. Per block: instances,
active rows and the share of positive rows that are active; then validation F1 with the v2
classifier settings (V2 R0's XGBoost parameters). Harness-only and upstream-only rows (Q12, Q14,
and GFP facts such as A29 and A33 that `blz` never copied) are marked not applicable. Output:
`results/e16_clean.{json,md}`. E16 informs §3.5 only. Its legacy profiles were retired at D-108:
its results stand, and its legacy runs were last runnable at `3f7b780`.

---

## 4. Formal verification

### 4.1 What deserves verification

The rule from `/create-formal-verification-skill`: verify a promise the code makes where a break
silently harms users and tests rarely reach the case that breaks it.

| Target | Promise | Why tests are not enough |
|---|---|---|
| T1 | The generated `<pattern>_trigger` of every spec in `patterns/`, as compiled, equals the clean oracle (the legacy specs and their oracle were deleted at D-108) on every graph within a stated bound, and on sampled larger graphs (translation validation of `blzc`'s output; the unbounded part is T3's). | Fuzz graphs are small, dense and random. Boundary cases (an edge exactly at t − δ, ties, parallel edges, a binding excluded by two filters) are rare in them. |
| T2 | Every optimised path equals the unoptimised one: the sweep lowering (V2 D-29), scan fusion (D-46), packing (D-45), and every hillclimb algorithm (§5.3). | A speedup that drops one row in a million is invisible to a hash on one dataset until it changes a classifier. |
| T3 | The algorithmic lemmas the generated code and the optimisations rely on: the earliest-witness rule (§4.6, R4) and its latest-witness mirror (`pair_latest`), the slab lemmas of §5.3, interval-sum and wedge identities (V2 D-43's pruning, and its soundness proof, were deleted at D-105). | They must hold at every size; a bound is not enough. |
| T4 | Index primitives' contracts: `range`, `distinct_first` (`prev_same`), `pair_exists`, and the index builder that establishes them. | Every pattern's correctness proof assumes them. |
| T5 | Runtime certificates for results computed by unverified code (e.g. SCC labels, §5.3 H1). | A certificate checked on every run is cheaper than a proof of the producer. |

Not verified, on purpose: CSV parsing and `blz prepare` (asserted invariants), the classifier and
XGBoost glue, the CLI, reports, the Python tools and the GFP harness, CUDA scheduling and OpenMP
drivers (covered by the bit-exact differential checks), and `blzc`'s front end and planner as
programs (their output is validated per spec instead, T1).

### 4.2 Tool evaluation

Each tool was prototyped on the same two targets on 2026-11-22: **T-code**, the real generated
`sg_gather_trigger` (`tests/snapshots/sg_gather.hpp` with the real `include/blz/primitives.hpp`)
against §4.5's gather role, and **T-algo**, §4.6's earliest-witness rule. Each prototype had to
catch planted mutations. The prototypes are throwaway, kept outside the repository (Appendix E).

| | Lean 4 (core) | Dafny | CBMC | Property-based testing |
|---|---|---|---|---|
| Version, install | 4.36.0 via elan; 608 MB download, 3.1 GB on disk, 27 s, no Mathlib | 4.11.0; 65 MB self-contained zip (bundled .NET and Z3), 4 s | CBMC 6.11.0, 73 MB .deb unpacked without dpkg, 212 MB, 4 s; ESBMC 8.7.0 also tried (302 MB, static binary) | RapidCheck at commit `2c3c4365` (untagged; pin the SHA); 2 MB source, builds in 7 s, runs inside Catch2 v3 |
| Reads the real C++ | No | No (C++ backend emits code, it does not read it) | CBMC: not as shipped. It needed 5 mechanical lowerings of the real headers, one on the emitter's `const TCsrView& L = c ? a : b` idiom that every intersection uses. ESBMC parses everything unchanged | Yes: calls the real templated trigger functions over the real `GraphIndex` |
| T-algo | Proved for all sizes (143 lines). Also proved: V2 D-43 pruning soundness against a 3-fact search contract, a hand model of `sg_gather_trigger` equal to §4.5, wedge-counting SG and a sliding-window degree sweep (about 470 lines in all) | Proved both directions over T-CSR-shaped arrays (130 lines); a machine-typed copy also proves no int32/uint32/int64 overflow | Bounded, value-symbolic, fast when "exists" is a nondeterministic choice: 9 hops in 0.9 s, 32 hops in 244 s, ts up to 2·10⁹ | Sampled, not proved: 200,000 random hop lists against exhaustive search |
| T-code | Hand model only; links to the C++ by human comparison and goes stale when `blzc` changes | Hand model only (121 lines), same limit | Every graph with ≤ 5 edges (n = 4, ts < 4, both visibilities, every trigger): pass, 7,528 CPU s at m = 5, about 2 CPU days extrapolated for m = 6. ESBMC ran out of memory under 2 GB at m = 3. **Plain enumeration in compiled C++ of the unmodified code covers the same m = 5 domain (58.7 M graphs, 2.94 G trigger checks) in 133 s on one thread** | Real code against a 30-line naive §4.5 reference, both visibilities; plus a reference-free check of optimised against `blzc --disable` builds |
| Check time | 1.1 s clean build of all proofs | 4–9 s per file | T-code m = 4: 278 CPU s; the SAT solver is the whole cost (symex 0.9 s, solving 291 s) | about 50 µs a case; 10,000 cases in 0.4–0.8 s per property |
| Mutants caught | 13/13 (4 at a brittle proof step, not at the false claim) | 12/12, with line-level errors | 7/7 on T-code at m = 4, 3/3 on T-algo in under 0.2 s; its built-in bounds, overflow and conversion checks caught a planted underflow and an off-by-one read; no false alarms | 12/13, each in a median of 27–65 cases, shrunk to 3–5 edges (18 for a sort-stability bug). Missed a length-10-cycle bug in 200,000 cases until hop and δ ranges were widened together. The existing `fuzz_diff` runs found all 13, but as 156–278-edge seed graphs with no shrinking; its AC1 run missed the timestamp-visibility mutant and the timestamp share missed an eid-tie mutant; the metamorphic suite caught 4 |
| Friction | Proofs follow the model's syntax; toolchain deprecations need small repairs | First draft hit Z3's 30 s timeout until restructured; batch mode timed out on one mutant | C++ front end gaps (no C++17 nested namespaces, no `using` aliases, crashes on conditional references); a wrong `malloc` declaration gave 241 bogus failures; `--unwindset` cannot name loops in member functions; cannot read CUDA or check OpenMP | Generator ranges must be derived from the spec constants (K_MAX, bins) or whole bug classes go unseen; needs `OMP_NUM_THREADS=1` per case |

### 4.3 The chosen stack

The prototypes agree on the shape: no single tool both reads the shipped C++ and proves claims for
every size. The stack therefore has one tool per job, and each layer covers the gap of the one
above it.

| Layer | Tool | Job | Why this tool |
|---|---|---|---|
| L1 proof | **Lean 4, core only, pinned toolchain** | V-proof for T3: every algorithmic lemma, for all sizes, against a Lean model of §3.2's rules. Each lemma states the contracts it assumes of the code (as the prototype's 3-fact search contract did for V2 D-43). | Proved every prototype target plus two new algorithms in about 470 lines; 1.1 s to check; kernel-checked, so no solver timeouts. Dafny did the same algorithm work equally well but hit Z3 timeouts, and a second proof language would double the upkeep. |
| L2 bounded code check | **Exhaustive enumeration in compiled C++** | V-code for T1, T2, T4: the real, unmodified generated code (and every optimised path) against the clean oracle, or optimised against unoptimised, on **every** graph within a stated bound, every trigger, both visibilities where they exist. A second pass of the same harness under ASan and UBSan at a smaller bound gives the memory and overflow checks. | The CBMC prototype proved m ≤ 5 in 7,528 CPU s; enumeration covered the same domain in 133 s on one thread, on code CBMC could not read unmodified. The harness is ordinary C++ that every agent can read and extend. |
| L3 always-on | **RapidCheck** properties in `blz_unit_tests`, plus the existing `fuzz_diff` and metamorphic suites | V-diff beyond L2's bound: larger graphs, long cycles, every pattern through the registry, every `blzc --disable` variant against the full build (reference-free), CPU and CUDA. Fixed seeds in CI, random nightly, shrinking for every failure. | Found 12 of 13 planted bugs in 27–65 cases with 3–5-edge counterexamples; `fuzz_diff` found all 13 but as 156–278-edge graphs. Generator ranges must come from the spec constants (the missed length-10 bug). |
| L4 value lemmas | **CBMC**, plain C, optional | Lemmas over full-width integers that enumeration cannot reach: slab and window arithmetic at int32/int64 extremes, interval endpoints, saturation. | Bounded but value-symbolic: 32 hops with ts up to 2·10⁹ in minutes. Use only where L1's unbounded integers abstract away a machine-width question. |
| L5 runtime certificates | the code itself | V-cert (T5): checks that run on every mine and abort on failure. | Verifies a result from unverified code without verifying the code. |

**The exhaustive layer is the main code-level check.** Its domain is every edge list with up to
m edges over n nodes with timestamps in [0, T), every span up to T and every trigger. The prototype
reached m = 5, n = 4, T = 4 in 133 s on one thread. An agent SHOULD push the bound with symmetry
reduction (canonical node relabelling, compressed timestamps) and threads, but no exhaustive bound
reaches every case: at `k_max` = 10, ten-edge cycles alone give trillions of lists after
relabelling. So each pattern's check has two parts:
- an **exhaustive core** at a bound that stays within a few minutes, stated in the harness, and at
  least the smallest instance of the pattern (4 edges for SG, 2 for a 2-cycle) plus one edge;
- **targeted generators** (L3) for what the core cannot reach: maximum-length cycles and chains
  (`k_max` hops), the last histogram bin and saturation, arithmetic extremes (int32 timestamps
  near the limits, δ near the span), packing widths and chunk boundaries.
Each planted code mutation must be caught by one of the two, and the harness records which.

Not adopted:
- **Dafny.** It proved the algorithm targets as well as Lean did, and a machine-typed copy proved
  no overflow. But it cannot read C++, its C++ backend needs workarounds, and Z3 timeouts needed
  proof restructuring. Lean covers its proving role and L2/L4 its overflow role.
- **CBMC as the main code checker.** It needed five lowerings of the real headers, one on an idiom
  every intersection uses, and was about 60× slower than enumeration over the same domain.
  ESBMC parsed the code unchanged but ran out of memory at m = 3 under 2 GB.
- **Verifying `blzc` itself.** A Lean or Dafny model of the IR and the lowering would take weeks
  (the prototypes' estimate) and would still trust the C++ emitter text. Validating each
  generated output (L2, L3) checks what ships.

An agent MAY replace any layer's tool with evidence, recorded as a decision.

### 4.4 What "verified" means for a speed change

A change to how rows are computed (a new algorithm, lowering, layout or kernel) is verified when
all of these hold, each shown able to fail on a planted break:

1. **V-proof.** The algorithm's identity or soundness lemma is proved for all sizes, against the
   clean reference model, with the assumptions it makes on the code stated as contracts.
2. **V-code.** The real C++ of the new path, as compiled, is checked against the reference path
   on every input within a stated bound, and the contracts of V-proof are checked on the code.
3. **V-cert.** Where the algorithm consumes a result from code that V-proof and V-code do not
   cover (a graph labelling, a partition, a set of marks), either that producer is itself proved
   and checked like the algorithm, or a cheap certificate is checked on every run and failure
   aborts the run. A filter whose producer has neither MUST NOT land: a dropped mark silently
   zeroes a valid row.
4. **V-diff.** Bit-exact rows against the clean oracle on HI-Small, TransXion and 10,000 fuzz graphs
   per backend, including a **sparse-time fuzz setting** with δ well below the time span (so that
   slab and window boundaries are crossed and graphs hold several components), plus the
   metamorphic suite.
5. **V-mut.** A recorded list of planted code mutations, each caught by at least one of the
   above.
6. **Path hit.** Every executable check (L2, L3, V-diff) records evidence that the new path
   actually ran: counters of the triggers, bindings or lists it handled, nonzero in the check's
   runs. A proof (L1) has no runtime; its coverage record names the code each lemma describes, and
   the executable checks carry the path hits. A run can silently skip a path (a profile mines
   only the blocks it lists, so `clean_default` has no `lcyc`, and the `--disable` ablation builds
   are CPU only), so each check names the profile and build that enables the path, and CUDA-only
   paths are checked on a CUDA build. Clean test profiles enable every pattern in `patterns/`, as
   the registry's default profile (`clean_registry_profile`) does.

### 4.5 Project-local verify skills

P14 runs `/create-formal-verification-skill` once per verification area. The intended areas:

- **verify-algorithms**: the proof project of §4.3 (T3), one module per lemma, the mutant runner,
  and a coverage record mapping each lemma to the code it justifies.
- **verify-codegen**: the bounded code checks (T1, T2, T4), one harness per pattern and per
  optimisation, generated from the pattern list, not written by hand per pattern.

Each skill records the files and functions it covers and the commit at which the coverage was last
confirmed. An agent changing covered code reruns the check, and moves the sync commit only after
confirming the verification still describes the code. `/maintain-formal-verification-skill`
brings a skill back in line after changes that skipped it. An agent MAY merge, split or rename the
skills.

---

## 5. Hillclimb

### 5.1 Metric

- **Metric M.** Median wall time of mining every block of a clean profile on a dataset, from the
  loaded `.blzg` in memory to the delivery of every logical row to a **bounded host sink**: rows
  arrive in trigger-range chunks of a fixed size, are decoded to the row contract (one `uint32`
  per count column, the histogram bins, float64 vertex statistics), hashed, and dropped. Baseline
  and candidates use the same sink, contract and hashes. M includes every index, slab, label or
  auxiliary structure the algorithm builds, chunk assembly and decoding, and the certificate
  checks. It excludes CSV parsing, `blz prepare` and file writes, which are reported beside it.
  The sink's work may run concurrently with mining (D-117), and M ends when the last stream's
  tally is final. Lower is better.
- **Samples and noise.** Median of 5 runs on an idle machine; min and max are kept. A change is kept
  only when its median beats the incumbent's by more than the incumbent's min-to-max spread. A
  workload counts as regressed when its median exceeds its baseline's max by more than 5 %.
- **Each run prints** its error count, the triggers mined, the instances emitted, and the row hash
  per block, so a fast run that did less work is visible.

### 5.2 Workloads and target

| Workload | Role |
|---|---|
| HI-Medium, `clean_default`, CPU 12 threads on `local` | **Target.** The stop predicate is measured here. |
| HI-Medium, `clean_wc` | Long-window target (tcyc and sg dominate, F16). |
| HI-Small, both profiles | Development loop; fast to rerun. |
| TransXion, `clean_default` | A different shape: 47,526 accounts for 3.0 M edges (mean degree about 64, merchant hubs). Guards against tuning to the IBM generator. |
| 1650S, HI-Small, both profiles; HI-Medium in trigger-range chunks | Secondary backend and guard. |

The two HI-Medium CPU rows are the **primary** workloads; the others are **guards**. A workload a
backend cannot hold (memory) is recorded as a capacity limit, not a failure. The capacity
exclusions are frozen with the baseline: a candidate that cannot complete a workload the baseline
completed has regressed on it.

**Stop predicate.** All of:
1. M on both primary workloads is at least 4× lower than the clean baseline (P15's measurement of
   P13's implementation, which uses v2's algorithms);
2. every seeded hypothesis H1–H4 was attempted, or ruled out by a recorded measurement, so a lucky
   early win cannot end the run;
3. no guard workload regressed (§5.1);
4. every kept change is verified (§4.4).
The 1650S goal, 3× on HI-Small `clean_default`, is reported but does not gate. These targets come
from §5.3's inferred estimates; if the user names others, use theirs.

### 5.3 Seed hypotheses

Two independent surveys (Opus and Codex, 2026-11-22) ranked candidates from the measured timings
and, for the Opus survey, an operation-counting replica of the generated code. The list below merges
them. Counts are [M3] from that replica; gains are [I].

| # | Hypothesis | Mechanism | Evidence | Verification obligation |
|---|---|---|---|---|
| H1 | **Slab SCC filter** for tcyc and lcyc (CPU and CUDA). | Cut time into slabs of width δ. Graph k holds the edges with ts in [(k−1)δ, (k+1)δ), which contains every window of a trigger in slab k. Label graph k's strongly connected components. Skip a trigger whose endpoints are in different components, and a binding whose node is in a different component from u. | HI-Small: 2,387 / 67,639 / 221,352 of 4.49 M triggers survive at 24 h / 89 h / 20 d (99.95 %, 98.5 %, 95.1 % cut); HI-Medium 15,593 / 411,425 / 2,704,941 of 29.3 M. 0 rows differ from the unpruned DFS. 398 bindings left at 24 h on HI-Small. Inferred tcyc 10–30× on CPU. | V-proof: the slab contains the window (int64 floor division, negative t); a closed walk has one label when labels never increase along an edge; a filter every instance passes leaves the rows unchanged. V-cert: check label monotonicity on every slab edge each run (a split component fails, a merged one is still sound). V-code: slab index and eid ranges at boundaries. lcyc's work limit becomes a resource guard (R11), so a run that aborted unpruned may complete. |
| H2 | **Pair marks for SG.** | In each slab graph, count 2-paths s→y→w per s and keep the pairs with two or more distinct y; a trigger runs only when its edge is a leg of a kept pair, a binding only when its pair is kept. Cheaper fallback with a local proof: a gather trigger x → w runs only when w has at least two distinct in-neighbours other than w in the window, and a binding (s, w) only when s has at least two distinct out-neighbours other than s and w and w at least two distinct in-neighbours other than s and w (necessary for \|I\| ≥ 2). R6's ordered instances are a subset of unordered ones, so marks built without order stay complete. | HI-Small 6 h: 3,053 of 15.5 M bindings survive, 0 instances lost; the fallback filters keep 669 K. Risk: 2-paths grow faster than edges (476 M on HI-Medium against 21 M). | V-proof: an instance implies a mark. The mark builder has no cheap certificate, so under §4.4 V-cert it needs its own completeness proof (V-proof) and V-code check; if that is not done, use only the fallback filters, whose producers are the verified window primitives. |
| H3 | **Count blocks without per-trigger scans** (R7 makes them scalars). | Degree is a difference of two range ranks. Fan is an interval sum: each list entry counts for a contiguous range of triggers, so a difference array and one prefix sum give every count (CUDA); the CPU sweep (V2 D-29) already does this in order. | fan_out windows sum to 4.32 G entries at 24 h on HI-Small; 1650S fused fan and degree kernels 206 ms, inferred 15–30 ms. | V-proof: interval-sum identity with `prev_same`; prefix-sum identity. V-code: the interval endpoints against `count_distinct`. |
| H4 | **Compact output.** | Count blocks send one integer per row; histogram blocks send sparse rows (788 nonzero sg rows and 1,109 tcyc rows of 5.08 M on HI-Small). | A30 D2H is 33 % of T; host widening bounds packed D2H. | V-proof: encode/decode identity. V-code: boundary bins, saturation, row order, chunk offsets. |
| H5 | **Shared hop-bounded reachability labels** for tcyc (Codex's first). | Latest-departure labels to u per (u, time slab), reused across triggers. | Likely subsumed by H1 (398 bindings left at 24 h); try only if H1 leaves heavy residue at 20 d (939 K bindings). | V-proof by induction on hops (the shape of V2 D-43's proof). |
| H6 | **CPU two-phase emission** for count blocks. | Count in list order, write rows in eid order with streaming stores. | Inferred bound: one random row write per trigger. Profile first. | Permutation lemma; V-diff. |
| H7 | **Mining in trigger ranges** for HI-Medium. | Rows for a range of eids at a time, with the index resident. | HI-Medium rows are 8.55 GB at 67 dense columns; R7 brings `clean_default` to 33 columns (4 counts, sg 10, sg_ord 10, tcyc 9), about 4.2 GB. Needed for the 1650S's 4 GB. | Range-split identity (rows depend only on the trigger); V-diff. |

Subtract as you go: if H1 lands, V2 D-43's reachability pruning and V2 D-44's hybrid split may have
no measured job left (at 24 h all 2,876 heavy tcyc triggers fail H1's root test). Measure, and
delete them if so; that also removes their verification burden. H3 retires the CUDA light/heavy
split for count blocks. (Both were deleted after P16: D-105, D-106, D-108.)

Considered and not seeded, with the reason: row sharing for duplicate (u, v, t) triggers (2.0 % of
rows); 2SCENT, temporal Johnson, path bundling, meet-in-the-middle and hop-constrained search (after
H1 nothing is left to prune at 24 h; revisit at 20 d if H1 leaves enough); index compression,
bitsets, merge-path and warp-cooperative intersection (no measured bound after H1–H3). An agent MAY
revive any of them with a measurement.

### 5.4 After the algorithms

Once H1–H3 land, output rows bound every backend (inferred). R7 and H4 are the levers: fewer
columns and fewer bytes per row. A change to the row contract (what `blz mine` hands to the
classifier) is a decision, not a hillclimb step.

### 5.5 Loop

The pstack Hillclimb playbook, with this spec's rules:

1. P16 starts from the harness (§5.1) and the baseline M for every workload in §5.2, both frozen
   once in P15 after range mining is verified, and records a green regression gate (`ctest -L
   fast`, the AC-V3-1 differential checks, the verify skills).
2. One hypothesis per attempt, from §5.3 or a new one grounded in a profile or a counter. Order
   them by measured share of M.
3. Each attempt: implement, run its §4.4 verification, measure M, keep or revert in full. One commit
   per kept change on `main`. Log every attempt in `decision.tsv` (outside the tree): id,
   hypothesis, change, before, after, delta, verification, verdict, note.
4. Independent hypotheses MAY run in parallel worktrees. Timing runs never overlap each other or a
   build.

### 5.6 Stop

Stop when §5.2's predicate holds, or when the remaining ideas are marginal and each costs more than
it can save. Never relax the predicate to meet it. If stuck, report the profile and the ideas left.

---

## 6. Datasets

### 6.1 Loading

- A **dataset descriptor** (one small file per dataset) names the transaction file, its column
  mapping, its timestamp format, and optional node-attribute tables. `blz prepare` reads it instead
  of the hard-coded IBM layout (Q13).
- IBM files (HI-Small, LI-Small, HI-Medium): `YYYY/MM/DD HH:MM`, columns Timestamp, From Bank,
  Account, To Bank, Account, Amount Received, Receiving Currency, Amount Paid, Payment Currency,
  Payment Format, Is Laundering. Nodes are (bank, account) strings (D-2).
- TransXion `tx.csv`: `YYYY-MM-DD HH:MM:SS`, columns Timestamp, From Bank, From Account, To Bank,
  To Account, then the IBM order. `person.csv` and `merchant.csv` attach attributes to accounts by
  (`bank`, `bank_account_number`). Check that every account in `tx.csv` resolves, and report the
  ones that do not.
- The epoch is midnight of the first row's day; timestamps stay int32 seconds and `blz prepare`
  rejects a range that does not fit. The stable sort, dense ids and `.blzg` cache stay as in v1/v2
  unless an agent changes them.
- Invariants per dataset: row and node counts (Table 1 for the IBM sets; F20 records LI-Small's
  6-row difference from Table 1, reported, not chased), self-loops, distinct timestamps and
  positives. The gate uses counts under `blz prepare`'s exact (bank, account) key only: HI-Small's
  are the existing invariants (591,212 self-loops); for each new dataset P15 measures them once,
  checks them by an independent count over the CSV, and pins them. F18/F19's survey figures are
  estimates and are not gate values.

### 6.2 HI-Medium preflight

HI-Medium has 31.9 M rows.

- **Prepare runs in bounded memory.** Today's parser holds every raw column in memory, about
  4.24 GB on HI-Medium before sorting (`src/io/csv.cpp:68`). P15 makes `blz prepare` stream the CSV
  (for example two passes, or chunks with an external merge) under a stated memory cap, and
  measures its peak on HI-Small and LI-Small before running it on HI-Medium. A trigger sample
  cannot preflight this step.
- **Separate budgets.** The preflight estimates, and the run records, peak host RSS for each of:
  index construction (T-CSR, P-CSR including its distinct-pair metadata, not only the
  ≈ 0.47 GB edge-run floor), auxiliary structures (slabs, labels, marks), the row chunks in
  flight, and training; and peak device memory for the graph upload, scratch and output chunks on
  the 1650S. A step whose estimate exceeds what is free is aborted and recorded, never truncated.
- Expected sizes [I]: T-CSR both directions without self-loops ≈ 0.94 GB; `clean_default` rows
  ≈ 4.2 GB in all, so rows are always delivered in chunks (§5.1), never held whole.
- Training runs from a batched `QuantileDMatrix`. If it does not fit on `local`, the preflight
  result goes to the user with the options (fewer negative rows for training only, a rented
  instance).

### 6.3 Splits

- **New datasets:** temporal 60/20/20, with V2 D-17's boundary rule at both cuts (the first eid at
  or after ⌊0.6·m⌋ that starts a new timestamp, and the same at ⌊0.8·m⌋), so no timestamp
  straddles a cut and R3 cannot let a validation row see a test edge of its own timestamp.
- **HI-Small keeps its legacy split** (fit < 3,047,216 ≤ validation < 4,062,676 ≤ test, V2 §3.3);
  its test rows stay spent. If eid 4,062,676 does not start a new timestamp, clean validation on
  HI-Small ends at the first eid of the timestamp that holds it, and those rows are scored nowhere.

### 6.4 Evaluation protocol

The new datasets' test splits are unspent. Per dataset:

1. Select the classifier recipe (feature profile among the clean ones, XGBoost settings) on that
   dataset's validation split only, with V2 D-19's rule, within a budget of 12 fits per dataset.
2. Commit the frozen recipe.
3. Score the test split once. Report F1 ×100, precision, recall and PR-AUC, next to the paper's
   Table 2 numbers where they exist.
4. No change after the test run.

TransXion MAY add its person and merchant attributes as raw classifier columns; mining ignores
them. With and without the attributes is a validation-only comparison inside step 1's budget; only
the frozen winner is scored on test.

---

## 7. Phases

Phases land on `main` in order. Each ends in a check. Within a phase the agent orders the work.

```
P12 subtract ──► P13 clean semantics ──► P14 verification stack ──► P16 hillclimb ──► P17 exit
                       │                                                ▲
                       └──────────────► P15 datasets ───────────────────┘
```

P14 and P15 are independent once P13 lands. P16 needs both.

### P12 — Subtract

- [x] Depends on: nothing.
- [x] Change: take GFP batch mode and `credit: participants` (Q11) and the GFP plumbing in the
      runtime (Q12) out of the default build and the clean code path: delete them, or isolate them
      behind legacy tooling if a GFP parity helper still needs them. Either way, migrate or retire
      each caller in the same change (for example `tools/gfp/vstats_vs_gfp.py` runs
      `blz fuzz --vstats`, and the coverage and DG-2 tools read batch recipes).
- [x] Result: the clean path and the default build have no batch mode and no GFP-only flags; every
      remaining GFP tool still runs or is recorded as retired.
- [x] Unit: `ctest -L fast` passes.
- [x] Live: `bench/ac1_cpu.sh` and, when built, `bench/ac1_cuda.sh` pass; AC-V3-0's hashes hold for
      `v1_default` and `v1_parity`.
- [x] Perf: none (no row computation changes).

**Outcome (2026-11-24): done.** Batch mode is deleted, not isolated (D-55). The vertex statistics
lose the GFP ts offset (D-56).
- The commits:
  - 0cd309d: batch mode, `credit: participants`, the GFP path of `blz coverage`, and their callers;
  - b047934: the ts offset;
  - 2df9a0c: the comments and one test that the deletions left behind;
  - 37a8f34: `bench/s5_report.py` reads E9's frozen eligibility from `results/e9_coverage.json`,
    since nothing writes `features/e9/` any more;
  - the exit checks' results, committed with this outcome.
- Retired, and last runnable at 9bdc1ee: `blz fuzz --batch`, `tools/gfp/fuzz_vs_gfp.py --batch`,
  `blz coverage --eligibility`, `tools/gfp/coverage_gfp.py`, `bench/e9.sh` with `bench/e9/`, the
  probes A34–A37 and A39–A42 with `tests/golden/gfp_batch_probes.json`, the HI-Small mode of
  `tools/gfp/vstats_vs_gfp.py`, and the profiles `batch_b4`, `batch_b32` and `dg2_g1`. Their
  results (S1, S2, E9) stay in `results/`.
- The checks:
  - `ctest -L fast` passes, 128 of 128 tests on `rel` (one CUDA-only test skipped) and 144 of
    144 on `rel-cuda`.
  - `bench/ac1_cpu.sh` and `bench/ac1_cuda.sh` pass (`results/ac1_cpu_p12_run.log`,
    `results/ac1_cuda_p12_run.log`). Every block's fnv1a equals P11's, so AC-V3-0 holds for
    `v1_default` and `v1_parity`.
  - The binaries of 9bdc1ee and of 2df9a0c were run on the same inputs, giving 122 outputs: the
    fuzz-diff summary and profile id of each of the 14 remaining profiles and feature configs on
    cpu and cuda, `blz fuzz`, `blz vstats`, `blz metamorphic`, `blz coverage` of `v1_default`, and
    `blz mine` manifests and rows. 119 outputs are identical. The other 3 are the intended
    changes: the ts columns of `blz fuzz --vstats`, whose means move by exactly 1, and the
    dropped `ts_offset` key in two `blz vstats` manifests.
  - The GFP tools still run (`results/p12_gfp_tools.json`). `probes.py` writes the remaining
    golden files byte for byte. `fuzz_vs_gfp.py` finds no mismatch on 2,000 graphs.
    `vstats_vs_gfp.py` at raw ts gives S2's counts exactly: 196,100 mismatched values, all on
    sides with evicted edges (A45).
- The review: sol-loop on gpt-6.2-sol took 2 rounds (max, then xhigh) and approved. Round 1 found
  that `bench/s5_report.py` still read `features/e9/`, fixed in 37a8f34. Its nit, that
  `fuzz_vs_gfp.py --report ""` no longer falls back to the default report, was declined because
  no caller passes an empty report.

### P13 — Clean semantics

- [x] Depends on: P12.
- [x] Change: the clean oracle (R1–R11, literal), the compiler and runtime support for the clean
      profiles (R1's loop-free index, R2's single window, R3's timestamp-only ranges, R4's order,
      R6's two sg blocks, R7's count blocks, R8's statistics), `clean_default` and `clean_wc`, and the
      new metamorphic relations (tie permutation, duplicate (u, v, t)).
- [x] Result: `blz mine --profile clean_default` runs on HI-Small on every backend.
- [x] Unit: oracle unit tests written from §3.2's rules, one per rule, each with a hand-checked
      graph; the metamorphic suite.
- [x] Live: AC-V3-1's HI-Small and fuzz parts (CPU, CUDA at the default thresholds, the
      sparse-time setting); E16's HI-Small part.
- [x] Perf: none gating; timings here are informal (the harness and baseline are frozen in P15).

**Outcome (2026-11-25): done.** `clean_wc` is `configs/profiles/clean_wc_hi_small.yaml`, with
HI-Small's W-C windows (V2 D-25). LI-Small's and HI-Medium's W-C profiles come with their
`Patterns.txt` joins in P15. `configs/profiles/clean_all.yaml` has every clean block plus R8's
statistics at 86,400 s, and the gates run on it. R8 has four sides (D-57). A computed denominator
of 0 gives skew and kurtosis 0 (D-58).
- The commits:
  - count blocks and the loop-free index: 9d4ca75, ae5c432, a2deb4f, f4e51e4, 216503f (the
    thirteen clean specs), f84b6c2 (`clean_default`, `clean_wc_hi_small`, `clean_all`), 1a8867c;
  - the clean oracle: 5ffb04d, dbf2b64 and 08f25d2 (its tests), 94af16b (D-58), fcb7b2a (the
    reference of clean profiles, with `blz mine --backend oracle --quirks`);
  - fuzz and metamorphic: d0c0e91 (metamorphic on the hybrid; a block at the work limit is
    inconclusive), 50c6b50 (tie permutation, duplicate (u, v, t)), 10021cb (the dense fuzz
    graphs pinned by a hash), 422af7e (the sparse-time setting);
  - the vertex statistics: d132baf, c69a84a, a916a1e, b5b80b5;
  - the review's fixes: 86c7776, 89523d2;
  - the gates and the A30 campaign: df0af58, f3c946b. bec68e8 lets `bench/p11_checks.py` read a
    sweep block's plan by value, so the clean profiles' `clean_<block>` patterns pass. E16:
    bfb6691, 55619aa;
  - the exit checks' results, committed with this outcome.
- The checks:
  - Unit: `tests/unit/test_clean_oracle.cpp` has one test case per rule (R1–R11, with R6a and
    R6b as two), each on a hand-checked graph. It also checks the legacy equivalence: with every quirk
    on, the clean oracle gives the legacy oracle's rows and `vstats_cpu`'s bits on fuzz graphs.
    `ctest -L fast` passes at HEAD: 168 tests on `rel` (one CUDA-only test skipped), 187 on
    `rel-cuda`.
  - AC-V3-0: `bench/ac1_cpu.sh` and `bench/ac1_cuda.sh` pass at HEAD
    (`results/ac1_{cpu,cuda}_p13_run.log`). Every block's fnv1a equals P12's.
  - HI-Small on the A30 (`results/p13_a30.json`): `clean_default`, `clean_wc_hi_small` and
    `clean_all` give the same `output_fnv1a` for every block on the oracle, cpu, cuda and hybrid.
    The vertex statistics are included.
  - Fuzz graphs on the A30 (`results/ac_v3_1_a30.json`, logs in `results/ac_v3_1_a30_logs.tgz`;
    `bench/ac_v3_1.sh`, `clean_all`, work limit 10⁶). The four gates are fuzz-diff of cpu and
    cuda against the oracle, dense and sparse. Every block, the vertex statistics included, has
    0 mismatching rows. Dense: 11,000 graphs; lcyc reached the work limit on 658, so 10,342
    completed (R11). Sparse: 10,000 graphs, none at the limit. cuda ran at its default heavy
    thresholds (0, 4, all).
  - Scope: the user stopped the campaign after these gates on 2026-11-25. The hybrid fuzz-diff
    and the metamorphic suite on every backend would have taken about 54 more hours on the A30.
    They ran only at smoke scale in U2b, with 0 mismatching rows:
    - hybrid fuzz-diff: 200 dense and 300 sparse graphs;
    - metamorphic, dense / sparse: oracle 200 / 1,000, cpu 300 / 1,000, cuda 100 / 500, hybrid
      50 / 200.
  - Run time (informal): fd_cpu_dense took 39 min on 16 vCPUs. fd_cuda_dense took 8.7 h, against
    the 5 h projected from the 1650S's smoke rate (1.65 s per graph); not investigated. Two
    likely parts: each 256-seed batch waits for its slowest oracle graph (one sampled batch's
    oracle phase took about 3 minutes, with the 16 threads about 30 % busy), and lcyc's few-warp
    searches leave most of the A30 idle (inferred).
  - E16's HI-Small part (`results/e16_clean.{json,md}`, `bench/e16.py`):
    - The setup: each quirk alone over `clean_e16` on the oracle, Q7 and Q8 as profile variants,
      and `v1_e16` as the legacy comparison. Each is fit on the fit rows with V2 R0's XGBoost
      settings and scored on validation, which ends at eid 4,062,463 (§6.3). No test row was
      scored.
    - Q2 (vertex statistics that keep self-loops) is the only quirk whose effect exceeds training
      noise. It adds +27.07 F1 points in the main fit and +10.26 to +13.57 in three resampled
      fits, against a clean F1 of 9.89. Reinvestment self-loops carry the signal: 481,056 of the
      569,769 self-loops in the fit and validation rows, none of them laundering.
    - Q4, Q8, Q9 and Q10 gain 5 to 12 points in the main fit but lose 0.06 to 7.62 points in the
      resamples. Q1, Q3, Q5, Q6 and Q7 leave the main fit's F1 unchanged.
    - The legacy check holds: `clean_e16_q8` with `--quirks all` gives `v1_e16`'s output on every
      block, the vertex statistics bit for bit.
- For §3.5 (the user's decision): whether a clean feature should keep the self-loop signal that
  Q2 shows. Nothing was changed.
- The review: sol-loop on gpt-6.2-sol (max, then xhigh) approved in round 3. Then Gemini 4 Neon
  (high) approved in round 1.
  - Round 1 found that a clean mine reaching the work limit could leave rows from earlier blocks.
    Fixed in 86c7776: lcyc runs first, and the sample's eids are written with the first block.
  - Round 1 also found `compiled_k_max` reading the clean patterns. Fixed in 89523d2.
  - Round 1's concern that work-limit stops could hide a mismatch was resolved without a change.
    Every implementation counts the same bindings, so a stop on one side only is itself a mismatch
    and fails the gate.
- Follow-ups, not fixed:
  - `CleanVstats` rejects a non-finite amount even on a self-loop, whose amount R1 keeps out of
    the values.
  - `blz bench --blocks vstats` drops the block without an error.
  - `CleanVstats::rows` trusts that sampled eids are below m; blz's trigger selection ensures it.
  - CUDA vstats issues a 0-byte copy on an empty graph.
  - `bench/a30.sh`'s wait loop runs in the local session. When the session ended mid-campaign,
    the instance kept billing with nothing waiting to stop it. A stand-in watcher downloaded the
    outputs and destroyed the instance. `jl run` has no stop-on-exit for detached runs, so the
    wait needs a way to re-attach to a running run.

### P14 — Verification stack

- [x] Depends on: P13 (the clean reference to verify against).
- [x] Change: pin the tools of §4.3; run `/create-formal-verification-skill` for each area of §4.5;
      re-prove R4's earliest-witness rule and its latest-witness mirror (`pair_latest`,
      V2 `witness: latest`) for the non-strict order; cover T1 for every pattern in `patterns/`, T2
      for the existing optimisations (sweep lowering, scan fusion, packing, reachability pruning:
      note that V2's planner applies pruning only to strict-order chains, so under R4 either extend
      and re-prove it or record it as legacy-only) and T4.
    - L1 (D-63): `verify/algorithms.sh`, Lean 4.36.0 pinned in verify/lean/lean-toolchain. It has
      24 main theorems, among them R4's earliest witness (`clean_tcyc_earliest_witness`) and its
      mirror (`clean_tchain_latest_witness`), each also in the legacy strict form. It also proves
      sg_ord's and gs's order tests, the distinct-first scan, the sweep lowering under both
      visibilities, and pruning for the strict order only (D-60). verify/lean/COVERAGE.md maps
      each theorem to the generated function and snapshot it describes, and each contract to its
      executable check.
    - L2 (D-61): `verify/codegen.sh`. `blz fuzz-diff --bound` checks every canonical graph of a
      bound, packed into disjoint unions, against the oracle. It covers every spec of `patterns/`
      (tests/profiles/l2_legacy_{stream,tsvis}.yaml, both visibilities) and of `patterns/clean/`
      (clean_all, with vstats), on CPU (both schedules, pruning both ways), CUDA (H = 0, 4, all;
      fuse and pack, the fused members at different windows), the hybrid, the `blzc --disable`
      build (rel-noopt) and ASan + UBSan (dev). `blz index-contracts` checks T4 and the `Search`
      contract that the pruning proofs assume.
    - L3 (D-62): RapidCheck pinned at commit 2c3c4365 in cmake/deps.cmake. tests/unit/test_l3.cpp
      has nine properties for what L2's bound cannot reach: K_MAX cycles and chains, R10
      saturation, packing at 2 and 4 bytes, int32 limits and batch position.
    - CBMC (L4) is not adopted in P14 (D-64).
- [x] Result: each verify skill runs with one command and reports pass with its bounds. The skills
      are `.claude/skills/verify-algorithms` (L1) and `.claude/skills/verify-codegen` (L2, L3, T4,
      V-mut), synced at 3a02e81.
- [x] Unit: each check fails on its planted breaks (V-mut) and passes on the real code. E20
      (results/e20_verification.{json,md}, 3a02e81) ran 79 checks and all passed. A check passes
      only when its report shows the comparisons ran: every block compared, the limit reached in
      the limit-1 runs, and the paths it asks for hit.
    - Proof mutants: 37 of 37 failed the build at their recorded declarations (mutant 37 was added
      after the Live run).
    - Code mutants: 13 of 13 were caught by the check `verify/mutants.py` records for each (D-65),
      and a catch counts only as a reported mismatch or a falsified property. Eight were caught by
      L2 or T4, at 1 to 4 edges. Fused members at different windows is one, caught once L2
      staggered the windows, and `keep_eq`, the review's break of the pruning check, is another.
      The other five need L3 and pass L2 at its full bounds (`--escape`): a K_MAX cycle in
      pruning, a count clamp at UINT32_MAX, int32 timestamps, packing at 4 bytes, and the pack
      kernel's tail.
- [x] Live: following each generated skill cold, on a scratch mutation of the artifact it checks (the proof project for the proof skill, the real C++ for the code skill), catches it.
    - verify-codegen, on a sweep.hpp line that counts a neighbour's second copy as new. The quick
      check failed at 2 edges (`0->1@0 0->1@0`, fan_in, got [2], want [1]).
    - verify-algorithms, on `orderTest` answering true for a missing witness. `order_test` failed
      with "Missing cases" exactly at the missing-witness inputs, and the agent named
      clean_sg_ord.hpp's `if (pw_intermediates == kNoTs) continue;` as the reference.
    - Both runs found gaps in the skills, now fixed (28839d3, fe68eeb). The staleness diff
      `SYNC..HEAD` missed uncommitted edits. A green L1 says nothing about an edit to a
      hand-written header. A model-only edit is judged against the snapshot.
- [x] Perf: the full verification run time, recorded (target: short enough to run on every
      relevant change).
    - The quick per-change subset (D-66) took 3 s for `verify/algorithms.sh`, 130 s for
      `ctest --preset rel` and 630 s for `ctest --preset rel-cuda`. About 600 s of the last
      predates P14, so P14's own fast checks add about 30 s.
    - The full run took 108 min at 3a02e81: L2 on four builds 51 min, the code mutants with
      `--escape` 53 min, the rest under 4 min. Foreign load averaged 8 % to 31 % of a core per
      step, with peaks to 63 % (measured).
- Not covered, by design or measured as out of reach (results/e20_verification.md):
  - CUDA under compute-sanitizer;
  - the hybrid's work limit;
  - a single theorem for sg_ord's count `len_I`;
  - the DFS over node sequences and machine width, which are L2's and L3's, not L1's;
  - the `Search` check beyond L2's bound;
  - CPU races, run at 2 threads only, with no thread sanitizer;
  - CUDA on sm_80 (the A30 was not used).
- The review: sol-loop on gpt-6.2-sol (max, then xhigh) approved in round 3. Then Gemini 4 Neon
  (high) approved in round 2. Every finding was in the checks, not in the generated code.
  - sol-loop found checks that could pass on wrong code. L2 compared only sg's sum of its two
    roles, the `search` contract tested one threshold of `keep`, UBSan only warned, a run could
    pass with nothing compared, any exit counted as a mutant catch, and E20 could mix revisions.
    Fixed in 90b9ee7, e79b190 and 6b72ad8.
  - Gemini found that the L3 k_max property failed on correct code in about a quarter of
    `l3_random` runs: its sanity check read the case's random bins. It also found three missing
    path gates. Fixed in 3a02e81.
  - Declined: counting sweep and search work inside the hand-written hot headers. The mutants
    caught at L2, T4 and L3 show those paths run at the checked bounds.

### P15 — Datasets

- [x] Depends on: P13.
- [x] Change: dataset descriptors, bounded-memory `blz prepare` (§6.2) for both schemas and
      TransXion's node tables, per-dataset epoch and range checks (Q13), the `Patterns.txt` joins
      for LI-Small and HI-Medium and their W-C windows (§3.3; the join is preflighted on its own,
      since today's `blz` join scans the whole CSV and allocates a per-row inverse index, and it is
      made bounded-memory if it exceeds the cap), the HI-Medium preflight, and
      trigger-range mining with the bounded sink (§5.1, H7).
    - Datasets: `configs/datasets/<id>.yaml` for hi_small, li_small, hi_medium and transxion (D-67).
      `blz prepare` streams the CSV through a 4 MiB buffer into `.blzg` v3, whose dataset section
      holds the epoch, the splits and the descriptor hash (D-68 to D-71). HI-Small's v2 sections
      are unchanged byte for byte. TransXion's node tables are checked for resolution and not
      stored (D-72).
    - Joins: `blz gt-join` reads the CSV through the same buffer and maps only matched rows (D-73).
      The LI-Small and HI-Medium joins (D-74) give `clean_wc_li_small` and `clean_wc_hi_medium`
      (D-75). TransXion borrows `clean_wc_hi_small` (D-76).
    - Range mining: `blz mine`, `blz measure` (§5.1's M, D-80) and `blz fuzz-diff --chunk-rows`
      run through one chunk driver into block sinks (D-77 to D-79, D-84). The harness chunk is 2^20
      triggers (D-81). `blz train` scores a test split only with `--score-test` (§6.4).
    - Preflight: every backend P15 runs on HI-Medium fits `local`, and no step was aborted (D-82,
      D-91).
- [x] Result: `.blzg` caches for LI-Small, HI-Medium and TransXion; clean rows for each. Their
      prepare peaks are under the stated cap: LI-Small 403 MiB, HI-Medium 1,643 MiB and TransXion
      145 MiB (D-68). Every block of clean_default and the dataset's W-C profile is mined on cpu,
      cuda and hybrid (E17), and clean_all on LI-Small and TransXion (AC-V3-1).
- [x] Unit: prepare invariants per dataset (§6.1); trigger-range mining equals whole-graph mining
      on HI-Small, by row hash, for several chunk sizes.
    - Invariants: `prepare` asserts each descriptor's pinned values, which come from an independent
      count (`bench/p15_counts.py`) that reproduces HI-Small's. E17 recounts the 8 that need no
      test label from each `.blzg`: 8 of 8 equal on all four datasets, and each descriptor hash
      matches.
    - Range mining: HI-Small chunked equals whole on cpu, cuda, cuda --fuse --pack and hybrid, at
      the whole stream, 2^20, 1,000,003 and 65,537 rows. That is 573 checks with 0 failures
      (results/p15_chunks_local.json, 0c14c04), among them AC-V3-0's v1_parity hashes and the oracle
      against P13's.
    - H7 against §4.4: V-proof Chunks.lean (8 theorems, proof mutants 38 to 48, D-86); V-code L2 at
      chunk sizes 1 to 3 within the bound (D-83) and L3's chunked property past it (D-87); V-mut 8
      driver mutants, all caught (D-87); path hits per block and vstats (D-83). The 10,000-graph
      fuzz-diff was not rerun in chunks (D-90, the user's call), and D-90 lists what covers it.
- [x] Live: AC-V3-1's dataset parts: oracle = CPU = CUDA on LI-Small and TransXion, oracle = CPU on
      HI-Medium in ranges; E16's TransXion part; E17.
    - AC-V3-1 (results/ac_v3_1_datasets_local.{json,md}, 42d880c): PASS, 15 comparisons equal per
      block by row hash. LI-Small and TransXion ran whole on every profile, except
      clean_wc_li_small's oracle (3 ranges, 76.8 % of triggers). HI-Medium ran in 3 ranges per
      profile: clean_default 18.8 % and clean_wc_hi_medium 2.0 % of triggers. The oracle took 3,143 s
      of D-92's 3,600 s budget.
    - E16 on TransXion (results/e16_clean_transxion.{json,md}, af5dc36): the v1 check holds on
      every block, vstats bit for bit. On validation, clean scores F1 ×100 28.93. Q8's histograms
      add +7.12 [+4.21, +9.98], Q10 −14.11 and all quirks −20.70. Test rows were neither mined nor
      read (D-93). The report took 23 min 44 s at a 5.6 GB peak RSS.
    - E17 (results/e17_datasets_local.{json,md}, 7e419b5): 24 cells, 0 errors, each measured after
      an idle window. Row hashes agree across backends in every dataset and profile.
- [x] Perf: E17 records M and the §6.2 budgets per dataset and backend. **The harness (§5.1, the
      bounded sink included) and the clean baseline M for every §5.2 workload are frozen here,
      once**, after range mining is verified against §4.4, as the hillclimb's starting point.
    - Frozen in results/p15_baseline_local.{json,md}: harness 7e419b5, chunk 2^20, 9 workloads, 0
      capacity limits. The primary targets on cpu are HI-Medium clean_default, M 35.023 s
      [34.251, 35.240], and clean_wc_hi_medium, 124.759 s [123.783, 124.881]. HI-Medium on cuda is
      14.338 s and 48.973 s, at a 1,902 MiB device peak. Foreign load (firefox, t3code, syncthing)
      averaged 5 % to 42 % of one core per cell.
    - HI-Medium training is estimated, not run: about 3.5 GB for clean_default's recipe and 4.7 GB
      for clean_all's (D-91). Both are over §2.5's 3 GiB, so the user chooses at P17.
- Departures: no chunked 10,000-graph fuzz-diff (D-90); HI-Medium's oracle in sampled ranges, not
  whole (D-92); TransXion's test split scored once by accident in a smoke test and ruled not spent
  (D-94).
- The review: sol-loop on gpt-6.2-sol (max, then xhigh) approved in round 4. Then Gemini 4 Neon
  (high) approved in round 3.
  - sol-loop round 1 raised the accidental TransXion test score, recorded as D-94 (`--score-test`
    came in 6b38fbb, before the review, and was hardened in 60f0dfc). It also found harness gates
    that could pass a bad cell (no idle window, a stale smoke record, a missing block), and chunked
    fuzz-diff counts that called a stopped case completed, fixed in 60f0dfc. Rounds 2 and 3 found
    that an incomplete rep still counted toward M, that vstats counted a stopped case as completed,
    cleanup that could fail silently, and E17 cells that report or freeze misread. Fixed in 475246a
    and b04709e.
  - Gemini found oracle ranges resized from the wrong rate, legacy stopped runs counted completed,
    and missing block-set checks (b88f9ba). Then it found E17 reading a stale M after a run died
    (42d880c).
  - Declined: S14, a guard for `--edges` with a named split, which no caller uses.

### P16 — Hillclimb

- [x] Depends on: P14 and P15.
- [x] Change: §5's loop until §5.6. §5.2's predicate first held at `h8a`: 6.61× on `clean_default`
  and 8.15× on `clean_wc_hi_medium`; H1–H4 attempted or ruled out; no guard regressed; every kept
  change verified (D-96, D-99, D-101, D-103, D-97). The user kept P16 open for more attempts
  (D-110) and closed it at `h15a` on 2026-12-02 (D-118), with the predicate still holding and
  every kept change verified (D-111 … D-117).
- [x] Result: `build/p16/decision.tsv` (26 rows: 11 kept, 8 rebases, 7 reverted; kept code
  `7413686`, `655a96e`, `67d980c`, `2aab445`, `e828cac`, `2e7229d`, `0e97b00` + `d4d805b`,
  `28e86c1`, `de39cea`, `15c0312`, `8d5d557`), `results/e19_hillclimb_local.{json,md}`.
- [x] Unit / live: §4.4 for every kept change, and the fast gate green after each (205/205 at
  `8d5d557`). `/verify-algorithms` full passed at `9f70755` and `/verify-codegen`'s at `de899c3`
  (D-107, D-109). Both full runs on H9–H15's code are owed and run once, at P17's final commit
  (D-118).
- [x] Perf: HI-Medium cpu M 35.023 → 2.670 s [2.644, 2.692] on `clean_default` (13.12×) and
  124.759 → 7.985 s [7.912, 8.290] on `clean_wc_hi_medium` (15.62×)
  (`results/e19_hillclimb_local.md`; the × figures compare sessions, D-110). The limiter on
  `clean_default` is now tcyc (28 %), the index (24 %), sg (20 %), the count blocks (19 %) and
  sg_ord (7 %); on `clean_wc_hi_medium`, sg (50 %), sg_ord (19 %) and tcyc (16 %).
- [x] Gate G-LEGACY (§3.4): retire the legacy semantics (D-105) and delete the hybrid (D-106) in
  one subtraction task after P16.

### P17 — Exit

- [x] Depends on: P16.
- [x] Change: E18 (§6.4) per dataset (D-119 … D-123); an optional A30 campaign (CUDA parity on
      sm_80 and E19 on the A30) with the user's approval; the status of this spec. The A30
      campaign did not run: it needs the user's approval and was not approved. CUDA on sm_80
      stands from P13's A30 runs (`results/p13_a30.json`, `results/ac_v3_1_a30.json`).
- [x] Unit: `ctest -L fast` (the presets' label): 205/205 on rel and 190/190 on rel-cuda at
      `4d56755`. Every verify skill is green there: E20's full run (D-125).
- [x] Live: AC-V3-0 … AC-V3-5 checked and recorded (below).
- [x] Perf: E19 final table: `results/e19_hillclimb_local.{json,md}` at `h15a` (D-118).

**Outcome (2026-12-02): done, and with it v3 core (§2.4).** Each criterion of §2.3, checked at the
final code (`4d56755`; no later commit changes code, D-125):

- **AC-V3-0 holds, as retired.** The legacy semantics were retired (D-105) and deleted (D-108).
  Until then the hashes held: P12 on cpu and cuda (`results/ac1_cpu_p12_run.log`,
  `results/ac1_cuda_p12_run.log`), and P15's chunked mining (`results/p15_chunks_local.json`). They
  stand in `results/`, and the code was last runnable at `3f7b780`.
- **AC-V3-1 holds.** The clean oracle is written from §3.2's rules, one unit test per rule (P13).
  Oracle = cpu = cuda on HI-Small (P13, A30), LI-Small and TransXion (P15). Oracle = cpu on HI-Medium
  in trigger ranges (P15). All four were rechecked on the final code (D-124). The fuzz part ran on
  the final code: 11,000 dense and 10,000 sparse `clean_all` graphs on cpu, and 10,000 sparse on
  cuda, 0 mismatches (D-120). cuda dense stands from P13's A30 run (8.7 h, 0 mismatches), and E20's
  L2 runs cuda over every graph within bound A at the final code. The metamorphic suite has
  tie-permutation invariance (P13), and it passes in the fast gate.
- **AC-V3-2 holds.** Every row of §3.1 has its decision (P13). E16 reports each change's effect on
  instance counts, active rows and validation F1 (`results/e16_clean.{json,md}`, HI-Small;
  `results/e16_clean_transxion.{json,md}`).
- **AC-V3-3 holds.** §4.3's tools are pinned and each runs by one command (P14). Proof mutations
  and code mutations are recorded apart: 73 of 73 and 57 of 57, both at the final code (D-125).
  Each verify skill caught a cold mutation of its artifact at P14. Every §4.1 target has a passing
  check, its bound, path hits and a coverage record (`results/e20_verification.{json,md}`,
  `verify/lean/COVERAGE.md`, the skills' tables).
- **AC-V3-4 holds.** §5.2's predicate held from `h8a` on. At `h15a` it reached 13.12× on
  `clean_default` and 15.62× on `clean_wc_hi_medium`, with no guard regressed. The user stopped the
  loop there under §5.6 (D-118), which lists the ideas left. Each kept change has its §4.4 evidence
  (D-96 … D-117). `build/p16/decision.tsv` has all 26 attempts.
- **AC-V3-5 holds.** LI-Small, HI-Medium and TransXion pass their `blz prepare` invariants (P15)
  and have E17 rows (`results/e17_datasets_local.{json,md}`). E18 rows: validation F1, a freeze
  committed before any test label was read (`73afb98`), and one test score each
  (`results/e18_<dataset>.{json,md}`, D-120 … D-123). Test F1 ×100: HI-Medium 48.73 (the
  paper's 51.1: GAP), LI-Small 10.36 (18.4: GAP), TransXion 39.66 (no paper number).

Left open, none of it gating: D-122's three follow-ups for `bench/e18.py`, the D-111 … D-117
nits, and D-118's ideas left.

---

## 8. Experiments

| ID | What | Output |
|---|---|---|
| E16 | Effect of each quirk change alone, and of `clean_e16` against `v1_e16` (§3.6) | `results/e16_clean.{json,md}` |
| E17 | Datasets: prepare invariants, mining M and peak RSS per backend | `results/e17_datasets_<host>.{json,md}` |
| E18 | Classifier per new dataset: validation selection, frozen recipe, one test score | `results/e18_<dataset>.{json,md}` |
| E19 | Hillclimb: baseline and final M per workload; the decision log summarised | `results/e19_hillclimb_<host>.{json,md}` |
| E20 | Verification: per check, bounds, run time, mutants caught | `results/e20_verification.{json,md}` |

---

## 9. Risks and gates

| ID | Risk | Rule |
|---|---|---|
| R14 | A clean rule makes a feature fire far more (R4 with minute ties, R5 with ties) or far less (R6b), and the cost or the classifier moves a lot. | E16 measures each rule alone; §3.5 lets the user flip it. Preflight on a 1 % sample before a full run. |
| R15 | HI-Medium does not fit in `local`'s RAM or the 1650S's memory. | §6.2 preflight; trigger-range mining (H7); report and ask before renting. |
| R16 | A bounded code check passes because the bound is too small to reach the failing case. | V-mut: every check must catch planted breaks; record the bound and the smallest graph each mutant needs. |
| R17 | A proof proves the hand model, not the code. | Each proof states its contracts; V-code checks the contracts on the real code; the coverage record pins the code it describes. |
| R18 | Fuzz graphs miss slab and window boundaries (dense, short time spans). | The sparse-time fuzz setting of §4.4. |
| R19 | The verification run becomes too slow to run on every change. | E20 tracks it; split the fast subset into `ctest -L fast` and keep the rest for phase exits. |
| R20 | H2's 2-path counts explode on HI-Medium hubs. | Degree-ordered enumeration or a heavy/light split of centres, or the fallback filters; measure before committing. |

---

## Appendix C‴ — decisions added by v3

| ID | Decision |
|---|---|
| D-47 | SPEC v3 is malleable (§0): agents own data structures, module boundaries, optimisation strategies and sequencing, and replace any earlier design with a recorded decision. |
| D-48 | `clean` is the default semantic family (R1–R11). Legacy profiles stay frozen; new fast paths need not support them (§3.4). |
| D-49 | GFP batch mode and `credit: participants` leave the default build and the clean path, deleted or isolated behind legacy tooling with their callers migrated or retired (Q11, P12); S1's results stand. |
| D-50 | Streaming replay (V2 S8) is postponed out of v3. |
| D-51 | The verification stack is Lean 4 (proofs), exhaustive enumeration of the real compiled code (bounded code checks), RapidCheck with `fuzz_diff` and the metamorphic suite (always-on), optional CBMC (machine-width lemmas) and runtime certificates (§4.3). |
| D-52 | A speed change is verified only with V-proof, V-code, V-cert where applicable, V-diff and V-mut (§4.4). |
| D-53 | The new datasets' test splits are scored once each, after a committed per-dataset freeze (§6.4). |
| D-54 | The user confirmed timestamp visibility (Q4, R3) and non-decreasing hop order (Q5, R4) on 2026-11-22, and chose to keep both SG variants for Q7: unordered `sg` (R6a) and ordered `sg_ord` (R6b), as two blocks of the clean profiles. |
| D-55 | P12 deletes GFP batch mode and `credit: participants` instead of isolating them. No GFP parity helper needs them once `fuzz_vs_gfp.py --batch`, `coverage_gfp.py` and E9's G1 path retire. `credit:` stays a required profile key whose only value is `trigger`, so every remaining profile id is unchanged. The frozen DG-2 recipe can no longer be recomputed in C++ (§3.4). |
| D-56 | The vertex statistics lose D-12's ts offset: `VstatsParams::ts_offset`, `blz vstats --ts-offset`, and the +1 of `blz fuzz --vstats`. `tools/gfp/vstats_vs_gfp.py` sends GFP raw ts. GFP's ts-0 artifact (A33) only drops temporal cycles, and the tool compares no temp-cycle column. The tool's HI-Small mode is retired, because F1 was mined at ts + 1. `fuzz_amounts` stays, because its ties, repeats, tiny values and large values are the cases that R8's equal-value and small-side rules need. |
| D-57 | R8's vertex statistics have four sides, GFP's: u's out-edges, u's in-edges, v's out-edges and v's in-edges, 13 columns each (`fan, deg, ratio`, then mean, sum, var, skew and kurt of the age and of the amount; 52 in all, named `vs_<side>_<stat>` with sides `u_out, u_in, v_out, v_in`). R8's first text listed two. V2's F1 and E16's comparison use four, and the side count is not a quirk of §3.1. |
| D-58 | R8's skew and kurtosis are 0 whenever their computed denominator (m2·√m2 or m2²) is 0, which includes a positive m2 that underflows (m2 = 10⁻³²⁰), not only m2 = 0; never 0/0. Q10 keeps GFP's own division, which its variance guard protects. |
| D-59 | On 2026-11-24 the user removed §2.5's limit of one A30 campaign, at the end: a campaign runs whenever a phase needs one, with the user's approval. |
| D-60 | Reachability pruning (V2 D-43) stays legacy-only in P14. The planner applies it only to strict-order chains (clean tcyc has `cpu_reach` false), and its binding check `ld[c] > h` is unsound under R4's ≤: proof mutant 36 ("prune: extended to R4's ≤ greedy") is rejected by the checker. A pruner for R4 is a P16 candidate with its own §4.4 evidence. |
| D-61 | L2's domain is every canonical graph of a bound {m, n, t}: 1..m edges over at most n nodes with ts in [0, t), ts[0] = 0, node ids in first-appearance order (one graph per relabelling orbit), every tie order, the windows 1..t (src/graph/exhaustive.hpp). Graphs are checked in disjoint-union batches through fuzz_diff's one comparison owner (`DiffSource`): every row depends only on its trigger's component, and the stable merge keeps each member's eid order (checked). That fixes each union's right answer, not that a backend runs a member the same way batched as alone: L2 claims the unions and each-alone runs its bounds hold, other standalone launch sizes are L3's, and a mismatch in a union fails the run even when no member fails alone. The bounds are A = m=5,n=5,t=4 (the smallest sg, sg_ord and gs instance plus one edge, cycles to 5) on every backend, B = m=6,n=4,t=3 on the CPU, and m=4,n=4,t=3 for the smoke tests (label fast), the sanitizer run and the CUDA work-limit run. Each graph runs alone at a work limit of 1 to check R11's stop eids. Fused members run again at different windows. CUDA is compared with the oracle, which cost no more than comparing with the CPU (measured). |
| D-62 | L3 is RapidCheck at commit 2c3c4365, run inside Catch2 v3 by test_l3.cpp's own `check()` (not `RC_ENABLE_CATCH`, which builds an old Catch). Each test's fixed seed is a hash of its name (label fast); `l3_random` (label verify) runs fresh seeds with 10× the cases, rerun with `BLZ_L3_SEED` and `BLZ_L3_SCALE`. Shrinking stops after 60 s at the smallest failing case. CUDA is compared with the CPU's rows after CPU = oracle on the same case. Generator ranges come from the compiled K_MAX, the profiles' bins and the windows; negative timestamps are in the domain. |
| D-63 | L1 models a primitive's answer as a function whose contract (`IsEarliest`, `IsLatest`, `Search`) is a hypothesis, and timestamps as unbounded integers (machine width is L3's). `blz index-contracts` checks each contract on the real code. `Search` is checked as `keep(x, h)` at every threshold h from t − δ − 1 to ldJ[x] − 1 against a transcription of the proof's round-by-round `ldJ` after 9 rounds, which is sufficient because the proofs read ld at round 9 only. `verify/algorithms.sh` builds a fresh copy of verify/lean, so every run starts from an empty `.lake`. |
| D-64 | CBMC (L4) is not adopted in P14. No lemma needs machine-width reasoning beyond what L3's int32-limit property reaches; the code mutant that narrows `first_ts_at_least`'s bound to int32 is caught there. |
| D-65 | V-mut for code is `verify/mutants.py`: one-line, text-matched mutants applied in a scratch worktree (never the main tree), built CPU-only or for sm_75 with XGBoost off, and checked cheapest first. The unmutated tree must pass every check up to the deepest recorded catch first. A mutant caught by another check than recorded (MOVED) fails the run, because its record is stale. `--escape` confirms that the L3-only mutants pass L2 at its full bounds. |
| D-66 | The quick per-change verification is `verify/algorithms.sh` plus `ctest --preset rel-cuda` (`ctest --preset rel` without a GPU). The full verification, at phase exits and before a new algorithm, lowering, optimised path or check lands, is `verify/algorithms.sh --mutants`, `verify/codegen.sh`, `l3_random` and `verify/mutants.py --escape`; `bench/e20.py` runs it with a load sampler. |
| D-67 | Dataset descriptors are `configs/datasets/<id>.yaml` with the keys `id`, `transactions`, `schema` (`ibm` or `transxion`), `split` (`legacy_hi_small` or `temporal_60_20_20`), optional `patterns` and `node_tables` (`{file, bank, account}`), and `invariants`. Paths are relative to the repository root, and an unknown key is a located error. `blz prepare --dataset <descriptor> --out <.blzg>` replaces `--csv`. The schemas are a two-row C++ table (header, date separator, seconds), not format strings. Every dataset pins edges, nodes, self_loops, distinct_timestamps, positives, b_fv, b_test and the fit, val and test positives. An `ibm` dataset also pins concatenated_keys (V2 §4.4 R1), and a dataset with node tables pins unresolved_accounts and unmatched_node_rows. `prepare` fails when a value differs, or when a count is not pinned or a pin is not counted. The pins come from `bench/p15_counts.py`, a Python count with its own parsing. It reproduces every HI-Small value of SPEC §3.5 and V2 §3.3, and adds distinct_timestamps = 15,018. `check_hi_small_invariants` and `kMaxTimestamp` are deleted (Q13). |
| D-68 | `blz prepare` reads the CSV twice through a 4 MiB buffer and never maps the whole file. The first pass counts lines, so every column is allocated once at its final size: a vector that grows by doubling can hold up to 3× a column while it reallocates. The second pass parses and hashes. The columns are kept in file order with provisional node ids and dictionary codes. The sort keys (ts − epoch) << 32 \| row take ts's place, and because they are distinct, `std::sort` gives the stable sort. Columns are then permuted one at a time. Stated cap: 44 B per row + 200 B per node + the buffer + about 11 MiB for the binary. Measured peak RSS (getrusage) and time on `local`, with the cap in brackets: HI-Small 303 MiB in 5.3 s [326 MiB] (the v2 builder took 1,395 MiB and 6.0 s), LI-Small 403 MiB in 7.5 s [440 MiB], HI-Medium 1,643 MiB in 37.7 s [1,750 MiB], TransXion 145 MiB in 2.2 s [151 MiB]. |
| D-69 | The epoch is midnight, with no time zone, of the earliest timestamp's day. §6.1's "first row" means the first row of the stream, since a file's first line need not be its earliest. ts is int32 seconds from the epoch, and `prepare` rejects a range above 2³¹ − 1. HI-Small, LI-Small and HI-Medium start on 2022-09-01, so HI-Small's ts are unchanged, and TransXion starts on 2025-01-01. `gt-join` takes the schema and the epoch from the `.blzg`, so its `ts_min` and `ts_max` count from the dataset's epoch. |
| D-70 | `.blzg` version 3 keeps every version 2 section byte for byte (HI-Small: the header's m, n and CSV hash and all 14 sections equal, `bench/p15_blzg_sections.py`). It adds a dataset section at the end: epoch, b_fv, b_test, the descriptor's SHA-256, and the strings id, epoch date, schema and split rule. The schema is stored as well, because `gt-join` reads the CSV again. The reader rejects versions 1 and 2, and a file whose splits differ from its rule's on its timestamps, so a change to a rule can never move a split silently. The file's own SHA-256 changes with the version, so features mined from a version 2 file fail `coverage`'s and E16's `blzg_sha256` checks and must be mined again. |
| D-71 | A `.blzg` owns its `Splits {b_fv, b_test}`. `select_triggers` (fit, val, train, test), `gt-join`, `stats`, `coverage` and `train` read the splits instead of recomputing them from ts. legacy_hi_small: b_test = ⌊0.8 m⌋ and b_fv = min(start(⌊0.6 m⌋), b_test). Every consumer already applied that min, and it gives HI-Small's 3,047,216 and 4,062,676. temporal_60_20_20 puts both cuts at timestamp starts (§6.3). Pinned splits: LI-Small 4,154,859 and 5,539,449, HI-Medium 19,139,453 and 25,519,347, TransXion 1,817,503 and 2,423,336. `--edges k` keeps the whole stream's splits, and a named split that ends past k is an error, not clipped. Synthetic graphs get their splits from `compute_splits`. |
| D-72 | P15 stores none of TransXion's node attributes. It only checks the resolution: 0 of the 47,526 tx accounts resolve to no person or merchant row, and 204 of the 47,730 rows match no tx account. Attributes are a P17 classifier option (§6.4), and `prepare` is cheap to rerun (2.2 s). |
| D-73 | `blz gt-join` reads the CSV through `prepare`'s 4 MiB buffer (D-68) and hashes it in the same pass, checking the SHA-256 against the `.blzg`'s after the pass. It reads the CSV a second time only when a listed line needs rule `fields`. Only the matched rows get eids, through a hash map from data row to eid filled by one scan of `file_row`, so the join itself needs the buffer and O(listed lines + matched rows), not O(m). Before this change it mapped the whole CSV and allocated an m-entry inverse index. Its measured peak RSS (getrusage) was 579 MiB on HI-Small and 781 MiB on LI-Small. A model of about 22 MiB + the CSV's bytes + 21 B per row fits both runs. The 21 B are the view's validation reads of src, dst, ts and file_row, its bitmap, the inverse index and label. On HI-Medium the model gives about 3.5 GiB, over §2.5's cap. Measured after the change: HI-Small 106 MiB in 2.1 s, LI-Small 135 MiB in 3.0 s, HI-Medium 594 MiB in 15.0 s. The model predicted 547 MiB for HI-Medium; the rest is probably the JSON of its 22,743 listed rows (inferred). HI-Small's output equals `results/gt_join.json` apart from git and paths (`bench/p15_gt_join_diff.py`). |
| D-74 | The joins of P15. LI-Small (`results/gt_join_li_small.json`) has 117 attempts and 1,023 listed rows. HI-Medium (`results/gt_join_hi_medium.json`) has 2,756 attempts and 22,743 rows. In both, every listed row matches one CSV row by text, every attempt is complete, and no listed row has label 0. Positives that no listed row maps to: LI-Small 2,542 of 3,565, HI-Medium 12,487 of 35,230 (HI-Small: 1,968 of 5,177). This is recorded, not chased (§2.5). |
| D-75 | `bench/p15_wc.py` computes the W-C windows (§3.3, V2 D-25) from a join and writes `configs/profiles/clean_wc_li_small.yaml` and `clean_wc_hi_medium.yaml`. Each is `clean_wc_hi_small` with its own windows, its own name and a header that names its join. `--check` fails on any difference, and on HI-Small it reproduces `clean_wc_hi_small`'s windows from `results/gt_join.json`. The windows, with the complete fit attempts of each group: LI-Small fan and degree 342,000 s (95 h, 14 attempts), sg and sg_ord 284,400 s (79 h, 3), tcyc 183,600 s (51 h, 1). HI-Medium fan and degree 493,200 s (137 h, 243), sg and sg_ord 514,800 s (143 h, 88), tcyc 489,600 s (136 h, 99). Every group has a complete fit attempt, so none falls back to `clean_default`, and no window reaches the 20-day cap. LI-Small's tcyc window rests on one attempt and its sg windows on three. That is recorded, not chased. GATHER-SCATTER sets no window, as in V2 D-25. |
| D-76 | TransXion has no attempt file, so its `clean_wc` workload uses `configs/profiles/clean_wc_hi_small.yaml` itself (profile id d46576bd06654fdf), labelled borrowed in reports. No TransXion profile file is added. |
| D-77 | Mining runs through one chunk driver (`src/runtime/chunk_driver.*`, H7). `ChunkDriver` builds what a backend mines from (the profile's oracle, or its index, and for cuda and hybrid the device mirror and a miner) and `run` mines each unit (a block, or a fused CUDA unit, SPEC v2 §8 S7) in chunks of `chunk_rows` triggers (a sample's next `chunk_rows` eids), lcyc first (R11), then vstats. Each block writes into its own stream of a `BlockSink` (`src/runtime/block_sink.*`), so a fused unit has two streams open. A stream takes whole rows in eid order and keeps one tally for every sink: FNV-1a over the data bytes continued across chunks (the whole block's `output_fnv1a`), rows, chunks, instances (the sum of the uint32 cells) and saturated emits. `NpySink` writes `<block>.npy.tmp` and renames it at finish, and a stream destroyed unfinished removes it, so a work-limit abort leaves no block file. `HashSink` hashes, counts and drops (§5.1). `MemorySink` keeps rows for tests and for fuzz-diff through the driver. Pinned host buffers and the CUDA miner's device scratch grow once and are reused by later chunks and blocks. `blz mine` is its flags, the driver and `NpySink`. Its manifest adds `chunk_rows`, `memory` (index bytes, row buffer bytes, RSS by kind) and per block `chunks`, `whole`, `instances` and `write_seconds` (the sink's time). `write_vstats` is deleted. cuda and hybrid still take an eid range only. `file_sha256` reads through a 4 MiB buffer: mapping HI-Medium's 1.2 GB `.blzg` to hash it kept it all in RSS. |
| D-78 | The sinks hash with an exact FNV-1a over cells. A uint32 cell below 256 is one step with the prime to the 4th power (its 3 zero high bytes), below 65,536 two steps, eight zero cells one multiply by the prime to the 32nd. A float64 skips its low zero bytes the same way. The value equals byte-wise FNV-1a (unit test on adversarial cells, splits at every position, and HI-Small's 7 clean_default blocks). Measured on those blocks' 670 MB: 0.069 s against 0.69 s byte-wise, while mining them takes about 1.2 s on 12 threads. At byte-wise speed the hash would have been about 30 % of HI-Small's M and a floor on every hillclimb speedup. |
| D-79 | A block with a CPU sweep plan (SPEC v2 §7.1: fan and degree) runs once over the whole selection on cpu and on the hybrid, whose CPU side runs it too, and its rows go to the sink in chunks. A sweep walks every list entry whatever the range, so chunking it would repeat the walk per chunk. `include/blz/sweep.hpp` is unchanged. The buffer is rows × cols × 4 B: 128 MB for a clean count block on HI-Medium. A legacy binned fan block would be 32 times that, but legacy profiles run on HI-Small only. |
| D-80 | `blz measure` is §5.1's M. Every block of the profile and its vstats run through the chunk driver into `HashSink`, `--reps` times (5). The `.blzg` is mapped, its used columns are faulted in, and for cuda and hybrid the CUDA context is created, before the first clock. A rep is timed from the start of index construction (plus the graph upload for cuda and hybrid) to the last chunk hashed. It records its errors, triggers, instances, saturated emits, index and row buffer bytes, RSS, `/proc/loadavg` before and after, and per block its time and row hash. A rep that throws, or whose hashes differ from the first completed rep's, is an error. The result holds the median, min and max, per block too, and `blz bench`'s environment. It exits 2 on any error. |
| D-81 | The harness chunk is 2^20 = 1,048,576 triggers (`kDefaultChunkRows`), chosen by a rule written before the run: 2^20 if its median overhead over one chunk is within one chunk's min-to-max spread on cpu and cuda, else 2^22. `bench/p15_chunk_cost.py` ran HI-Small `clean_default` at one chunk, 2^22, 2^20 and 2^18, two interleaved rounds of 5 reps each (`results/p15_chunk_cost_local.json`; about one core of foreign load). cpu, 12 threads: one chunk 1.551 s [1.501, 1.774], 2^20 1.556 s [1.502, 1.796]. cuda: one chunk 1.285 s [1.263, 1.366], 2^20 1.201 s [1.186, 1.245]. The cuda gain is outside the blocks: one chunk pins 203 MB of rows (sg's 10 cells × 5.08 M), about 105 ms more than 2^20's 42 MB. Inside the blocks 2^20 costs about +5 ms (cpu) and +10 ms (cuda), and 2^18 about +35 ms and +52 ms, so smaller chunks start to cost. At 2^20 a HI-Medium chunk of a 10-cell block is 42 MB on the host, and as much again pinned and on the device. |
| D-82 | HI-Medium (m = 31,898,238, n = 2,077,023) mines within the desktop's memory. Both runs below are `clean_default` on cpu with 12 threads at the 2^20 chunk. `blz mine --triggers range:15000000:17000000` (2,000,000 triggers) takes 9.6 s, 3.9 s of it the index. Its peak RSS is 2,093 MiB: 1,564 anonymous and 528 file-backed. `blz measure --reps 1` over the whole graph (`results/p15_measure_hi_medium_local.json`) gives M = 32.8 s with 0 errors and 0 saturated emits: index 3.2 s, tcyc 15.7 s, sg 9.1 s, sg_ord 2.6 s and about 0.55 s for each sweep block. Its peak RSS is 2,303 MiB, reached during the sweep blocks. File-backed: 526 MiB, the used columns (src, dst, ts) faulted in plus the binary. Anonymous: 1,777 MiB. The index takes 1,420 MiB (1,489 MB, 47 B per edge, the term that grows with m). The row buffers take 122 MiB: the sweep blocks' whole-selection rows, which sg's 40 MiB chunks reuse. The distinct sweep's per-thread `seen` arrays take 95 MiB (12 × n × 4 B). About 140 MiB is left unattributed (thread stacks and the allocator). After the sweeps the anonymous part settles at 1,647 MiB. While `file_sha256` reads the 1.2 GB file (the first 4.5 s), file-backed RSS stays at 529 MiB. |
| D-83 | The chunked L2 checks (H7, §4.4 V-code) were chosen by measured cost. Times are on `local`, 12 threads. The cpu checks (`cpu-chunks`) run on the three L2 profiles. In chunks of 1, 2 and 3 at SMOKE they take 3.2 s on clean_all and 2.4 s on each legacy profile. In chunks of 3 and 1000 at A they take 132, 91 and 100 s, against 16,384-edge unions; chunks of 3 alone took 96 s on clean_all for 522 M puts. The GPU checks (`cuda-chunks`, `cuda-fuse-pack-chunks`, `hybrid-chunks`) run at H = C = 4. In chunks of 1000 at A on the three profiles they take 40 to 108 s each. In chunks of 1, 2 and 3 at CHUNKS_GPU = SMOKE they run on clean_all only, in 2,048-edge unions (cuda 322 s, --fuse --pack 361 s, hybrid 452 s, 12.8 M puts each). A put costs the GPU about 25 µs when 16 cases' drivers overlap, against 60 µs (cuda) and 158 µs (hybrid) for a case alone. At A, chunks of 1 to 3 would be about 0.5 G puts on the GPU, which is hours. The 2,048-edge unions give 59 cases at SMOKE where 16,384-edge unions give 10, so the drivers overlap. The legacy profiles get the GPU's chunks of 1000 at A, and the cpu's chunks of 1 to 3. The driver's code is the same for every profile, and bench/p15_chunks.py has checked HI-Small's legacy and clean profiles through it on every backend (c59e8a6). H = 4 runs both kernels (at SMOKE with --fuse --pack, 17.7 M light and 9,324 heavy triggers), and the direct checks cover H = 0 and all. `--smoke`, ctest's `l2_smoke_chunks_cuda`, `_cuda_fuse_pack` and `_hybrid`, and the mutant rungs run the GPU's chunks of 1 to 3 at CHUNKS_GPU_SMOKE = m=3,n=4,t=3. They use 256-edge unions, which took 11, 14 and 17 s where 2,048-edge unions took 17, 17 and 42 s. They run at H = C = 2: at H = C = 4, 3-edge graphs give no heavy triggers and no CPU-side triggers. ctest's `l2_smoke_chunks_cpu_<profile>` runs the cpu's at SMOKE. A chunked check also needs, in every block and in vstats, a stream of more than one put. It needs a run over a range, and the path its backend takes: sweep streams (cpu, hybrid), fused streams and 1-byte packed rows (--fuse --pack), and a sample (cpu). The chunked checks add 5.5 min to rel's part of verify/codegen.sh and 28 min to rel-cuda's (all 18 passed in 35.7 min). `verify/codegen.sh --only=GLOB` runs the checks whose names match. |
| D-84 | `blz fuzz-diff --chunk-rows K1,K2,…` (`fuzz_diff_chunks`) runs the backend through `ChunkDriver` into a `MemorySink`, as `blz mine` and `blz measure` do. It runs instead of the backend's direct paths, not beside them. It runs once per chunk size and threshold, over each case's selections: every trigger, the range [m/4, m − m/5), and on cpu a 40 % sample. cpu runs the dynamic schedule. The hybrid's CPU side runs the sorted schedule with pruning, as `fuzz_diff_hybrid` does. Each stream's rows and vstats are compared with the reference's at its triggers. Its tally is compared too: rows, ⌈rows / k⌉ puts, FNV-1a against `fnv1a_bytes` over the reference's cells, and instances. A `std::logic_error` from the driver (a stream's guard, `slice`'s precondition) counts as a mismatch of the block whose stream opened last, and its counterexample prints a note. Any other error still stops the run. Under R11, the run over every trigger must stop at the reference's lcyc stop eid and keep no stream. A sub-selection of a case the reference stopped is inconclusive. The cases run in parallel on every backend, 16 at a time, and each case's drivers own their device graph, miner and pinned buffers. Parallel cases ran 2.3× faster on cuda at SMOKE. The report adds `chunk_rows`, `selections` and `path_hits.chunk_driver`. Seeds work too. On 20 dense seeds at a work limit of 10⁶, cuda took 25 s in chunks of 64 at H = 4 and 293 s in chunks of 7 and 64 at the three default thresholds. The direct paths took 68 s. A small chunk probably splits the GPU's lcyc searches into many short launches (inferred, not profiled). `bench/ac_v3_1.sh` passes `CHUNKS` to its fuzz-diff runs. The 10,000-graph and metamorphic runs and E20 were not rerun through the driver. Chunk sizes near a graph's trigger count keep those runs near their direct cost. |
| D-85 | A bug, found by D-83's path hit and fixed in 024be12. From b8bfa99 on, the chunk driver reported a packed D2H width of 4 for every block. `BlockRun::cuda` took the widest of its chunks' widths with max, starting from `CudaBlockTiming`'s default of 4. So `blz mine --pack`'s manifest (`cuda.pack.width`) said 4 bytes whatever was copied. Rows and hashes were not affected. The width now starts at 0. HI-Small `clean_default` on cuda --fuse --pack (triggers 0 to 10⁶) now reports widths 1 and 2, matching its bytes. `cuda-fuse-pack-chunks` requires 1-byte packed rows. |
| D-86 | H7's V-proof is `verify/lean/Blz/Chunks.lean`, in D-63's style. A backend's answer for a part is a function `mine`. Its contract `Local` (each part's cells are its triggers' rows, whatever the part) is a hypothesis, and D-84's runs check it on the code. The module models the driver's loops (`chunksFrom`, `runBlock`, `runChunked`), `slice`, and `BlockStream::put`'s FNV-1a continued across puts. It has 8 main theorems. `chunks_cover`, `mem_chunks` and `length_chunks` cover the chunk enumeration, `slice_eids` covers `slice`, `runChunked_flatten` and `runBlock_flatten` (any part size, so D-79's sweep path too) give chunked mining = whole mining, and `stream_hash` and `runBlock_hash` give the hash. Proof mutants 38 to 48 each fail where recorded. Out of the model: the lost-emit count, the block order and the abort path, the sinks' bytes, and the buffers' reuse. |
| D-87 | L3 adds one chunked property. Its cases are random graphs past the bound, and stars and layered graphs with cells past 255, mined through the driver at a chunk size drawn from 1 to m + 1. cpu runs every profile against the oracle. In a CUDA build, cuda fused and packed runs on clean_all and the hybrid on one profile, both against the CPU. It reaches cases L2 cannot: 2-byte cells in the driver's packed chunks, a hub's heavy triggers, and a chunk that holds every trigger of a graph past the bound. It takes about 7 s at its fixed seed. The driver and its sinks get 8 one-line code mutants: `chunk_end_past_sel`, `chunk_last_dropped`, `whole_offset_rows`, `hash_restarts`, `row_buffer_unzeroed`, `sample_slice_start`, `vstats_slice_start` and `fused_slot_swapped`. The new rungs `l2-smoke-cpu-chunks` (cpu) and `l2-chunks-cuda`, `l2-chunks-cuda-fuse-pack` and `l2-chunks-hybrid` (cuda, at CHUNKS_GPU_SMOKE) sit after each ladder's direct smoke rungs, which never enter the driver. At b5b70af all 8 are caught where recorded. `l2-smoke-cpu-chunks` catches the 7 cpu mutants in 2.7 to 5.5 s, on graphs of 1 or 2 edges. `l2-chunks-cuda-fuse-pack` catches `fused_slot_swapped` in 15.7 s. The 5 mutants recorded at `l3` are still caught there behind the new rungs. The unmutated tree passes every rung up to `l3` on both ladders. The run took 952 s with builds. `whole_offset_rows` passes on clean_all, whose sweep blocks are count blocks of one cell, and l2_legacy_stream's binned fan and degree blocks catch it. |
| D-88 | Sync commits after U3b. `/verify-algorithms` moves from 3a02e81 to b5b70af. Between them, the only change to its covered files before U3b was SPEC_V3.md outside §3.2 (P15's §5 to §7 and decisions), which no model describes. At b5b70af `verify/algorithms.sh --mutants` passes (32 main theorems, 48 mutants) and `blzc_snapshots` passes. `/verify-codegen` stays at 3a02e81. Its record now covers the chunk driver, its sinks and `blz measure`'s hash path. Its chunked checks (D-83), the L3 property and the driver's mutants (D-87) passed at 6edf4ab, but its full run (verify/codegen.sh on every build, `l3_random`, `verify/mutants.py --escape`) has not run since 3a02e81. |
| D-89 | A feature folder belongs to a graph when it was mined from the same CSV: `blz coverage`, `bench/dg2/ladder.py`'s `Features` and `bench/e16.py`'s `Blocks` compare the folder's recorded CSV SHA-256 (`run.csv_sha256` from `blz mine`, the top-level `csv_sha256` of `blz vstats` and tools/gfp) with the `.blzg` header's, not the `.blzg` file's own SHA-256. D-70 keeps every column byte for byte across versions, so the CSV's hash identifies the stream, and the folders mined from a version 2 file stay usable without mining them again. Checked with no mining at HI-Small v3: `Features` accepts features/p7_cpu_default, dg2_R6_G1 (tools/gfp) and p10_sg_ordered_v1w_oracle, whose recorded `.blzg` hash 9ac57fd… is v2's (v3's is 7b2e608…), and `blz coverage` on p7_cpu_default under v1_default runs in 3.2 s and gives results/e9_coverage.json's eligibility and activation for every typology (detection needs `--pred`, which this check did not pass). |
| D-90 | P15 departs from §4.4's V-diff for H7: the 10,000-graph fuzz-diff is not rerun in chunks on any backend (the user: no long waits for the oracle). At the 2^20 harness chunk every fuzz graph is one chunk, so a chunked rerun needs each graph cut. `fuzz-diff --chunk-parts N` (each selection in N chunks) was built with a unit test, which caught a planted mutant, and measured on cpu at a foreign load average of about 37: 500 dense graphs took 160.4 s at 3 parts, 162.3 s at 4 and 165.5 s direct; 2,000 sparse graphs 2.3 s each way. 11,000 dense graphs extrapolate to about 59 min on cpu alone, not a few minutes, so the option was reverted and no GPU chunked run is wired. H7 is covered instead by: Chunks.lean (D-86); L2's exhaustive checks at chunk sizes 1 to 3 within the bound (D-83); L3's chunked property past it (D-87); the 8 driver mutants, all caught (D-87); HI-Small chunked = whole by row hash (results/p15_chunks_local.json, 573 checks, 0 failures); TransXion `clean_all` in chunks of 2^20 (3 chunks) and 65,537 (47) = whole on cpu and cuda in every block's hash, and cpu = cuda (U4, build/p15_costs/tx_chunks.json); and P14's unchunked 10,000-graph fuzz-diff of cpu and cuda against the oracle, dense and sparse (results/ac_v3_1_a30.json, 0 mismatching rows), which checks the backends while the chunked checks check the driver. |
| D-91 | The HI-Medium preflight (§6.2: `bench/p15_preflight.py`, results/p15_preflight_hi_medium.{json,md} at 7160042) finds that every backend P15 runs on HI-Medium fits `local`, and no step was aborted. Recorded runs are reused, not rerun: D-81, D-82, U3a's smokes and D-68. Measured peak host RSS, and device memory on the 1650S: cpu `clean_default` 2,302 MiB (D-82); cpu `clean_wc_hi_medium` 2,066 MiB on a 1 % sample (2,176 MiB whole [I]); the oracle 1,147 and 1,244 MiB on 0.2 % samples; cuda `clean_default` 2,180 MiB host and 1,902 MiB device in 15.1 s, of which the graph upload is 1,785 MiB, as its formula gives; hybrid `clean_default` 2,402 MiB and 2,284 MiB in 23.1 s (scratch and output 487 MiB, against 97 estimated); cuda and hybrid `clean_wc_hi_medium` on [15,000,000, 17,097,152): 2,179 and 2,258 MiB host, 1,902 and 1,914 MiB device. The cuda and hybrid whole runs give D-82's cpu hashes. The index-bytes formula is exact on LI-Small, TransXion and HI-Medium. Training is not run on HI-Medium. Three HI-Small fits give 2.43 B per cell and 156.7 ns per fit cell, so HI-Medium's `clean_default` recipe (40 columns) needs about 3,460 MiB and 120 s, and `clean_all`'s (61) 4,700 MiB and 183 s [I]: over §2.5's 3 GiB but under the 7.5 GiB or so free, so the user chooses at P17. Whole oracle runs on HI-Medium would take about 59 min (`clean_default`) and 14.7 h (`clean_wc_hi_medium`) [I], dominated by fan_out and deg_out at hubs; D-92 plans around this. |
| D-92 | AC-V3-1's dataset parts (`bench/p15_ac_v3_1_datasets.py`) give the oracle about 1 h of wall time in all, at the user's request. The rule was written before any full run. HI-Medium `clean_default` runs whole only if its estimate is at most 20 min, and `clean_wc_hi_medium` always runs in ranges. A cap c is found so that the items' estimates, each min(whole, c), sum to 3,600 s. An item whose estimate is at most c runs whole; any other runs as three ranges at the start, middle and end, sized to c, of at most 2,000,000 triggers each. Each estimate comes from the preflight's oracle sample: the build and the sweep blocks as measured, the other blocks per trigger. Every selection is compared per block by row hash with cpu, and with cuda on LI-Small and TransXion, where cpu and cuda also run over every trigger. A range that runs more than 1.3× slower than planned shrinks the next ones, and past 1.25× the budget the oracle is skipped and recorded. The plan from the preflight's results at 7160042 has c = 1,081.7 s. TransXion's three profiles run whole (2.1, 11.0 and 6.5 s). On LI-Small, `clean_default` (178 s) and `clean_all` (560 s) run whole and `clean_wc_li_small` in 3 ranges of 1,772,937. On HI-Medium, `clean_default` runs in 3 ranges of 2,000,000 (678.6 s; whole would be 3,564 s) and `clean_wc_hi_medium` in 3 ranges of 214,967 (1,081.7 s; whole would be 53,075 s). That is 3,599.9 s in all [I]. The results file records each selection and the measured oracle times. The smoke run took 2.1 min for 16 comparisons, all equal. |
| D-93 | E16's TransXion part (`bench/e16.py --dataset transxion`) mines only the fit and validation rows on the oracle (`--triggers train`, [0, 2,423,336)). It fits on the .blzg's fit rows and scores its validation rows, and reads no test label. sg_ord is checked against sg_ordered_v1w mined on the same rows, since P10's legacy folder is HI-Small's. The DG-2 ledger reproduction and AC-V2-0's hashes, both HI-Small's, are not run. HI-Small stays the default and is unchanged: `render()` of the committed results/e16_clean.json gives results/e16_clean.md byte for byte. E17 (`bench/e17.py`) measures every dataset, its two profiles and three backends: `clean_default` and its W-C profile (TransXion takes HI-Small's windows, as AC-V3-1 does), on cpu, cuda and hybrid. Each cell is `blz measure --reps 5` over every trigger, with every backend at its default options (no `--fuse`, `--pack` or `--reach-prune`; cpu and hybrid at 12 threads) and chunk 2^20. Before each cell it logs `ps` and `free`, waits for an idle window (busy < 10 % over 3 s), and checks the cell's §6.2 estimate (the preflight's models, or its HI-Medium measurement when larger) against MemAvailable and the GPU's free memory; a cell over either is a capacity limit. The prepare invariants are checked without a test label: the .blzg's descriptor hash against configs/datasets/<id>.yaml (`blz prepare`'s gate), and a recount of the eight invariants that need no test label. The baseline freeze copies the §5.2 workloads from E17's records and measures nothing, so the freeze and E17 share one set of runs. The 1650S workloads are cuda at its defaults. The freeze refuses a missing workload, mixed or dirty commits, runs with errors, and an existing results/p15_baseline_local.json. |
| D-94 | During P15's U1 smoke tests (before 6b38fbb), one `blz train --set xgb_only` run on TransXion fit on [0, b_test) and scored its test split: src and dst ids only, no mined block. No recipe was chosen from it, its output was deleted, and its metrics were not passed on. The user ruled on 2026-11-26 that this does not spend TransXion's §6.4 test split: its one scoring is still the one after the freeze, and its P17 score counts as usual. Since 6b38fbb, `blz train` requires `--score-test` (and rejects `--score-test=false`), `bench/xgb_xcheck.py` scores HI-Small only, and no P15 script reads a test label. |
| D-95 | P16 H1 (commit `7413686`, attempt `h1b`) enables the slab SCC filter by default for clean `tcyc` on CPU (`include/blz/slab_scc.hpp`, `src/ir/plan.cpp`, `src/codegen/cpu_emitter.cpp`, `src/runtime/chunk_driver.cpp`). Slab width is `W = δ` with int64 floor division `slab(t) = floor(t / δ)`; slab graph `G_k = [e_lo, e_hi)` covers `{k-1, k}` (timestamps in `[(k-1)δ, (k+1)δ)`). Labels `comp[0..n-1]` (uint32) are built per run inside `M` via core-compacted iterative Tarjan SCC (sources `UINT32_MAX`, sinks `0`, isolated core `1`, core SCCs `2..num_sccs+1`) and certified on every slab edge (`verify_slab_scc_cert`: `comp[dst] <= comp[src]`, throwing `SlabCertError` on violation). A chunk-shared rolling-batch `SlabSccCache` caps `comp` storage to 64 MiB (at most 64 slots: 7 slots / 58 MiB on HI-Medium `clean_default`, 5 slots / 41.5 MiB on `clean_wc_hi_medium`) and reuses per-thread `SlabSccScratch` buffers across batches. On HI-Medium, `W = δ` cuts `tcyc` from 15.853 s to 1.163 s (0.974 s build, 0.113 s DFS, 91.9 % triggers filtered) on `clean_default` and from 47.032 s to 1.558 s (1.194 s build, 0.290 s DFS, 89.0 % triggers filtered) on `clean_wc_hi_medium`, raising `M` speedups to 1.91× (35.023 -> 18.299 s) and 1.67× (124.759 -> 74.845 s) with peak RSS 2,420 and 2,467 MiB. Narrower `W = δ/2` is ruled out by Amdahl's law (residual DFS is 0.11–0.29 s while build is 0.97–1.19 s). Attempt `h1a` dispatched one OpenMP region per slab and slowed TransXion +8.4 % (0.488 s across 365 slabs); `h1b` dispatches one OpenMP region per loaded batch (`for_each_slab_batch`), bringing TransXion `tcyc` to 0.035 s vs 0.033 s baseline (`M` 0.472 s, noise) with no dataset-specific gate. |
| D-96 | H1's L1 V-proof is `verify/lean/Blz/SlabScc.lean` (7 main theorems covering `slab_floor_div`, window/trigger containment, monotone closed walks, greedy `tcyc` preservation, and row invariance) with 7 proof mutants (#49–55). At `7413686`, `verify/algorithms.sh --mutants` passes (39 main theorems, no sorry, 55/55 proof mutants killed) and `blzc_snapshots` passes, so `/verify-algorithms` moves its sync commit from `b5b70af` to `7413686`. H1 adds T4 contract `Contract::slab_scc`, `slab_scc` path hits in `fuzz_diff` and `verify/codegen.sh`, 6 unit tests in `tests/unit/test_slab_scc.cpp` (including a planted split-component V-cert test), negative-timestamp slab interval checks in `L3 arithmetic`, and 5 code mutants in `verify/mutants.py` (`slab_range_no_prev`, `slab_cache_stale_clear`, `slab_root_inverted`, `slab_binding_inverted`, `slab_floor_div_trunc`). At `7413686`, `verify/codegen.sh rel dev rel-noopt` passes 26/26, `verify/codegen.sh --only='rel-cuda/hybrid*/clean_all/*' rel-cuda` passes 3/3, `ctest --preset rel-cuda` passes 246/246, `l3_random` passes, and `verify/mutants.py --escape` catches 5/5 H1 code mutants where recorded (confirming `slab_floor_div_trunc` escapes L2 and T4 and is caught by L3). Because CUDA-only L2 checks and prior non-H1 code mutants were not rerun on unchanged CUDA code, `/verify-codegen`'s sync commit stays at `3a02e81` (as in D-88). |
| D-97 | **Resolved by the user on 2026-11-29.** §4.4 item 4 asks for a dense 10,000-graph fuzz-diff per kept change. H2 ran its run on `clean_default` (D-99) and H3 on its four count blocks (D-101), to stay under the 1 h cap. H1's record (D-96) has none. In place of a per-attempt `clean_all` run, the user chose one dense 10,000-graph fuzz-diff on `clean_default` at P16's final code (`9f70755`): 0 mismatching rows over 2,053,897 edges in 2,250 s (`build/p16/p16_exit_vdiff.{json,log}`), with path hits in every path H1–H3 changed (sweep 16,431,176 rows, 3,910,124 tie-skipped and 7,159,820 range-rank; slab SCC 482,684 triggers and 5,693,982 bindings filtered; SG filter 951,302 triggers and 1,115,204 bindings filtered). The zeroed direct store runs only through the chunk driver, which plain fuzz-diff skips. L2's `l2-smoke-cpu-chunks` check (bound `m=4,n=4,t=3`, `--chunk-rows 1,2,3`) covers it, clean on the unmutated code at `9f70755` and catching `sweep_direct_wrong_val` there (`build/p16/h3h8_r3_mutant.json`), and so does the parity unit test in `tests/unit/test_sweep.cpp`. A 200-graph dense `clean_all` sample took 254.5 s with 0 mismatches (`build/p16/p16_exit_vdiff_sample.{json,log}`), putting 10,000 graphs at about 3.5 h. No P16 change touches the blocks only `clean_all` has (lcyc, tchain, gs, fan_total, fan_oneway_out, vstats): the sweep runs only the four clean count patterns, and the zeroed store is set only for them. The sparse 10,000-graph runs on `clean_all` and L2 cover those blocks. |
| D-98 | P16 H2 (commit `655a96e`, attempt `h2a`) enables the fallback degree-2 filter by default for clean `sg` (both gather and scatter roles) and `sg_ord` on CPU (`include/blz/primitives.hpp`, `src/ir/plan.cpp`, `src/codegen/cpu_emitter.cpp`). For every trigger with a non-empty first binding scan (`r_e1.lo != r_e1.hi`), the filter checks `PCsrView::degree >= 2` and `TCsrView::has_two_distinct` on the trigger-fixed intersection endpoint (`W.in` in gather and `sg_ord`, `S.out` in scatter), hoisting that endpoint's window range out of the binding loop. For each binding, it checks `PCsrView::degree >= 2` and `TCsrView::has_two_distinct` on the varying endpoint (`S.out` in gather and `sg_ord`, `W.in` in scatter) and reuses both ranges in the intersection. Checking `r_e1.lo == r_e1.hi` before the fixed endpoint avoids extra binary searches on empty-binding triggers (95.3 % of TransXion triggers), so TransXion speeds up 7.5 % (0.472 s to 0.437 s) with no dataset-specific gate. Testing `has_two_distinct` without excluding the other endpoint was chosen over a 3-distinct exclusion check (`Distinct3`): it is both faster on HI-Medium (gather 4.210 s vs 4.225 s, scatter 2.891 s vs 2.988 s at 143 h) and unconditionally sound under both `SelfLoops::drop` and `SelfLoops::keep`. On HI-Medium, `h2a` cuts `sg` from 9.110 s to 1.433 s and `sg_ord` from 2.587 s to 0.792 s on `clean_default` (M 18.299 s to 8.727 s, -52.3 %, 4.01× baseline, peak RSS 2,412 MiB), and cuts `sg` from 46.346 s to 7.121 s and `sg_ord` from 21.501 s to 4.436 s on `clean_wc_hi_medium` (M 74.845 s to 18.391 s, -75.4 %, 6.78× baseline, peak RSS 2,463 MiB). Because `h2a` already meets the 4× Amdahl budget on both primary workloads with zero added memory, slab pair marks (`h2b`) are not built. (D-97 records the dense V-diff scope.) |
| D-99 | H2's L1 V-proof is `verify/lean/Blz/SgFilter.lean` (7 main theorems covering `hasTwoDistinct_iff`, `pcsrDegree_ge2_of_two`, `ordInter_subset_unord`, unordered and ordered completeness, and `min_size = 2` trigger and binding emit invariance) with 6 proof mutants (#56–61). At `655a96e`, `verify/algorithms.sh --mutants` passes (46 main theorems, no sorry, 61/61 proof mutants killed) and `blzc_snapshots` passes, so `/verify-algorithms` moves its sync commit from `7413686` to `655a96e`. V-cert needs no runtime certificate because every filter consumes only verified window primitives (`TCsrView::range`, `TCsrView::has_two_distinct`, `PCsrView::degree`, checked by T4 contracts `list`, `range` and `sg_deg2`). H2 adds `Contract::sg_deg2`, `sg_filter` path hits in `fuzz_diff`, `blz measure`, `verify/codegen.sh` and L3's random-graph test (`tests/unit/test_l3.cpp`; `l3_random` at `BLZ_L3_SCALE=10`: 65,544 rows, 19,574 triggers and 4,883 bindings filtered) and the CPU metamorphic runs on `clean_default` (`build/p16/h2_r2_metamorphic.json`: 2,000 dense graphs filter 95,337 triggers and 110,978 bindings, 2,200 sparse graphs 244,416 and 132,361). The metamorphic report now records H1's slab SCC counters too (50,925 / 121,554 dense, 119,541 / 32,185 sparse), which closes that H1 follow-up, and 5 code mutants in `verify/mutants.py` (`sg_has_two_distinct_ge3`, `sg_has_two_distinct_eq`, `sg_pcsr_degree_minus1`, `sg_filter_trig_inverted`, `sg_filter_bind_inverted`). At `655a96e`, `verify/codegen.sh rel dev rel-noopt` passes 26/26, `verify/codegen.sh --only='rel-cuda/hybrid*/clean_all/*' rel-cuda` passes 3/3, `ctest --preset rel-cuda -L fast` passes 246/246, `l3_random` passes, V-diff passes with 0 mismatches on HI-Small, TransXion, 10,000 dense fuzz graphs on `clean_default` (D-97), 10,000 sparse fuzz graphs on `clean_all` and 4,200 metamorphic graphs on `clean_default`, and `verify/mutants.py --escape` catches 5/5 H2 code mutants where recorded. Because CUDA-only L2 checks and prior non-H2 code mutants were not rerun on unchanged CUDA code, `/verify-codegen`'s sync commit stays at `3a02e81` (as in D-88 and D-96). |
| D-100 | P16 H3 (commit `67d980c`, attempt `h3c`) removes the measured CPU count-block limiters in `include/blz/{primitives,registry,sweep}.hpp`, `src/codegen/cpu_emitter.cpp` and `src/runtime/{cpu_backend,chunk_driver}.*`. Profiling `fan_in`, `fan_out`, `deg_in` and `deg_out` on HI-Medium (12 threads, `build/p16/prof_h3_h8`, `prof_h3_detail`, `prof_h3_opt`) showed that D-79 already runs each sweep once (`whole = true`, not 31 times) and that pure counting takes only 43–64 ms per block (213 ms total; H3's §5.3 interval-sum with `prev_same` cannot beat the O(len) two-pointer sweep on CPU, and H6's two-phase radix scatter was slower at 300–321 ms vs 177–223 ms direct store). Instead, the 1.850 s of sweep `mine_seconds` went to: (1) random DRAM reads of `g.src[e]` and `g.dst[e]` inside `emit` (~751 ms total) when `sweep_count` already holds `(x, l.nbr[j], l.ts[j])` sequentially; (2) `RowSink::emit` read-modify-write `row[0] += size` (~254 ms) when `ChunkDriver` just zeroed the buffer for a single `one_instance` pattern; (3) dead 128 MB `triggers(count)` allocation in `mine_cpu` (~45–70 ms/block); and (4) `sweep_order`'s serial counting sort (~56 ms total). `h3c` passes `(x, l.nbr[j], t)` directly to `emit`, adds `BlockOut::zeroed` / `RowSink::zeroed` direct count stores (set only by callers that zeroed `out`, keeping L3's pre-filled saturation test on the additive path), hoists the whole-range check, skips `triggers` allocation for sweep-only blocks, uses `count = hi - lo` range-rank for `!Distinct && TrivialKeep`, reuses the window count across timestamp tie groups `[j, hi)` under timestamp visibility, and replaces `sweep_order` in `sweep_count` with heavy-first scheduling (`len >= 4096`, `nowait` into light nodes). On HI-Medium, `h3c` cuts the four count blocks' `mine_seconds` from 1.850 s to 0.732 s (-60.4 %, 2.53×): `deg_in` 0.172 s, `deg_out` 0.163 s, `fan_in` 0.202 s, `fan_out` 0.195 s; `M` drops from 8.727 s to 7.858 s [7.821, 7.888] (-10.0 %, 4.46× baseline, peak RSS 2,417 MiB) on `clean_default` and from 18.391 s to 17.749 s [17.609, 17.870] (-3.5 %, 7.03× baseline, peak RSS 2,446 MiB) on `clean_wc_hi_medium`, while HI-Small drops -17.1 % / -8.2 % and TransXion -20.6 % with zero guard regressions and identical row hashes on all 9 workloads. Attempts `h3a` and `h3b` were logged as reverted/superseded due to post-build thermal/THP drift (`index` 3.663 s) and transient `vivaldi-bin` foreign load (93–96 %, max 192 %). |
| D-101 | H3's L1 V-proof extends `verify/lean/Blz/Sweep.lean` with `range_rank_count` (`TrivialKeep`, non-distinct count = `hi - lo`) and `tie_group_same_count` (timestamp-visibility tie-group `[j, hi)` count invariance and strict progress) plus 3 proof mutants (#33–35 in `verify/lean/mutants.py`). At `67d980c`, `verify/algorithms.sh --mutants` passes (48 main theorems, no sorry, 64/64 proof mutants killed) and `blzc_snapshots` passes, so `/verify-algorithms` moves its sync commit from `655a96e` to `67d980c`. V-cert needs no runtime certificate because `sweep_count` consumes only verified T-CSR arrays (T4 `list`). H3 adds `SweepStats` path-hit counters (`direct_writes`, `tie_skipped`, `range_rank_rows`) across `fuzz_diff`, `blz measure`, `verify/codegen.sh`, L3 (`tests/unit/test_l3.cpp`; `l3_random` at `BLZ_L3_SCALE=10`, `build/p16/h3_l3_random.log`: `L3 chunks` hits 540,628 sweep rows, 110,312 direct, 188,110 tie-skip, 74,884 range-rank; `L3 random` hits 398,736 sweep rows, 50,572 tie-skip, 45,440 range-rank), and `metamorphic` (`build/p16/h3_vdiff.log`: 2,000 dense graphs hit 1,405,040 direct, 370,838 tie-skipped, 702,520 range-rank; 2,200 sparse graphs hit 1,710,004 / 378,844 / 855,002), a unit test in `tests/unit/test_sweep.cpp` covering heavy nodes (`>= kHeavySweepLen`) and direct zeroed writes, and 4 new code mutants in `verify/mutants.py` (`sweep_range_rank_off1`, `sweep_tie_skip_overstep`, `sweep_direct_wrong_val`, `sweep_direct_offset`). At `67d980c`, `verify/codegen.sh rel dev rel-noopt` passes 26/26, `verify/codegen.sh --only='rel-cuda/hybrid*/clean_all/*' rel-cuda` passes 3/3, `ctest --preset rel-cuda -L fast` passes 247/247, `l3_random` passes, `verify/mutants.py --escape` catches 5/5 sweep mutants (the 4 new H3 mutants plus `sweep_evict_le`) where recorded, and V-diff passes with 0 mismatches on 10,000 dense fuzz graphs on the 4 changed clean count blocks (direct and `--chunk-rows 3,1000`, `build/p16/h3_vdiff.log`, reusing `h2a`'s unchanged `sg`/`sg_ord`/`tcyc` 10k dense run per the no-rerun rule; D-97 settles the scope), 10,000 sparse fuzz graphs on `clean_all`, 4,200 metamorphic graphs on `clean_default`, and HI-Small/TransXion/HI-Medium exact hashes. `/verify-codegen`'s sync commit stays at `3a02e81` (as in D-88, D-96, D-99). |
| D-102 | P16 H8 (commit `2aab445`, attempt `h8a`; new hypothesis under §5.5 step 2 grounded in index build's 39.6 % share of `M` at `h3c`) adds a byte-identical parallel bucketed `GraphIndex` builder (`src/graph/index.{hpp,cpp}`). Profiling `GraphIndex` construction on HI-Medium (12 threads, `build/p16/prof_h3_h8`) showed 2,799 ms of 3,122 ms (89.7 %) went to single-threaded `build_tcsr` (scatter 2,206 ms, `prev_same` 273 ms, histogram 216 ms, single-threaded zeroing 102 ms), while parallel `build_pcsr` took 301 ms (9.6 %). `GraphIndex` now uses `std::unique_ptr<T[]>` allocated via `std::make_unique_for_overwrite` (avoiding single-threaded zero-fill while preserving exact `GraphIndex::bytes()`) and dispatches to `build_dir_parallel` when `m >= 8192` outside an existing OpenMP parallel region (`IndexBuild::auto_select`; tiny graphs keep the serial builder). Inside one OpenMP parallel region per direction (fixing `actual_nt = omp_get_num_threads()` across passes so nested calls stay exact): Pass 1 counts per-thread node buckets (`B <= 128`, power-of-2 width `W`); Pass 2 scatters edges in thread-major bucket order into a compact 16-byte AoS buffer preserving exact `eid` order; Pass 3 processes buckets heaviest-first in L2/L3 cache, counting-sorting into T-CSR and fusing `prev_same` + P-CSR run generation via `(nbr << 32) | pos` keys with `std::sort` (`d < 2048`) and 4-pass 8-bit LSD radix sort (`d >= 2048`); the temporary buffer is freed before allocating P-CSR pair arrays, and Pass 4 finalizes `p.off`, `p.nbr` and `p.run`. On HI-Medium, `h8a` cuts index construction from 3.114 s to 0.627 s (4.97×; 3.083 s to 0.608 s standalone), dropping `M` from 7.858 s to 5.300 s [5.157, 5.343] (-32.5 %, 6.61× baseline, peak RSS 2,590 MiB) on `clean_default` and from 17.749 s to 15.314 s [15.092, 15.493] (-13.7 %, 8.15× baseline, peak RSS 2,672 MiB) on `clean_wc_hi_medium`. All 9 of 9 CPU and CUDA workloads speed up (HI-Small CPU -28.4 % / -15.4 %, TransXion -24.8 %, CUDA -20.4 % / -11.2 % / -17.4 % / -4.7 %) with identical row hashes on every workload. |
| D-103 | **Confirmed by the user on 2026-11-29:** producer-identity verification for H8 (`2aab445`, tests finalized at `991d1c3`) under §4.4's intent. Because every downstream consumer (CPU, CUDA, hybrid, fusion, packing, vstats, chunk driver) reads only `GraphView`'s T-CSR and P-CSR arrays and `GraphIndex::bytes()`, an index whose 10 arrays and byte count are byte-identical to the unchanged serial builder's computes identical rows by substitution without rerunning the full row suite. Evidence recorded for exact byte-identity (`GraphIndex::arrays_equal`, `arrays_fnv1a`, `bytes()`): (1) T4 `Contract::parallel_build` (`src/graph/index_contracts.{hpp,cpp}`) checks `IndexBuild::parallel` against `IndexBuild::serial` on every canonical graph of bound A (`m=5,n=5,t=4`, 3,105,502 graphs × 2 self-loop modes = 6,211,004 checks, 0 violations, `build/p16/h8_t4_a.log`) and under ASan+UBSan (`build/dev`, `m=4,n=4,t=3`, 58,238 checks, 0 violations, `build/p16/h8_t4_dev.log`); (2) `tests/unit/test_index.cpp` checks 200 dense + 200 sparse fuzz graphs (both self-loop modes), empty/all-self-loop edge cases, and a 9,000-edge multi-byte hub (`n = 70,000`); (3) `L3 H8` (`tests/unit/test_l3.cpp`, `BLZ_L3_SCALE=10`, `build/p16/h8_l3_identity.log`) runs 600 multi-threaded (4-thread) parallel builds including 146 radix-hub builds (`d >= 2048`), 0 mismatches; (4) `build/p16/check_h8_datasets` (`build/p16/h8_dataset_hashes.log`) checks `arrays_fnv1a()` and `bytes()` on HI-Small, TransXion and HI-Medium in both `SelfLoops::drop` and `SelfLoops::keep` at 12 threads, 6/6 MATCH with `built_parallel() == true`; (5) `ctest --preset rel -L fast` passes 218/218; (6) 3/3 H8 code mutants in `verify/mutants.py` are caught where recorded (`h8_parallel_dedup_dropped` and `h8_parallel_prev_same_off1` by `t4-smoke` at 2 edges; `h8_radix_skip_byte0` by `l3`, escaping `t4-a` per `build/p16/h8_mutants.json` and `h8_mutants_all.json`); and (7) E19's 9/9 workloads match baseline row hashes. `/verify-codegen`'s sync commit stays at `3a02e81`. After sol-loop's round 2, `build_dir_parallel` catches an exception in any step of its OpenMP region and rethrows it after the team joins. Under `ulimit -v` on HI-Small, the old builder aborted with `std::terminate` (rc 134) and the new one reports `std::bad_alloc` (rc 2). The identity checks were rerun on that code: T4 bound A 6,211,004 `parallel_build` checks, 0 violations (`build/p16/h8_t4_a_r2.log`); L3 H8 600 parallel builds, 132 radix hubs, 0 mismatches (`h8_l3_identity_r2.log`); the 6 dataset array hashes unchanged (`h8_dataset_hashes_r2.log`). |
| D-104 | P16 H4 (compact output, §5.3) is ruled out on CPU by recorded measurement (attempt `h4a` logged in `decision.tsv` via `e19.py reject`). Under R7, count blocks already emit one `uint32` per row; on the three sparse histogram blocks (`sg`, `sg_ord`, `tcyc`), median `sink_seconds` is 0.250 s (`clean_default`, 2.9 % of `M`) and 0.257 s (`clean_wc_hi_medium`, 1.4 %) at `h2a`, and 0.254 s (4.8 %) and 0.262 s (1.7 %) at `h8a`. Even combining histogram `sink_seconds` with 100 % of per-run unattributed chunk buffer zeroing and driver overhead across all seven blocks (`other` median: 0.182 s / 0.180 s at `h2a`; 0.185 s / 0.183 s at `h8a`), the hard upper bound on CPU is <= 0.432 s / 0.437 s (5.0 % / 2.4 % of `M`) at `h2a` and <= 0.439 s / 0.445 s (8.3 % / 2.9 % of `M`) at `h8a`. Because §5.1 still requires delivering the decoded row contract and computing exact FNV-1a hashes (which D-78 already accelerates over 32-byte zero runs), realistic CPU savings are ~0.10–0.15 s (< 3 % of `clean_default`, < 1 % of `clean_wc`), below H4's encode/decode and §4.4 verification cost. A CUDA H4 remains out of scope for this CPU run and stays a choice for the user. |
| D-105 | **Gate G-LEGACY (§3.4), decided by the user on 2026-11-29: retire the legacy semantics.** The measured cost in the code the hillclimb touched is small. H1 and H2 are gated to the clean family by the planner, and H3's sweep and H8's index builder serve legacy profiles with the same code, where `SelfLoops::keep` is one branch. The user retires them anyway. One subtraction task after P16 deletes the legacy path and its oracle and keeps the recorded hashes and golden files (AC-V3-0's outputs stay readable in `results/`). V2 D-43's reachability pruning is legacy-only (D-60) and goes with it. After H1 it still cut HI-Small `v1_default` cpu from 1.655 s to 1.548 s (`build/p16/d43_d44_check.json`). |
| D-106 | **V2 D-44's hybrid backend is deleted after P16, decided by the user on 2026-11-29.** After H1, HI-Medium `clean_default` took 18.58 s on the hybrid (`build/p16/d43_d44_check.json`) against 18.30 s CPU-only (D-95), and the hybrid's tcyc took 6.49 s against CPU's 1.16 s, because the hybrid uses no H1–H3 path. CPU-only is now 5.30 s. The deletion goes in the same subtraction task as D-105. E13's results stay recorded. |
| D-107 | P16's exit verification. `verify/algorithms.sh --mutants` passes at `9f70755` (48 main theorems, no sorry, 64/64 proof mutants, `build/p16/p16_exit_l1_full.log`), so `/verify-algorithms` moves its sync commit from `67d980c` to `9f70755`. The only covered change since `67d980c` is the deletion of `sweep_order`, which COVERAGE.md never named. The user moved `/verify-codegen`'s full run (about 108 min at P14) to after D-105 and D-106's subtraction, because the subtraction rewrites the legacy and hybrid checks it covers. Its sync stays at `3a02e81`, and CUDA L2 at full bounds stays unrun since P14 until then. Open follow-ups from the P16 reviews, none a row bug: H1's scratch reuse after an out-of-memory error and a slab-rollover unit test; H2's count-sink direct caller and the tied-copies scan cost; H3/H8's stream-visibility proof mutant that breaks the proof script rather than the claim, H8 hit counts that record the builder and not the team size, L3's radix-hub count under `drop`, and the direct-offset mutant that can write out of bounds; exception safety in the serial `build_pcsr_serial`. The hybrid follow-ups lapse with D-106. |
| D-108 | **D-105's and D-106's subtraction, done in three commits on `3f7b780` (P17 prep).** `2cd575e` deletes V2 D-44's hybrid: `src/runtime/hybrid.*`, `Backend::hybrid` and `--cpu-threshold`, the CUDA miner's hybrid side (`mine_subset`, `mine_split`, blocking sync), `bench/e13.sh` and `e13_report.py`, `test_hybrid.cpp`, and the hybrid checks of `verify/codegen.sh`, `verify/mutants.py` and ctest. `e6f9a25` deletes V2 D-43's reachability pruning: `include/blz/reach.hpp`, `Params::reach_prune`, `PatternInfo::cpu_reach`, the emitted `<pattern>_trigger_reach`, `--reach-prune`, T4's `search` contract, `test_reach.cpp`, Prune.lean and its proof mutants, and the code mutants `reach_range_lo`, `reach_rounds_from_1`, `search_stale_mark` and `keep_eq`. `48b7e0e` retires the legacy semantics: the 13 specs in `patterns/` (only `patterns/clean/` is left) with their snapshots and IR dumps; the legacy oracle (`src/oracle/oracle.*`, `profile_oracle.*`) and vstats (`src/runtime/vstats*`); E402 registration (`src/runtime/registration.*`), the v1 configs (`configs/features_*.yaml`) and `--config`; the 12 legacy profiles and 3 legacy test profiles (a profile must now say `family: clean`); `blz fuzz`, `blz vstats` and `blz export-edges`; stream visibility and `SelfLoops::keep` on every mining path; `tools/gfp/`; the bench scripts that ran only legacy profiles (`bench/{e2.sh,s7.sh,ac1_cpu.sh,ac1_cuda.sh,e10.py,e11.py,p7_contracts.py,p10_semantics.py,p11_checks.py,dg2/e8.py}`; `a30.sh` and `a30_remote.sh` keep only P13's campaign and `p15_chunks.py` drops its AC-V3-0 run); the legacy-only unit tests; the legacy checks of `verify/codegen.sh` (every check now runs on `clean_all`) and `verify/mutants.py` (one run per check; `order_keep_le` is retargeted to clean sg_ord's `<=` as `order_keep_lt`, 38 code mutants down to 34); and Lean's four legacy theorems with their proof mutants. `git diff --stat 3f7b780..48b7e0e`: 237 files, +1,631 / −14,036, net −12,405 lines. **Last runnable at `3f7b780`:** the legacy profiles and AC-V3-0's hashes (which stand in `results/`), E16's legacy runs, the hybrid and E13, pruning, and the rows AC-V3-2 moved to `tools/gfp`, which now live in history there. **Kept on purpose:** `results/`, `tests/golden/*.json` (no test reads them now) and `configs/dg2_frozen.yaml` (a frozen record, unread); the primitives' general bounds (`max_eid` and `kNoUpper` in `range`, `head_range`, `pair_exists` and `pair_latest`), which T4 checks and into which the generated code passes `kAnyEid` and `t`; Lean's generic strict `Order.lt`, which the emitter can still lower; `SelfLoops::keep`, which H8's builder, T4 and the index tests use; the clean oracle's quirks Q1–Q10 for E16 and `blz mine --quirks`; `blz coverage` (E9), `blz bench` and `bench_cuda`; `bench/e16.py`'s clean runs and `clean`, and the parts of `bench/dg2/{ladder,ledger,blzg}.py` that e16, e17, e19 and ctest's `dg2_ledger_selftest` import; the report scripts that read recorded results (`bench/{e2_table2,e4_report,e5_report,e12_report,s5_report,s7_report,p15_wc}.py`); `SplitRule::legacy_hi_small`, a split name. **Checks at `48b7e0e`** (logs in `build/p16/sub_logs/`): `ctest --preset rel-cuda -L fast` 191/191 with `blzc_snapshots` (`ctest_fast_u3b.log`); `verify/algorithms.sh --mutants` 39 main theorems, no sorry, 55/55 proof mutants (`l1_full_48b7e0e.log`), so `/verify-algorithms` moves its sync commit from `9f70755` to `48b7e0e`; `blz index-contracts --bound m=4,n=4,t=3` 645,226,440 queries, 0 violations, 423,224 triggers filtered by slab SCC (`smoke_t4_48b7e0e.log`); `blz fuzz-diff --bound m=4,n=4,t=3` on `clean_all`, cpu and cuda, 0 mismatching rows, every block nonzero, cpu 2,766,192 sweep / 691,548 slab-scc / 1,383,096 sg-filter rows, cuda 8,987,268 light / 4,497,918 heavy triggers (`smoke_fd_{cpu,cuda}_48b7e0e.log`); `blz metamorphic --seeds 0:20` on `clean_all` on the oracle, cpu and cuda, 0 mismatching rows (`smoke_meta_*_48b7e0e.log`); `verify/mutants.py order_keep_lt` caught by `l2-smoke-cpu` at 4 edges (`mutant_order_keep_lt.{log,json}`); E19 `measure sub1 --set all` then `judge sub1`: every block hash equals the baseline's, no cell regressed, verdict NOISE (`e19_{measure,judge}_sub1.log`; `keep`, `reject` and `report` not run). The three CPU cells it calls slower than `h8a` (HI-Medium `clean_wc_hi_medium` +13.6 %, `clean_default` +5.2 %, HI-Small `clean_wc_hi_small` +3.5 %) ran under foreign load. An interleaved A/B of the `3f7b780` and `48b7e0e` binaries gives HI-Medium `clean_default` 5.53–5.56 s on both, but the four count blocks 4–9 % slower on `48b7e0e` with identical machine code for their sweeps (`ab/`); that is open. `/verify-codegen`'s full run (D-107) is still owed, and its sync stays at `3a02e81`. **Round 1** (the review's findings S1–S9; four code commits on `9a71ccb`, `git diff --shortstat 9a71ccb 6559104`: 170 files, +917 / −1,505). `06533a7` (S2, S3): the frontend rejects every family but `clean` (E101, `e101_family_legacy` and `e101_family_missing` are new invalid specs); `dsl::Family`, the IR's `family`, `lower_open` and `visibility`, `PatternInfo::{family, visibility}`, `is_clean`, E403's legacy-pattern check, the manifest's `visibility_pin` and the planner's family tests on H1 and H2 go, and E206/E207 hold for every spec; `Params::ts_visibility` and the stream branches go from the generated CPU and CUDA prologues (`vis_e = kAnyEid`, `vis_t = t`) and from `sweep_count` (the window ends at the first ts > t, the tie group at hi); the snapshots and IR dumps change in comments, the prologue and the registry only; Lean's Sweep model drops `tsVis` and `eid`, `sweep_correct` and `tie_group_same_count` drop `heid` (and `hts`), its stream mutant goes and the tie-group mutant now moves the group's end (54 proof mutants); COVERAGE.md follows and drops `Search`. `2e64385` (S9): `write_npy_i64` and its test go; the uint32 reader's wrong-dtype fixture is written as float64. `cc00acc` (S1, S4): `whole_offset_rows` (D-79's whole sweep buffer put at an offset in rows, not cells) is invisible on `clean_all`, whose sweep blocks have one cell, so the cpu ladder gains `l2-smoke-q8-chunks` (fuzz-diff on `clean_e16_q8`'s histogram sweep blocks through the chunk driver at `m=3,n=3,t=2`, chunks of 1, 2 and 3, about 0.1 s) and the mutant is recorded there; `bench/e20.py`'s COVERS gains `cpu-chunks`, `cuda-chunks` and `cuda-fuse-pack-chunks`. `6559104` (S5–S7): `bench/dg2/ladder.py` keeps only the pieces e16 and the P15 preflight import (its rung runner, R4 and R5's `blz mine` of DG-2 profiles and R6 and R7's tools/gfp go); `bench/e16.py` no longer mines `v1_e16` or calls `blz vstats`, and its report drops the v1 check, v1_e16's fit and the DG-2 ledger reproduction (the recorded `results/e16_clean*` stand); the A30 campaign writes a fresh `results/a30_hashes_<tag>.json` per run (tag: the UTC start, `BLZ_RUN_TAG`), refuses an existing one and judges only its own entries, so P13's `results/p13_a30.json` is never written. The docs commit (S8) drops `registration.cpp` and `vstats.cpp` from `/verify-codegen`'s table and sends its CUDA example to `build/rel-cuda/blz`, fixes §4.4 item 6 (the registry's default profile has every block, `lcyc` included) and drops pruning from T3. **Checks at `6559104`** (logs in `build/p16/sub_logs/`): `ctest --preset rel-cuda -L fast` 191/191, `blzc_snapshots` included (`ctest_fast_6559104.log`); `verify/algorithms.sh --mutants` 39 main theorems, no sorry, 54/54 proof mutants killed where recorded (`l1_full_6559104.log`), so `/verify-algorithms` moves its sync from `48b7e0e` to `6559104`; `blz index-contracts --bound m=4,n=4,t=3` 645,226,440 queries, 0 violations; `blz fuzz-diff --bound m=4,n=4,t=3` on `clean_all`, cpu and cuda, 0 mismatching rows, path hits equal to `48b7e0e`'s; `blz metamorphic --seeds 0:20` on `clean_all` on the oracle, cpu and cuda, 0 mismatching rows (`smoke_*_6559104.log`); `verify/mutants.py whole_offset_rows` caught by `l2-smoke-q8-chunks` at 2 edges, the baseline passing every rung up to it (`mutant_whole_offset_rows.{log,json}`). Row identity, hashes only: each of E19's nine cells mined once (`blz measure --reps 1 --chunk-rows 1048576`, every trigger) gives all 63 block hashes equal to the incumbent `h8a`'s `block_hash` in `build/p16/incumbent.json` (`rowid_6559104{.json,.log,_compare.txt}`). **Open:** the primitives keep `max_eid` and search it even at `kAnyEid`; `verify/codegen.sh` has no `clean_e16_q8` chunk check, so only the mutant ladder sees `whole_offset_rows`; the A30 download still overwrites `results/ac_v3_1_a30.json` and `ac_v3_1_a30_logs.tgz`, and AC-V3-1's wrapper reuses a stale summary (a follow-up); and the count blocks' 4–9 % A/B gap above. After sol-loop's round 2, `bench/dg2/ladder.py` also drops `Features`' tools/gfp manifest branch, the uncalled `fit()` and the v1 profile constants, and `r0_recipe()` returns only the XGBoost settings E16 uses; `bench/e16.py` writes a rerun to `results/e16_clean_rerun.{json,md}` and `results/e16_clean_rerun_transxion.{json,md}`, so the recorded E16 reports, which hold the v1 comparison no rerun can make, are never overwritten. After round 3, `Features` no longer skips its CSV check for DG-2's smoke stand-ins, and `recipe_columns` loses its `set_name` parameter and the F1, F2 and `all` branches, since every caller asks for the base columns only. The recipes lose their unused `features` and `family` fields. |
| D-109 | `/verify-codegen`'s full run, which D-107 moved to after D-108's subtraction, passes at `de899c3`. Its code is that of `6559104`, and the later commits change only bench Python and docs. It ran with the four builds rebuilt (rel, rel-cuda, dev, rel-noopt) in 81 min (`build/p17_verify/`): `verify/codegen.sh` passes 17 of 17 L2 checks in 31 min, all on `clean_all` with 0 mismatches. rel runs cpu at bounds A and B, cpu-limit1 and cpu-chunks of 3 and 1000 at A, cpu-chunks of 1, 2 and 3 at m=4,n=4,t=3, and index-contracts at A (159,558,154,216 queries). rel-cuda runs cuda, cuda-fuse-pack, cuda-chunks of 1000 and cuda-fuse-pack-chunks of 1000 at A, plus cuda-limit1 and the CUDA chunks of 1, 2 and 3 at m=4,n=4,t=3. dev runs cpu-alone and index-contracts under ASan and UBSan, and rel-noopt runs cpu and cpu-limit1 at A. `l3_random` passes on rel-cuda (80 s), and `verify/mutants.py --escape` catches 34 of 34 code mutants where recorded (2,799 s), `whole_offset_rows` by the new `l2-smoke-q8-chunks`. This closes the gap D-96, D-99, D-101 and D-103 left: CUDA L2 at full bounds and the mutants written before P16 now run on P16's code. `/verify-codegen` moves its sync commit from `3a02e81` to `de899c3`. |
| D-110 | **P16 stays open; the incumbent is re-measured at HEAD (`head0`).** The user kept P16 open on 2026-11-30 for more attempts, starting with H9, the slab SCC build schedule. `bench/e19.py rebase` (`a9d788d`, `70d8e4e`) moves the incumbent to a measured record of committed code that changed without an attempt, and needs both primary cells, every measured cell valid and none regressed. `head0` at `70d8e4e` (code of `6559104`) has every row hash and trigger count equal to the baseline, and every cell is 9 to 26 % faster than h8a's record, CUDA included: HI-Medium cpu 4.643 / 13.090 s against 5.300 / 15.314 s. That gap mixes code and machine state and is not split between them. D-108 changed code on both backends after h8a and after sub1 (`48b7e0e`): `06533a7` removed the runtime visibility branches from the generated CPU and CUDA kernels. No kernel, driver or microcode changed. h8a and sub1 ran 6 and 11 h into one boot, and head0 ran 14 min after a reboot. The same code also moves within one boot. head1b, head0's code measured 34 min later, gave 4.521 / 12.672 s (−2.6 % / −3.2 %), and its min-to-max range does not overlap head0's. So each attempt from H9 on is judged against a `rebase` of its base on the primary cells, measured just before it. × baseline figures compare sessions, so they are not same-machine-state ratios. |
| D-111 | **P16 H9 (commit `e828cac`, attempt `h9a`) reschedules `SlabSccCache` batch builds on CPU (`include/blz/slab_scc.hpp`, `tests/unit/test_slab_scc.cpp`).** Limiter profile on HI-Medium `clean_default` (`n = 2,077,023`, 28 slabs, 7.92 MiB/slab, `build/p16/attempts/h9a/limiter_{profile,detail}.txt`): under H1's 64 MiB cap (`batch_cap = 8`, 6 threads), the 28 slabs built in 4 batches (0.408 s, 0.438 s, 0.147 s, 0.001 s; unmodified median 1.004 s), with batch 2 stranding slab 16 (3.02 M edges, 147 ms) on 1 core while 5 cores sat idle (1.11× eff) and batch 1 finishing late on slab 15 (4.95 M edges). Single-batch thread scaling (28 slabs, 1..12 threads) showed 6 physical cores is the optimum (2.422 s at 1T, 1.483 s at 2T, 0.861 s at 4T, 0.797 s at 6T, slowing to 0.854 / 0.904 / 0.870 s at 8 / 10 / 12T because each thread's ~34 MiB working set exceeds the Ryzen 5 3600's 32 MiB L3 and saturates DRAM bandwidth). `h9a` raises `SlabSccCache::kDefaultCompBudget` from 64 MiB to 256 MiB (`<= 64` slots; fits all 28 HI-Medium `clean_default` slabs in 1 batch while leaving `clean_wc_hi_medium` at 5 slots), retains the 6-thread cap for `g.n > 262,144` (keeping 12T on small graphs like TransXion), dispatches slabs within each batch in descending edge-count order (LPT), and initializes per-thread `SlabSccScratch` lazily in parallel inside the OpenMP region (saving ~13 ms serial page-faulting). **Memory bound:** `slots_` <= `max(comp_budget, 4 * g.n)` bytes (256 MiB default; `<= 32` slots / 253.5 MiB at HI-Medium `n`; 221.8 MiB for 28 slots on `clean_default`, 39.6 MiB for 5 slots on `clean_wc`), plus `cap_t <= 6` threads × (`5 * g.n` fixed `flags` + `local_id` = 59.4 MiB at HI-Medium, plus a `4 * |V_touched| + 36 * nc + 4 * |E_core|` dynamic payload, about 145 MiB on `clean_default`, which is not an allocation bound because the vectors keep their capacity across slabs, loose worst case `45 * g.n + 4 * max|E_k|` per thread; ~426 MiB cache+scratch total vs ~269 MiB at 64 MiB). Measured `blz measure` peak RSS: HI-Medium `clean_default` 2,609.8 MiB (+21.9 MiB over `head0`'s 2,587.9 MiB, +52.8 MiB over `head1b`'s 2,557.0 MiB; well under the +512 MiB cap), `clean_wc_hi_medium` 2,670.7 MiB (−39.1 MiB vs `head0`'s 2,709.8 MiB, −8.5 MiB vs `head1b`'s 2,679.2 MiB). **Same-window E19 (`head1b` -> `h9a`):** `head1` collided with a `syncthing` spike (110 % CPU, 0.867 s spread), so `head1b` re-measured HEAD cleanly (4 % foreign load: `4.521 s [4.498, 4.570]` / `12.672 s [12.514, 12.844]`) and rebased the incumbent. `h9a` verdict **KEEP**: HI-Medium `clean_default` CPU `4.521 -> 4.331 s [4.271, 4.517]` (**−4.2 %**, `tcyc` `1.129 -> 0.901 s`, `slab_scc.build_seconds` `0.973 -> 0.745 s`, −23.4 %); `clean_wc_hi_medium` CPU `12.672 -> 12.693 s` (+0.2 %, noise); HI-Small CPU −3.1 % / −1.3 %; TransXion +1.6 % (noise); all 4 CUDA cells within ±0.2 %; all 9/9 row hashes and triggers match baseline. **Verification (logs in `build/p16/attempts/h9a/`):** new multi-slab/multi-thread byte-identity unit test in `tests/unit/test_slab_scc.cpp` passes (47/47 assertions, 12T single-batch and 4T rolling multi-batch byte-identical to 1-slab/1T and fresh per-slab reference) and fails on planted `slab_cache_stale_clear` (`exit 42`, `SlabCertError`); `ctest --test-dir build/rel-cuda -L fast` passes 192/192 (167 s); `verify/mutants.py` catches 5/5 slab mutants where recorded (`mutants.json`, 184 s); `verify/algorithms.sh` quick check passes (39 main theorems, no sorry, 7 s) and hand comparison confirms `SlabScc.lean`'s modelled functions (`slab_floor_div`, `build_slab_runs`, `slab_edge_range`, `verify_slab_scc_cert`, `clean_tcyc_trigger_slab`) are untouched. Full `verify/codegen.sh`, `--mutants` and `verify/algorithms.sh --mutants` wait for P16 exit; sync commits stay at `de899c3` and `6559104`. |
| D-112 | **P16 H10 (commit `2e7229d`, attempt `h10a`) mines `sg`'s gather role and `sg_ord` in one CPU pass (§3.2 R6).** Limiter profile on HI-Medium (12T, standalone harness `build/p16/attempts/h10a/limiter_profile.txt`): on `clean_default`, `sg_gather` takes 0.670 s (51.7 % of `sg`), `sg_scatter` 0.626 s (48.3 %), `sg_ord` 0.677 s, unfused gather+ord 1.347 s vs fused 0.759 s (−0.588 s, −43.7 %, shared prefix 77.1 % of gather, 339.2k mirror `pair_latest` probes); on `clean_wc_hi_medium`, `sg_gather` takes 3.893 s (59.4 % of `sg`), `sg_scatter` 2.659 s (40.6 %), `sg_ord` 4.078 s, unfused gather+ord 7.971 s vs fused 4.223 s (−3.748 s, −47.0 %, shared prefix 65.6 % of gather, 18.31M mirror `pair_latest` probes). `blzc` (`plan_cpu_fusions`, `emit_fused_cpu` in `src/codegen/cpu_emitter.cpp`) emits `fused_cpu.cpp` only when two plans match structurally up to `sg_ord`'s intersection order constraint with full optimizations enabled, so a spec drift emits no fused kernel and the runtime falls back. The runtime unifies `MiningUnit` in `src/runtime/fusion.{hpp,cpp}` across CPU and CUDA; a CPU unit pairs `{sg, sg_ord}` only when both blocks are selected, adjacent in that order (so the streams keep the selection's order; sol-loop round 1, `8008527`), with equal windows and equal `sg_filter`. `ChunkDriver::run_fused` holds two per-slot chunk buffers, runs `mine_cpu_fused` through two `RowSink`s with separate `saturated` counts and shared H2a filter counters, then runs `clean_sg_scatter` into `sg`'s buffer, and delivers both streams in profile order. `--no-cpu-fuse` (`MineOptions::cpu_fuse = false`) keeps the unfused path reachable. **Time attribution in `blz measure`:** `run_fused` splits the shared fused pass time evenly (`fused_s / 2`) across `sg` and `sg_ord` and adds `clean_sg_scatter` to `sg`, so `sum(block_seconds)` stays non-overlapping; `blocks[b].cpu_fuse.fused_seconds` reports the full fused pass time (0.537 s on `clean_default`, 3.689 s on `clean_wc_hi_medium`), slot 0 holds the shared `triggers` and `bindings` counts without double-counting, and `M` is unaffected. **Memory bound:** one extra host chunk buffer of `2^20 × 10 × 4 B = 40.0 MiB` (`row_buffer_bytes` 121.7 to 161.7 MiB), well under the +128 MiB cap over `h9a`. Measured peak RSS on HI-Medium CPU is 2,636.0 MiB on `clean_default` (+26.2 MiB vs `h9a`'s 2,609.8 MiB, +13.5 MiB vs `head2`'s 2,622.5 MiB) and 2,583.9 MiB on `clean_wc_hi_medium` (−86.8 MiB vs `h9a`'s 2,670.7 MiB, −43.0 MiB vs `head2`'s 2,626.9 MiB). **Same-window E19 (`head2` at `65e8239` -> `h10a` at `2e7229d`, `build/p16/attempts/h10a/e19_judge.log`):** `head2` rebased the primary cells cleanly (`4.317 [4.292, 4.540]` / `12.744 [12.390, 13.240]`, noise vs `h9a`). `h10a` verdict **KEEP**: HI-Medium `clean_default` CPU `4.317 -> 3.921 s [3.829, 3.980]` (**−9.2 %**, `sg+sg_ord` `1.671 -> 1.185 s`, fused pass 0.537 s, scatter ~0.484 s); `clean_wc_hi_medium` CPU `12.744 -> 9.439 s [9.394, 9.526]` (**−25.9 %**, `sg+sg_ord` `9.468 -> 6.255 s`, fused pass 3.689 s, scatter ~2.396 s); HI-Small CPU −8.2 % / −21.7 %; TransXion CPU −8.8 %; CUDA guards −0.6 % / +1.0 % / +1.6 % / +1.4 % (0 regressions); all 9/9 row hashes and triggers match baseline. **Verification (§4.4, logs in `build/p16/attempts/h10a/`):** V-proof adds `verify/lean/Blz/SgFuse.lean` (3 main theorems `sameSupport_of_earliest_latest`, `fused_inter_counts_eq`, `fused_binding_loop_eq`) and 3 proof mutants (#55–57), with `verify/algorithms.sh --mutants` passing (42 main theorems, no sorry, 57/57 proof mutants killed, `v_proof.log`), so `/verify-algorithms` moves its sync commit from `6559104` to `2e7229d`; V-code passes `verify/codegen.sh --smoke rel dev rel-noopt` 8/8 (`l2_smoke.{log,json}`, nonzero `cpu_fused` hits on `rel` and ASan+UBSan `dev`, clean fallback on `rel-noopt`), `ctest --test-dir build/rel-cuda -L fast` 195/195 (`ctest_fast.log`, `blzc_snapshots` and `blzc_snapshots_disable_*` included) and L3 default (`l3_default.log`, including `L3 H10` equal-window parity, saturation and fallback); V-cert is none (consumes no new producer beyond T4-checked window primitives); V-diff passes with 0 mismatches and nonzero `cpu_fused` hits on 10,000 dense (2,053,897 edges, 5.1 s) and 10,000 sparse (2,101,458 edges, 1.9 s) fuzz graphs on `build/p16/clean_sg_pair.yaml` (`vdiff.{json,log}`), 2,000 dense + 2,200 sparse metamorphic graphs (`metamorphic.{json,log}`), and E19's 9/9 dataset hashes; V-mut catches 5/5 code mutants where recorded (`mutants.{json,log}`: `cpu_fuse_ord_takes_unord`, `cpu_fuse_sinks_swapped`, `cpu_fuse_diff_window` by `l2-smoke-cpu` at 4 edges, `cpu_fuse_mirror_pair_exists` by `l3` at 7 edges in `L3 position`, since `L3 H10`'s mirror cases are not shown to separate the two probes, and updated `row_buffer_unzeroed` by `l2-smoke-cpu-chunks` at 1 edge). Full `verify/codegen.sh`, full mutant pass and `l3_random` (10× scale) wait for P16 exit; `/verify-codegen`'s sync commit stays at `de899c3`. **Review:** sol-loop approved in round 2 (gpt-6.2-sol, max then xhigh). The round 1 fixes are in `8008527`: a CPU fusion needs its blocks adjacent in slot order, which deleted `MiningUnit::profile_order` and restored CUDA's fused stream order; the drift test keeps both plans `sg_deg2`-eligible; and CUDA's L3 chunks check counts its own fused rows. Follow-up nits: H10 pairs any structural match rather than the named pair (S5); a spec named `fused.yaml` would collide with `fused_cpu.cpp` (S6); the shared schedule and loop seconds and the scatter call's setup are attributed to `sg` or to no block (S7, S9); and `L3 H10` counts mirror drafts, not mirror-branch hits (S8). |
| D-113 | **P16 H11 (commits `0e97b00`, `d4d805b`, `24e3018`; attempt `h11b`) marks the clean SG triggers that would emit nothing in two forward sweeps per node, and the sg_filter drivers skip them (§3.2 R6).** Limiter profile of `clean_sg_scatter` on HI-Medium (12T, `build/p16/attempts/h11a/limiter_profile.txt`): on `clean_default`, 24,539,093 of 31,898,238 triggers have an empty `X.out` window and 470,026 + 2,068,918 more fail H2's trigger tests (`deg(S) < 2`, `S.out` without two distinct neighbours); only 2,258,341 survive. Yet each failing trigger pays its `range` binary searches, and the first stage alone (`X.out` range, empty test) takes 0.402 s of the kernel's 0.634 s. On `clean_wc_hi_medium`, 11,796,695 survive and the kernel is 2.738 s. So the per-trigger searches are replaced by per-node sweeps (`include/blz/sg_marks.hpp`, `sg_mark_sweep`): for every node x, walk x's trigger list in ts order with two pointers `lo`, `hi` into x's window list (`hi` past ts ≤ t, R3; `lo` past ts < lower(t)), plus `d`, the last position below `hi − 1` whose neighbour differs from position `hi − 1`'s. The binding scan's window is non-empty iff `lo < hi`; the fixed endpoint's window (`W.in` in gather and ord, `S.out` in scatter) has two distinct neighbours iff `d ≥ lo`. The marks start at 1 and a failing test stores 0 (stores only: about 1.7× faster than `&=`, which read random bytes). blzc plans `sg_marks` when both operands are window-only (`window_only`, `src/ir/plan.cpp`) and emits `<pattern>_sg_marks`; the single and fused (H10) sg_filter drivers skip a trigger whose mark is 0. `SgMarkCache` (`src/runtime/cpu_backend.cpp`) builds each pattern's marks once per block run over a contiguous selection on CPU (a sample's would cost a whole pass), shared by the chunks and, in a fused unit, by the extra `clean_sg_scatter`. `--no-sg-marks` (`MineOptions::sg_marks = false`) keeps the unmarked path reachable. **Memory:** one byte per selected trigger per marked pattern, live only during the SG unit: 2 × 31.9 MB on HI-Medium (gather's for the fused pass, scatter's). `h11a` (`0e97b00`) took them from `std::vector`, and its peak RSS climbed about 65 MiB a rep (2,599 → 2,861 MiB over 5 reps on `clean_default`; `head3` 2,593 → 2,632). The cause: freeing a mapped chunk raises glibc's dynamic mmap threshold to its size, capped at 32 MiB. HI-Medium's 31.9 MB marks sit just under that cap, so later allocations up to that size stayed resident on the heap. With `GLIBC_TUNABLES=glibc.malloc.mmap_threshold=131072`, the same binary held 2,520 MiB flat over 3 reps. `d4d805b` takes marks of 128 KiB or more from an anonymous mapping and smaller ones from the heap. An munmap per small fuzz graph cost a TLB shootdown on every OpenMP thread: rel's `cpu-limit1` smoke took 20.0 s with mmap throughout, against 1.4 s. `h11a` was logged as superseded and `h11b` measured. `h11b`'s peak RSS on HI-Medium is 2,641 MiB on `clean_default` (+9 MiB vs `head3`) and 2,637 MiB on `clean_wc_hi_medium` (−112 MiB, noise): the SG unit is not the peak. **Same-window E19 (`head3` at `66ee81d` → `h11b` at `d4d805b`, `build/p16/attempts/h11b/e19_judge.log`):** `head3` rebased the primary cells (`3.898 [3.879, 3.972]` / `9.520 [9.492, 9.569]`, noise vs `h10a`, foreign load 23 % / 20 %). `h11b` verdict **KEEP**. HI-Medium `clean_default` CPU `3.898 → 3.534 s [3.490, 3.585]` (**−9.3 %**): `sg` `0.827 → 0.587 s` and `sg_ord` `0.343 → 0.222 s`, with marks built in 0.303 s and 55,437,733 triggers skipped. `clean_wc_hi_medium` CPU `9.520 → 9.113 s [9.034, 9.289]` (**−4.3 %**): `sg` `4.322 → 4.126 s` and `sg_ord` `1.910 → 1.788 s`, with marks built in 0.206 s and 30,724,931 skipped. HI-Small CPU −1.3 % / +3.3 % (`clean_wc_hi_small` reads slower against `h10a`'s older record, but its `sg` and `sg_ord` blocks are flat or faster, 0.331 → 0.330 s and 0.138 → 0.131 s; the +0.028 s is in untouched blocks). TransXion CPU +4.8 % (noise). CUDA guards +0.7 % / −1.0 % / −0.2 % / −0.5 %. No regressions; all 9/9 row hashes and triggers match the baseline. `h11a`'s own measurement gave −9.5 % / −3.2 %. **Verification (§4.4, logs in `build/p16/attempts/h11a/` before `d4d805b` and `build/p16/attempts/h11b/` after):** V-proof adds `verify/lean/Blz/SgMarks.lean`, with 6 main theorems (`marks_nonempty`, `marks_two_distinct`, `marks_two_distinct_eq` = `SgFilter.hasTwoDistinct`, `le_lastDiff_iff`, `marks_store_zero`, `marks_skip_unchanged` via `SgFilter.sg_trigger_filter_unchanged`) and 6 proof mutants (#58–63). `verify/algorithms.sh --mutants` passes at `d4d805b` (48 main theorems, no sorry, 63/63 killed, `v_proof.log`), so `/verify-algorithms` moves its sync commit from `2e7229d` to `d4d805b`. The eid clipping, the lists each call takes and OpenMP are outside the model; T4 checks `sg_mark_sweep` itself. V-code: the new T4 contract `sg_marks` covers all four trigger/window direction pairs, both tests, windows 1..t and three eid ranges against a naive per-trigger test (13,801,728 queries at SMOKE, 0 violations). `verify/codegen.sh --smoke rel dev rel-noopt` passes 8/8 at `0e97b00` and again with the mmap change (`codegen_smoke{,_mmap}.log`; sg-marks rows 2,766,192, 2,452,950 triggers skipped). `ctest --preset rel-cuda -L fast` passes 195/195 at `0e97b00` (`ctest_fast_rel-cuda.log`, snapshots included). L3 default passes, and `l3_random` passes at 10× scale (sg_marks 11,328 rows, 7,614 skipped at one fresh seed). V-cert: none; the marks consume only the T4-checked lists. V-diff: 10,000 dense (2,053,897 edges) and 10,000 sparse (2,101,458 edges) fuzz graphs on `build/p16/clean_sg_pair.yaml` give 0 mismatches, with marks on and off in each run (4,373,022 / 9,155,670 triggers skipped, `vdiff.{json,log}`). Metamorphic on 2,000 dense and 2,200 sparse graphs gives 0 mismatches. It first reported 0 skips because its CPU runner never summed `sg_marks_skipped`; `24e3018` adds them (178,408 / 399,866, `metamorphic.{json,log}`) and a unit check that fails without the fix. E19's 9/9 dataset hashes run the mmap path. V-mut catches 7/7 code mutants where recorded (`mutants.{json,log}`): `sg_marks_hi_strict`, `sg_marks_evict_le` and `sg_marks_d_any` by `t4-smoke`; `sg_marks_skip_inverted`, `sg_marks_trigger_lists_swapped` and `sg_marks_cache_any_pattern` by `l2-smoke-cpu`; and `row_buffer_unzeroed` by `l2-smoke-cpu-chunks`. Full `verify/codegen.sh` and the full mutant pass wait for P16's exit; `/verify-codegen`'s sync commit stays at `de899c3`. **Review:** sol-loop approved in round 1 (gpt-6.2-sol, max), with nits only, all left as follow-ups. S1: T4 `sg_marks` reuses the whole range's buffer, so a write at `eid == last` goes unseen; a canary past the range would catch it. S2: the L2/L3 marks hits are summed, so the fused gather+ord loop could ignore its marks unseen; `L3 H10` could check `ftm.fused.sg_marks_skipped`. S3: the new metamorphic check fails on rel-noopt, where blzc's optimizations are off. So do H2's L3 checks already (`test_l3.cpp:1002`), and no run uses that build's unit tests; the path-hit checks should follow the build's disabled set. S4: `run_fused` builds its pattern list even when marks are off. |
| D-114 | **P16 H12 (commits `28e86c1`, `b4f1def`, `4bcfbc2`; attempt `h12a`) batches the CPU sweep's count rows by eid range (`RowScatter`).** The idea first proposed was to compute degree inside the fan sweep, which already holds the window bounds. The limiter profile (HI-Medium, 12T, window 86,400 s, `build/p16/attempts/h12a/limiter_profile.txt`) showed the stores, not the sweep, limit the four count blocks: of a degree block's 0.168 s, 0.039 s is the sweep and 0.135 s the row stores alone, since a node's list holds triggers from the whole eid range and each 4-byte store misses and moves a cache line in and out (about 30 GB/s). A fan+deg sweep writing two row arrays took 0.357 s against 0.359 s for the two blocks. An interleaved row split afterwards took 0.237 s, but the profiles list `fan_in, fan_out, deg_in, deg_out`, so a pair is never adjacent and the CPU fusion rule (D-112) would need a 4-slot unit. `RowScatter` (`include/blz/row_scatter.hpp`) instead appends each (row, value) to the thread's buffer for the row's partition (at most 256 partitions of 2^shift rows, 2^17 on HI-Medium, 32 entries a buffer), moves a full buffer into the partition's region of a rows × 8 B store with one `fetch_add`, and after a barrier writes one partition at a time while its rows stay in cache. Each row is put at most once (a list holds a trigger once); a partition that takes more entries than rows sets an overflow flag, nothing is written, and `sweep_count` throws. `sweep_count` takes it for a zeroed direct count block (H3) when `BlockOut::batch` holds, which `mine_cpu` sets from `BlockParams::sweep_batch_rows` (`kSweepBatchRows` = 2^23 rows, 32 MiB of counts, the 3600's L3; `MineOptions::sweep_batch_rows`, `--no-sweep-batch`). Below that the rows stay in cache and one store each is faster (HI-Small, 5.1M rows: 0.030 s against 0.035 s per direction). Generated code is unchanged. **Memory:** the store is rows × 8 B per count block, 255 MB on HI-Medium, live only during the block, from `new[]` (glibc maps it, and at over 32 MiB its free does not move the mmap threshold, D-113). Peak RSS on HI-Medium CPU is 2,654 MiB on `clean_default` and 2,574 MiB on `clean_wc_hi_medium` (`head4` 2,624 / 2,618); it climbs over the reps in both, as in `h11b`. **Same-window E19 (`head4` at `9d5aaa0` → `h12a` at `28e86c1`, `build/p16/attempts/h12a/e19_judge.log`):** `head4` rebased the primary cells (`3.588 [3.526, 3.656]` / `9.358 [9.153, 9.559]`, noise vs `h11b`). `h12a` verdict **KEEP**: HI-Medium `clean_default` CPU `3.588 → 3.366 s [3.292, 3.432]` (**−6.2 %**), the four count blocks mining `0.706 → 0.485 s`; `clean_wc_hi_medium` CPU `9.358 → 9.020 s [8.795, 9.204]` (−3.6 %, inside the spread), `0.705 → 0.470 s`. HI-Small `clean_default` CPU +2.2 % (0.439 s) is outside the count blocks, which stay on one store a row there and kept their times; HI-Small wc, TransXion and the four CUDA guards are noise or faster; 9/9 row hashes equal. **Verification (§4.4, logs in `build/p16/attempts/h12a/`):** V-proof: none; batching changes the order of the stores, not a count, and COVERAGE.md names its checks. V-code: the new T4 contract `row_scatter` puts every list entry's row of three eid ranges, alone and with 512 unused rows after it, against one store per entry; `verify/codegen.sh --smoke rel dev rel-noopt` passes 8/8 (`codegen_smoke.log`, 3,189,936 batched rows on rel's `cpu-chunks`, which now requires `sweep_batched_rows`); `ctest --test-dir build/rel-cuda -L fast` passes 196/196 (`ctest_fast_rel-cuda.log`), with `test_sweep`'s batched drivers on 1 and 3 threads, a 4-thread hub list, and RowScatter on 4 threads and with a row put twice. fuzz-diff's chunked runs batch at every other chunk size, from the first. V-cert: none. V-diff: 10,000 dense (2,053,897 edges) and 10,000 sparse (2,101,458 edges) fuzz graphs on `build/p16/clean_counts.yaml` through the chunk driver in chunks of 1,000 and 3 give 0 mismatches (11,124,136 / 12,151,764 batched rows, `vdiff.{json,log}`), and E19's 9/9 dataset hashes run the batched path on HI-Medium. V-mut catches 5/5 code mutants where recorded (`mutants{,_r2}.{json,log}`): `row_scatter_no_partial_flush`, `row_scatter_cap_full` and `row_scatter_value_bits` by `t4-smoke`; `sweep_batch_drops_ones` and `sweep_batch_no_flush` by `l2-smoke-cpu-chunks`. The first pass caught `row_scatter_no_partial_flush` only at `l2-smoke-cpu-chunks`: at T4's bounds a partition is one row, so every put filled its buffer and the last flush of part-full buffers never ran. `b4f1def` adds the padded run. **Review:** sol-loop approved in round 2 (gpt-6.2-sol, max then xhigh). Round 1's fixes are in `4bcfbc2`: the existing H3 mutant `sweep_direct_offset` named the `RowSink` line H12 replaced, so the full mutant pass would have marked it BAD. It now offsets `store()`'s row in range and is caught by `l2-smoke-cpu-chunks` at 2 edges (`mutants_r3.log`). RowScatter's comment now says a row put twice is caught only when it overflows its partition, and `run_fused` no longer copies the threshold. Declined: crediting `batched_rows` inside the batched specialization (S3), since `scatter` is set exactly when that specialization runs. Follow-ups: the mutants `order_keep_lt` and `vstats_slice_start` already matched two lines at `9d5aaa0`, and the full mutant pass will report them BAD. |
| D-115 | **P16 H13 (commits `de39cea`, `d47d630`; attempts `h13a`, `h13b`) skips the clean SG gather and sg_ord bindings whose source has fewer than 2 distinct out-neighbours, with one bit per in-list position (§3.2 R6).** This is attempt 3 of the post-H10 survey, which needed one diagnostic run first. `build/p16/prof_h13_bits.cpp` (HI-Medium, 12T; `build/p16/prof_h13_bits{,_scatter_life,_gather_next}.txt`) splits H2's binding rejects. On `clean_wc_hi_medium`, the fused gather scan binds 1,841,324,194 sources. 1,655,474,725 fail `pout.degree(S) < 2` (lifetime), 69,595,467 have no other neighbour within the window of their own edge, 20,789,050 fail the trigger's window test, and 95,464,952 survive. Scatter's 39,749,851 split 4,084,912 / 1,849,548 / 4,973,722 / 28,841,669. The rejects sum to `h12a`'s 1,756,767,424 `bindings_filtered`, and the survivors to its `cpu_fuse` bindings. On `clean_default`, 36,484,351 of gather's 40,674,586 are lifetime rejects. Each lifetime reject loads its entry and the source's P-CSR offsets only to fail. A lifetime bitmap walked with a next-set-bit loop took the profiled gather kernel on `clean_wc` from 4.15–4.55 s to 3.61 s, and gained 0.02 s on `clean_default`; it builds in about 8 ms. An edge-window bitmap ran 0.11 s faster than the lifetime bitmap in the same loop (3.668 against 3.776 s) but costs 0.12 s to build. On scatter the lifetime bitmap was slower (2.648 → 2.737 s on `clean_wc`), since scatter's bound nodes almost all pass the test. So `GraphIndex` (src/graph/index.cpp) builds `GraphView::in_src_deg2` after the views, for both builders. Bit j is set iff `pout.degree(in.nbr[j]) >= 2`, the bits past `in.off[n]` are 0, and it takes 3.67 MB on HI-Medium. The CUDA `DeviceGraph`'s view leaves it null. blzc plans `sg_bits` on an `sg_deg2` plan whose binding scans an in-list and tests the bound node's out-list: gather and sg_ord, not scatter. The sg_filter driver's binding loop, single and fused (H10), becomes `for (j = next_set_bit(bits, lo, hi); j < hi; j = next_set_bit(bits, j + 1, hi))`, with `bits = p.sg_bits ? g.in_src_deg2 : nullptr`. `next_set_bit` (include/blz/sg_marks.hpp) returns j for null bits, so `--no-sg-bits` (`MineOptions::sg_bits = false`) and every view without bits visit every position; in the profile that cost 4.13 s, as plain. The body keeps its degree test. The bit is a function of the node, so a scan visits all of a node's positions or none, and distinct-first is unchanged. `arrays_equal` and `arrays_fnv1a` leave the bits out, so the recorded dataset hashes stand; `bytes()` counts them. **Same-window E19 (`head5` at `91ed72c` → `h13b` at `de39cea`, `build/p16/attempts/h13b/e19_judge.log`):** `head5` rebased the primary cells (`3.254 [3.237, 3.391]` / `8.885 [8.719, 9.020]`, noise vs `h12a`, foreign load 9 % / 6 %). `h13a` measured the same code first and read NOISE: `clean_wc` CPU 8.744 s under 38 % foreign load (max 91 %), though its fused pass already fell from 3.385 to 2.989 s. As with `head1` and `h3b`, it was logged as superseded, not reverted, and `h13b` measured again. `h13b` verdict **KEEP**. HI-Medium `clean_wc_hi_medium` CPU `8.885 → 8.324 s [8.302, 8.333]` (**−6.3 %**, 14.99× baseline). The fused gather+ord pass, the only code H13 changes, takes `3.385 → 2.922 s` (−0.463 s, −13.7 %; `sg` 4.087 → 3.856 s, `sg_ord` 1.775 → 1.543 s), with 1,664,733,682 positions skipped. The other −0.10 s is tcyc's noise (1.514 → 1.380 s, untouched code). HI-Medium `clean_default` CPU `3.254 → 3.254 s [3.225, 3.292]` (fused 0.271 → 0.265 s, 36,553,161 skipped), as the profile predicted. HI-Small `clean_default` −3.0 %. HI-Small wc reads +2.7 % under 76 % foreign load, with all its blocks slower together (untouched `deg_out` +12 %). TransXion reads +11.8 % under 56 % foreign load with its SG blocks flat (278 positions skipped). CUDA guards −0.8 % / +0.6 % / +0.1 % / −0.3 %. No regressions; 9/9 row hashes and triggers equal the baseline. Peak RSS on HI-Medium CPU 2,641 / 2,576 MiB (`head5` 2,630 / 2,607). **Verification (§4.4, logs in `build/p16/attempts/h13a/` and `h13b/`):** V-proof adds `verify/lean/Blz/SgBits.lean` with 7 main theorems. `loop_visits_set`: given `next_set_bit`'s contract, every run of the loop (an inductive relation) visits exactly the window's set positions, in order. `loop_terminates`: a run exists. `guarded_skips_unset` and `body_skips_unset`: the guards emit nothing at an unset position. `bits_rows_unchanged`: the loop emits the full scan's rows. `hashed_filter` and `bits_rows_unchanged_hashed`: the same for `--disable distinct_first`'s per-scan hash set, where the bit being a function of the node matters. 7 proof mutants (#64–70). `verify/algorithms.sh --mutants` passes (55 main theorems, no sorry, 70/70 killed), so `/verify-algorithms` moves its sync commit from `d4d805b` to `de39cea`. `next_set_bit` and the bits are modelled by their contracts. V-code: the new T4 contract `sg_bits` checks every bit of every graph from both builders, padding included, against a naive count of distinct out-neighbours; `next_set_bit` against a naive scan over every [j, hi] of every in-list, and the null case; and, once per run, every 0 ≤ j ≤ hi ≤ 256 on 26 four-word patterns that cross words. That is 10,997,486 queries at SMOKE, 0 violations. A unit test does the same on 400 fuzz graphs in both self-loop modes and a 5,000-node hub. `verify/codegen.sh --smoke rel dev rel-noopt` passes 8/8 (sg-bits rows 2,766,192 on `cpu` and 4,050,072 on `cpu-chunks`; the bits' path hits are now required of every build but rel-noopt). `ctest --preset rel-cuda -L fast` failed only `blzc_snapshots_disable_sweep` and the IR snapshot test of 197, on the new registry column and plan flag; both pass after the reviewed snapshot updates (`tests/snapshots`, `tests/snapshots_disable/*`, `tests/specs/ir`). L3 default and `l3_random` (10×) pass, with `sg_bits` hits and skips now required. V-cert: none. V-diff: 10,000 dense and 10,000 sparse fuzz graphs on `build/p16/clean_sg_pair.yaml` give 0 mismatches with the bits off and on in each run (108,054 / 106,998 positions skipped, `h13a/vdiff.{json,log}`). Metamorphic on 2,000 dense + 2,200 sparse graphs gives 0 (3,758 / 3,776 skipped). E19's 9/9 dataset hashes run the bits path. V-mut catches 5/5 code mutants where recorded (`h13b/mutants{,_r2}.{json,log}`): `sg_bits_deg3`, `sg_bits_null_hi` and `sg_bits_word_step` by `t4-smoke`, `sg_bits_skip_first` and `sg_bits_out_scans` by `l2-smoke-cpu` at 4 edges. The first pass marked `sg_bits_word_step` BAD. T4 found its violation on a word pattern, which no graph holds, so `index-contracts` threw in `gs.edges(UINT64_MAX)` and exited 1. `d47d630` writes `first_violation`'s graph and edges only when it has one. Full `verify/codegen.sh` and the full mutant pass wait for P16's exit; `/verify-codegen`'s sync commit stays at `de899c3`. **Review:** sol-loop approved in round 2 (gpt-6.2-sol, max then xhigh). Round 1's fixes are in `8b2fa00`. S1: H13 split the fused sg_filter call that the H10 mutant `cpu_fuse_sinks_swapped` matched, so the full mutant pass would have marked it BAD. It now matches the call's first line and is caught by `l2-smoke-cpu` at 4 edges (`h13b/mutants_r3.log`). S7: COVERAGE.md's SgBits section had split SgMarks' bullets. Declined: S2, since the fused pass takes `sg_filter` and the marks from slot 0 too and every caller sets both slots alike; and S6, since the identity check keeps the in-list bits on the one scan whose positions they index. Follow-ups: a chunk-driver test that flips `MineOptions::sg_bits` (S3), a T4 violation instead of a crash for a null bitmap (S4), and the bitmap in `bench/p15_preflight.py`'s `index_bytes`, which still matches the P15 runs it checks (S5). |
| D-116 | **P16 H14 (commits `15c0312`, `7b5ec01`; attempt `h14a`) labels one SCC graph per trigger slab of width W = 2δ with a δ halo, G_k = [kW − δ, (k+1)W), in place of H1's graph of slabs k − 1 and k of width δ (§5.3 H1's [(k−1)δ, (k+1)δ) is the case W = δ).** This is attempt 4 of the post-H8 survey. Under H1 every edge enters two graphs: on HI-Medium `clean_default` the 28 graphs label 63.8 M edges, and the build (0.744 s of tcyc's 0.910 s at `h13b`) is DRAM-bound at its 6-thread cap (D-111). With W = cδ each edge enters about 1 + 1/c graphs. The limiter profile (`build/p16/prof_h14_width.cpp`, the generated clean_tcyc CPU driver on the whole trigger range in 2^20-row chunks with one shared cache, 12T, median of 3 with reps interleaved; `build/p16/attempts/h14a/limiter_profile.txt`) ran c = 1..4. Rows, FNV-1a and instances are equal at every c, and c = 1 gives `h13b`'s filter counts exactly. On `clean_default`, c = 1/2/3/4 label 63.8/47.3/41.1/39.6 M edges in 28/14/10/7 graphs; tcyc takes 0.895/0.685/0.609/0.651 s (build 0.829/0.606/0.538/0.584 s, pass 0.096/0.066/0.071/0.067 s). At c = 2 the largest graph is days 0–1, 7.49 M edges, the same as c = 1's, so the build falls with the total; at c ≥ 3 the largest graph grows (8.41 M, 10.74 M) and the gain stops. On `clean_wc_hi_medium` (δ = 489,600) c = 1/2/3/4 take 1.292/1.226/1.909/1.839 s: c = 2 keeps the largest graph at 21.83 M edges and labels 41.4 M instead of 63.8 M (build 1.066 → 0.903 s), but its bigger graphs filter 0.42 M fewer triggers (pass 0.228 → 0.323 s); c ≥ 3 puts the dense weeks in one 31.9 M-edge graph (build 1.37 s, pass 0.53 s). HI-Small 0.079/0.068/0.079/0.079 and 0.147/0.131/0.171/0.174 s, TransXion 0.022/0.018/0.057/0.034 s. Only c = 2 beats c = 1 on all five CPU workloads, so the width is fixed, not a rule from run sizes. It lives in one place: `SlabSccCache::default_width(span)` = `kWidthSpans * span` with `kWidthSpans = 2`, saturating at INT64_MAX, next to `kDefaultCompBudget`; the constructor takes an explicit `width` for tests and the T4 contract. `build_slab_runs(g, W)` partitions by floor(ts / W). `slab_edge_range(g, runs, r, W, δ)` returns [first eid with ts ≥ kW − δ, runs[r].end), by binary search on the sorted timestamps below the run, with the halo start saturating; at W = δ that is H1's range. The batch build computes each graph's range once, for LPT and the workers. The trigger loop is unchanged. Labels at HI-Medium fall from 221.8 to 110.9 MiB on `clean_default` (14 slots) and 39.6 to 23.8 MiB on `clean_wc` (3 slots). **Same-window E19 (`head6` at `fae9386` → `h14a` at `7b5ec01`, `build/p16/attempts/h14a/e19_judge.log`):** `head6` rebased the primary cells (`3.277 [3.267, 3.286]` / `8.517 [8.371, 8.574]`, foreign load 19 % / 14 %). `h14a` verdict **KEEP**. HI-Medium `clean_default` CPU `3.277 → 3.141 s [3.065, 3.161]` (**−4.2 %**, 11.15× baseline): tcyc `0.931 → 0.795 s`, the slab build `0.775 → 0.642 s` (28 → 14 graphs), the pass `0.083 → 0.079 s`; every other block is within 3 ms. The profile predicted −0.21 s on tcyc; E19 gives −0.136 s (−0.115 s against `h13b`'s 0.910). HI-Medium `clean_wc_hi_medium` CPU `8.517 → 8.307 s [8.264, 8.495]` (**−2.5 %**, 15.02×): tcyc `1.543 → 1.315 s` (build 1.243 → 0.938 s, 5 → 3 graphs; pass 0.228 → 0.299 s, 27,952,911 triggers filtered instead of 28,375,375). Most of that is `head6`'s slow tcyc: `h13b` ran the same tcyc code in 1.380 s (build 1.074 s), and against it `h14a` gains 0.065 s, as the profile's 0.066 s; `sg` and `sg_ord` are flat (3.873 → 3.878, 1.550 → 1.551 s). The guards read against `h13b`: HI-Small `clean_default` +0.1 % (tcyc 0.092 → 0.083 s), HI-Small wc −4.8 % (tcyc 0.159 → 0.154 s), TransXion −12.9 % (tcyc 0.035 → 0.027 s, 365 → 183 graphs, 0.008 s of the 0.033 s) under 17 % / 11 % / 17 % foreign load. CUDA, which never builds slabs, reads −0.3 % / +0.5 % / +0.9 % / +1.1 %; the last two are "slower" by the judge's spread test and far inside the 5 % regression bar. No regressions; 9/9 row hashes and triggers equal the baseline. Peak RSS on HI-Medium CPU 2,579 / 2,499 MiB (`head6` 2,650 / 2,573); the guards' peaks (765 / 693 / 489 MiB) are within their run-to-run range (`h12a` 730 / 672 / 508). **Verification (§4.4, logs in `build/p16/attempts/h14a/`):** V-proof generalises `verify/lean/Blz/SlabScc.lean` from W = δ to any W > 0, δ > 0. `slab_contains_window`: for k = floor(t / W) and t − δ ≤ t' ≤ t, kW − δ ≤ t' < (k+1)W. `slab_contains_trigger` follows, and `slabEdges`, `walk_of_witness`, `slab_scc_keeps_cycle` and `slab_scc_greedy_keeps_cycle` take W and δ; H1's bucket-adjacency fact and `cppFloorDiv_eq_of_bounds` are no longer needed and are gone. The 2 slab-bound proof mutants are retargeted and 3 are new, in the SlabScc group of `verify/lean/mutants.py` (the halo one short of the window's closed end, kW − δ + 1; the slab ending at kW + δ, H1's end only at W = δ; the graph model's halo two short). `verify/algorithms.sh --mutants` passes (55 main theorems, no sorry, 73/73 killed, `vproof.log`), so `/verify-algorithms` moves its sync commit from `de39cea` to `15c0312`. V-cert: unchanged; `verify_slab_scc_cert` checks every graph at the new width. V-code: T4 `slab_scc` checks every window δ = 1..t at W = δ and W = `default_width(δ)`, with `slab_edge_range` against the exact [kW − δ, (k+1)W) filter (349,428 queries at SMOKE, 834,644 triggers filtered, 0 violations; after a last refactor of the contract's loop, the full bound m=5, n=5, t=4 gives 49,688,032 `slab_scc` queries of 163.7 G, 0 violations, `t4_recheck.log`). Unit tests (`unit_slab_scc{,_omp1}.log`, 771,004 assertions in 10 cases at 12 threads and 1): at W = δ the ranges and labels equal H1's byte for byte, and at W = 2δ..4δ the ranges equal a naive ts filter, on 120 fuzz graphs of both settings with timestamps 3t − 50 (negative timestamps, empty slabs between runs) at windows 1, 2, 3, 5 and the graph's own; `default_width` and its saturation; rows at W = δ..4δ equal the plain rows on 200 fuzz graphs; the multi-slab schedule test runs both widths. L3 arithmetic checks both widths; `l3_random` passes. `verify/codegen.sh --smoke rel dev rel-noopt` passes 8/8 (`codegen_smoke.log`). `7b5ec01` adds the path hit `slab_scc_multi_slab_rows`, the rows of runs whose cache built 2+ trigger slabs, which codegen.sh now requires with the other slab hits, since at W = 2δ a small fuzz graph often fits in one slab: 691,548 slab-scc rows on `cpu` with 230,512 multi-slab, and 2,025,036 on `cpu-chunks` with 674,853. `ctest --preset rel-cuda -L fast` passes 200/200 after the reviewed planner-note updates of `tests/snapshots/clean_tcyc.hpp` and `tests/specs/ir/clean_tcyc.ir.txt`. V-diff on `build/p16/clean_tcyc_only.yaml` (tcyc alone): 10,000 dense and 10,000 sparse fuzz graphs give 0 mismatches (`vdiff.{json,log}`): 4,107,794 / 4,202,916 slab-scc rows, 1,850,704 / 4,202,916 of them multi-slab, 320,518 / 826,596 triggers and 515,786 / 223,986 bindings filtered. E19's 9/9 dataset hashes run W = 2δ and equal the baseline's, which AC-V3-1 matched to the clean oracle on HI-Small and TransXion (P15); the CPU metamorphic test on `clean_all` against the clean oracle (ctest #127) passes in `ctest_fast.log`. V-mut catches 6/6 slab code mutants where recorded (`mutants.{json,log}`, 215 s, on a commit object of the tree before the contract-loop refactor): `slab_range_no_prev` (retargeted: lo_k = runs[k].begin, no halo), the new `slab_halo_short` (kW − δ + 2; + 1 is equivalent for rows, as no window holds an edge at t − δ) and `slab_cache_stale_clear` by `t4-smoke` at 2 edges, `slab_root_inverted` and `slab_binding_inverted` by `l2-smoke-cpu` at 2 and 3 edges, `slab_floor_div_trunc` by `l3` at 1 edge. Full `verify/codegen.sh` and the full mutant pass wait for P16's exit; `/verify-codegen`'s sync commit stays at `de899c3`. **Review:** sol-loop approved in round 1 (gpt-6.2-sol, max) with nits only. S4 (cite the metamorphic test and the oracle-matched dataset hashes) is folded in above. Follow-ups: S1, an L2 fixture whose cycle needs a halo witness at the default width (today's L2 multi-slab hits come only at δ = 1; the halo is covered by T4 at W = δ and 2δ, the 10k V-diff and the caught halo mutants); S2, T4's per-graph width vector and context string; S3, `default_width(INT64_MIN)` overflows where H1 returned an empty cache, unreachable since windows are positive int32. |
| D-117 | **P16 H15 (commit `8d5d557`; attempt `h15a`) puts the rows on the sink on one worker thread while the driver mines the next chunk, and re-zeroes the CPU row buffers in the hash's pass.** This is attempt 6 of the post-H8 survey. The user ruled (2026-12-01) that §5.1's sink stays as it is (`HashSink`, FNV-1a per block, the same tally, the same chunk boundaries and puts per stream), that its work may run concurrently with mining, and that M still ends when the last stream's tally is final. §5.1 now says so. The limiter profile (`build/p16/attempts/h15a/profile/`: a copy of the driver with phase timers, HI-Medium, 12T, median of 3, reps interleaved) found 0.663 s of `clean_default`'s 3.111 s M (21.3 %) serial on the driver thread: the row buffers' zero-fill took 0.179 s and the puts and finishes 0.484 s, while the OpenMP team waited; 0.024 s was left unaccounted. On `clean_wc_hi_medium` it was 0.669 s of 8.199 s (8.2 %). **Design.** A run of at least `kSinkWorkerRows` = 2^16 triggers (`MineOptions::sink_worker_rows`; `--no-sink-worker` turns the worker off) opens a `SinkPipe` with one worker thread. The driver queues each mined part as one job that puts it in chunks (a chunk, or a sweep block's whole selection), and each stream's finish as another. The worker runs them first in, first out, so each stream gets inline's puts in inline's order. Each row buffer slot has two sets (`RowSet`): the driver mines into one while the worker reads the other, and takes a set back only once its last put has run. The CPU and oracle buffers stay all zero while the driver holds them. `BlockStream::put_clear` writes the bytes and then hashes them with `fnv1a_cells_clear`, which zeroes each cell as it reads it (the zero runs it skips are already zero), so no memset per chunk is needed. CUDA's pinned buffers use the same pipeline (its D2H is synchronous) without the clear. `on_block` runs on the driver thread, in block order, after the block's finish has run. A worker exception is rethrown at the driver's next wait. A driver exception drains the worker's queue before any stream is destroyed: blocks whose finish was queued end as they would inline, and the rest discard their rows (R11 is unchanged). `sink_seconds` stays the stream's time on the thread that ran it. `sink_wait_seconds` is the part of that time the driver waited for (all of it, inline), and `blz measure` counts a block's time as mine plus wait. A first version ran the worker beside a 12-thread team and gained only 0.2 s: the worker was descheduled for about 30 % of its busy time and ran 1.85× slower than inline (SMT and memory contention). The team now mines with n − 1 threads while the worker runs, and gets n back after the run. **Same-window E19 (`head7` at `eb5c05e` → `h15a` at `8d5d557`, `build/p16/attempts/h15a/e19_judge.log`):** `head7` rebased the primary cells (`3.173 [3.117, 3.208]` / `8.393 [8.300, 8.529]`, foreign load 24 % / 20 %). `h15a` verdict **KEEP**; all nine workloads are faster. HI-Medium `clean_default` CPU `3.173 → 2.670 s [2.644, 2.692]` (**−15.8 %**, 13.12× baseline); `clean_wc_hi_medium` CPU `8.393 → 7.985 s [7.912, 8.290]` (**−4.9 %**, 15.62×). The worker's sink time is 0.809 / 0.951 s: `head7`'s 0.488 / 0.498 s, plus the re-zero, plus SMT contention. The driver waited for 0.060 / 0.014 s of it (92.6 % / 98.5 % overlapped). Mining on n − 1 threads rose from 1.813 to 1.901 s and from 7.017 to 7.266 s. Taking 0.603 s off the driver and adding 0.088 s of mining gives −0.515 s; for wc, −0.655 + 0.249 = −0.406 s. Measured: −0.503 / −0.408 s. Guards, against `h14a`'s records: HI-Small `clean_default` −13.4 %, HI-Small wc −4.0 % and TransXion −11.2 % on CPU; on CUDA, HI-Small −6.4 % / −3.5 % and HI-Medium −4.7 % / −0.8 %. On CUDA HI-Medium `clean_default` the driver waited 0.001 s of the worker's 0.652 s. Foreign load was 13–29 %. No regressions; 9/9 row hashes and triggers equal the baseline. Peak RSS on HI-Medium CPU is 2,697 / 2,630 MiB (`head7` 2,629 / 2,540): the two sets double the row buffers, 162 → 323 MiB. The guards peak at 756 / 719 / 663 MiB (`h14a` 765 / 693 / 489). A same-session TransXion A/B (3 reps each, `transxion_rss_ab.txt`) peaks at 464–583 MiB with the worker and 338–373 MiB inline (row buffers 160 vs 80 MiB), with M 0.197–0.202 vs 0.215–0.228 s. **Gate.** On HI-Small `clean_default`, the run alone over [0, K) (index excluded, median of 7, interleaved; `gate/gate_hi_small.txt`) is within −1.5 % to +2.2 % of inline for K = 2^10 to 2^18 (0.108–0.119 s, dominated by fixed per-run costs). It is −11.4 % at 2^20 and −16.1 % at 2^22. So the worker costs nothing measurable there, and 2^16 keeps tests, fuzz cases and small samples from starting a thread. The cost is per put: fuzz-diff's chunks of 2 rows took 3.07 s through the worker and 0.86 s inline (4.39 M puts, about 0.5 µs a put). `fuzz-diff --chunk-rows` therefore forces the worker only at its last chunk size. `verify/codegen.sh --smoke`'s `rel cpu-chunks` takes 4.8 s (3.3 s at `h14a`; 8.6 s with the worker at every other size), and its other checks are unchanged. **Verification (§4.4, logs in `build/p16/attempts/h15a/`):** V-proof: the chunk driver's loops and each stream's put sequence are still Chunks.lean's. COVERAGE.md lists `put_clear` under `stream_hash` (its hash is `fnv1a_cells`', contract `hcells`) and puts the worker out of the model. `verify/algorithms.sh` passes (55 main theorems, `vproof.log`). verify/lean is unchanged, so `/verify-algorithms` moves its sync commit from `15c0312` to `8d5d557`. V-code: new unit tests check that a worker's rows and tallies equal inline's at chunk sizes 1, 2 and 2^20 on every backend (oracle, cpu, cuda, cuda fused and packed), over all triggers, a range and a sample, with one driver reused per mode and `worker_puts` equal to the chunks; that a sink throwing at a stream's second write is rethrown after inline's on_block calls, and the same driver then mines the right rows; that the R11 abort leaves no file, with the worker and without; that on_block runs on the driver thread, in block order, after its stream committed; that `fnv1a_cells_clear` equals `fnv1a_cells` and zeroes every cell at any split; and that `put_clear` gives `put`'s bytes and tally on all three sinks. `ctest --preset rel-cuda -L fast` passes 205/205 at `8d5d557`. A TSan build (scratch, CUDA off, `OMP_NUM_THREADS=1`) of the chunk driver tests found a race in the first on_block test, which read the `MemorySink` map while the worker committed a later stream. The test now logs commits under a lock, and `BlockSink`'s comment says that a run's streams commit on the worker while the driver opens others. After the fix: 21,419 assertions and no report (`tsan_chunk_driver.log`). With `next_set`'s wait removed, TSan reports the worker's write racing the oracle's emit (`tsan_mutant_no_wait.log`). `verify/codegen.sh --smoke rel dev rel-noopt` passes 8/8 (`codegen_smoke.log`; rel cpu-chunks was rerun after the last-size change, `codegen_smoke_chunks_last.log`). It now requires puts by a sink worker on every `-chunks` check (2,925,429 at SMOKE). V-mut catches all 9 chunk driver mutants at the recorded rungs (`h15-cpu2.log`, `h15-cuda2.log`): the new `sink_jobs_lifo` (the queue runs last in, first out; `row stream fan_in: 0 of 1 rows`) by `l2-smoke-cpu-chunks` at 1 edge; `row_buffer_unzeroed` (retargeted to `put_clear`'s clear) and `hash_restarts` (retargeted to `put_clear`'s hash) by the same rung; `fused_slot_swapped` (retargeted to `pipe.put`) by `l2-chunks-cuda-fuse-pack`; and the other five where they were. A first new mutant, `sink_jobs_newest` (the worker takes the newest job), crashed when a finish ran twice, so it was replaced. `vstats_slice_start`'s text had matched two lines since H10 (BAD); it matches one again. The full `verify/codegen.sh` and full mutant pass wait for P16's exit; `/verify-codegen`'s sync commit stays at `de899c3`. **Review:** sol-loop approved in round 2 (gpt-6.2-sol, max then xhigh). Round 1 fixes (`0170c58`, `4d8ba88`): S1, a wait for a row set is split evenly across the streams whose puts hold it (`RowSet::holders`), so a fused unit's stalls are no longer all billed to `sg_ord`; S2, a mined part is one sink job with a chunk size, min(chunk_rows, b − a) · cols cells, from which `SinkPipe::run` issues the same puts, so a sweep block's whole selection stages one job, not one per chunk (smoke `cpu-chunks` still makes 16,088,241 puts, 2,925,429 on the worker), and `whole_offset_rows`, retargeted to that chunk size, is now caught earlier, by `l2-smoke-cpu-chunks` at 1 edge, since every block's put uses it; S3, `--blocks` rejects a block listed twice (two streams of one file); S5, the team size is restored only when the run cut it; S6, a stale mutant comment. Checks at the fix (`build/p16/attempts/h15a/r1/`): `ctest --preset rel-cuda -L fast` 205/205 (203 in a `-j 6` run that oversubscribed the two 12-thread chunk driver tests, which pass serially in 3.7 and 3.2 s); `verify/codegen.sh --smoke --only='*-chunks/*' rel rel-cuda` 3/3; `fused_slot_swapped` and `whole_offset_rows` caught where recorded. verify/lean is unchanged and `--mutants` was not rerun, so `/verify-algorithms`' sync stays at `8d5d557`; COVERAGE.md's `runBlock_flatten` text names the job's chunk loop. Follow-ups: S4, if `on_block` itself throws, the drain can still finish (and rename) a later block's file that the callback never recorded; the n − 1-thread mining cost (0.088 / 0.249 s); a batch of jobs per lock for tiny chunks; the second row set's RAM (`--no-sink-worker`). |
| D-118 | **P16 closes at `h15a`, decided by the user on 2026-12-02 (§5.6).** Since D-107 the decision log gained 18 rows: 7 kept (H9 `e828cac`, H10 `2e7229d`, H11 `0e97b00` + `d4d805b`, H12 `28e86c1`, H13 `de39cea`, H14 `15c0312`, H15 `8d5d557`; D-111 … D-117), 8 rebases (D-110), and 3 reverted (`head1`, a discarded measurement; `h11a` and `h13a`, superseded). In all, `build/p16/decision.tsv` has 26 rows: 11 kept, 8 rebases, 7 reverted. Every row of the post-H8 survey was tried: the SCC build schedule (H9), the fused sg and sg_ord gather (H10), the SG binding bits (H13), wider SCC slabs (H14), degree inside the fan sweep (profiled, and replaced by H12's batched row stores) and the sink overlap (H15). H11 was a new idea. E19 at `h15a` (`results/e19_hillclimb_local.{json,md}`, written from the records with no new run): HI-Medium cpu `clean_default` 35.023 → 2.670 s [2.644, 2.692] (13.12×) and `clean_wc_hi_medium` 124.759 → 7.985 s [7.912, 8.290] (15.62×). Every guard is faster than the baseline: HI-Small cpu 4.06× and 4.60×, TransXion cpu 2.23×, CUDA 1.35× to 1.75×. All 9 cells' row hashes equal the baseline's. The × figures compare sessions (D-110); each kept attempt's same-window gain is in its D-row. The limiter at `h15a` (median per block, HI-Medium cpu, `build/p16/attempts/h15a/measure.json`): on `clean_default`, tcyc 0.760 s (28.5 %), the index 0.641 s (24.0 %), sg 0.529 s (19.8 %), the four count blocks 0.500 s (18.7 %) and sg_ord 0.178 s (6.7 %); on `clean_wc_hi_medium`, sg 3.957 s (49.6 %), sg_ord 1.550 s (19.4 %), tcyc 1.276 s (16.0 %) and the index 0.634 s (7.9 %). sg's figure includes the fused pass's shared time (D-112 S7). **Ideas left, none started:** sg's scatter role is still its own pass (41–48 % of sg at H10); a 4-slot CPU fusion unit for fan and degree's interleaved rows (D-114: 0.237 against 0.361 s per direction); CUDA ports of H1 … H15, which need their own keep rule, since E19's verdict keeps only CPU-primary wins; and CUDA H4 (D-104). **Exit verification:** each kept change has its §4.4 evidence in its D-row and in `decision.tsv`, and the fast gate passed after each (205/205 at `8d5d557`). Lean has not changed since `15c0312` (55 main theorems, 73/73 proof mutants). `/verify-algorithms` and `/verify-codegen` owe their full runs on H9 … H15's code (syncs at `8d5d557` and `de899c3`). P17 must run both at its final commit, so they run once, there. If P17 changes covered code, they run after that change. Before the codegen run, the code mutant `order_keep_lt` needs a new target: since H10's fused emitter, its text matches two lines of `src/codegen/cpu_emitter.cpp`, so the full pass would report it BAD (D-114; `vstats_slice_start` now matches one line). The follow-up nits of D-111 … D-117 stay open. |
| D-119 | **P17's first runs, decided by the user on 2026-12-02.** (1) HI-Medium's E18 fits run on `local` over §2.5's 3 GiB (D-91's estimate: 3.5–4.7 GB; about 12 GB was available). (2) AC-V3-1's fuzz part is rerun on the final code on `local`: `FD_RUNS="cpu_dense cpu_sparse cuda_sparse" bench/ac_v3_1.sh fd` (`15addd5` added `FD_RUNS`), 11,000 dense and 10,000 sparse `clean_all` graphs against the clean oracle, into `results/ac_v3_1_fuzz_local.json`. P16's 200-graph sample put cpu dense at about 3.9 h. cuda dense is not rerun: it took 8.7 h on the A30 at P13 (`results/ac_v3_1_a30.json`), and the final L2 runs cuda over every graph within bound A. **E18's tool, `bench/e18.py` (§6.4), with its ladder fixed before any fit.** Per dataset, `blz mine --backend cpu` mines every row of D = `clean_default`, W = the dataset's long windows (`clean_wc_hi_medium`, `clean_wc_li_small`; TransXion uses `clean_wc_hi_small`, as P15 did) and A = `clean_all` into `features/e18/<dataset>/`. Every fit has the DG-2 ladder's carried base columns (v1 ids and raw S2, as E16). The feature sets are base; D; W; A (A's twelve pattern blocks); WX (W's seven plus A's five extra blocks); and +vs (the incumbent's columns plus A's 52 vertex statistics). The XGBoost settings are R0 (`configs/xgb_default.yaml`), S5 (R0 with spw 5) and X7 (spw 5, depth 10, 500 rounds, DG-2's carried settings). The ladder is 8 of §6.4's 12 fits: 1 base/R0 (the first incumbent), 2 D/R0, 3 W/R0, 4 A/R0, 5 WX/R0, 6 the incumbent's columns +vs, 7 the incumbent's columns with S5, 8 the incumbent's columns with X7. A rung replaces the incumbent by V2 D-19's rule: at least 2.0 points of validation F1 x100 at threshold 0.5, or within 0.1 with fewer columns. A rung whose estimated peak RSS (1 GiB plus 2.43 B per fit and validation cell, D-91) is over 6 GiB is recorded as a capacity limit and not fitted. On HI-Medium that is rung 6 (6.5–7.7 GB). Each fit saves its booster and validation scores, and `test` scores the frozen booster with no refit, by the same batched `inplace_predict` as validation. `test` needs `--score-test`, a committed and unchanged `configs/e18_<dataset>_frozen.yaml`, and no earlier test score. A 100,000-row TransXion smoke run passes every phase (`build/e18_smoke/`). A sample of `clean_all` on HI-Medium's last 1,000,000 triggers took 27.6 s with a 3.8 GB peak RSS, so the whole run should take about 5–11 min. TransXion's person and merchant attributes (§6.4's MAY, D-72) are not in the ladder. |
| D-120 | **D-119's runs, 2026-12-02.** **AC-V3-1's fuzz part passes on the final code** (blz built from `827e51a`'s code, which no later commit changes; `results/ac_v3_1_fuzz_local.{json,/}`, `dacf5bc`). cpu dense: 11,000 `clean_all` graphs, 0 mismatching rows in every block. lcyc reached the 10^6 work limit on 658 graphs, so the fewest completed graphs in a block is 10,342, and the gate needs 10,000. It took 7,669 s, against D-119's 3.9 h estimate. cpu sparse: 10,000 graphs, 0 mismatches, 11 s. cuda sparse: 10,000 graphs, 0 mismatches, 70 s. The cpu runs hit H10's fused pass (13.5 M dense triggers), H11's marks (4.8 M / 9.2 M skipped), H13's bits, H1 and H14's slab SCC (2.0 M / 4.2 M rows in runs of 2+ slabs) and H3's sweep. H12's batched rows and H15's worker never occur on fuzz-sized graphs; L2's chunk checks and the unit tests cover them. **E18 on HI-Medium, validation only** (`results/e18_hi_medium.{json,md}`). Mining with `blz mine --backend cpu`, every row: D 8.6 s (2,650 MiB, 3.9 GiB on disk), W 13.7 s (2,528 MiB, 3.9 GiB), A 283.8 s (4,353 MiB, 18.8 GiB). The ladder (19,139,453 fit rows with 15,536 positives; 6,379,894 validation rows with 9,054): 1 base/R0 F1 3.42; 2 D/R0 15.02 (adopted); 3 W/R0 31.06 (adopted); 4 A/R0 15.74; 5 WX/R0 31.98 (+0.92, kept W); 6 W+vs a capacity limit (estimated 6,465 MiB); 7 W/S5 44.20 (adopted: precision 0.679, recall 0.328, PR-AUC 0.420); 8 W/X7 43.10. That is 7 fits. The fits took 50–148 s at R0 and S5 and 481 s at X7, with peak RSS 3.0–5.2 GB, as D-91 estimated. The incumbent's gain shares: base columns 58 %, W's fan_out 13 %, fan_in 10 %, deg_out 7 %, deg_in 6 %, tcyc 3 %, sg 2 %. The long windows carry the pattern blocks: at D's 1-day windows, F1 is half of W's. The recipe is not frozen and the test split is unread; both wait for the user. |
| D-121 | **E18 on LI-Small and TransXion, validation only, 2026-12-02** (the user: train both without TransXion's attributes; `results/e18_{li_small,transxion}.{json,md}`). **LI-Small** (4,154,859 fit rows with 1,813 positives; 1,384,590 validation rows with 827): mining D 2.3 s, W 2.5 s, A 21.2 s. The ladder: base 0.48; D 2.38 (+1.90, kept base); W 3.08 (adopted); A 3.10; WX 4.49 (+1.41, kept W); W+vs 6.98 (adopted; vstats take 62 % of the gain); W+vs/S5 8.88 (+1.89, kept); W+vs/X7 4.46. That is 8 fits, and the incumbent is W+vs/R0 at 6.98 (precision 0.938, recall 0.036). **TransXion** (1,817,503 fit rows with 2,960 positives; 605,833 validation rows with 779): base 6.58; D 31.43 (adopted); W 31.58; A 31.48; WX 29.29; D+vs 32.98; D/S5 44.20 (adopted: precision 0.345, recall 0.616, PR-AUC 0.300); D/X7 25.33. The incumbent is D/S5 (44.199; HI-Medium's 44.201 is a coincidence, with other counts). Fits took 3–188 s with peak RSS at most 2.3 GB. Neither recipe is frozen. The user asked for a sol-loop review of `bench/e18.py` before any freeze. |
| D-122 | **E18's tool review, 2026-12-02.** sol-loop on `bench/e18.py`: 3 rounds on gpt-6.2-sol (max, then xhigh twice). It ended at its budget without approval. Fixed: `freeze` needs the finished ladder and records the incumbent's ordered column names; `test` parses the freeze's bytes only when they equal HEAD's copy; `test` requires the freeze's rung, booster path, booster SHA-256 and fit key to equal the finished ledger's incumbent; `freeze` and `test` re-score the validation rows with that booster on today's columns (`reproduce()`) and require its saved scores bit for bit; `test` creates `features/e18/<dataset>/TEST_STARTED` atomically (O_EXCL) before it reads the first test label and never removes it; a rerun of `select` clears the old fit count; the unused hash of the whole `.blzg` is deleted (`0cedff7`, `15a527b`). Declined as nits: a half-finished mine needs manual cleanup, a cap below the base estimate crashes, and `report` opens the graph. The user had Gemini 4 Neon (high) arbitrate the three findings still disputed. **S4** (column order is not bound to the fit; Sol's fix was to refit with names and input fingerprints): ruled for neither side, a follow-up. Sol is right in general: `reproduce()` cannot tell apart columns that are equal on every validation row, and LI-Small's incumbent has such a pair. But `bench/e18.py` at `dacf5bc` and `7b6e81b`, where the three ladders ran, equals `98babc8`. `columns()`, `Source`, `BASE`, `FEATURE_SETS`, `bench/dg2/` and `configs/` are unchanged through HEAD, and all three incumbents pass `fit_key` and `reproduce()` today. **S6** (the 12-fit budget can be exceeded across interrupted resumes) and **S7** (a cache hit trusts the booster file by its existence): ruled for Sol, as follow-ups. The real ladders ran once each, uninterrupted, within budget, and neither `freeze` nor `test` calls `select`. Follow-ups: column names in each fit record, checked when present; a durable count of training starts and a keyed cache that survives partial replays; digests checked on cache hits. Gemini found no new blocker. |
| D-123 | **E18's test scores (§6.4 step 3), scored once on 2026-12-02 from the freezes committed in `73afb98`.** The user ran `bench/e18.py test <dataset> --score-test` for the three datasets. Claude Code's auto mode had refused the command as irreversible. Each run passed every guard of D-122 and left its `TEST_STARTED` reservation. **HI-Medium** (W/S5; test rows [25,519,347, 31,898,238) with 10,640 positives): F1 48.73, precision 0.638, recall 0.394, PR-AUC 0.488 (validation 44.20). The paper's Table 2 gives 10.4 for XGB only and 51.1 for Fan+Degree+Cycle+SG: GAP, 2.4 points under. **LI-Small** (W+vs/R0; test rows [5,539,449, 6,924,049) with 925 positives): F1 10.36, precision 0.850, recall 0.055, PR-AUC 0.126 (validation 6.98). The paper gives 10.1 and 18.4: GAP, 8.0 points under its full set, at about its XGB-only score. **TransXion** (D/S5; test rows [2,423,336, 3,029,170) with 902 positives): F1 39.66, precision 0.314, recall 0.539, PR-AUC 0.248 (validation 44.20). The paper has no TransXion number. Not like for like: the paper fits on the first 80 % and scores the last 20 % (BlazingAML.md §7.2), with classifier settings and windows it does not give (§10). These recipes fit on the first 60 %, were chosen by §6.4's ladder on the next 20 %, and score the last 20 % at V2 D-17's timestamp boundary (§6.3). As with DG-2 on HI-Small, the gaps are recorded and not chased. Nothing changes after these scores (§6.4 step 4). |
| D-124 | **AC-V3-1's dataset parts, rechecked on the final code, 2026-12-02** (`results/ac_v3_1_recheck_local.json`, which names each reference's backends; P15's `results/ac_v3_1_datasets_local.json` is the reference). No source, header or pattern file has changed since `827e51a` (`git diff 827e51a HEAD -- src include patterns` is empty), so the oracle is not run again. On TransXion and LI-Small, for `clean_default`, the dataset's W profile and `clean_all` over every row: the cpu `output_fnv1a` of E18's `blz mine` runs (`features/e18/<dataset>/<profile>/features.json`) and a fresh cuda `blz measure --reps 1 --triggers all` (1.0–14.4 s each) both equal P15's hash in all six cases. P15's whole-stream hash is oracle = cpu = cuda for five of them. For `clean_wc_li_small` it is cpu = cuda, and the oracle matched in three ranges with 76.8 % of the triggers; an equal whole-stream hash gives those rows too. On HI-Medium, P15 checked oracle = cpu on three ranges per profile; a fresh cpu `blz measure` of the same six ranges (5.8–6.4 s each) gives P15's hashes in every block. On HI-Small, P13 checked oracle = cpu = cuda = hybrid over every row on the A30 (`results/p13_a30.json`); fresh cpu and cuda runs of `clean_default`, `clean_wc_hi_small` and `clean_all` on the 1650S (1.4–11.9 s each) give those hashes in every block. PASS. |
| D-125 | **P17's verification at the final code, 2026-12-02.** Since H10's fused emitter copied the statement (D-118), the code mutant `order_keep_lt` (clean sg_ord's order keep `<=` written as `<`, D-108's target) matched two lines of `src/codegen/cpu_emitter.cpp`. `verify/mutants.py` now reads an `old` text that starts with spaces as its line's indent. `order_keep_lt` is pinned to the unfused copy, and the new `cpu_fuse_order_keep_lt` plants the same break in H10's fused kernel; `l2-smoke-cpu` catches both at 4 edges (`4d56755`). The four builds were rebuilt at `4d56755`, and `bench/e20.py run` ran every step there in 130 min (`results/e20_verification.{json,md}`). The foreign load averaged 2–8 % of a core per step, and 45 % during the 5 s `quick-l1`. The fast gate (`ctest --preset`, label `fast`): 205 of 205 tests on rel (661 s) and 190 of 190 on rel-cuda (787 s). L1: 55 main theorems and 73 of 73 proof mutants (56 s). L2 and T4: 17 of 17 checks of `verify/codegen.sh` on rel, rel-cuda, dev and rel-noopt (2,085 s), with every path counter nonzero, among them H10's fused rows, H11's marks, H12's batched rows, H13's bits and H14's multi-slab rows. L3: the fixed seeds on rel, rel-cuda and dev, and fresh seeds with ten times the cases on rel and rel-cuda. V-mut: 57 of 57 code mutants caught where recorded, with `--escape` (4,052 s). Both verify skills' sync commits move to `4d56755`. The commits after it change only `results/`, this spec's records and the skills' text: `git diff --stat 4d56755 HEAD -- src include patterns verify tests configs CMakeLists.txt` is empty. |

## Appendix E — planning prototypes (not normative)

Built on 2026-11-22 to settle §4.2 and §5.3; throwaway, outside the repository, and they may be
gone. An agent may reuse them or ignore them.

Copied to `~/.cache/blz-fv/prototypes-2026-11-22/` (tool installs stay in `~/.cache/blz-fv/<tool>/`):

- `lean/`: the five Lean modules (earliest witness, pruning soundness, the sg hand model, wedge
  counting, the degree sweep), `mutate.py` (13 mutants) and `check.sh`.
- `dafny/`: `tcyc_greedy.dfy`, `greedy_native.dfy`, `sg_gather.dfy`, `mutants.py`, `run.sh`.
- `cbmc/`: `tcode.cpp`, `index_cf.hpp`, `talgo.c`, `tsweep.cpp`, the lowering script `prep.sh`, and
  **`exh.cpp`, the exhaustive enumeration harness that L2 starts from**, with `diff_index.cpp`.
- `pbt/`: `pbt.cpp` (six RapidCheck properties, including the reference-free `flags` property),
  `mutate.py`, `rerun.sh`, `results/`.
- `algos/`: both speed surveys (`opus.md`, `codex.md`), the operation-counting replica
  `scripts/work.cpp` and the HI-Medium counters `scripts/scc_csv.cpp`, `scripts/bfly_csv.cpp`, with
  their outputs. These produced every [M3] count in §1 and §5.3.
