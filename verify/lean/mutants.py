"""L1's proof mutants (SPEC v3 §4.3, AC-V3-3): each one changes one line of a model of the code, of
a contract or of a claim, and must make the build fail. Run by `verify/algorithms.sh --mutants`:

    python3 -I mutants.py BUILT_PROJECT_DIR

BUILT_PROJECT_DIR is a copy of verify/lean whose `lake build` has passed; each mutant builds in a
fresh copy of it (with its .lake, so only the mutated module and what imports it rebuild).

Each entry is (name, module, old, new, where, claim); `old` must occur exactly once in the module.
`where` lists the declarations that fail to elaborate, in source order, as Module.decl; the run
checks it, so the record cannot go stale. `claim` is the one among them whose statement the mutant
makes false, so that no proof of it can exist. The first failure is then either

  claim  the false claim itself, or
  step   a proof step of a declaration whose statement still holds (a brittle proof), before the
         false claim fails further down.

A mutant that builds is SURVIVED, one that fails elsewhere than `where` is MOVED; either, or a
pattern not found exactly once (BAD), fails the run.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

LAKE = os.environ.get("LAKE") or os.path.join(
    os.environ.get("ELAN_HOME", os.path.expanduser("~/.cache/blz-fv/lean/elan")), "bin", "lake")

R4_GREEDY = "| some x => (greedy o first lo hi (max lo (o.next x)) Ls).map (x :: ·)"
CLEAN_TCYC = "(greedy .le first (t - δ + 1) t (t - δ + 1) hops).isSome"
MIRROR = "| some y => (latestGreedy o last lo vis (min (o.prev y) vis) Ls).map (y :: ·)"
CLEAN_TCHAIN = "(latestGreedy .le last (t - δ + 1) t t hops.reverse).isSome"

MUTANTS = [  # (name, module, old, new, where, claim)
    # Hops: the rule itself
    ("spec drops the closing link t_k R t", "Hops",
     "  | [x], t => R x t", "  | [x], _ => True",
     ["Hops.Chain.head_rel", "Hops.Chain.le_end", "Hops.Chain.mono_end", "Hops.chain_snoc"],
     "Hops.Chain.head_rel"),
    ("spec drops the window's lower bound", "Hops",
     "Picks ts hops ∧ (∀ x ∈ ts.head?, lo ≤ x) ∧ Chain o.rel ts t",
     "Picks ts hops ∧ True ∧ Chain o.rel ts t",
     ["EarliestWitness.Witness.mono_lo", "EarliestWitness.Witness.cons",
      "EarliestWitness.Witness.uncons", "EarliestWitness.clean_tcyc_earliest_witness",
      "LatestWitness.Witness.snoc", "LatestWitness.witness_snoc",
      "LatestWitness.clean_tchain_latest_witness"],
     "EarliestWitness.Witness.uncons"),
    # EarliestWitness: tcyc, R4 and the strict order
    ("R4: the greedy advances to x + 1 under ≤", "EarliestWitness",
     R4_GREEDY, R4_GREEDY.replace("(o.next x)", "(x + 1)"),
     ["EarliestWitness.greedy_sound", "EarliestWitness.greedy_complete",
      "EarliestWitness.example@215"],
     "EarliestWitness.greedy_complete"),
    ("R4: a strict spec under the ≤ greedy", "EarliestWitness",
     "Chain (· ≤ ·) ts t) ↔", "Chain (· < ·) ts t) ↔",
     ["EarliestWitness.clean_tcyc_earliest_witness"],
     "EarliestWitness.clean_tcyc_earliest_witness"),
    ("R4: an open upper bound, t_k < t", "EarliestWitness",
     CLEAN_TCYC, CLEAN_TCYC.replace("(t - δ + 1) t (t - δ + 1)", "(t - δ + 1) (t - 1) (t - δ + 1)"),
     ["EarliestWitness.clean_tcyc_earliest_witness"],
     "EarliestWitness.clean_tcyc_earliest_witness"),
    ("R4: a closed lower bound, t - δ ≤ t_1", "EarliestWitness",
     CLEAN_TCYC, CLEAN_TCYC.replace("(t - δ + 1) t (t - δ + 1)", "(t - δ) t (t - δ)"),
     ["EarliestWitness.clean_tcyc_earliest_witness"],
     "EarliestWitness.clean_tcyc_earliest_witness"),
    ("strict order: the greedy stays at x under <", "EarliestWitness",
     R4_GREEDY, R4_GREEDY.replace("(o.next x)", "x"),
     ["EarliestWitness.greedy_sound", "EarliestWitness.greedy_complete"],
     "EarliestWitness.greedy_sound"),
    ("contract: a hop's answer need not be the earliest", "EarliestWitness",
     "  | some y => y ∈ L ∧ b ≤ y ∧ y ≤ hi ∧ ∀ x ∈ L, b ≤ x → x ≤ hi → y ≤ x",
     "  | some y => y ∈ L ∧ b ≤ y ∧ y ≤ hi",
     ["EarliestWitness.greedy_sound", "EarliestWitness.greedy_complete",
      "EarliestWitness.earliestIn_spec", "EarliestWitness.IsEarliest.unique"],
     "EarliestWitness.greedy_complete"),
    # LatestWitness: tchain's mirror, R4 and the strict order
    ("R4 mirror: the cap drops to y - 1 under ≤", "LatestWitness",
     MIRROR, MIRROR.replace("(o.prev y)", "(y - 1)"),
     ["LatestWitness.latestGreedy_sound", "LatestWitness.latestGreedy_complete",
      "LatestWitness.example@208"],
     "LatestWitness.latestGreedy_complete"),
    ("strict order mirror: the cap stays at y under <", "LatestWitness",
     MIRROR, MIRROR.replace("(o.prev y)", "y"),
     ["LatestWitness.latestGreedy_sound", "LatestWitness.latestGreedy_complete"],
     "LatestWitness.latestGreedy_sound"),
    ("R4 mirror: hop 1's cap t - 1", "LatestWitness",
     CLEAN_TCHAIN, CLEAN_TCHAIN.replace("(t - δ + 1) t t", "(t - δ + 1) t (t - 1)"),
     ["LatestWitness.clean_tchain_latest_witness"],
     "LatestWitness.clean_tchain_latest_witness"),
    ("R4 mirror: a closed lower bound t - δ", "LatestWitness",
     CLEAN_TCHAIN, CLEAN_TCHAIN.replace("(t - δ + 1) t t", "(t - δ) t t"),
     ["LatestWitness.clean_tchain_latest_witness"],
     "LatestWitness.clean_tchain_latest_witness"),
    ("R4 mirror: the hops walked forward, not from the trigger back", "LatestWitness",
     CLEAN_TCHAIN, CLEAN_TCHAIN.replace("hops.reverse", "hops"),
     ["LatestWitness.clean_tchain_latest_witness"],
     "LatestWitness.clean_tchain_latest_witness"),
    ("contract: a hop's answer need not be the latest", "LatestWitness",
     "  | some y => y ∈ L ∧ lo ≤ y ∧ y ≤ c ∧ ∀ x ∈ L, lo ≤ x → x ≤ c → x ≤ y",
     "  | some y => y ∈ L ∧ lo ≤ y ∧ y ≤ c",
     ["LatestWitness.latestGreedy_sound", "LatestWitness.latestGreedy_complete",
      "LatestWitness.latestIn_spec", "LatestWitness.IsLatest.unique"],
     "LatestWitness.latestGreedy_complete"),
    # OrderTest: sg_ord
    ("sg_ord: the test compares max(e3) R min(e2)", "OrderTest",
     "  | some a, some c => decide (o.rel a c)", "  | some a, some c => decide (o.rel c a)",
     ["OrderTest.order_test", "OrderTest.example@66"],
     "OrderTest.order_test"),
    ("sg_ord: y → w probed for its earliest edge, not its latest", "OrderTest",
     "(hA : IsEarliest A lo hi ea) (hB : IsLatest B lo hi la)",
     "(hA : IsEarliest A lo hi ea) (hB : IsEarliest B lo hi la)",
     ["OrderTest.order_test", "OrderTest.clean_sg_ord_order_test"],
     "OrderTest.order_test"),
    ("sg_ord: a missing witness keeps y (the cold run of verify-algorithms)", "OrderTest",
     "  | _, _ => false", "  | _, _ => true",
     ["OrderTest.order_test"],
     "OrderTest.order_test"),
    ("sg_ord R6b: the window's upper bound t - 1", "OrderTest",
     "(hA : IsEarliest A (t - δ + 1) t ea) (hB : IsLatest B (t - δ + 1) t la)",
     "(hA : IsEarliest A (t - δ + 1) (t - 1) ea) (hB : IsLatest B (t - δ + 1) (t - 1) la)",
     ["OrderTest.clean_sg_ord_order_test"],
     "OrderTest.clean_sg_ord_order_test"),
    # Scan: distinct_first and count_distinct
    ("distinct_first: a scan visits every entry", "Scan",
     "if e.nbr ∈ pre then firstsFrom (e.nbr :: pre) es else e :: firstsFrom (e.nbr :: pre) es",
     "if e.nbr ∈ pre then e :: firstsFrom (e.nbr :: pre) es else e :: firstsFrom (e.nbr :: pre) es",
     ["Scan.mem_nbr_firstsFrom", "Scan.mem_firstsFrom", "Scan.firstsFrom_nodup",
      "Scan.firstsFrom_earliest"],
     "Scan.mem_nbr_firstsFrom"),
    ("scan: the earliest binding without the list sorted by ts", "Scan",
     "theorem scanBinding_isEarliest {L : List Entry} (hs : L.Pairwise (fun a c => a.ts ≤ c.ts))",
     "theorem scanBinding_isEarliest {L : List Entry}",
     ["Scan.scanBinding_isEarliest", "Scan.scanBinding_eq_earliestIn"],
     "Scan.scanBinding_isEarliest"),
    ("range: an open lower bound b < ts", "Scan",
     "decide (b ≤ e.ts) && decide (e.ts ≤ hi) && decide (e.eid ≤ me)",
     "decide (b < e.ts) && decide (e.ts ≤ hi) && decide (e.eid ≤ me)",
     ["Scan.scanBinding_isSome", "Scan.scanBinding_isEarliest"],
     "Scan.scanBinding_isSome"),
    # Gs: R7
    ("gs: the gate emits a when b = 0", "Gs",
     "def gsRow (a b : Nat) : Nat := if a = 0 then 0 else if b = 0 then 0 else min a b",
     "def gsRow (a b : Nat) : Nat := if a = 0 then 0 else if b = 0 then a else min a b",
     ["Gs.gsRow_eq"],
     "Gs.gsRow_eq"),
    ("gs R7: A keeps the source w", "Gs",
     "gsRow (countDistinct (fun s => !(s == w))", "gsRow (countDistinct (fun _ => true)",
     ["Gs.clean_gs_row"],
     "Gs.clean_gs_row"),
    # Sweep: the sweep lowering
    ("sweep: evicts ts ≤ lower(t_j), one too many", "Sweep",
     "if _h : s.lo < s.hi ∧ c.ts s.lo < lts then", "if _h : s.lo < s.hi ∧ c.ts s.lo ≤ lts then",
     ["Sweep.advLo_spec"],
     "Sweep.advLo_spec"),
    ("sweep, timestamp visibility: ts < t leaves the ties out", "Sweep",
     "decide (k < c.b) && decide (c.ts k ≤ c.ts j)",
     "decide (k < c.b) && decide (c.ts k < c.ts j)",
     ["Sweep.advHi_spec"],
     "Sweep.advHi_spec"),
    ("sweep, distinct: leave tests seen before the decrement", "Sweep",
     "(if c.distinct then s.count - (if seen' y = 0 then 1 else 0) else s.count - 1)",
     "(if c.distinct then s.count - (if s.seen y = 0 then 1 else 0) else s.count - 1)",
     ["Sweep.CountInv.leave"],
     "Sweep.CountInv.leave"),
    ("sweep, distinct: clearing misses the window's last entry", "Sweep",
     "(List.range' s.lo (s.hi - s.lo)).foldl", "(List.range' s.lo (s.hi - s.lo - 1)).foldl",
     ["Sweep.clear_zero"],
     "Sweep.clear_zero"),
    ("sweep, H3 range-rank: off-by-one hi - lo - 1", "Sweep",
     "(after c (j + 1)).count = Int.ofNat ((after c (j + 1)).hi - (after c (j + 1)).lo)",
     "(after c (j + 1)).count = Int.ofNat ((after c (j + 1)).hi - (after c (j + 1)).lo - 1)",
     ["Sweep.range_rank_count"],
     "Sweep.range_rank_count"),
    ("sweep, H3 range-rank: distinct count is not hi - lo", "Sweep",
     "(hnd : c.distinct = false) (hkeep : ∀ y, c.keep y = true)",
     "(hnd : c.distinct = true) (hkeep : ∀ y, c.keep y = true)",
     ["Sweep.range_rank_count"],
     "Sweep.range_rank_count"),
    ("sweep, H3 tie-group: the group runs one past hi", "Sweep",
     "∀ j', j ≤ j' → j' < (after c (j + 1)).hi →",
     "∀ j', j ≤ j' → j' ≤ (after c (j + 1)).hi →",
     ["Sweep.tie_group_same_count"],
     "Sweep.tie_group_same_count"),
    # Chunks: range mining through the chunk driver (H7)
    ("chunks: the last partial chunk dropped", "Chunks",
     "if _h : a < n ∧ 0 < k then", "if _h : a + k ≤ n ∧ 0 < k then",
     ["Chunks.chunksFrom_flatMap", "Chunks.length_chunksFrom"],
     "Chunks.chunksFrom_flatMap"),
    ("chunks: a chunk ends one past the next chunk's start", "Chunks",
     "(a, a + min k (n - a))", "(a, a + min (k + 1) (n - a))",
     ["Chunks.mem_chunksFrom", "Chunks.chunksFrom_flatMap"],
     "Chunks.mem_chunksFrom"),
    ("chunks: the next chunk starts one past the chunk's end", "Chunks",
     "chunksFrom k n (a + k)", "chunksFrom k n (a + k + 1)",
     ["Chunks.chunksFrom_flatMap", "Chunks.length_chunksFrom"],
     "Chunks.chunksFrom_flatMap"),
    ("contract: chunk_rows may be 0", "Chunks",
     "theorem chunks_cover {k n : Nat} (hk : 0 < k) :", "theorem chunks_cover {k n : Nat} :",
     ["Chunks.chunks_cover"],
     "Chunks.chunks_cover"),
    ("slice: a range's part from a, not first + a", "Chunks",
     "| .range f _, a, b => .range (f + a) (f + b)", "| .range f _, a, b => .range a b",
     ["Chunks.slice_eids"],
     "Chunks.slice_eids"),
    ("slice: every part of a sample from its first eid", "Chunks",
     "| .sample es, a, b => .sample ((es.drop a).take (b - a))", "| .sample es, a, b => .sample (es.take (b - a))",
     ["Chunks.slice_eids"],
     "Chunks.slice_eids"),
    ("run_block: each put from the buffer's start, not buf + (c - a) * cols", "Chunks",
     ".drop ((q.1 - p.1) * cols))", ".drop 0)",
     ["Chunks.runBlock_flatten"],
     "Chunks.runBlock_flatten"),
    ("run_block: the put's offset in rows, not cells", "Chunks",
     ".drop ((q.1 - p.1) * cols))", ".drop (q.1 - p.1))",
     ["Chunks.runBlock_flatten"],
     "Chunks.runBlock_flatten"),
    ("stream: the hash restarts at each put", "Chunks",
     "puts.foldl (fun h c => cellHash h c) h0", "puts.foldl (fun _ c => cellHash h0 c) h0",
     ["Chunks.stream_hash"],
     "Chunks.stream_hash"),
    ("contract: rows depend on the trigger only for the whole selection", "Chunks",
     "(hk : 0 < k) (hmine : Local mine row) (sel : Sel) :",
     "(hk : 0 < k) (sel : Sel) (hmine : mine sel = sel.eids.flatMap row) :",
     ["Chunks.runChunked_flatten"],
     "Chunks.runChunked_flatten"),
    ("contract: a row may have fewer than cols cells", "Chunks",
     "(hcols : ∀ e, (row e).length = cols) (sel : Sel) :", "(hcols : ∀ e, (row e).length ≤ cols) (sel : Sel) :",
     ["Chunks.runBlock_flatten", "Chunks.runBlock_hash"],
     "Chunks.runBlock_flatten"),
    # SlabScc: slab SCC filter for clean tcyc (H1; trigger slab width W, H14)
    ("slab_scc: truncating division instead of floor division", "SlabScc",
     "  if t.tmod w < 0 then t.tdiv w - 1 else t.tdiv w", "  t.tdiv w",
     ["SlabScc.cppFloorDiv_bounds"],
     "SlabScc.cppFloorDiv_bounds"),
    ("slab_scc: slab drops the halo (k * W lower bound)", "SlabScc",
     "    k * W - δ ≤ t' ∧ t' < (k + 1) * W := by",
     "    k * W ≤ t' ∧ t' < (k + 1) * W := by",
     ["SlabScc.slab_contains_window", "SlabScc.slab_contains_trigger", "SlabScc.walk_of_witness"],
     "SlabScc.slab_contains_window"),
    ("slab_scc: halo one short of the window's closed end (k * W - δ + 1)", "SlabScc",
     "    k * W - δ ≤ t' ∧ t' < (k + 1) * W := by",
     "    k * W - δ + 1 ≤ t' ∧ t' < (k + 1) * W := by",
     ["SlabScc.slab_contains_window", "SlabScc.slab_contains_trigger", "SlabScc.walk_of_witness"],
     "SlabScc.slab_contains_window"),
    ("slab_scc: slab ends at k * W + δ, H1's end only at W = δ", "SlabScc",
     "    k * W - δ ≤ t' ∧ t' < (k + 1) * W := by",
     "    k * W - δ ≤ t' ∧ t' < k * W + δ := by",
     ["SlabScc.slab_contains_window", "SlabScc.slab_contains_trigger", "SlabScc.walk_of_witness"],
     "SlabScc.slab_contains_window"),
    ("slab_scc: slab graph model's halo two short (k * W - δ + 2)", "SlabScc",
     "  E_all.filter fun e => decide (k * W - δ ≤ e.ts) && decide (e.ts < (k + 1) * W)",
     "  E_all.filter fun e => decide (k * W - δ + 2 ≤ e.ts) && decide (e.ts < (k + 1) * W)",
     ["SlabScc.mem_slabEdges"],
     "SlabScc.mem_slabEdges"),
    ("slab_scc: slab excludes trigger timestamp (upper bound k * W)", "SlabScc",
     "    k * W - δ ≤ t ∧ t < (k + 1) * W :=",
     "    k * W - δ ≤ t ∧ t < k * W :=",
     ["SlabScc.slab_contains_trigger", "SlabScc.slab_scc_keeps_cycle"],
     "SlabScc.slab_contains_trigger"),
    ("slab_scc: drops V-cert label monotonicity", "SlabScc",
     "  ∀ e ∈ E, label e.dst ≤ label e.src", "  ∀ e ∈ E, label e.dst ≤ label e.dst",
     ["SlabScc.walk_mono", "SlabScc.walk_mem_bounds", "SlabScc.closed_walk_same_label"],
     "SlabScc.walk_mono"),
    ("slab_scc: drops trigger edge from closed walk", "SlabScc",
     "    (htrig : (⟨U, V, t⟩ : Edge) ∈ E) (hw : Walk E V cs) (hend : (V :: cs).getLast? = some U) :",
     "    (htrig : True) (hw : Walk E V cs) (hend : (V :: cs).getLast? = some U) :",
     ["SlabScc.closed_walk_same_label", "SlabScc.slab_scc_keeps_cycle"],
     "SlabScc.closed_walk_same_label"),
    ("slab_scc: drops window lower bound t - δ < e.ts", "SlabScc",
     "    (hwin : ∀ e ∈ E_win, e ∈ E_all ∧ t - δ < e.ts ∧ e.ts ≤ t) :",
     "    (hwin : ∀ e ∈ E_win, e ∈ E_all ∧ e.ts ≤ t) :",
     ["SlabScc.walk_of_witness", "SlabScc.slab_scc_keeps_cycle"],
     "SlabScc.walk_of_witness"),
    ("slab_scc: filter reverses valid -> keep implication", "SlabScc",
     "    (hkeep : ∀ x, valid x = true → keep x = true) :",
     "    (hkeep : ∀ x, keep x = true → valid x = true) :",
     ["SlabScc.filter_rows_unchanged"],
     "SlabScc.filter_rows_unchanged"),
    # SgFilter: SG fallback degree-2 filter for clean sg and sg_ord (H2)
    ("sg_filter: hasTwoDistinct tests equality instead of inequality", "SgFilter",
     "  | a :: rest => rest.any (fun y => y != a)",
     "  | a :: rest => rest.any (fun y => y == a)",
     ["SgFilter.hasTwoDistinct_iff"],
     "SgFilter.hasTwoDistinct_iff"),
    ("sg_filter: hasTwoDistinct rejects two-element lists", "SgFilter",
     "  | [_] => false",
     "  | [_] => false\n  | [_, _] => false",
     ["SgFilter.hasTwoDistinct_iff"],
     "SgFilter.hasTwoDistinct_iff"),
    ("sg_filter: pcsrDegree drops window containment hsub", "SgFilter",
     "    (hsub : ∀ y ∈ win, y ∈ all)",
     "    (hsub : True)",
     ["SgFilter.pcsrDegree_ge2_of_two", "SgFilter.sg_filter_keeps_unordered"],
     "SgFilter.pcsrDegree_ge2_of_two"),
    ("sg_filter: unordered filter demands degree >= 3", "SgFilter",
     "    (2 ≤ distinctCount allW ∧ hasTwoDistinct nw = true) ∧",
     "    (3 ≤ distinctCount allW ∧ hasTwoDistinct nw = true) ∧",
     ["SgFilter.sg_filter_keeps_unordered", "SgFilter.sg_filter_keeps_ordered"],
     "SgFilter.sg_filter_keeps_unordered"),
    ("sg_filter: binding filter reverses size>=2 -> keep implication", "SgFilter",
     "    (hkeep : ∀ x ∈ cands, 2 ≤ size x → keep x = true) :",
     "    (hkeep : ∀ x ∈ cands, keep x = true → 2 ≤ size x) :",
     ["SgFilter.sg_filter_emits_unchanged"],
     "SgFilter.sg_filter_emits_unchanged"),
    ("sg_filter: trigger filter weakens size < 2 to size <= 2", "SgFilter",
     "    (htrig : trigKeep = false → ∀ x ∈ cands, size x < 2) :",
     "    (htrig : trigKeep = false → ∀ x ∈ cands, size x ≤ 2) :",
     ["SgFilter.sg_trigger_filter_unchanged"],
     "SgFilter.sg_trigger_filter_unchanged"),
    # SgFuse: CPU SG+sg_ord one-pass fusion (H10)
    ("sg_fuse: drops SameSupport probe contract", "SgFuse",
     "  ∀ y, (f y).isSome = (g y).isSome",
     "  ∀ _y : α, True",
     ["SgFuse.fusedStep_eq"],
     "SgFuse.fusedStep_eq"),
    ("sg_fuse: ord count takes unordered count", "SgFuse",
     "      | some s => if (if scanOut then keep s p else keep p s) then o + 1 else o",
     "      | some _ => o + 1",
     ["SgFuse.fusedStep_eq"],
     "SgFuse.fusedStep_eq"),
    ("sg_fuse: drops shared binding guard equality", "SgFuse",
     "    (hbind : ∀ b ∈ bs, bindKeepU b = bindKeepO b)",
     "    (hbind : True)",
     ["SgFuse.fused_binding_loop_eq"],
     "SgFuse.fused_binding_loop_eq"),
    # SgMarks: SG trigger marks for clean sg and sg_ord (H11)
    ("sg_marks: the upper end stops before ts = t", "SgMarks",
     "  if _h : s.hi < c.bw ∧ c.ts s.hi ≤ t then advHi t (enter c s) else s",
     "  if _h : s.hi < c.bw ∧ c.ts s.hi < t then advHi t (enter c s) else s",
     ["SgMarks.advHi_spec"],
     "SgMarks.advHi_spec"),
    ("sg_marks: the lower end evicts ts = lower(t)", "SgMarks",
     "  if _h : s.lo < s.hi ∧ c.ts s.lo < lts then advLo lts { s with lo := s.lo + 1 } else s",
     "  if _h : s.lo < s.hi ∧ c.ts s.lo ≤ lts then advLo lts { s with lo := s.lo + 1 } else s",
     ["SgMarks.advLo_spec"],
     "SgMarks.advLo_spec"),
    ("sg_marks: d moves on a repeated neighbour", "SgMarks",
     "    d := if 0 < s.hi ∧ c.nbr (s.hi - 1) ≠ c.nbr s.hi then ((s.hi - 1 : Nat) : Int) else s.d }",
     "    d := if 0 < s.hi ∧ c.nbr (s.hi - 1) = c.nbr s.hi then ((s.hi - 1 : Nat) : Int) else s.d }",
     ["SgMarks.DInv.enter"],
     "SgMarks.DInv.enter"),
    ("sg_marks: the two-distinct test drops lo", "SgMarks",
     "def twoDistinct (s : State) : Bool := decide ((s.lo : Int) ≤ s.d)",
     "def twoDistinct (s : State) : Bool := decide ((0 : Int) ≤ s.d)",
     ["SgMarks.marks_two_distinct"],
     "SgMarks.marks_two_distinct"),
    ("sg_marks: a failing first test keeps its mark", "SgMarks",
     "    (if !p₂ then false else (if !p₁ then false else true)) = (p₁ && p₂) := by",
     "    (if !p₂ then false else (if !p₁ then true else true)) = (p₁ && p₂) := by",
     ["SgMarks.marks_store_zero"],
     "SgMarks.marks_store_zero"),
    ("sg_marks: skip admits a candidate of size 2", "SgMarks",
     "    (hmark : mark = false → cands = [] ∨ ∀ x ∈ cands, size x < 2) :",
     "    (hmark : mark = false → cands = [] ∨ ∀ x ∈ cands, size x ≤ 2) :",
     ["SgMarks.marks_skip_unchanged"],
     "SgMarks.marks_skip_unchanged"),
    # SgBits: SG binding bits for clean sg and sg_ord (H13)
    ("sg_bits: the loop steps from j, not j + 1", "SgBits",
     "  | step {j : Nat} {l : List Nat} : j < hi → Run nsb hi (nsb (j + 1) hi) l → Run nsb hi j (j :: l)",
     "  | step {j : Nat} {l : List Nat} : j < hi → Run nsb hi (nsb j hi) l → Run nsb hi j (j :: l)",
     ["SgBits.loop_visits_set", "SgBits.loop_terminates"],
     "SgBits.loop_terminates"),
    ("sg_bits: next_set_bit may pass a set bit", "SgBits",
     "  hit : ∀ j hi, j ≤ hi → nsb j hi < hi → bit (nsb j hi) = true",
     "  hit : ∀ j hi, j ≤ hi → nsb j hi < hi → True",
     ["SgBits.loop_visits_set"],
     "SgBits.loop_visits_set"),
    ("sg_bits: the binding filter rejects degree 0 only", "SgBits",
     "  if nbr k = w then [] else if deg (nbr k) < 2 then [] else rest k",
     "  if nbr k = w then [] else if deg (nbr k) < 1 then [] else rest k",
     ["SgBits.guarded_skips_unset"],
     "SgBits.guarded_skips_unset"),
    ("sg_bits: the body skips at a set bit only", "SgBits",
     "    (hbit : bit k = decide (2 ≤ deg (nbr k))) (hk : bit k = false) :",
     "    (hbit : bit k = decide (2 ≤ deg (nbr k))) (hk : bit k = true) :",
     ["SgBits.body_skips_unset", "SgBits.bits_rows_unchanged"],
     "SgBits.body_skips_unset"),
    ("sg_bits: the bits test degree >= 3", "SgBits",
     "    (hbits : ∀ k ∈ window lo hi, bit k = decide (2 ≤ deg (nbr k)))",
     "    (hbits : ∀ k ∈ window lo hi, bit k = decide (3 ≤ deg (nbr k)))",
     ["SgBits.bits_rows_unchanged"],
     "SgBits.bits_rows_unchanged"),
    ("sg_bits: the hashed scan skips by position, not node", "SgBits",
     "    hashed nbr g (ks.filter (fun k => q (nbr k))) seen' = hashed nbr g ks seen",
     "    hashed nbr g (ks.filter (fun k => q k)) seen' = hashed nbr g ks seen",
     ["SgBits.hashed_filter", "SgBits.bits_rows_unchanged_hashed"],
     "SgBits.hashed_filter"),
    ("sg_bits: the hashed bits test degree >= 3", "SgBits",
     "    (hbitsH : ∀ k ∈ window lo hi, bit k = decide (2 ≤ deg (nbr k)))",
     "    (hbitsH : ∀ k ∈ window lo hi, bit k = decide (3 ≤ deg (nbr k)))",
     ["SgBits.bits_rows_unchanged_hashed"],
     "SgBits.bits_rows_unchanged_hashed"),
]

DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable)\s+)*"
                  r"(theorem|lemma|def|example|instance|structure|abbrev|inductive)\b\s*([^\s:({\[]*)")
ERROR = re.compile(r"^error: (?:\./)*Blz/(\w+)\.lean:(\d+):\d+:")


def decl_at(lines, line):
    """The declaration that contains 1-based `line`."""
    for i in range(line - 1, -1, -1):
        m = DECL.match(lines[i])
        if m:
            return m.group(2) if m.group(1) != "example" else f"example@{i + 1}"
    return f"line{line}"


def failed_decls(root, out):
    found = []
    for l in out.splitlines():
        m = ERROR.match(l)
        if not m:
            continue
        mod, line = m.group(1), int(m.group(2))
        with open(os.path.join(root, "Blz", mod + ".lean"), encoding="utf-8") as f:
            name = f"{mod}.{decl_at(f.read().split(chr(10)), line)}"
        if name not in found:
            found.append(name)
    return found


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -I mutants.py BUILT_PROJECT_DIR")
    base = os.path.abspath(sys.argv[1])
    bad = 0
    with tempfile.TemporaryDirectory(prefix="blz-l1-mutants-") as tmp:
        for i, (name, mod, old, new, where, claim) in enumerate(MUTANTS, 1):
            root = os.path.join(tmp, str(i))
            shutil.copytree(base, root, symlinks=True)
            path = os.path.join(root, "Blz", mod + ".lean")
            with open(path, encoding="utf-8") as f:
                src = f.read()
            if src.count(old) != 1:
                print(f"BAD      {i:2} {name}: the pattern occurs {src.count(old)} times in {mod}.lean")
                bad += 1
                continue
            with open(path, "w", encoding="utf-8") as f:
                f.write(src.replace(old, new))
            r = subprocess.run([LAKE, "build"], cwd=root, capture_output=True, text=True)
            got = failed_decls(root, r.stdout + r.stderr)
            status = "SURVIVED" if r.returncode == 0 else "KILLED" if got == where else "MOVED"
            bad += status != "KILLED"
            kind = "claim" if got[:1] == [claim] else "step"
            print(f"{status:8} {i:2} {name}")
            print(f"{'':11} fails at {', '.join(got) or '(no error line)'}")
            if status == "KILLED":
                tail = "" if kind == "claim" else f"; the false claim: {claim}"
                print(f"{'':11} first failure: {kind}{tail}")
            else:
                print(f"{'':11} recorded: {', '.join(where)}")
            shutil.rmtree(root)
    print(f"{len(MUTANTS) - bad} of {len(MUTANTS)} mutants killed where recorded")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
