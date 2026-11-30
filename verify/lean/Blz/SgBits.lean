/-!
# SG binding bits: the binding scan visits only the set positions (SPEC v3 §5.3 H13)

`clean_sg_gather_trigger_sg_filter`, `clean_sg_ord_trigger_sg_filter`
(tests/snapshots/clean_sg_{gather,ord}_cpu.cpp) and
`fused_clean_sg_gather__clean_sg_ord_trigger_sg_filter` (tests/snapshots/fused_cpu.cpp) walk the
binding scan of X.in's window [lo, hi) as

    for (j = next_set_bit(bits, lo, hi); j < hi; j = next_set_bit(bits, j + 1, hi)) body(j)

over `GraphView::in_src_deg2` (built in src/graph/index.cpp), whose bit j is set iff in.nbr[j] has
pout.degree ≥ 2. Each body starts with the same guards, in this order, before anything it can emit:
distinct-first, `S == W`, then H2's binding filter `pout.degree(S) < 2`. This module proves, for all
sizes:
1. **`loop_visits_set`**: given `next_set_bit`'s contract, every run of the loop visits exactly the
   positions of [lo, hi) whose bit is set, in order; **`loop_terminates`**: every start has a run.
2. **`guarded_skips_unset`** and **`body_skips_unset`**: the body emits nothing at an unset position.
3. **`bits_rows_unchanged`**: so the loop emits the rows of the full scan, `for (j = lo; j < hi; ++j)`.
4. **`hashed_filter`** and **`bits_rows_unchanged_hashed`**: the same when distinct-first comes from a
   per-scan hash set (`blzc --disable distinct_first`). The bit is a function of the position's
   node, so the scan skips all of a node's positions or none, and the set agrees on every node the
   scan visits.

`next_set_bit` (include/blz/sg_marks.hpp) and the bits are modelled by their contracts, which T4's
`sg_bits` contract checks on the real code. The rows `body` emits are of any type: the fused
driver's two sinks are one list of tagged rows.
-/
namespace Blz.SgBits

/-! ### The loop -/

/-- `next_set_bit(bits, j, hi)`'s contract for j ≤ hi: the first position in [j, hi) whose bit is
set, or hi. -/
structure NextSetBit (bit : Nat → Bool) (nsb : Nat → Nat → Nat) : Prop where
  ge : ∀ j hi, j ≤ hi → j ≤ nsb j hi
  le : ∀ j hi, j ≤ hi → nsb j hi ≤ hi
  skip : ∀ j hi k, j ≤ hi → j ≤ k → k < nsb j hi → bit k = false
  hit : ∀ j hi, j ≤ hi → nsb j hi < hi → bit (nsb j hi) = true

/-- `Run nsb hi j l`: the loop, at loop variable j, visits l and stops. -/
inductive Run (nsb : Nat → Nat → Nat) (hi : Nat) : Nat → List Nat → Prop
  | stop {j : Nat} : ¬ j < hi → Run nsb hi j []
  | step {j : Nat} {l : List Nat} : j < hi → Run nsb hi (nsb (j + 1) hi) l → Run nsb hi j (j :: l)

/-- The window's positions lo … hi − 1, which the full scan visits. -/
def window (lo hi : Nat) : List Nat := List.range' lo (hi - lo)

theorem window_cons {lo hi : Nat} (h : lo < hi) : window lo hi = lo :: window (lo + 1) hi := by
  unfold window
  rw [show hi - lo = (hi - (lo + 1)) + 1 by omega]
  rfl

/-- Unset positions at the window's head drop out of its filter. -/
theorem filter_window_skip (bit : Nat → Bool) : ∀ (d j m hi : Nat), m - j = d → j ≤ m → m ≤ hi →
    (∀ k, j ≤ k → k < m → bit k = false) → (window j hi).filter bit = (window m hi).filter bit
  | 0, j, m, _, hd, hjm, _, _ => by rw [show j = m by omega]
  | d + 1, j, m, hi, hd, hjm, hmh, hoff => by
    rw [window_cons (show j < hi by omega),
      List.filter_cons_of_neg (by simp [hoff j (Nat.le_refl j) (by omega)])]
    exact filter_window_skip bit d (j + 1) m hi (by omega) (by omega) hmh
      (fun k hk hkm => hoff k (by omega) hkm)

/-- **The loop visits exactly the set positions.** Given `next_set_bit`'s contract, a run from
`next_set_bit(bits, j, hi)` visits the positions of [j, hi) whose bit is set, in order. -/
theorem loop_visits_set {bit : Nat → Bool} {nsb : Nat → Nat → Nat} (hn : NextSetBit bit nsb)
    {hi : Nat} {j' : Nat} {l : List Nat} (hr : Run nsb hi j' l) :
    ∀ j, j ≤ hi → j' = nsb j hi → l = (window j hi).filter bit := by
  induction hr with
  | @stop m hm =>
    intro j hj he
    subst he
    have hmh : nsb j hi = hi := by have := hn.le j hi hj; omega
    rw [filter_window_skip bit _ j hi hi rfl hj (Nat.le_refl hi)
      (fun k hk hkh => hn.skip j hi k hj hk (by omega))]
    simp [window]
  | @step m l hm _ ih =>
    intro j hj he
    subst he
    rw [filter_window_skip bit _ j (nsb j hi) hi rfl (hn.ge j hi hj) (Nat.le_of_lt hm)
        (fun k hk hkm => hn.skip j hi k hj hk hkm),
      window_cons hm, List.filter_cons_of_pos (hn.hit j hi hj hm),
      ih (nsb j hi + 1) hm rfl]

/-- **The loop terminates**: given `next_set_bit`'s contract, a run exists from every j. -/
theorem loop_terminates {bit : Nat → Bool} {nsb : Nat → Nat → Nat} (hn : NextSetBit bit nsb)
    (hi j : Nat) : ∃ l, Run nsb hi j l := by
  by_cases h : j < hi
  · obtain ⟨l, hl⟩ := loop_terminates hn hi (nsb (j + 1) hi)
    exact ⟨j :: l, .step h hl⟩
  · exact ⟨[], .stop h⟩
termination_by hi - j
decreasing_by have := hn.ge (j + 1) hi (by omega); omega

/-! ### The body -/

/-- The body past distinct-first: `if (v_S == v_W) continue;`, then H2's
`if (g.pout.degree(v_S) < 2) { ++bind_filt; continue; }`, then `rest`, the part that may emit. -/
def guarded {R : Type} (nbr : Nat → Nat) (w : Nat) (deg : Nat → Nat) (rest : Nat → List R)
    (k : Nat) : List R :=
  if nbr k = w then [] else if deg (nbr k) < 2 then [] else rest k

/-- The body with the default distinct-first, `if (!g.in.distinct_first(j, lo)) continue;`: a test
of the position alone (its prev_same link against lo), not of what the scan has visited. -/
def body {R : Type} (first : Nat → Bool) (nbr : Nat → Nat) (w : Nat) (deg : Nat → Nat)
    (rest : Nat → List R) (k : Nat) : List R :=
  if first k then guarded nbr w deg rest k else []

/-- **The guards emit nothing at a node of degree < 2.** -/
theorem guarded_skips_unset {R : Type} (nbr : Nat → Nat) (w : Nat) (deg : Nat → Nat)
    (rest : Nat → List R) (k : Nat) (hk : decide (2 ≤ deg (nbr k)) = false) :
    guarded nbr w deg rest k = [] := by
  have : deg (nbr k) < 2 := by simpa using hk
  simp [guarded, this]

/-- **The body emits nothing at an unset position**, as the bits' contract makes its degree < 2. -/
theorem body_skips_unset {R : Type} {bit : Nat → Bool} (first : Nat → Bool) (nbr : Nat → Nat)
    (w : Nat) (deg : Nat → Nat) (rest : Nat → List R) (k : Nat)
    (hbit : bit k = decide (2 ≤ deg (nbr k))) (hk : bit k = false) :
    body first nbr w deg rest k = [] := by
  rw [hbit] at hk
  simp [body, guarded_skips_unset nbr w deg rest k hk]

theorem flatMap_filter_of_nil {α R : Type} (p : α → Bool) (f : α → List R) :
    ∀ (xs : List α), (∀ x ∈ xs, p x = false → f x = []) → (xs.filter p).flatMap f = xs.flatMap f
  | [], _ => rfl
  | x :: xs, h => by
    have ih := flatMap_filter_of_nil p f xs (fun y hy => h y (List.mem_cons_of_mem x hy))
    cases hp : p x
    · rw [List.filter_cons_of_neg (by simp [hp]), List.flatMap_cons, h x List.mem_cons_self hp,
        List.nil_append, ih]
    · rw [List.filter_cons_of_pos hp, List.flatMap_cons, List.flatMap_cons, ih]

/-- **The rows are unchanged.** Given `next_set_bit`'s contract and the bits' (bit k is
`pout.degree(in.nbr[k]) ≥ 2` on the window), a run of the bits loop emits the rows of the full scan
`for (j = lo; j < hi; ++j) body(j)`. -/
theorem bits_rows_unchanged {R : Type} {bit : Nat → Bool} {nsb : Nat → Nat → Nat}
    (hn : NextSetBit bit nsb) (first : Nat → Bool) (nbr : Nat → Nat) (w : Nat) (deg : Nat → Nat)
    (rest : Nat → List R) {lo hi : Nat} (hlo : lo ≤ hi)
    (hbits : ∀ k ∈ window lo hi, bit k = decide (2 ≤ deg (nbr k)))
    {l : List Nat} (hr : Run nsb hi (nsb lo hi) l) :
    l.flatMap (body first nbr w deg rest) = (window lo hi).flatMap (body first nbr w deg rest) := by
  rw [loop_visits_set hn hr lo hlo rfl]
  exact flatMap_filter_of_nil bit _ (window lo hi)
    (fun k hk hb => body_skips_unset first nbr w deg rest k (hbits k hk) hb)

/-! ### Distinct-first from a hash set (`blzc --disable distinct_first`) -/

/-- `ds.clear()`, then per position: `if (!ds.insert(g.in.nbr[j])) continue;`, then `g`. -/
def hashed {R : Type} (nbr : Nat → Nat) (g : Nat → List R) : List Nat → List Nat → List R
  | [], _ => []
  | k :: ks, seen => if nbr k ∈ seen then hashed nbr g ks seen else g k ++ hashed nbr g ks (nbr k :: seen)

/-- **Skipping by node keeps the hashed scan's rows.** Dropping every position whose node fails q,
where g emits nothing, gives the same rows from any two sets that agree on the nodes passing q. -/
theorem hashed_filter {R : Type} (nbr : Nat → Nat) (q : Nat → Bool) (g : Nat → List R) :
    ∀ (ks seen seen' : List Nat), (∀ k ∈ ks, q (nbr k) = false → g k = []) →
    (∀ y, q y = true → (y ∈ seen' ↔ y ∈ seen)) →
    hashed nbr g (ks.filter (fun k => q (nbr k))) seen' = hashed nbr g ks seen
  | [], _, _, _, _ => rfl
  | k :: ks, seen, seen', hg, hs => by
    have hg' : ∀ k' ∈ ks, q (nbr k') = false → g k' = [] :=
      fun k' hk' => hg k' (List.mem_cons_of_mem k hk')
    cases hq : q (nbr k)
    · rw [List.filter_cons_of_neg (by simp [hq])]
      simp only [hashed]
      split
      · exact hashed_filter nbr q g ks seen seen' hg' hs
      · rw [hg k List.mem_cons_self hq, List.nil_append]
        refine hashed_filter nbr q g ks (nbr k :: seen) seen' hg' (fun y hy => ?_)
        have hne : y ≠ nbr k := fun e => by rw [e, hq] at hy; cases hy
        simp [hne, hs y hy]
    · rw [List.filter_cons_of_pos (by simp [hq])]
      simp only [hashed]
      have hk := hs (nbr k) hq
      by_cases hin : nbr k ∈ seen
      · rw [ite_eq_left (hk.mpr hin), ite_eq_left hin]
        exact hashed_filter nbr q g ks seen seen' hg' hs
      · rw [ite_eq_right (fun h => hin (hk.mp h)), ite_eq_right hin]
        congr 1
        exact hashed_filter nbr q g ks (nbr k :: seen) (nbr k :: seen') hg'
          (fun y hy => by simp [hs y hy])

/-- **The rows are unchanged with a hash-set distinct-first.** Given the contracts of
`bits_rows_unchanged`, a run of the bits loop with the hashed body emits the full scan's rows. -/
theorem bits_rows_unchanged_hashed {R : Type} {bit : Nat → Bool} {nsb : Nat → Nat → Nat}
    (hn : NextSetBit bit nsb) (nbr : Nat → Nat) (w : Nat) (deg : Nat → Nat) (rest : Nat → List R)
    {lo hi : Nat} (hlo : lo ≤ hi)
    (hbitsH : ∀ k ∈ window lo hi, bit k = decide (2 ≤ deg (nbr k)))
    {l : List Nat} (hr : Run nsb hi (nsb lo hi) l) :
    hashed nbr (guarded nbr w deg rest) l [] = hashed nbr (guarded nbr w deg rest) (window lo hi) [] := by
  rw [loop_visits_set hn hr lo hlo rfl, List.filter_congr hbitsH]
  exact hashed_filter nbr (fun y => decide (2 ≤ deg y)) _ (window lo hi) [] []
    (fun k _ hq => guarded_skips_unset nbr w deg rest k hq) (fun _ _ => Iff.rfl)

end Blz.SgBits
