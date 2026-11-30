import Blz.Sweep
import Blz.SgFilter

/-!
# SG trigger marks: one forward pass per node gives every trigger's sg_filter test (SPEC v3 §5.3 H11)

`clean_sg_{gather,scatter,ord}_sg_marks` (tests/snapshots/clean_sg_{gather,scatter,ord}_cpu.cpp)
fill a trigger range's marks with 1 and call `sg_mark_sweep` (include/blz/sg_marks.hpp) twice. Each
call walks, for every node x, the triggers of x's list `trig` (the triggers whose src, for an
out-list, or dst, for an in-list, is x) in ts order, with two pointers into x's list `win`: `hi`
moves forward over the entries the trigger sees (ts ≤ t, SPEC v3 R3), `lo` over the entries older
than `lower(t)`, capped at `hi`. A third variable `d` holds the last position below `hi − 1` whose
neighbour differs from position `hi − 1`'s, or −1. The non-empty test is `lo < hi`, the two-distinct
test `lo ≤ d`, and a failing test stores 0 in the trigger's mark.

The sg_filter driver (`<pattern>_trigger_sg_filter`) computes the same two tests per trigger with
`range(x, lower(t), t, kAnyEid)`: it returns when the binding scan's range is empty, and its
degree-2 trigger filter (H2) returns when the fixed endpoint's range lacks two distinct neighbours.
This module proves, for all sizes:
1. **`marks_nonempty`**: the pass's non-empty test after trigger j is true iff trigger j's window
   in `win` has an entry.
2. **`marks_two_distinct`**: its two-distinct test is true iff the window's neighbours contain two
   distinct ones, which is `SgFilter.hasTwoDistinct` of them (`marks_two_distinct_eq`).
3. **`marks_store_zero`**: storing 0 on a failing test, starting from 1, leaves the conjunction of
   the tests.
4. **`marks_skip_unchanged`**: skipping a trigger whose mark is 0 leaves the emitted `min_size = 2`
   instances unchanged, as its scan binds nothing or (H2) no candidate reaches size 2.

The lists are modelled by their arrays, positions 0 … bt − 1 of `trig` and 0 … bw − 1 of `win`
being off[x] … off[x + 1] − 1. The eid-range clipping (uint32 arithmetic) and OpenMP are out of
the model; T4's `sg_marks` contract checks `sg_mark_sweep` itself.
-/
namespace Blz.SgMarks

/-- One node's two lists as `sg_mark_sweep` reads them. -/
structure Cfg where
  /-- The trigger list's length, trig.off[x + 1] − trig.off[x]. -/
  bt : Nat
  /-- trig.ts: the triggers' times. -/
  tt : Nat → Int
  /-- The window list's length, win.off[x + 1] − win.off[x]. -/
  bw : Nat
  /-- win.ts. -/
  ts : Nat → Int
  /-- win.nbr. -/
  nbr : Nat → Nat
  /-- lower(t): the window's inclusive lower bound for a trigger at t. -/
  lower : Int → Int

/-- The pass's state: the window [lo, hi) and d. -/
structure State where
  lo : Nat
  hi : Nat
  d : Int

variable (c : Cfg)

/-- One turn of the upper loop's body: `if (hi > wa && win.nbr[hi - 1] != win.nbr[hi]) d = hi - 1;`
(the two-distinct pass only; the other never reads d), then `++hi`. -/
def enter (s : State) : State :=
  { lo := s.lo, hi := s.hi + 1,
    d := if 0 < s.hi ∧ c.nbr (s.hi - 1) ≠ c.nbr s.hi then ((s.hi - 1 : Nat) : Int) else s.d }

/-- `for (; hi < wb && win.ts[hi] <= t; ++hi) …` -/
def advHi (t : Int) (s : State) : State :=
  if _h : s.hi < c.bw ∧ c.ts s.hi ≤ t then advHi t (enter c s) else s
termination_by c.bw - s.hi
decreasing_by show c.bw - (s.hi + 1) < c.bw - s.hi; omega

/-- `while (lo < hi && win.ts[lo] < lts) ++lo;` -/
def advLo (lts : Int) (s : State) : State :=
  if _h : s.lo < s.hi ∧ c.ts s.lo < lts then advLo lts { s with lo := s.lo + 1 } else s
termination_by s.hi - s.lo
decreasing_by show s.hi - (s.lo + 1) < s.hi - s.lo; omega

/-- Trigger j's turn: both loops, then the test reads the state. -/
def step (j : Nat) (s : State) : State := advLo c (c.lower (c.tt j)) (advHi c (c.tt j) s)

/-- The state after triggers 0, …, j − 1, from `lo = hi = wa`, `d = -1`. -/
def after : Nat → State
  | 0 => ⟨0, 0, -1⟩
  | j + 1 => step c j (after j)

/-- The non-empty test, `lo < hi`. -/
def nonempty (s : State) : Bool := decide (s.lo < s.hi)

/-- The two-distinct test, `d >= lo`. -/
def twoDistinct (s : State) : Bool := decide ((s.lo : Int) ≤ s.d)

/-- Whether position k of `win` is in trigger j's window as `range(x, lower(t_j), t_j, kAnyEid)`
reads it: lower(t_j) ≤ ts ≤ t_j. -/
def inWindow (j k : Nat) : Bool :=
  decide (c.lower (c.tt j) ≤ c.ts k) && decide (c.ts k ≤ c.tt j)

/-- The neighbours of trigger j's window, in list order. -/
def windowNbrs (j : Nat) : List Nat :=
  ((List.range c.bw).filter (inWindow c j)).map c.nbr

/-! ### d: the last position below hi − 1 whose neighbour differs from position hi − 1's -/

/-- That position for the window's upper end h, or −1. -/
def lastDiff : Nat → Int
  | 0 => -1
  | 1 => -1
  | h + 2 => if c.nbr h ≠ c.nbr (h + 1) then (h : Int) else lastDiff (h + 1)

theorem lastDiff_enter (h : Nat) :
    lastDiff c (h + 1) = if 0 < h ∧ c.nbr (h - 1) ≠ c.nbr h then ((h - 1 : Nat) : Int) else lastDiff c h := by
  cases h with
  | zero => simp [lastDiff]
  | succ i => simp [lastDiff]

/-- lastDiff h is −1 or a position k < h − 1 whose neighbour differs from position h − 1's. -/
theorem lastDiff_cases : ∀ h, lastDiff c h = -1 ∨
    ∃ k : Nat, lastDiff c h = k ∧ k + 1 < h ∧ c.nbr k ≠ c.nbr (h - 1)
  | 0 => by simp [lastDiff]
  | 1 => by simp [lastDiff]
  | h + 2 => by
    simp only [lastDiff]
    split
    · rename_i hne
      exact Or.inr ⟨h, rfl, by omega, by simpa using hne⟩
    · rename_i heq
      have heq' : c.nbr h = c.nbr (h + 1) := by simpa using heq
      rcases lastDiff_cases (h + 1) with h1 | ⟨k, hk, hlt, hne⟩
      · exact Or.inl h1
      · refine Or.inr ⟨k, hk, by omega, ?_⟩
        simp only [Nat.add_sub_cancel] at hne
        rw [show h + 2 - 1 = h + 1 by omega, ← heq']
        exact hne

/-- Every position k < h − 1 whose neighbour differs from position h − 1's is at most lastDiff h. -/
theorem le_lastDiff : ∀ h k, k + 1 < h → c.nbr k ≠ c.nbr (h - 1) → (k : Int) ≤ lastDiff c h
  | 0, _, hk, _ => by omega
  | 1, _, hk, _ => by omega
  | h + 2, k, hk, hne => by
    simp only [lastDiff]
    split
    · omega
    · rename_i heq
      have heq' : c.nbr h = c.nbr (h + 1) := by simpa using heq
      have hk' : k ≠ h := fun e => by subst e; exact hne (by simpa using heq')
      apply le_lastDiff (h + 1) k (by omega)
      simp only [Nat.add_sub_cancel]
      rw [show h + 2 - 1 = h + 1 by omega] at hne
      rw [heq']
      exact hne

/-- **The two-distinct test is exact on any window [lo, h)**: lo ≤ lastDiff h iff two positions in
[lo, h) have different neighbours. -/
theorem le_lastDiff_iff (lo h : Nat) :
    (lo : Int) ≤ lastDiff c h ↔ ∃ k₁ k₂, lo ≤ k₁ ∧ k₁ < h ∧ lo ≤ k₂ ∧ k₂ < h ∧ c.nbr k₁ ≠ c.nbr k₂ := by
  constructor
  · intro hle
    rcases lastDiff_cases c h with h1 | ⟨k, hk, hlt, hne⟩
    · rw [h1] at hle; omega
    · rw [hk] at hle
      exact ⟨k, h - 1, by omega, by omega, by omega, by omega, hne⟩
  · rintro ⟨k₁, k₂, hl1, hh1, hl2, hh2, hne⟩
    -- one of the two differs from position h − 1's neighbour, and lies below h − 1
    by_cases h1 : c.nbr k₁ = c.nbr (h - 1)
    · have hk2 : c.nbr k₂ ≠ c.nbr (h - 1) := fun e => hne (h1.trans e.symm)
      have : k₂ + 1 < h := by
        rcases Nat.lt_or_ge (k₂ + 1) h with h' | h'
        · exact h'
        · exact absurd (by rw [show k₂ = h - 1 by omega]) hk2
      exact Int.le_trans (by omega) (le_lastDiff c h k₂ this hk2)
    · have : k₁ + 1 < h := by
        rcases Nat.lt_or_ge (k₁ + 1) h with h' | h'
        · exact h'
        · exact absurd (by rw [show k₁ = h - 1 by omega]) h1
      exact Int.le_trans (by omega) (le_lastDiff c h k₁ this h1)

/-! ### The loops: the window's ends and d -/

/-- d describes the window's upper end. -/
def DInv (s : State) : Prop := s.d = lastDiff c s.hi ∧ s.lo ≤ s.hi ∧ s.hi ≤ c.bw

theorem DInv.enter {s : State} (hs : DInv c s) (hb : s.hi < c.bw) : DInv c (SgMarks.enter c s) := by
  obtain ⟨hd, hlo, _⟩ := hs
  refine ⟨?_, by simp only [SgMarks.enter]; omega, by simp only [SgMarks.enter]; omega⟩
  simp only [SgMarks.enter]
  rw [lastDiff_enter, hd]

section
variable (hsorted : ∀ i k, i ≤ k → k < c.bw → c.ts i ≤ c.ts k)
include hsorted

theorem advHi_spec (t : Int) : ∀ (s : State), DInv c s → (∀ k < s.hi, c.ts k ≤ t) →
    DInv c (advHi c t s) ∧ (advHi c t s).lo = s.lo ∧ (∀ k < c.bw, k < (advHi c t s).hi ↔ c.ts k ≤ t)
  | s, hs, hsee => by
    rw [advHi]
    split
    · rename_i h
      have hsee' : ∀ k < (enter c s).hi, c.ts k ≤ t := by
        intro k hk
        simp only [enter] at hk
        rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
        · exact hsee k hk
        · exact h.2
      have := advHi_spec t (enter c s) (hs.enter c h.1) hsee'
      exact ⟨this.1, this.2.1.trans (by simp [enter]), this.2.2⟩
    · rename_i h
      refine ⟨hs, rfl, fun k hk => ⟨hsee k, fun hkt => ?_⟩⟩
      apply Classical.byContradiction
      intro hn
      have hle : s.hi ≤ k := Nat.le_of_not_lt hn
      exact h ⟨Nat.lt_of_le_of_lt hle hk, Int.le_trans (hsorted s.hi k hle hk) hkt⟩
termination_by s => c.bw - s.hi
decreasing_by show c.bw - (s.hi + 1) < c.bw - s.hi; omega

theorem advLo_spec (lts : Int) : ∀ (s : State), DInv c s → (∀ k < s.lo, c.ts k < lts) →
    DInv c (advLo c lts s) ∧ (advLo c lts s).hi = s.hi ∧
      (∀ k < (advLo c lts s).lo, c.ts k < lts) ∧
      (∀ k, (advLo c lts s).lo ≤ k → k < (advLo c lts s).hi → lts ≤ c.ts k)
  | s, hs, hold => by
    rw [advLo]
    split
    · rename_i h
      have hs' : DInv c { s with lo := s.lo + 1 } := ⟨hs.1, by simp only; omega, hs.2.2⟩
      have hold' : ∀ k < s.lo + 1, c.ts k < lts := by
        intro k hk
        rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
        · exact hold k hk
        · exact h.2
      exact advLo_spec lts { s with lo := s.lo + 1 } hs' hold'
    · rename_i h
      refine ⟨hs, rfl, hold, fun k hlk hkh => ?_⟩
      have hlt : s.lo < s.hi := Nat.lt_of_le_of_lt hlk hkh
      have : lts ≤ c.ts s.lo := Int.le_of_not_gt fun hc => h ⟨hlt, hc⟩
      exact Int.le_trans this (hsorted s.lo k hlk (Nat.lt_of_lt_of_le hkh hs.2.2))
termination_by s => s.hi - s.lo
decreasing_by show s.hi - (s.lo + 1) < s.hi - s.lo; omega

/-- After trigger j's turn: every position below hi is seen by j, every position below lo is
older than lower(t_j), and every position in between is not. -/
structure PosInv (j : Nat) (s : State) : Prop where
  hi : ∀ k < c.bw, k < s.hi ↔ c.ts k ≤ c.tt j
  lo : ∀ k < s.lo, c.ts k < c.lower (c.tt j)
  mid : ∀ k, s.lo ≤ k → k < s.hi → c.lower (c.tt j) ≤ c.ts k

theorem after_inv (htsorted : ∀ i k, i ≤ k → k < c.bt → c.tt i ≤ c.tt k)
    (hlower : ∀ a a', a ≤ a' → c.lower a ≤ c.lower a') :
    ∀ j, j < c.bt → DInv c (after c (j + 1)) ∧ PosInv c j (after c (j + 1))
  | j, hj => by
    -- before trigger j: what is entered is seen by j, what has left is older than lower(t_j)
    have pre : DInv c (after c j) ∧ (∀ k < (after c j).hi, c.ts k ≤ c.tt j) ∧
        (∀ k < (after c j).lo, c.ts k < c.lower (c.tt j)) := by
      cases j with
      | zero => exact ⟨⟨by simp [after, lastDiff], by simp [after], by simp [after]⟩, by simp [after], by simp [after]⟩
      | succ i =>
        obtain ⟨hc, hp⟩ := after_inv htsorted hlower i (by omega)
        have hti : c.tt i ≤ c.tt (i + 1) := htsorted i (i + 1) (by omega) hj
        refine ⟨hc, fun k hk => ?_, fun k hk => Int.lt_of_lt_of_le (hp.lo k hk) (hlower _ _ hti)⟩
        exact Int.le_trans ((hp.hi k (Nat.lt_of_lt_of_le hk hc.2.2)).1 hk) hti
    obtain ⟨hc, hsee, hold⟩ := pre
    obtain ⟨hc1, hlo1, hhi1⟩ := advHi_spec c hsorted (c.tt j) (after c j) hc hsee
    obtain ⟨hc2, hhi2, hlo2, hmid2⟩ :=
      advLo_spec c hsorted (c.lower (c.tt j)) (advHi c (c.tt j) (after c j)) hc1 (by rw [hlo1]; exact hold)
    refine ⟨hc2, ⟨fun k hk => ?_, hlo2, hmid2⟩⟩
    show k < (step c j (after c j)).hi ↔ _
    simp only [step]; rw [hhi2]; exact hhi1 k hk

/-- After trigger j's turn, position k is in [lo, hi) iff it is in trigger j's window. -/
theorem inWindow_iff (htsorted : ∀ i k, i ≤ k → k < c.bt → c.tt i ≤ c.tt k)
    (hlower : ∀ a a', a ≤ a' → c.lower a ≤ c.lower a') (j : Nat) (hj : j < c.bt) :
    ∀ k < c.bw, inWindow c j k = true ↔ (after c (j + 1)).lo ≤ k ∧ k < (after c (j + 1)).hi := by
  intro k hk
  obtain ⟨hc, hp⟩ := after_inv c hsorted htsorted hlower j hj
  have hhi := hp.hi k hk
  simp only [inWindow, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨hlow, hvis⟩
    refine ⟨Nat.le_of_not_lt fun hkl => ?_, hhi.2 hvis⟩
    have := hp.lo k hkl; omega
  · rintro ⟨hlk, hkh⟩
    exact ⟨hp.mid k hlk hkh, hhi.1 hkh⟩
end

/-! ### The theorems -/

/-- **The non-empty test is exact.** After trigger j's turn, `lo < hi` iff trigger j's window in
`win` has an entry. Contracts: `win` is sorted by ts (`list` and src/graph/index.cpp:20), the
triggers come in ts order (the same contract on `trig`), and lower is monotone (t − δ + 1 in
every generated `<pattern>_sg_marks`). -/
theorem marks_nonempty (hsorted : ∀ i k, i ≤ k → k < c.bw → c.ts i ≤ c.ts k)
    (htsorted : ∀ i k, i ≤ k → k < c.bt → c.tt i ≤ c.tt k)
    (hlower : ∀ a a', a ≤ a' → c.lower a ≤ c.lower a') :
    ∀ j < c.bt, nonempty (after c (j + 1)) = true ↔ ∃ k < c.bw, inWindow c j k = true := by
  intro j hj
  obtain ⟨hc, _⟩ := after_inv c hsorted htsorted hlower j hj
  have hw := inWindow_iff c hsorted htsorted hlower j hj
  simp only [nonempty, decide_eq_true_eq]
  constructor
  · intro hlt
    exact ⟨(after c (j + 1)).lo, by have := hc.2.2; omega, (hw _ (by have := hc.2.2; omega)).2 ⟨Nat.le_refl _, hlt⟩⟩
  · rintro ⟨k, hk, hin⟩
    have := (hw k hk).1 hin
    omega

/-- **The two-distinct test is exact.** After trigger j's turn, `lo ≤ d` iff trigger j's window
neighbours hold two distinct ones. Contracts as for `marks_nonempty`. -/
theorem marks_two_distinct (hsorted : ∀ i k, i ≤ k → k < c.bw → c.ts i ≤ c.ts k)
    (htsorted : ∀ i k, i ≤ k → k < c.bt → c.tt i ≤ c.tt k)
    (hlower : ∀ a a', a ≤ a' → c.lower a ≤ c.lower a') :
    ∀ j < c.bt, twoDistinct (after c (j + 1)) = true ↔
      ∃ y₁ ∈ windowNbrs c j, ∃ y₂ ∈ windowNbrs c j, y₁ ≠ y₂ := by
  intro j hj
  obtain ⟨hc, _⟩ := after_inv c hsorted htsorted hlower j hj
  have hw := inWindow_iff c hsorted htsorted hlower j hj
  have hb := hc.2.2
  simp only [twoDistinct, decide_eq_true_eq, hc.1, le_lastDiff_iff]
  simp only [windowNbrs, List.mem_map, List.mem_filter, List.mem_range]
  constructor
  · rintro ⟨k₁, k₂, hl1, hh1, hl2, hh2, hne⟩
    exact ⟨_, ⟨k₁, ⟨by omega, (hw k₁ (by omega)).2 ⟨hl1, hh1⟩⟩, rfl⟩,
      _, ⟨k₂, ⟨by omega, (hw k₂ (by omega)).2 ⟨hl2, hh2⟩⟩, rfl⟩, hne⟩
  · rintro ⟨_, ⟨k₁, ⟨hk1, hin1⟩, rfl⟩, _, ⟨k₂, ⟨hk2, hin2⟩, rfl⟩, hne⟩
    obtain ⟨hl1, hh1⟩ := (hw k₁ hk1).1 hin1
    obtain ⟨hl2, hh2⟩ := (hw k₂ hk2).1 hin2
    exact ⟨k₁, k₂, hl1, hh1, hl2, hh2, hne⟩

/-- The two-distinct test is H2's `has_two_distinct` of the window, as the sg_filter driver's
degree-2 trigger filter reads it (`SgFilter.hasTwoDistinct`, the exact transcription). -/
theorem marks_two_distinct_eq (hsorted : ∀ i k, i ≤ k → k < c.bw → c.ts i ≤ c.ts k)
    (htsorted : ∀ i k, i ≤ k → k < c.bt → c.tt i ≤ c.tt k)
    (hlower : ∀ a a', a ≤ a' → c.lower a ≤ c.lower a') :
    ∀ j < c.bt, twoDistinct (after c (j + 1)) = SgFilter.hasTwoDistinct (windowNbrs c j) := by
  intro j hj
  rw [Bool.eq_iff_iff, marks_two_distinct c hsorted htsorted hlower j hj, SgFilter.hasTwoDistinct_iff]

/-- **Storing 0 on a failing test, from 1, is the conjunction.** `std::fill(marks, …, 1)` then each
pass's `if (!pass) marks[r] = 0;`. -/
theorem marks_store_zero (p₁ p₂ : Bool) :
    (if !p₂ then false else (if !p₁ then false else true)) = (p₁ && p₂) := by
  cases p₁ <;> cases p₂ <;> rfl

/-- **Skipping an unmarked trigger leaves its emitted `min_size = 2` instances unchanged.** A mark
is 0 only when the binding scan's window is empty, so it binds no candidate, or the fixed
endpoint's window lacks two distinct neighbours, so (H2, `SgFilter.sg_filter_keeps_unordered` and
`sg_filter_keeps_ordered`) no candidate reaches size 2. -/
theorem marks_skip_unchanged {α : Type} (cands : List α) (size : α → Nat) (mark : Bool)
    (hmark : mark = false → cands = [] ∨ ∀ x ∈ cands, size x < 2) :
    (if mark then cands else []).filter (fun x => decide (2 ≤ size x)) =
      cands.filter (fun x => decide (2 ≤ size x)) := by
  cases mark with
  | true => rfl
  | false =>
    rcases hmark rfl with h | h
    · subst h; rfl
    · exact SgFilter.sg_trigger_filter_unchanged cands size false (fun _ => h)

end Blz.SgMarks
