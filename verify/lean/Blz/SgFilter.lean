/-!
# SG fallback degree-2 filter soundness (SPEC v3 §5.3 H2, §4.4 V-proof)

`clean_sg_gather_trigger_sg_filter`, `clean_sg_scatter_trigger_sg_filter` and
`clean_sg_ord_trigger_sg_filter` (tests/snapshots/clean_sg_{gather,scatter,ord}_cpu.cpp) use
`PCsrView::degree` and `TCsrView::has_two_distinct` (`include/blz/primitives.hpp`) to skip triggers
whose fixed intersection endpoint has fewer than 2 distinct window neighbours, and bindings whose
varying intersection endpoint has fewer than 2 distinct window neighbours.

Because the filters consume only the verified window primitives (`TCsrView::range`,
`TCsrView::has_two_distinct`, `PCsrView::degree`, checked by T4 `index-contracts`), no runtime
certificate is needed (§4.4 V-cert). This module proves for all sizes:
1. **`hasTwoDistinct_iff`**: `hasTwoDistinct xs = true` iff `xs` contains two distinct elements.
2. **`pcsrDegree_ge2_of_two`**: if a window list `win ⊆ all` contains two distinct elements, then
   `all.eraseDups.length ≥ 2`.
3. **`sg_filter_keeps_unordered`**: any pair `(S, W)` with `|I(S, W)| ≥ 2` (two distinct common
   neighbours in `N_out(S)` and `N_in(W)`) passes both the trigger-level and binding-level degree-2
   checks (both roles, R6a).
4. **`sg_filter_keeps_ordered`**: ordered intermediates `I_ord(S, W)` are a subset of unordered
   `I(S, W)`, so any pair with `|I_ord(S, W)| ≥ 2` passes the same degree-2 checks (R6b).
5. **`sg_filter_emits_unchanged`** and **`sg_trigger_filter_unchanged`**: filtering triggers and
   bindings by predicates that every instance with `|I| ≥ 2` passes leaves the emitted `min_size = 2`
   histogram instances unchanged.
-/
namespace Blz.SgFilter

/-! ### 1. Model of `TCsrView::has_two_distinct` -/

/-- Exact transcription of C++ `TCsrView::has_two_distinct(Range r)` in
`include/blz/primitives.hpp`: false for length < 2, otherwise true iff some entry after the first
differs from the first entry. -/
def hasTwoDistinct : List Nat → Bool
  | [] => false
  | [_] => false
  | a :: rest => rest.any (fun y => y != a)

/-- `hasTwoDistinct xs = true` iff `xs` contains two distinct elements. -/
theorem hasTwoDistinct_iff (xs : List Nat) :
    hasTwoDistinct xs = true ↔ ∃ y₁ ∈ xs, ∃ y₂ ∈ xs, y₁ ≠ y₂ := by
  cases xs with
  | nil =>
    simp [hasTwoDistinct]
  | cons a rest =>
    cases rest with
    | nil =>
      simp [hasTwoDistinct]
    | cons b tl =>
      simp only [hasTwoDistinct, List.any_eq_true, bne_iff_ne, ne_eq]
      constructor
      · rintro ⟨y, hy, hne⟩
        exact ⟨a, List.mem_cons_self, y, List.mem_cons_of_mem a hy, Ne.symm hne⟩
      · rintro ⟨y₁, hy₁, y₂, hy₂, hne⟩
        rcases List.mem_cons.mp hy₁ with rfl | h1
        · rcases List.mem_cons.mp hy₂ with rfl | h2
          · exact absurd rfl hne
          · exact ⟨y₂, h2, Ne.symm hne⟩
        · by_cases ha : y₁ = a
          · subst ha
            rcases List.mem_cons.mp hy₂ with rfl | h2
            · exact absurd rfl hne
            · exact ⟨y₂, h2, Ne.symm hne⟩
          · exact ⟨y₁, h1, ha⟩

/-- Convenience direction: two distinct members of `xs` force `hasTwoDistinct xs = true`. -/
theorem hasTwoDistinct_of_two {xs : List Nat} {y₁ y₂ : Nat}
    (h1 : y₁ ∈ xs) (h2 : y₂ ∈ xs) (hne : y₁ ≠ y₂) :
    hasTwoDistinct xs = true :=
  (hasTwoDistinct_iff xs).mpr ⟨y₁, h1, y₂, h2, hne⟩

/-! ### 2. Model of `PCsrView::degree` containment -/

/-- Distinct count in a list (models `PCsrView::degree(x) = off[x + 1] - off[x]`). -/
def distinctCount (xs : List Nat) : Nat :=
  xs.eraseDups.length

private theorem mem_eraseDups_of_mem {a : Nat} {xs : List Nat} (h : a ∈ xs) : a ∈ xs.eraseDups := by
  have aux : ∀ n (l : List Nat), l.length ≤ n → a ∈ l → a ∈ l.eraseDups := by
    intro n
    induction n with
    | zero =>
      intro l hlen hm
      cases l with
      | nil => cases hm
      | cons _ _ => simp at hlen
    | succ n ih =>
      intro l hlen hm
      cases l with
      | nil => cases hm
      | cons x tl =>
        rw [List.eraseDups_cons]
        rcases List.mem_cons.mp hm with rfl | htl
        · exact List.mem_cons_self
        · by_cases hx : a = x
          · subst hx; exact List.mem_cons_self
          · apply List.mem_cons_of_mem
            apply ih (tl.filter (fun b => !b == x))
            · have hf : (tl.filter (fun b => !b == x)).length ≤ tl.length := List.length_filter_le _ _
              simp only [List.length_cons] at hlen
              omega
            · exact List.mem_filter.mpr ⟨htl, by simp [hx]⟩
  exact aux xs.length xs (Nat.le_refl _) h

/-- If a window list `win ⊆ all` contains two distinct elements, then `distinctCount all ≥ 2`. -/
theorem pcsrDegree_ge2_of_two {win all : List Nat} {y₁ y₂ : Nat}
    (hsub : ∀ y ∈ win, y ∈ all)
    (h1 : y₁ ∈ win) (h2 : y₂ ∈ win) (hne : y₁ ≠ y₂) :
    2 ≤ distinctCount all := by
  have hm1 : y₁ ∈ all.eraseDups := mem_eraseDups_of_mem (hsub y₁ h1)
  have hm2 : y₂ ∈ all.eraseDups := mem_eraseDups_of_mem (hsub y₂ h2)
  cases hd : all.eraseDups with
  | nil => rw [hd] at hm1; cases hm1
  | cons a tl =>
    cases tl with
    | nil =>
      rw [hd] at hm1 hm2
      simp only [List.mem_singleton] at hm1 hm2
      exact absurd (hm1.trans hm2.symm) hne
    | cons b rest =>
      simp [distinctCount, hd]

/-! ### 3. Unordered (R6a) and ordered (R6b) SG filter completeness -/

/-- Unordered intermediate membership (SPEC v3 R6a): `y ∈ N_out(S) ∩ N_in(W)`. -/
def IsInter (ns nw : List Nat) (y : Nat) : Prop :=
  y ∈ ns ∧ y ∈ nw

/-- Ordered intermediate membership (SPEC v3 R6b): `∃ S→y@t₁, y→W@t₂` in window with `t₁ ≤ t₂`. -/
def IsOrdInter (es ew : List (Nat × Int)) (y : Nat) : Prop :=
  ∃ t₁ t₂, (y, t₁) ∈ es ∧ (y, t₂) ∈ ew ∧ t₁ ≤ t₂

/-- Every ordered intermediate is an unordered intermediate (`I_ord ⊆ I`). -/
theorem ordInter_subset_unord {es ew : List (Nat × Int)} {y : Nat}
    (h : IsOrdInter es ew y) :
    IsInter (es.map Prod.fst) (ew.map Prod.fst) y := by
  rcases h with ⟨t₁, t₂, h1, h2, _⟩
  exact ⟨List.mem_map.mpr ⟨(y, t₁), h1, rfl⟩, List.mem_map.mpr ⟨(y, t₂), h2, rfl⟩⟩

/-- **Unordered SG (R6a) filter completeness**: if `(S, W)` has at least two distinct common
intermediates `y₁ ≠ y₂`, then both endpoints pass the global `PCsrView::degree ≥ 2` and window
`TCsrView::has_two_distinct` checks (covering gather trigger/binding and scatter trigger/binding). -/
theorem sg_filter_keeps_unordered
    {ns nw allS allW : List Nat}
    (hsubS : ∀ y ∈ ns, y ∈ allS)
    (hsubW : ∀ y ∈ nw, y ∈ allW)
    {y₁ y₂ : Nat} (hne : y₁ ≠ y₂)
    (hi1 : IsInter ns nw y₁) (hi2 : IsInter ns nw y₂) :
    (2 ≤ distinctCount allW ∧ hasTwoDistinct nw = true) ∧
    (2 ≤ distinctCount allS ∧ hasTwoDistinct ns = true) :=
  ⟨⟨pcsrDegree_ge2_of_two hsubW hi1.2 hi2.2 hne, hasTwoDistinct_of_two hi1.2 hi2.2 hne⟩,
   ⟨pcsrDegree_ge2_of_two hsubS hi1.1 hi2.1 hne, hasTwoDistinct_of_two hi1.1 hi2.1 hne⟩⟩

/-- **Ordered SG (R6b) filter completeness**: because `I_ord ⊆ I`, any `(S, W)` with at least two
distinct ordered intermediates passes the exact same degree-2 filter checks. -/
theorem sg_filter_keeps_ordered
    {es ew : List (Nat × Int)} {allS allW : List Nat}
    (hsubS : ∀ y ∈ es.map Prod.fst, y ∈ allS)
    (hsubW : ∀ y ∈ ew.map Prod.fst, y ∈ allW)
    {y₁ y₂ : Nat} (hne : y₁ ≠ y₂)
    (hi1 : IsOrdInter es ew y₁) (hi2 : IsOrdInter es ew y₂) :
    (2 ≤ distinctCount allW ∧ hasTwoDistinct (ew.map Prod.fst) = true) ∧
    (2 ≤ distinctCount allS ∧ hasTwoDistinct (es.map Prod.fst) = true) :=
  sg_filter_keeps_unordered hsubS hsubW hne
    (ordInter_subset_unord hi1) (ordInter_subset_unord hi2)

/-! ### 4. Emitted histogram rows (`min_size = 2`) are unchanged -/

/-- Filtering candidate bindings by `keep` leaves the emitted `min_size = 2` instances unchanged
whenever every binding with `size x ≥ 2` satisfies `keep x = true`. -/
theorem sg_filter_emits_unchanged {α : Type} (cands : List α) (size : α → Nat) (keep : α → Bool)
    (hkeep : ∀ x ∈ cands, 2 ≤ size x → keep x = true) :
    (cands.filter keep).filter (fun x => decide (2 ≤ size x)) =
    cands.filter (fun x => decide (2 ≤ size x)) := by
  induction cands with
  | nil => rfl
  | cons x xs ih =>
    have ih' := ih (fun y hy hsz => hkeep y (List.mem_cons_of_mem x hy) hsz)
    by_cases hsz : 2 ≤ size x
    · have hk : keep x = true := hkeep x List.mem_cons_self hsz
      simp [hk, hsz, ih']
    · cases hk : keep x <;> simp [hk, hsz, ih']

/-- Trigger-level filter invariance: skipping a trigger when `trigKeep = false` leaves the emitted
`min_size = 2` instances unchanged whenever `trigKeep = false` implies no candidate reaches size 2. -/
theorem sg_trigger_filter_unchanged {α : Type} (cands : List α) (size : α → Nat) (trigKeep : Bool)
    (htrig : trigKeep = false → ∀ x ∈ cands, size x < 2) :
    (if trigKeep then cands else []).filter (fun x => decide (2 ≤ size x)) =
    cands.filter (fun x => decide (2 ≤ size x)) := by
  cases trigKeep with
  | true => rfl
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, List.filter_nil]
    have hnone := htrig rfl
    clear htrig
    induction cands with
    | nil => rfl
    | cons x xs ih =>
      have hx : ¬ (2 ≤ size x) := Nat.not_le.mpr (hnone x List.mem_cons_self)
      simp [hx, ih (fun y hy => hnone y (List.mem_cons_of_mem x hy))]

end Blz.SgFilter
