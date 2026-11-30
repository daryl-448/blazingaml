import Blz.EarliestWitness
import Blz.LatestWitness

/-!
# CPU SG + sg_ord one-pass fusion soundness (SPEC v3 §5.3 H10, §4.4 V-proof)

`fused_clean_sg_gather__clean_sg_ord_trigger` and
`fused_clean_sg_gather__clean_sg_ord_trigger_sg_filter` (`tests/snapshots/fused_cpu.cpp`)
mine `clean_sg_gather` (R6a gather role) and `clean_sg_ord` (R6b) in one pass when both blocks are
selected on CPU with equal windows and equal `sg_filter` settings.

Contracts assumed of the C++ code:
1. Both passes share the same trigger guard (`trigKeep`) and binding guard (`bindKeep`), enforced
   structurally by `blzc` (`plan_cpu_fusions`, `src/codegen/cpu_emitter.cpp`) and at runtime by
   `mining_units` (`src/runtime/fusion.cpp`, equal `window` and equal `sg_filter`).
2. `PCsrView::pair_latest` returns `≠ kNoTs` (`isSome = true`) on the exact same inputs as
   `PCsrView::pair_exists` (`SameSupport`), derived here from T4's `IsEarliest` and `IsLatest`
   contracts (`sameSupport_of_earliest_latest`).

This module proves for all sizes:
- **`sameSupport_of_earliest_latest`**: any earliest witness (`pair_exists`) and latest witness
  (`pair_latest`) over the same edge list and `[lo, hi]` are `some` on the exact same inputs.
- **`fused_inter_counts_eq`**: in either scan direction (`scanOut = true` scanning `S.out` and
  probing `W.in`, or `scanOut = false` scanning `W.in` and probing `S.out`), the fused intersection
  loop's `(len_I_u, len_I_o)` equals `(unordCount, ordCount)` of the two separate loops.
- **`fused_binding_loop_eq`**: under shared trigger and binding guards, the single fused binding
  loop emits the exact same `(sg_gather, sg_ord)` size lists as the two separate loops.
-/
namespace Blz.SgFuse

/-- Two witness probes agree on existence (`≠ kNoTs` iff `≠ kNoTs`). -/
def SameSupport {α : Type} (f g : α → Option Int) : Prop :=
  ∀ y, (f y).isSome = (g y).isSome

/-- T4's `pair_exists` (`IsEarliest`) and `pair_latest` (`IsLatest`) over the same edge list and
bounds `[lo, hi]` have identical support: both are `none` iff no edge lies in `[lo, hi]`. -/
theorem sameSupport_of_earliest_latest {L : List Int} {lo hi : Int} {e l : Option Int}
    (hE : IsEarliest L lo hi e) (hL : IsLatest L lo hi l) :
    e.isSome = l.isSome := by
  cases e with
  | none =>
    cases l with
    | none => rfl
    | some c =>
      rcases hL with ⟨hc, hlc, hch, _⟩
      have := hE c hc hlc
      omega
  | some a =>
    cases l with
    | none =>
      rcases hE with ⟨ha, hla, hah, _⟩
      have := hL a ha hla
      omega
    | some _ => rfl

/-- Unordered intersection step (`clean_sg_gather_trigger*`): probes `pair_exists` on the probed
side and increments iff `≠ kNoTs`. -/
def unordStep (scanOut : Bool) (pairExistsOut pairExistsIn : Nat → Option Int)
    (acc : Nat) (y : Nat) : Nat :=
  let pw := if scanOut then pairExistsIn y else pairExistsOut y
  match pw with
  | none => acc
  | some _ => acc + 1

def unordCount (scanOut : Bool) (pairExistsOut pairExistsIn : Nat → Option Int)
    (xs : List Nat) : Nat :=
  xs.foldl (unordStep scanOut pairExistsOut pairExistsIn) 0

/-- Ordered intersection step (`clean_sg_ord_trigger*`): probes `pair_latest` (scanning `S.out`)
or `pair_exists` (scanning `W.in`), then fetches the scanned-side witness (`ts` or `pair_latest`)
and increments iff the order test `keep` passes. -/
def ordStep (scanOut : Bool) (pairExistsOut pairLatestIn : Nat → Option Int)
    (scanTs : Nat → Int) (keep : Int → Int → Bool)
    (acc : Nat) (y : Nat) : Nat :=
  let pw := if scanOut then pairLatestIn y else pairExistsOut y
  match pw with
  | none => acc
  | some p =>
    let sw := if scanOut then some (scanTs y) else pairLatestIn y
    match sw with
    | none => acc
    | some s =>
      if (if scanOut then keep s p else keep p s) then acc + 1 else acc

def ordCount (scanOut : Bool) (pairExistsOut pairLatestIn : Nat → Option Int)
    (scanTs : Nat → Int) (keep : Int → Int → Bool)
    (xs : List Nat) : Nat :=
  xs.foldl (ordStep scanOut pairExistsOut pairLatestIn scanTs keep) 0

/-- Fused intersection step (`fused_clean_sg_gather__clean_sg_ord_trigger*` in
`tests/snapshots/fused_cpu.cpp`): one probe decides unordered membership (`u + 1`), then the
scanned-side witness and order test decide ordered membership (`o + 1`). -/
def fusedStep (scanOut : Bool) (pairExistsOut pairLatestIn : Nat → Option Int)
    (scanTs : Nat → Int) (keep : Int → Int → Bool)
    (acc : Nat × Nat) (y : Nat) : Nat × Nat :=
  let (u, o) := acc
  let pw := if scanOut then pairLatestIn y else pairExistsOut y
  match pw with
  | none => (u, o)
  | some p =>
    let u' := u + 1
    let sw := if scanOut then some (scanTs y) else pairLatestIn y
    let o' :=
      match sw with
      | none => o
      | some s => if (if scanOut then keep s p else keep p s) then o + 1 else o
    (u', o')

def fusedCounts (scanOut : Bool) (pairExistsOut pairLatestIn : Nat → Option Int)
    (scanTs : Nat → Int) (keep : Int → Int → Bool)
    (xs : List Nat) : Nat × Nat :=
  xs.foldl (fusedStep scanOut pairExistsOut pairLatestIn scanTs keep) (0, 0)

private theorem fusedStep_eq (scanOut : Bool)
    (pairExistsOut pairExistsIn pairLatestIn : Nat → Option Int)
    (scanTs : Nat → Int) (keep : Int → Int → Bool)
    (hsame : SameSupport pairLatestIn pairExistsIn)
    (u o y : Nat) :
    fusedStep scanOut pairExistsOut pairLatestIn scanTs keep (u, o) y =
      (unordStep scanOut pairExistsOut pairExistsIn u y,
       ordStep scanOut pairExistsOut pairLatestIn scanTs keep o y) := by
  unfold fusedStep unordStep ordStep
  cases scanOut with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    cases pairExistsOut y <;> rfl
  | true =>
    simp only [↓reduceIte]
    have hs := hsame y
    cases hL : pairLatestIn y <;> cases hE : pairExistsIn y
    · rfl
    · simp [hL, hE] at hs
    · simp [hL, hE] at hs
    · rfl

private theorem foldl_fused_eq (scanOut : Bool)
    (pairExistsOut pairExistsIn pairLatestIn : Nat → Option Int)
    (scanTs : Nat → Int) (keep : Int → Int → Bool)
    (hsame : SameSupport pairLatestIn pairExistsIn)
    (xs : List Nat) (u o : Nat) :
    xs.foldl (fusedStep scanOut pairExistsOut pairLatestIn scanTs keep) (u, o) =
      (xs.foldl (unordStep scanOut pairExistsOut pairExistsIn) u,
       xs.foldl (ordStep scanOut pairExistsOut pairLatestIn scanTs keep) o) := by
  induction xs generalizing u o with
  | nil => rfl
  | cons y ys ih =>
    simp only [List.foldl_cons]
    rw [fusedStep_eq scanOut pairExistsOut pairExistsIn pairLatestIn scanTs keep hsame u o y]
    exact ih _ _

/-- **Fused intersection count identity (H10).** For any list of distinct scanned intermediates `xs`
and either scan direction (`scanOut`), under `SameSupport pairLatestIn pairExistsIn`, the single
fused intersection loop yields the exact pair `(unordCount, ordCount)`. -/
theorem fused_inter_counts_eq (scanOut : Bool)
    (pairExistsOut pairExistsIn pairLatestIn : Nat → Option Int)
    (scanTs : Nat → Int) (keep : Int → Int → Bool)
    (hsame : SameSupport pairLatestIn pairExistsIn)
    (xs : List Nat) :
    fusedCounts scanOut pairExistsOut pairLatestIn scanTs keep xs =
      (unordCount scanOut pairExistsOut pairExistsIn xs,
       ordCount scanOut pairExistsOut pairLatestIn scanTs keep xs) :=
  foldl_fused_eq scanOut pairExistsOut pairExistsIn pairLatestIn scanTs keep hsame xs 0 0

/-- Emits of one binding loop (plain or SG-filtered): when `trigKeep` holds, filters bindings by
`bindKeep` and emits each nonzero count (`if len != 0 then emit`). -/
def loopEmits {α : Type} (trigKeep : Bool) (bindKeep : α → Bool)
    (count : α → Nat) (bs : List α) : List Nat :=
  if trigKeep then ((bs.filter bindKeep).map count).filter (fun n => n != 0) else []

/-- Emits of the fused binding loop: one pass over `bs` guarded by the shared `(trigKeep, bindKeep)`,
emitting nonzero counts into the two separate sinks. -/
def fusedLoopEmits {α : Type} (trigKeep : Bool) (bindKeep : α → Bool)
    (counts : α → Nat × Nat) (bs : List α) : List Nat × List Nat :=
  if trigKeep then
    let pairs := (bs.filter bindKeep).map counts
    ((pairs.map Prod.fst).filter (fun n => n != 0),
     (pairs.map Prod.snd).filter (fun n => n != 0))
  else ([], [])

/-- **Fused binding loop identity (H10).** When both passes share the same trigger guard
`trigKeep` and binding guard `bindKeep`, and the per-binding fused counts equal
`(countU b, countO b)` for every surviving binding `b`, the single fused binding loop emits the
exact same `(sg_gather, sg_ord)` size lists into the two sinks as the two separate loops. -/
theorem fused_binding_loop_eq {α : Type}
    (trigKeepU trigKeepO : Bool) (bindKeepU bindKeepO : α → Bool)
    (countU countO : α → Nat) (countsF : α → Nat × Nat) (bs : List α)
    (htrig : trigKeepU = trigKeepO)
    (hbind : ∀ b ∈ bs, bindKeepU b = bindKeepO b)
    (hcnt : ∀ b ∈ bs, bindKeepU b = true → countsF b = (countU b, countO b)) :
    fusedLoopEmits trigKeepU bindKeepU countsF bs =
      (loopEmits trigKeepU bindKeepU countU bs,
       loopEmits trigKeepO bindKeepO countO bs) := by
  subst htrig
  unfold fusedLoopEmits loopEmits
  cases trigKeepU with
  | false => rfl
  | true =>
    simp only [↓reduceIte]
    have hfilt : bs.filter bindKeepU = bs.filter bindKeepO := by
      clear hcnt
      induction bs with
      | nil => rfl
      | cons b rest ih =>
        have hb := hbind b List.mem_cons_self
        have hr := ih (fun x hx => hbind x (List.mem_cons_of_mem b hx))
        simp [List.filter_cons, hb, hr]
    have hfst : ((bs.filter bindKeepU).map countsF).map Prod.fst = (bs.filter bindKeepU).map countU := by
      rw [List.map_map]
      apply List.map_congr_left
      intro b hb
      have ⟨hmem, hbk⟩ := List.mem_filter.mp hb
      simp [Function.comp, hcnt b hmem hbk]
    have hsnd : ((bs.filter bindKeepU).map countsF).map Prod.snd = (bs.filter bindKeepU).map countO := by
      rw [List.map_map]
      apply List.map_congr_left
      intro b hb
      have ⟨hmem, hbk⟩ := List.mem_filter.mp hb
      simp [Function.comp, hcnt b hmem hbk]
    rw [hfst, hsnd, hfilt]

end Blz.SgFuse
