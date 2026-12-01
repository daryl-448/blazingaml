import Blz.EarliestWitness

/-!
# Slab SCC filter soundness (SPEC v3 §5.3 H1, H14, §4.4 V-proof)

`clean_tcyc_trigger_slab` (tests/snapshots/clean_tcyc_cpu.cpp) and `include/blz/slab_scc.hpp`
partition time into trigger slabs of width `W` (`SlabSccCache::default_width`: `2 * δ`; H1 used
`W = δ`) using floor division `slab_floor_div(t, W)`. For a trigger `U -> V` at timestamp `t` in
slab `k = slab_floor_div(t, W)`, slab graph `G_k` (`slab_edge_range`) contains every edge with
timestamp in `[k * W - δ, (k + 1) * W)`. Per-run V-cert verifies label monotonicity
`comp[e.dst] <= comp[e.src]` on every edge of `G_k`. The generated loop skips the trigger when
`comp[V] != comp[U]` and skips any hop binding `c` when `comp[c] != comp[U]`.

This module proves three facts for all sizes, all widths `W > 0` and all integers (positive, zero
and negative):
1. **Slab containment** (`cppFloorDiv_bounds`, `slab_contains_window`, `slab_contains_trigger`):
   `cppFloorDiv` (C++ `/` adjusted on negative remainder) equals floor division for `W > 0`, and
   `[k * W - δ, (k + 1) * W)` contains both `[t - δ, t]` and `t`.
2. **Closed walk under monotone labels** (`walk_mono`, `closed_walk_same_label`): when every edge
   `a -> b` of `E` satisfies `label b ≤ label a`, every vertex on any closed walk has one label.
3. **Filter leaves rows unchanged** (`slab_scc_keeps_cycle`, `slab_scc_greedy_keeps_cycle`,
   `filter_rows_unchanged`): every clean R4 temporal cycle satisfies both the root check
   `label V = label U` and every binding check `label c = label U`, so filtering candidate
   instances by a predicate that every valid instance passes leaves the emitted rows unchanged.

That `slab_edge_range`'s eid range `[e_lo, e_hi)` is exactly the edges with timestamp in
`[k * W - δ, (k + 1) * W)` is a contract, checked on the C++ by `blz index-contracts` (`slab_scc`).
-/
namespace Blz

/-! ### 0. The edge list and a node sequence's hop lists -/

structure Edge where
  src : Nat
  dst : Nat
  ts : Int
deriving DecidableEq, Repr

/-- One hop's timestamp list: the edges a → b of E. -/
def hopTs (E : List Edge) (a b : Nat) : List Int :=
  (E.filter fun e => e.src == a && e.dst == b).map (·.ts)

/-- The hop lists of a node sequence c_0, c_1, …, c_n (n hops). -/
def hopLists (E : List Edge) : List Nat → List (List Int)
  | a :: b :: cs => hopTs E a b :: hopLists E (b :: cs)
  | _ => []

theorem mem_hopTs {E : List Edge} {a b : Nat} {τ : Int} (h : τ ∈ hopTs E a b) :
    (⟨a, b, τ⟩ : Edge) ∈ E := by
  simp only [hopTs, List.mem_map, List.mem_filter, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨s, d, τ'⟩, ⟨hm, rfl, rfl⟩, rfl⟩ := h
  exact hm

end Blz

namespace Blz.SlabScc

/-! ### 1. Floor division and slab containment (including negative timestamps) -/

/-- Exact transcription of C++ `slab_floor_div(t, w)` in `include/blz/slab_scc.hpp`:
truncating quotient `t.tdiv w` decremented by 1 when truncating remainder `t.tmod w < 0`. -/
def cppFloorDiv (t w : Int) : Int :=
  if t.tmod w < 0 then t.tdiv w - 1 else t.tdiv w

/-- `cppFloorDiv t w` satisfies the floor-division bounds `k * w ≤ t < (k + 1) * w` for every
`t : Int` (positive, zero or negative) and `0 < w`. -/
theorem cppFloorDiv_bounds {t w : Int} (hw : 0 < w) :
    cppFloorDiv t w * w ≤ t ∧ t < (cppFloorDiv t w + 1) * w := by
  have hdiv : w * t.tdiv w + t.tmod w = t := Int.mul_tdiv_add_tmod t w
  unfold cppFloorDiv
  split
  · next hneg =>
    have hgt : -w < t.tmod w := by
      have h1 : (-t).tmod w = -(t.tmod w) := Int.neg_tmod t w
      have h2 : (-t).tmod w < w := Int.tmod_lt_of_pos (-t) hw
      omega
    have h1 : (t.tdiv w - 1) * w = w * t.tdiv w - w := by
      rw [Int.sub_mul, Int.one_mul, Int.mul_comm]
    have h2 : (t.tdiv w - 1 + 1) * w = w * t.tdiv w := by
      rw [Int.sub_add_cancel, Int.mul_comm]
    omega
  · next hnn =>
    have hlt : t.tmod w < w := Int.tmod_lt_of_pos t hw
    have h1 : t.tdiv w * w = w * t.tdiv w := Int.mul_comm _ _
    have h2 : (t.tdiv w + 1) * w = w * t.tdiv w + w := by
      rw [Int.add_mul, Int.one_mul, Int.mul_comm]
    omega

/-- **Slab containment for the window `(t - δ, t]`** (and even `[t - δ, t]`): for any `t, t' : Int`
(including negative timestamps), trigger slab width `W > 0` and `k = cppFloorDiv t W`, if
`t - δ ≤ t' ≤ t` then `t' ∈ [k * W - δ, (k + 1) * W)`. At `W = δ` this is H1's
`[(k - 1) * δ, (k + 1) * δ)`. -/
theorem slab_contains_window {t t' W δ : Int} (hW : 0 < W) (hlo : t - δ ≤ t') (hhi : t' ≤ t) :
    let k := cppFloorDiv t W
    k * W - δ ≤ t' ∧ t' < (k + 1) * W := by
  dsimp only
  have ⟨hb1, hb2⟩ := cppFloorDiv_bounds (t := t) hW
  omega

/-- The trigger timestamp `t` itself lies in its own slab graph `[k * W - δ, (k + 1) * W)`. -/
theorem slab_contains_trigger {t W δ : Int} (hW : 0 < W) (hδ : 0 < δ) :
    let k := cppFloorDiv t W
    k * W - δ ≤ t ∧ t < (k + 1) * W :=
  slab_contains_window hW (by omega) (Int.le_refl t)

/-! ### 2. One label on a closed walk under monotone labels (V-cert) -/

/-- **V-cert contract**: `verify_slab_scc_cert` checks `comp[e.dst] <= comp[e.src]` on every edge
of the slab graph `E`. -/
def Mono (E : List Edge) (label : Nat → Nat) : Prop :=
  ∀ e ∈ E, label e.dst ≤ label e.src

/-- A directed walk in `E` starting at `a` and stepping through `cs`. -/
inductive Walk (E : List Edge) : Nat → List Nat → Prop
  | nil {a : Nat} : Walk E a []
  | cons {a b : Nat} {cs : List Nat} {τ : Int} :
      ⟨a, b, τ⟩ ∈ E → Walk E b cs → Walk E a (b :: cs)

/-- Along any walk under monotone labels, the label never increases. -/
theorem walk_mono {E : List Edge} {label : Nat → Nat} (hm : Mono E label) :
    ∀ {a b : Nat} {cs : List Nat}, Walk E a cs → (a :: cs).getLast? = some b → label b ≤ label a
  | a, b, [], .nil, hlast => by
    simp at hlast; subst hlast; exact Nat.le_refl _
  | a, b, c :: cs, .cons he hw, hlast => by
    have hstep : label c ≤ label a := hm _ he
    have hlast' : (c :: cs).getLast? = some b := by simpa using hlast
    exact Nat.le_trans (walk_mono hm hw hlast') hstep

/-- Every vertex on a walk from `a` to `b` has its label sandwiched between `label b` and `label a`. -/
theorem walk_mem_bounds {E : List Edge} {label : Nat → Nat} (hm : Mono E label) :
    ∀ {a b : Nat} {cs : List Nat}, Walk E a cs → (a :: cs).getLast? = some b →
      ∀ x ∈ a :: cs, label b ≤ label x ∧ label x ≤ label a
  | a, b, [], .nil, hlast, x, hx => by
    simp at hlast hx; subst hlast; subst hx; exact ⟨Nat.le_refl _, Nat.le_refl _⟩
  | a, b, c :: cs, .cons he hw, hlast, x, hx => by
    have hstep : label c ≤ label a := hm _ he
    have hlast' : (c :: cs).getLast? = some b := by simpa using hlast
    rcases List.mem_cons.1 hx with rfl | hx
    · exact ⟨walk_mono hm (.cons he hw) hlast, Nat.le_refl _⟩
    · have ⟨h1, h2⟩ := walk_mem_bounds hm hw hlast' x hx
      exact ⟨h1, Nat.le_trans h2 hstep⟩

/-- **Closed walk under monotone labels**: if `U -> V` is in `E` and there is a walk in `E` from `V`
ending at `U`, then `label V = label U` and every vertex on the walk has `label x = label U`. -/
theorem closed_walk_same_label {E : List Edge} {label : Nat → Nat} (hm : Mono E label)
    {U V : Nat} {t : Int} {cs : List Nat}
    (htrig : (⟨U, V, t⟩ : Edge) ∈ E) (hw : Walk E V cs) (hend : (V :: cs).getLast? = some U) :
    label V = label U ∧ ∀ x ∈ V :: cs, label x = label U := by
  have hUV : label V ≤ label U := hm _ htrig
  have hall : ∀ x ∈ V :: cs, label x = label U := by
    intro x hx
    have ⟨hlo, hhi⟩ := walk_mem_bounds hm hw hend x hx
    omega
  exact ⟨hall V (List.mem_cons_self), hall⟩

/-! ### 3. Clean R4 tcyc witness preservation and unchanged rows -/

/-- The slab graph `G_k` of `E_all` for trigger time `t`, trigger slab width `W` and span `δ`:
`slab_edge_range`'s `[k * W - δ, (k + 1) * W)` with `k = slab_floor_div(t, W)`. -/
def slabEdges (E_all : List Edge) (t W δ : Int) : List Edge :=
  let k := cppFloorDiv t W
  E_all.filter fun e => decide (k * W - δ ≤ e.ts) && decide (e.ts < (k + 1) * W)

theorem mem_slabEdges {E_all : List Edge} {t W δ : Int} {e : Edge} :
    e ∈ slabEdges E_all t W δ ↔
      e ∈ E_all ∧ cppFloorDiv t W * W - δ ≤ e.ts ∧ e.ts < (cppFloorDiv t W + 1) * W := by
  simp [slabEdges, Bool.and_eq_true]

/-- A clean R4 witness over `E_win` yields a directed walk in `E_slab = slabEdges E_all t W δ`. -/
theorem walk_of_witness {E_all E_win : List Edge} {t W δ : Int} (hW : 0 < W)
    (hwin : ∀ e ∈ E_win, e ∈ E_all ∧ t - δ < e.ts ∧ e.ts ≤ t) :
    ∀ {a : Nat} {cs : List Nat} {lo : Int} {ts : List Int},
      Witness .le lo t (hopLists E_win (a :: cs)) ts → Walk (slabEdges E_all t W δ) a cs
  | _, [], _, _, _ => .nil
  | a, b :: cs, lo, ts, hw => by
    cases ts with
    | nil => exact absurd hw.1 (by simp [hopLists, Picks])
    | cons τ ts =>
      obtain ⟨hτ, _, _, hrest⟩ := Witness.uncons hw
      have he_win : (⟨a, b, τ⟩ : Edge) ∈ E_win := mem_hopTs hτ
      have ⟨he_all, hlo, hhi⟩ := hwin _ he_win
      have hbounds := slab_contains_window (W := W) (δ := δ) hW (by omega) hhi
      have he_slab : (⟨a, b, τ⟩ : Edge) ∈ slabEdges E_all t W δ :=
        mem_slabEdges.2 ⟨he_all, hbounds.1, hbounds.2⟩
      exact .cons he_slab (walk_of_witness hW hwin hrest)

/-- **Soundness of the slab SCC filter for clean R4 `tcyc`**: if trigger `U -> V` at `t` closes a
clean R4 cycle `V -> c_1 -> ... -> U` in `(t - δ, t]` (`δ > 0`), and `label` passes V-cert on the
slab graph of any trigger slab width `W > 0` (`Mono (slabEdges E_all t W δ) label`), then
`label V = label U` (root check passes) and `label c = label U` for every vertex `c` on the cycle
(every binding check passes). -/
theorem slab_scc_keeps_cycle {E_all E_win : List Edge} {label : Nat → Nat}
    {U V : Nat} {t W δ : Int} {cs : List Nat} {ts : List Int}
    (hW : 0 < W) (hδ : 0 < δ) (htrig : (⟨U, V, t⟩ : Edge) ∈ E_all)
    (hwin : ∀ e ∈ E_win, e ∈ E_all ∧ t - δ < e.ts ∧ e.ts ≤ t)
    (hmono : Mono (slabEdges E_all t W δ) label)
    (hend : (V :: cs).getLast? = some U)
    (hw : Witness .le (t - δ + 1) t (hopLists E_win (V :: cs)) ts) :
    label V = label U ∧ ∀ c ∈ cs, label c = label U := by
  have htb := slab_contains_trigger (t := t) hW hδ
  have htrig_slab : (⟨U, V, t⟩ : Edge) ∈ slabEdges E_all t W δ :=
    mem_slabEdges.2 ⟨htrig, htb.1, htb.2⟩
  have hwalk := walk_of_witness hW hwin hw
  have ⟨hV, hall⟩ := closed_walk_same_label hmono htrig_slab hwalk hend
  exact ⟨hV, fun c hc => hall c (List.mem_cons_of_mem V hc)⟩

/-- **Code-level greedy soundness**: when `clean_tcyc_trigger`'s greedy finds a cycle witness
(`greedy .le`), every vertex of the cycle passes `slab_comp[x] == slab_comp[U]`. -/
theorem slab_scc_greedy_keeps_cycle {E_all E_win : List Edge} {label : Nat → Nat}
    {first : List Int → Int → Int → Option Int}
    (hfirst : ∀ L b hi, IsEarliest L b hi (first L b hi))
    {U V : Nat} {t W δ : Int} {cs : List Nat} {ts : List Int}
    (hW : 0 < W) (hδ : 0 < δ) (htrig : (⟨U, V, t⟩ : Edge) ∈ E_all)
    (hwin : ∀ e ∈ E_win, e ∈ E_all ∧ t - δ < e.ts ∧ e.ts ≤ t)
    (hmono : Mono (slabEdges E_all t W δ) label)
    (hend : (V :: cs).getLast? = some U)
    (hg : greedy .le first (t - δ + 1) t (t - δ + 1) (hopLists E_win (V :: cs)) = some ts) :
    label V = label U ∧ ∀ c ∈ cs, label c = label U :=
  slab_scc_keeps_cycle hW hδ htrig hwin hmono hend
    (greedy_sound hfirst (fun _ => Iff.rfl) (Int.le_refl _) hg)

/-- **Filter leaves rows unchanged**: for any candidate list `cands`, validity predicate `valid`,
filter `keep` that every valid candidate passes, and row-accumulation step `emit`, accumulating
emits over `cands.filter keep` produces the exact same row as accumulating over `cands`. -/
theorem filter_rows_unchanged {α Row : Type} (emit : Row → α → Row) (valid keep : α → Bool)
    (hkeep : ∀ x, valid x = true → keep x = true) :
    ∀ (cands : List α) (init : Row),
      ((cands.filter keep).filter valid).foldl emit init = (cands.filter valid).foldl emit init := by
  intro cands init
  have hfilt : (cands.filter keep).filter valid = cands.filter valid := by
    induction cands with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.filter_cons]
      cases hv : valid x
      · cases hk : keep x <;> simp [hv, ih]
      · have hk : keep x = true := hkeep x hv
        simp [hk, hv, ih]
  rw [hfilt]

end Blz.SlabScc
