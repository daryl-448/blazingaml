import Blz.Hops
import Blz.EarliestWitness
import Blz.LatestWitness
import Blz.OrderTest
import Blz.Scan
import Blz.Gs
import Blz.Sweep
import Blz.Chunks
import Blz.SlabScc
import Blz.SgFilter
import Blz.SgFuse
import Blz.SgMarks
import Blz.SgBits

/-!
# L1: the generated code's shortcuts against SPEC v3 §3.2's rules (T3), for all sizes

Each module proves one shortcut that the generated loop nests take over the literal rule, with
the contracts it assumes of the C++ as explicit hypotheses. COVERAGE.md maps every main theorem
to the C++ it justifies and every contract to the executable check that verifies it on the real
code. `verify/algorithms.sh` builds this library from scratch and fails if any theorem depends on
`sorryAx`; `--mutants` runs the proof mutants.

- `Hops`: hop lists, the window and the two orders (R4's ≤, and a strict <).
- `EarliestWitness`: tcyc's one greedy binding per hop finds a witness iff one exists.
- `LatestWitness`: the mirror, tchain's backward search with pair_latest.
- `OrderTest`: sg_ord compares one earliest with one latest witness (R6b).
- `Scan`: a distinct-first scan meets the hop contracts; count_distinct counts distinct
  neighbours.
- `Gs`: gs's two counts, its gate and its folded order test give min(|A|, |B|) (R7).
- `Sweep`: the sweep lowering emits the per-trigger count, edge and distinct, at timestamp visibility.
- `Chunks`: the chunk driver's range mining (H7): a selection mined in chunks gives the whole
  selection's rows and hash.
- `SlabScc`: slab SCC filter for clean tcyc (H1): floor-division slab containment (negative t
  included), one label on a closed walk under monotone labels (V-cert), and unchanged rows.
- `SgFilter`: SG fallback degree-2 filter for clean sg and sg_ord (H2): `has_two_distinct`
  exactness, global `PCsrView::degree` containment, completeness for unordered (R6a) and ordered
  (R6b) SG, and unchanged `min_size = 2` histogram emits.
- `SgFuse`: CPU SG + sg_ord one-pass fusion (H10): equal support of `pair_exists` and `pair_latest`
  from T4's contracts, fused intersection count identity in both scan directions, and fused binding
  loop emit identity under shared guards.
- `SgMarks`: SG trigger marks (H11): one forward pass per node gives every trigger's non-empty and
  two-distinct window tests exactly (the latter is `has_two_distinct`), the stored marks are their
  conjunction, and skipping an unmarked trigger leaves the `min_size = 2` emits unchanged.
- `SgBits`: SG binding bits (H13): the `next_set_bit` loop visits exactly the window positions whose
  bit is set, and the binding body emits nothing at an unset one, so the rows are the full scan's,
  with distinct-first by prev_same or by a hash set.
-/
