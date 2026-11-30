import Blz

/-! Each main theorem's axioms. verify/algorithms.sh runs this file after the build and fails if
any line names `sorryAx`. The expected axioms are `propext`, `Classical.choice` and `Quot.sound`
(or a subset). -/

-- EarliestWitness: tcyc (R4)
#print axioms Blz.earliest_witness
#print axioms Blz.clean_tcyc_earliest_witness
-- LatestWitness: tchain (R4)
#print axioms Blz.latest_witness
#print axioms Blz.clean_tchain_latest_witness
-- OrderTest: sg_ord (R6b)
#print axioms Blz.order_test
#print axioms Blz.clean_sg_ord_order_test
-- Scan: the hop answers and count_distinct
#print axioms Blz.countDistinct_eq
#print axioms Blz.scanBinding_isEarliest
#print axioms Blz.tchain_hop_isLatest
#print axioms Blz.scanBinding_eq_earliestIn
#print axioms Blz.tchainAnswer_eq_latestIn
-- Gs: R7
#print axioms Blz.gsRow_eq
#print axioms Blz.clean_gs_row
-- Sweep: the sweep lowering (and H3 fast paths)
#print axioms Blz.Sweep.sweep_correct
#print axioms Blz.Sweep.clear_zero
#print axioms Blz.Sweep.range_rank_count
#print axioms Blz.Sweep.tie_group_same_count
-- Chunks: range mining through the chunk driver (H7)
#print axioms Blz.Chunks.chunks_cover
#print axioms Blz.Chunks.mem_chunks
#print axioms Blz.Chunks.length_chunks
#print axioms Blz.Chunks.slice_eids
#print axioms Blz.Chunks.runChunked_flatten
#print axioms Blz.Chunks.runBlock_flatten
#print axioms Blz.Chunks.stream_hash
#print axioms Blz.Chunks.runBlock_hash
-- SlabScc: slab SCC filter for clean tcyc (H1)
#print axioms Blz.SlabScc.cppFloorDiv_bounds
#print axioms Blz.SlabScc.slab_contains_window
#print axioms Blz.SlabScc.slab_contains_trigger
#print axioms Blz.SlabScc.closed_walk_same_label
#print axioms Blz.SlabScc.slab_scc_keeps_cycle
#print axioms Blz.SlabScc.slab_scc_greedy_keeps_cycle
#print axioms Blz.SlabScc.filter_rows_unchanged
-- SgFilter: SG fallback degree-2 filter for clean sg and sg_ord (H2)
#print axioms Blz.SgFilter.hasTwoDistinct_iff
#print axioms Blz.SgFilter.pcsrDegree_ge2_of_two
#print axioms Blz.SgFilter.ordInter_subset_unord
#print axioms Blz.SgFilter.sg_filter_keeps_unordered
#print axioms Blz.SgFilter.sg_filter_keeps_ordered
#print axioms Blz.SgFilter.sg_filter_emits_unchanged
#print axioms Blz.SgFilter.sg_trigger_filter_unchanged
-- SgFuse: CPU SG+sg_ord one-pass fusion (H10)
#print axioms Blz.SgFuse.sameSupport_of_earliest_latest
#print axioms Blz.SgFuse.fused_inter_counts_eq
#print axioms Blz.SgFuse.fused_binding_loop_eq
-- SgMarks: SG trigger marks for clean sg and sg_ord (H11)
#print axioms Blz.SgMarks.le_lastDiff_iff
#print axioms Blz.SgMarks.marks_nonempty
#print axioms Blz.SgMarks.marks_two_distinct
#print axioms Blz.SgMarks.marks_two_distinct_eq
#print axioms Blz.SgMarks.marks_store_zero
#print axioms Blz.SgMarks.marks_skip_unchanged
-- SgBits: SG binding bits for clean sg and sg_ord (H13)
#print axioms Blz.SgBits.loop_visits_set
#print axioms Blz.SgBits.loop_terminates
#print axioms Blz.SgBits.guarded_skips_unset
#print axioms Blz.SgBits.body_skips_unset
#print axioms Blz.SgBits.bits_rows_unchanged
#print axioms Blz.SgBits.hashed_filter
#print axioms Blz.SgBits.bits_rows_unchanged_hashed
