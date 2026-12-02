#!/usr/bin/env python3
"""The code mutants (SPEC v3 §4.4 item 5, V-mut; AC-V3-3): one-line changes to the compiled C++ that
an executable check must catch. The proofs cannot see these; their mutants are L1's
(verify/lean/mutants.py).

    verify/mutants.py [--list] [--escape] [--keep] [--rev REV] [--jobs N] [--report PATH] [NAME ...]

Each mutant is applied in a scratch git worktree of REV (default HEAD) at build/mutants/src, never in
the main tree, and built in build/mutants/cpu or build/mutants/cuda: Release, XGBoost off, CUDA for
sm_75 only, the FetchContent sources taken from an existing preset build (build/rel/_deps). Only the
target the next check needs is built: blz for T4 and L2, blz_unit_tests for L3.

Each build has a ladder of checks, cheapest first (LADDERS). The unmutated tree must pass every rung
that a selected mutant's record reaches (the baseline). Then each mutant runs up the ladder until a
check fails: that check caught it. A mutant is

  CAUGHT   by the check its record names (`caught_by`),
  MOVED    by another check: the record is stale; update `caught_by`,
  ESCAPED  by none: every rung passed, so no check sees the bug,
  BAD      when its `old` text is not on exactly one line (an `old` that starts with spaces must
           start the line, so its indent tells apart copies of one statement), the mutant does
           not build, or a check fails without a mismatch: an exit other than blz's 2 with a
           counterexample or violation in its report, or an L3 failure that is not Catch2's exit
           42 on a falsified property (a property that threw, a crash, a timeout).

--escape then runs each mutant's `escapes`, the full-bound L2 and T4 checks that run its code path,
and requires that they pass: such a mutant is out of L2's reach, and only L3 sees it. A check that
catches it there is NOT ESCAPED: drop it from `escapes`.

Anything but CAUGHT (and, with --escape, ESCAPES) fails the run. The report (default
build/mutants/report.json) has per mutant the catching check and layer, the counterexample's size
in edges and its text, the seconds, and the load; build/mutants/logs/ has every command's output.
Without --keep the worktree and its builds are removed at the end; with it, the next run rebuilds
only what changed.
"""
import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "build", "mutants")
SRC = os.path.join(WORK, "src")
LOGS = os.path.join(WORK, "logs")
NVCC = "/opt/cuda/bin/nvcc"
DEPS = ("catch2", "nlohmann_json", "cli11", "yaml-cpp", "rapidcheck")
PROFILE = "configs/profiles/clean_all.yaml"  # L2's profile: every clean pattern, vstats and fusion
CHECK_TIMEOUT = 3600  # s; a check that hangs is an error (BAD), not a catch

# L2's bounds, read from verify/codegen.sh so the two never disagree: A, B, T4, DEV, LIMIT_GPU, SMOKE.
with open(os.path.join(ROOT, "verify", "codegen.sh"), encoding="utf-8") as _f:
    BOUND = dict(re.findall(r"^(\w+)=(m=\d+,n=\d+,t=\d+)", _f.read(), re.M))


@dataclass(frozen=True)
class Check:
    name: str
    layer: str           # T4: blz index-contracts; L2: blz fuzz-diff --bound; L3: the [l3] properties
    args: tuple = ()     # blz's arguments; L3 has none
    profiled: bool = False  # run with --profile PROFILE


def fd(bound, *extra):
    return ("fuzz-diff", "--bound", bound, *extra)


LIMIT1 = ("--batch-edges", "1", "--work-limit", "1")
# Through the chunk driver (SPEC v3 H7, D-83): chunks of 1, 2 and 3 triggers; on the GPU as codegen.sh
# --smoke runs it: H = 2, small unions.
CHUNKS = ("--chunk-rows", "1,2,3")
CHUNKS_GPU = (*CHUNKS, "--heavy", "2", "--batch-edges", "256", "--profile", os.path.join(SRC, PROFILE))
# clean_all's sweep blocks are count blocks of one cell; clean_e16_q8's are histograms (Q8), the only
# sweep rows of more than one cell, put in chunks (D-79). 3 edges: about 0.1 s.
CHUNKS_Q8 = (*CHUNKS, "--profile", os.path.join(SRC, "configs/profiles/clean_e16_q8.yaml"))
LADDERS = {  # cheapest first; the smoke rungs take about a second each, L3 a few
    "cpu": [
        Check("t4-smoke", "T4", ("index-contracts", "--bound", BOUND["SMOKE"])),
        Check("l2-smoke-cpu", "L2", fd(BOUND["SMOKE"]), True),
        Check("l2-smoke-cpu-limit1", "L2", fd(BOUND["SMOKE"], *LIMIT1), True),
        Check("l2-smoke-cpu-chunks", "L2", fd(BOUND["SMOKE"], *CHUNKS), True),
        Check("l2-smoke-q8-chunks", "L2", fd("m=3,n=3,t=2", *CHUNKS_Q8)),
        Check("l3", "L3"),
        Check("l2-a-cpu", "L2", fd(BOUND["A"]), True),
        Check("l2-a-cpu-limit1", "L2", fd(BOUND["A"], *LIMIT1), True),
        Check("t4-a", "T4", ("index-contracts", "--bound", BOUND["T4"])),
        Check("l2-b-cpu", "L2", fd(BOUND["B"]), True),
    ],
    "cuda": [
        Check("l2-smoke-cuda", "L2", fd(BOUND["SMOKE"], "--backend", "cuda"), True),
        Check("l2-smoke-cuda-fuse-pack", "L2", fd(BOUND["SMOKE"], "--backend", "cuda", "--fuse", "--pack"), True),
        Check("l2-chunks-cuda", "L2", fd(BOUND["CHUNKS_GPU_SMOKE"], "--backend", "cuda", *CHUNKS_GPU)),
        Check("l2-chunks-cuda-fuse-pack", "L2",
              fd(BOUND["CHUNKS_GPU_SMOKE"], "--backend", "cuda", "--fuse", "--pack", *CHUNKS_GPU)),
        Check("l3", "L3"),
        Check("l2-a-cuda", "L2", fd(BOUND["A"], "--backend", "cuda"), True),
        Check("l2-a-cuda-fuse-pack", "L2", fd(BOUND["A"], "--backend", "cuda", "--fuse", "--pack"), True),
        Check("l2-limit1-cuda", "L2", fd(BOUND["LIMIT_GPU"], "--backend", "cuda", *LIMIT1), True),
    ],
}


@dataclass(frozen=True)
class Mutant:
    name: str
    file: str
    old: str              # must occur on exactly one line of `file`; leading spaces pin that line's indent
    new: str | None       # replaces `old` on that line; None deletes the line
    build: str            # cpu or cuda
    caught_by: str        # the first rung of its build's ladder that fails
    what: str             # the bug, in the code's terms
    origin: str           # who planted it first
    escapes: tuple = ()   # --escape: full-bound L2/T4 checks that run its path and must pass


CPU_A = ("l2-a-cpu", "l2-a-cpu-limit1", "l2-b-cpu")
DRIVER = "src/runtime/chunk_driver.cpp"
MUTANTS = [
    Mutant("pair_latest_lo", "include/blz/primitives.hpp",
           "if (b == a || std::int64_t(run_ts[b - 1]) < lo_ts) return kNoTs;",
           "if (b == a || std::int64_t(run_ts[b - 1]) <= lo_ts) return kNoTs;",
           "cpu", "t4-smoke", "pair_latest drops a latest entry whose ts equals lo", "L2 M1"),
    Mutant("order_keep_lt", "src/codegen/cpu_emitter.cpp",
           "      const std::string pw = id(\"pw_\", sid), sw = id(\"sw_\", sid), keep = dsl::cmp_text(r.keep);",
           "      const std::string pw = id(\"pw_\", sid), sw = id(\"sw_\", sid), "
           "keep = dsl::cmp_text(r.keep == dsl::Expr::Cmp::le ? dsl::Expr::Cmp::lt : r.keep);",
           "cpu", "l2-smoke-cpu", "the emitter writes clean sg_ord's order keep `<=` as `<` (R6b)",
           "L2 M2, retargeted from legacy's `<` at D-108, pinned to the unfused copy at P17"),
    Mutant("sweep_evict_le", "include/blz/sweep.hpp",
           "for (; lo < hi && std::int64_t(l.ts[lo]) < lo_ts; ++lo)",
           "for (; lo < hi && std::int64_t(l.ts[lo]) <= lo_ts; ++lo)",
           "cpu", "l2-smoke-cpu", "the sweep evicts the entry at the window's lower end", "L2 M3"),
    Mutant("fused_window_m0", "src/codegen/cpu_emitter.cpp",
           'em[k].scan_test(list, "j", "y", "m" + std::to_string(k) + "_lo")',
           'em[k].scan_test(list, "j", "y", "m0_lo")',
           "cuda", "l2-smoke-cuda-fuse-pack", "a fused scan tests every member against member 0's window start",
           "L2 M5"),
    Mutant("work_limit_lt", "include/blz/registry.hpp",
           "if (++work <= limit) return false;",
           "if (++work < limit) return false;",
           "cpu", "l2-smoke-cpu-limit1", "RowSink::over stops one binding before the work limit (R11)", "L2 M6"),
    Mutant("count_clamp_ge", "include/blz/registry.hpp",
           "if (sum > UINT32_MAX) {",
           "if (sum >= UINT32_MAX) {",
           "cpu", "l3", "a count row that reaches UINT32_MAX exactly counts as saturated (R10)", "L3 mutant 2",
           CPU_A),
    Mutant("pack_width_2byte", "src/runtime/cuda_backend.cu",
           "width = max_cell <= 0xffu ? 1 : max_cell <= 0xffffu ? 2 : 4;",
           "width = max_cell <= 0xffu ? 1 : max_cell <= 0x1ffffu ? 2 : 4;",
           "cuda", "l3", "packed D2H keeps 2 bytes for cells up to 131,071", "L3 mutant 3",
           ("l2-a-cuda-fuse-pack",)),
    Mutant("first_ts_int32", "include/blz/primitives.hpp",
           "BLZ_HD std::uint32_t first_ts_at_least(std::uint32_t a, std::uint32_t b, std::int64_t v) const {",
           "BLZ_HD std::uint32_t first_ts_at_least(std::uint32_t a, std::uint32_t b, std::int32_t v) const {",
           "cpu", "l3", "range's time search narrows its int64 bound to int32", "L3 mutant 4",
           CPU_A + ("t4-a",)),
    Mutant("pack_tail_max", "src/runtime/cuda_backend.cu",
           "m = max(m, in[i]);", None,
           "cuda", "l3", "pack_kernel's tail loop leaves its cells out of the width's max", "L3 mutant 5",
           ("l2-a-cuda-fuse-pack",)),
    # The chunk driver and its sinks (SPEC v3 H7, §4.4 V-mut). The direct paths of the rungs before
    # the chunked ones do not run them.
    Mutant("chunk_end_past_sel", DRIVER,
           "const std::uint64_t b = a + std::min(part_rows, rows - a);",
           "const std::uint64_t b = a + part_rows;",
           "cpu", "l2-smoke-cpu-chunks", "run_block's last chunk ends a whole chunk on, past the selection's end",
           "P15 U3b"),
    Mutant("chunk_last_dropped", DRIVER,
           "for (std::uint64_t a = 0; a < rows; a += part_rows) {",
           "for (std::uint64_t a = 0; a + part_rows <= rows; a += part_rows) {",
           "cpu", "l2-smoke-cpu-chunks", "run_block drops the last partial chunk", "P15 U3b"),
    Mutant("whole_offset_rows", DRIVER,
           "std::min(o_.chunk_rows, b - a) * cols, sat,",
           "std::min(o_.chunk_rows, b - a), sat,",
           "cpu", "l2-smoke-cpu-chunks",
           "a block's part is put in chunks counted in rows, not cells (D-79)",
           "P15 U3b, moved to the sink job's chunk size at H15 review"),
    Mutant("hash_restarts", "src/runtime/block_sink.cpp",
           "tally_.fnv1a = fnv1a_cells_clear(cells, tally_.fnv1a, tally_.instances);",
           "tally_.fnv1a = fnv1a_cells_clear(cells, kFnv1aBasis, tally_.instances);",
           "cpu", "l2-smoke-cpu-chunks", "a stream's FNV-1a restarts at each chunk",
           "P15 U3b, moved to put_clear at H15"),
    Mutant("row_buffer_unzeroed", "src/runtime/block_sink.cpp",
           "if constexpr (kClear) c[i] = 0;", None,
           "cpu", "l2-smoke-cpu-chunks",
           "put_clear leaves the cells it read, so the CPU's reused row buffer keeps the last chunk's counts",
           "P15 U3b, moved to H15's clear in the hash"),
    Mutant("sample_slice_start", "src/runtime/triggers.cpp",
           "part.eids.assign(sel.eids.begin() + std::ptrdiff_t(a), sel.eids.begin() + std::ptrdiff_t(b));",
           "part.eids.assign(sel.eids.begin(), sel.eids.begin() + std::ptrdiff_t(b - a));",
           "cpu", "l2-smoke-cpu-chunks", "each chunk of a sampled selection takes the sample's first eids",
           "P15 U3b"),
    Mutant("vstats_slice_start", DRIVER,
           "const TriggerSel part = slice(sel, a, b);",
           "const TriggerSel part = slice(sel, 0, b - a);",
           "cpu", "l2-smoke-cpu-chunks", "each vstats chunk is the selection's first rows", "P15 U3b"),
    Mutant("fused_slot_swapped", DRIVER,
           "pipe.put(*streams[sl],",
           "pipe.put(*streams[nslots - 1 - sl],",
           "cuda", "l2-chunks-cuda-fuse-pack", "a fused unit puts each slot's rows into the other slot's stream",
           "P15 U3b"),
    # The sink worker (SPEC v3 H15): fuzz-diff --chunk-rows puts its last chunk size on one.
    Mutant("sink_jobs_lifo", DRIVER,
           "jobs_.push_back(j);",
           "jobs_.push_front(j);",
           "cpu", "l2-smoke-cpu-chunks", "the sink worker's queue is last in, first out: a stream's chunks out of order",
           "P16 H15"),
    # Slab SCC filter for clean tcyc (SPEC v3 §5.3 H1, §4.4 V-mut).
    Mutant("slab_range_no_prev", "include/blz/slab_scc.hpp",
           "return {a, e_hi};",
           "return {runs[r].begin, e_hi};",
           "cpu", "t4-smoke", "slab_edge_range drops the halo [k * W - delta, k * W), dropping cross-slab cycles",
           "P16 H1, H14"),
    Mutant("slab_halo_short", "include/blz/slab_scc.hpp",
           "const std::int64_t lo_ts = k_ts < kMin + span ? kMin : k_ts - span;",
           "const std::int64_t lo_ts = k_ts < kMin + span ? kMin : k_ts - span + 2;",
           "cpu", "t4-smoke", "slab_edge_range's halo starts at k * W - delta + 2, one past the window's first ts",
           "P16 H14"),
    Mutant("slab_cache_stale_clear", "include/blz/slab_scc.hpp",
           "for (std::uint32_t e = prev_lo; e < prev_hi; ++e) {",
           "for (std::uint32_t e = prev_lo; e < prev_lo; ++e) {",
           "cpu", "t4-smoke", "reused slab comp buffer skips clearing the previous slab's touched nodes",
           "P16 H1"),
    Mutant("slab_root_inverted", "src/codegen/cpu_emitter.cpp",
           'w.open("if (slab_comp[" + node(p_.plan.slab_scc_start) + "] != scc_target) {");',
           'w.open("if (slab_comp[" + node(p_.plan.slab_scc_start) + "] == scc_target) {");',
           "cpu", "l2-smoke-cpu", "clean_tcyc_trigger_slab skips triggers whose endpoints share a slab SCC",
           "P16 H1"),
    Mutant("slab_binding_inverted", "src/codegen/cpu_emitter.cpp",
           'w.open("if (slab_comp[" + L + ".nbr[" + j + "]] != scc_target) {  // slab SCC filter: node not in " +',
           'w.open("if (slab_comp[" + L + ".nbr[" + j + "]] == scc_target) {  // slab SCC filter: node not in " +',
           "cpu", "l2-smoke-cpu", "clean_tcyc_trigger_slab skips hop bindings that share U's slab SCC",
           "P16 H1"),
    Mutant("slab_floor_div_trunc", "include/blz/slab_scc.hpp",
           "return r < 0 ? q - 1 : q;",
           "return q;",
           "cpu", "l3", "slab_floor_div truncates toward zero instead of flooring negative timestamps",
           "P16 H1", CPU_A + ("t4-a",)),
    # SG fallback degree-2 filter for clean sg and sg_ord (SPEC v3 §5.3 H2, §4.4 V-mut).
    Mutant("sg_has_two_distinct_ge3", "include/blz/primitives.hpp",
           "if (r.hi - r.lo < 2) return false;",
           "if (r.hi - r.lo < 3) return false;",
           "cpu", "t4-smoke", "has_two_distinct requires 3 entries instead of 2, dropping valid 2-intermediate SG pairs",
           "P16 H2"),
    Mutant("sg_has_two_distinct_eq", "include/blz/primitives.hpp",
           "if (nbr[j] != first) return true;",
           "if (nbr[j] == first) return true;",
           "cpu", "t4-smoke", "has_two_distinct tests equality with first instead of inequality",
           "P16 H2"),
    Mutant("sg_pcsr_degree_minus1", "include/blz/primitives.hpp",
           "BLZ_HD std::uint32_t degree(std::uint32_t x) const { return off[x + 1] - off[x]; }",
           "BLZ_HD std::uint32_t degree(std::uint32_t x) const { return off[x + 1] > off[x] ? off[x + 1] - off[x] - 1 : 0; }",
           "cpu", "t4-smoke", "PCsrView::degree undercounts by 1, dropping degree-2 endpoints",
           "P16 H2"),
    Mutant("sg_filter_trig_inverted", "src/codegen/cpu_emitter.cpp",
           'w.open("if (!" + tcsr(fixed_op.dir) + ".has_two_distinct(" + rf + ")) {");',
           'w.open("if (" + tcsr(fixed_op.dir) + ".has_two_distinct(" + rf + ")) {");',
           "cpu", "l2-smoke-cpu", "clean_sg_*_trigger_sg_filter skips triggers whose fixed side has >= 2 distinct neighbours",
           "P16 H2"),
    Mutant("sg_filter_bind_inverted", "src/codegen/cpu_emitter.cpp",
           'w.open("if (!" + tcsr(var_op.dir) + ".has_two_distinct(" + rv + ")) {");',
           'w.open("if (" + tcsr(var_op.dir) + ".has_two_distinct(" + rv + ")) {");',
           "cpu", "l2-smoke-cpu", "clean_sg_*_trigger_sg_filter skips bindings whose varying side has >= 2 distinct neighbours",
           "P16 H2"),
    # CPU count-block sweep fast paths (SPEC v3 §5.3 H3, §4.4 V-mut).
    Mutant("sweep_range_rank_off1", "include/blz/sweep.hpp",
           "if constexpr (!Distinct && TrivialKeep) count = std::int64_t(hi - lo);",
           "if constexpr (!Distinct && TrivialKeep) count = std::int64_t(hi - lo - 1);",
           "cpu", "l2-smoke-cpu", "H3 range-rank count undercounts clean deg_in/deg_out by 1",
           "P16 H3"),
    Mutant("sweep_tie_skip_overstep", "include/blz/sweep.hpp",
           "const std::uint32_t j_end = hi;",
           "const std::uint32_t j_end = std::min(hi + 1, b);",
           "cpu", "l2-smoke-cpu", "H3 tie-skip reuses count one entry past the timestamp tie group",
           "P16 H3"),
    Mutant("sweep_direct_wrong_val", "include/blz/registry.hpp",
           "const std::uint64_t sum = (zeroed ? 0 : std::uint64_t(row[0])) + std::uint64_t(size);",
           "const std::uint64_t sum = (zeroed ? 0 : std::uint64_t(row[0])) + std::uint64_t(size) - (zeroed && size > 0 ? 1 : 0);",
           "cpu", "l2-smoke-cpu-chunks", "H3 zeroed direct count-block write undercounts by 1",
           "P16 H3"),
    Mutant("sweep_direct_offset", "include/blz/sweep.hpp",
           "store(std::uint32_t(e - first), x, l.nbr[j], t, count);",
           "store(std::uint32_t(e % (last - first)), x, l.nbr[j], t, count);",
           "cpu", "l2-smoke-cpu-chunks", "H3 sub-range direct count write ignores out.first offset (in range since H12)",
           "P16 H3"),
    # Parallel bucketed GraphIndex builder (SPEC v3 §5.5 H8, producer-identity V-mut).
    Mutant("h8_parallel_dedup_dropped", "src/graph/index.cpp",
           "if (k == 0 || y != prev_y) {",
           "if (true) {",
           "cpu", "t4-smoke", "H8 parallel builder fails to deduplicate repeated neighbours in P-CSR and prev_same",
           "P16 H8"),
    Mutant("h8_parallel_prev_same_off1", "src/graph/index.cpp",
           "t.prev_same[j] = std::int32_t(prev_j);",
           "t.prev_same[j] = std::int32_t(prev_j + 1);",
           "cpu", "t4-smoke", "H8 parallel builder shifts prev_same link by +1",
           "P16 H8"),
    Mutant("h8_radix_skip_byte0", "src/graph/index.cpp",
           "for (int shift = 32; shift < 64; shift += 8) {",
           "for (int shift = 40; shift < 64; shift += 8) {",
           "cpu", "l3", "H8 LSD radix sort skips the low byte of nbr on hubs >= 2048 edges",
           "P16 H8", ("t4-a",)),
    # CPU SG+sg_ord one-pass fusion (SPEC v3 §5.3 H10, §4.4 V-mut).
    Mutant("cpu_fuse_ord_takes_unord", "src/codegen/cpu_emitter.cpp",
           'w.line("if (" + no + " != 0) out1.emit(" + no + ", " + lit(s.emit->min_size) + ");");',
           'w.line("if (" + nu + " != 0) out1.emit(" + nu + ", " + lit(s.emit->min_size) + ");");',
           "cpu", "l2-smoke-cpu", "H10 fused kernel emits the unordered count into sg_ord's sink",
           "P16 H10"),
    Mutant("cpu_fuse_sinks_swapped", "src/codegen/cpu_emitter.cpp",
           'w.line("fused_" + fused_id + "_trigger_sg_filter(g, p, e, sink0, sink1, trig_filt, bind_filt, fused_binds" +',
           'w.line("fused_" + fused_id + "_trigger_sg_filter(g, p, e, sink1, sink0, trig_filt, bind_filt, fused_binds" +',
           "cpu", "l2-smoke-cpu", "H10 fused CPU driver swaps sg and sg_ord sinks",
           "P16 H10"),
    Mutant("cpu_fuse_diff_window", "src/runtime/fusion.cpp",
           "if (blocks[at[s]]->params.window != blocks[at[0]]->params.window) compat = false;",
           "if (false) compat = false;",
           "cpu", "l2-smoke-cpu", "H10 cpu_units fuses sg and sg_ord even when their windows differ",
           "P16 H10"),
    Mutant("cpu_fuse_mirror_pair_exists", "src/codegen/cpu_emitter.cpp",
           'return pcsr(o.dir) + ".pair_latest(" + node(o.node) + ", " + elem + ", " + lo + ", " + hi + ", vis_e)";',
           'return pcsr(o.dir) + ".pair_exists(" + node(o.node) + ", " + elem + ", " + lo + ", " + hi + ", vis_e)";',
           "cpu", "l3", "H10 fused mirror branch probes scanned-side witness with pair_exists instead of pair_latest",
           "P16 H10", CPU_A),
    Mutant("cpu_fuse_order_keep_lt", "src/codegen/cpu_emitter.cpp",
           "    const std::string pw = id(\"pw_\", sid), sw = id(\"sw_\", sid), keep = dsl::cmp_text(r.keep);",
           "    const std::string pw = id(\"pw_\", sid), sw = id(\"sw_\", sid), "
           "keep = dsl::cmp_text(r.keep == dsl::Expr::Cmp::le ? dsl::Expr::Cmp::lt : r.keep);",
           "cpu", "l2-smoke-cpu", "H10 fused kernel writes sg_ord's order keep `<=` as `<` (R6b)", "P17"),
    # SG trigger marks (SPEC v3 §5.3 H11, §4.4 V-mut).
    Mutant("sg_marks_hi_strict", "include/blz/sg_marks.hpp",
           "for (; hi < wb && std::int64_t(win.ts[hi]) <= t; ++hi)",
           "for (; hi < wb && std::int64_t(win.ts[hi]) < t; ++hi)",
           "cpu", "t4-smoke", "H11 mark sweep leaves out the window's entries at the trigger's own ts", "P16 H11"),
    Mutant("sg_marks_evict_le", "include/blz/sg_marks.hpp",
           "while (lo < hi && std::int64_t(win.ts[lo]) < lts) ++lo;",
           "while (lo < hi && std::int64_t(win.ts[lo]) <= lts) ++lo;",
           "cpu", "t4-smoke", "H11 mark sweep evicts the entry at the window's lower end", "P16 H11"),
    Mutant("sg_marks_d_any", "include/blz/sg_marks.hpp",
           "if (hi > wa && win.nbr[hi - 1] != win.nbr[hi]) d = hi - 1;",
           "if (hi > wa) d = hi - 1;",
           "cpu", "t4-smoke", "H11 mark sweep counts a repeated neighbour as a second distinct one", "P16 H11"),
    Mutant("sg_marks_skip_inverted", "src/codegen/cpu_emitter.cpp",
           'w.open("if (marks && !marks[e - p.sg_marks_first]) {  // it would emit nothing");',
           'w.open("if (marks && marks[e - p.sg_marks_first]) {  // it would emit nothing");',
           "cpu", "l2-smoke-cpu", "H11 sg_filter drivers skip the marked triggers instead of the unmarked", "P16 H11"),
    Mutant("sg_marks_trigger_lists_swapped", "src/codegen/cpu_emitter.cpp",
           'const auto triggers_of = [&](const std::string& n) { return std::string(n == p_.src_var ? "g.out" : "g.in"); };',
           'const auto triggers_of = [&](const std::string& n) { return std::string(n == p_.dst_var ? "g.out" : "g.in"); };',
           "cpu", "l2-smoke-cpu", "H11 <pattern>_sg_marks walks the other endpoint's list as the triggers", "P16 H11"),
    Mutant("sg_marks_cache_any_pattern", "src/runtime/cpu_backend.cpp",
           "if (b.pat == &pat) {",
           "if (true) {",
           "cpu", "l2-smoke-cpu", "H11 SgMarkCache hands one pattern's marks to another (scatter gets gather's)", "P16 H11"),
    Mutant("row_scatter_no_partial_flush", "include/blz/row_scatter.hpp",
           "if (fill_[p] != 0) {",
           "if (fill_[p] == s_.buffer_) {",
           "cpu", "t4-smoke", "H12 RowScatter drops the entries left in a writer's partly filled buffers", "P16 H12"),
    Mutant("row_scatter_cap_full", "include/blz/row_scatter.hpp",
           "if (at + k > cap) {",
           "if (at + k >= cap) {",
           "cpu", "t4-smoke", "H12 RowScatter reports a partition that took exactly its rows as overflowed", "P16 H12"),
    Mutant("row_scatter_value_bits", "include/blz/row_scatter.hpp",
           "data_[std::uint32_t(e[i])] = std::uint32_t(e[i] >> 32);",
           "data_[std::uint32_t(e[i])] = std::uint32_t(e[i] >> 31);",
           "cpu", "t4-smoke", "H12 RowScatter reads an entry's value one bit low", "P16 H12"),
    Mutant("sweep_batch_drops_ones", "include/blz/sweep.hpp",
           "if (cell != 0) writer->put(r, cell);",
           "if (cell > 1) writer->put(r, cell);",
           "cpu", "l2-smoke-cpu-chunks", "H12 batched sweep leaves a count of 1 unwritten", "P16 H12"),
    Mutant("sweep_batch_no_flush", "include/blz/sweep.hpp",
           "writer->flush();",
           None,
           "cpu", "l2-smoke-cpu-chunks", "H12 batched sweep applies the partitions without flushing its writers", "P16 H12"),
    # SG binding bits (SPEC v3 §5.3 H13, §4.4 V-mut).
    Mutant("sg_bits_deg3", "src/graph/index.cpp",
           "x |= std::uint64_t(view_.pout.degree(view_.in.nbr[j]) >= 2) << (j - j0);",
           "x |= std::uint64_t(view_.pout.degree(view_.in.nbr[j]) >= 3) << (j - j0);",
           "cpu", "t4-smoke", "H13 GraphIndex sets a binding bit only for a source of out-degree >= 3", "P16 H13"),
    Mutant("sg_bits_word_step", "include/blz/sg_marks.hpp",
           "for (std::uint64_t k = j; k < hi; k = (k | 63) + 1)",
           "for (std::uint64_t k = j; k < hi; k += 64)",
           "cpu", "t4-smoke", "H13 next_set_bit steps a whole word from an unaligned start, past the next word's low bits",
           "P16 H13"),
    Mutant("sg_bits_null_hi", "include/blz/sg_marks.hpp",
           "if (!bits) return j;",
           "if (!bits) return hi;",
           "cpu", "t4-smoke", "H13 next_set_bit without bits skips the whole scan instead of visiting every position",
           "P16 H13"),
    Mutant("sg_bits_skip_first", "src/codegen/cpu_emitter.cpp",
           'w.open("for (std::uint32_t " + j + " = next_set_bit(" + bits + ", " + r + ".lo, " + r + ".hi); " + j + " < " +',
           'w.open("for (std::uint32_t " + j + " = next_set_bit(" + bits + ", " + r + ".lo + 1, " + r + ".hi); " + j + " < " +',
           "cpu", "l2-smoke-cpu", "H13 bits loop starts one past the window's first position", "P16 H13"),
    Mutant("sg_bits_out_scans", "src/ir/plan.cpp",
           "if (scan.dir == Dir::in && sg->var_dir == Dir::out) {",
           "if (true) {",
           "cpu", "l2-smoke-cpu", "H13 planner gives scatter's out-list scan the in-list bits", "P16 H13"),
]


def sh(cmd, log, cwd=None, timeout=None, env=None):
    """Runs cmd, appending its output to log; returns (rc, seconds, output). rc is -9 on a timeout."""
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
        rc, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out = -9, f"{e.stdout or ''}{e.stderr or ''}\n(timed out after {timeout} s)"
    dt = time.monotonic() - t0
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"$ {' '.join(cmd)}\n{out}\n(exit {rc}, {dt:.1f} s)\n")
    return rc, dt, out


def load():
    with open("/proc/meminfo") as f:
        avail = int(re.search(r"MemAvailable:\s+(\d+)", f.read()).group(1))
    return {"loadavg": [round(x, 2) for x in os.getloadavg()], "mem_available_gb": round(avail / 2**20, 1)}


def foreign_load():
    p = subprocess.run(["ps", "--sort=-pcpu", "-eo", "pid,pcpu,rss,etime,comm"], capture_output=True, text=True)
    return p.stdout.splitlines()[:8]


def git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


class Build:
    """One scratch build directory of the worktree: configured on first use, then incremental."""

    def __init__(self, kind, jobs):
        self.kind, self.jobs = kind, jobs
        self.dir = os.path.join(WORK, kind)
        self.built = set()  # targets built since the source last changed
        self.build_seconds = 0.0

    def configure(self, log):
        if os.path.exists(os.path.join(self.dir, "CMakeCache.txt")):
            return True
        args = ["cmake", "-S", SRC, "-B", self.dir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                "-DBLZ_WITH_XGBOOST=OFF"]
        for preset in ("rel", "rel-cuda", "rel-noopt", "dev"):  # share the sources already downloaded
            deps = os.path.join(ROOT, "build", preset, "_deps")
            if all(os.path.isdir(os.path.join(deps, d + "-src")) for d in DEPS):
                args.append("-DFETCHCONTENT_FULLY_DISCONNECTED=ON")
                args += [f"-DFETCHCONTENT_SOURCE_DIR_{d.upper()}={deps}/{d}-src" for d in DEPS]
                break
        if self.kind == "cuda":
            args += ["-DBLZ_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_COMPILER={NVCC}", "-DCMAKE_CUDA_ARCHITECTURES=75"]
        return sh(args, log)[0] == 0

    def ensure(self, target, log):
        """Builds target if the source changed since it was last built; False if the build fails."""
        if target in self.built:
            return True
        if not self.configure(log):
            return False
        rc, dt, _ = sh(["cmake", "--build", self.dir, "--target", target, "-j", str(self.jobs)], log)
        self.build_seconds += dt
        if rc == 0:
            self.built.add(target)
        return rc == 0


def l3_tests(build, log):
    exe = os.path.join(build.dir, "tests", "blz_unit_tests")
    rc, _, out = sh([exe, "[l3]", "--list-tests", "--verbosity", "quiet", "--order", "decl"], log)
    return [l for l in out.splitlines() if l.startswith("L3 ")] if rc == 0 else []


def run_check(check, build, log, report):
    """Runs one rung; returns a dict with caught (bool), seconds, and on a catch what and counterexample."""
    target = "blz_unit_tests" if check.layer == "L3" else "blz"
    if not build.ensure(target, log):
        return {"error": f"build of {target} failed"}
    res = {"check": check.name, "layer": check.layer, "seconds": 0.0, "caught": False}
    if check.layer == "L3":
        exe = os.path.join(build.dir, "tests", "blz_unit_tests")
        tests = l3_tests(build, log)
        if not tests:
            return {"error": "no [l3] tests listed"}
        for name in tests:
            rc, dt, out = sh([exe, name], log, timeout=CHECK_TIMEOUT)
            res["seconds"] += dt
            # A catch is Catch2's test-failure exit (42) on a falsified property; a property that threw
            # (a backend error), a crash, a timeout or a setup error is not.
            falsified = rc == 42 and "Falsifiable after" in out and not any(
                x in out for x in ("Exception thrown with message", "Unknown object thrown", "Unknown exception"))
            if rc != 0 and not falsified:
                return {**res, "error": f"{name}: exit {rc} without a falsified property: {tail(out)}"}
            if rc != 0:
                res.update(caught=True, rc=rc, part=name, counterexample=l3_counterexample(out))
                return res
        return res
    exe = os.path.join(build.dir, "blz")
    args = [exe, *check.args] + (["--profile", os.path.join(SRC, PROFILE)] if check.profiled else [])
    if os.path.exists(report):
        os.remove(report)
    rc, dt, out = sh(args + ["--report", report, "--name", "x"], log, timeout=CHECK_TIMEOUT)
    res["seconds"] += dt
    if rc != 0:
        part = os.path.basename(PROFILE)[:-5] if check.profiled else check.args[0]
        cx = blz_counterexample(report) if rc == 2 else None
        if cx is None:  # blz exits 2 on a mismatch, with its counterexample in the report
            return {**res, "error": f"{part}: exit {rc} without a mismatch in the report: {tail(out)}"}
        res.update(caught=True, rc=rc, part=part, counterexample=cx)
    return res


def tail(out):
    return " / ".join([l for l in out.splitlines() if l.strip()][-3:])


def blz_counterexample(report):
    try:
        with open(report, encoding="utf-8") as f:
            r = json.load(f)["x"]
    except (OSError, ValueError, KeyError):
        r = {}
    if "counterexample" in r:  # fuzz-diff
        cx = r["counterexample"]
        detail = {k: cx[k] for k in ("block", "window", "path", "trigger_eid", "got", "want", "got_stop", "want_stop",
                                     "note") if k in cx}
        return {"edges": len(cx["edges"]), "graph": cx["edges"], **detail}
    if "first_violation" in r:  # index-contracts
        v = r["first_violation"]
        return {"edges": v.get("edges"), "text": v["text"]}
    return None


def l3_counterexample(out):
    m = re.search(r"Falsifiable after (\d+) tests?(?: and (\d+) shrinks?)?", out)
    g = re.search(r"\bn (\d+), m (\d+), windows", out)
    msg = re.search(r"Falsifiable after[^\n]*\n\s*\n(.*?)(?:\n\s*\n|$)", out, re.S)
    return {"edges": int(g.group(2)) if g else None,
            "tests": int(m.group(1)) if m else None, "shrinks": int(m.group(2) or 0) if m else None,
            "text": " ".join(msg.group(1).split())[:400] if msg else " / ".join(out.splitlines()[-3:])}


def apply(mutant):
    """Applies the mutant in the worktree; returns (line number, None) or (None, why not)."""
    path = os.path.join(SRC, mutant.file)
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    pinned = mutant.old.startswith(" ")
    hits = [i for i, l in enumerate(lines) if (l.startswith(mutant.old) if pinned else mutant.old in l)]
    if len(hits) != 1:
        return None, f"`old` is on {len(hits)} lines of {mutant.file}"
    i = hits[0]
    if mutant.new is None:
        del lines[i]
    else:
        lines[i] = lines[i].replace(mutant.old, mutant.new)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return i + 1, None


def revert(mutant):
    git("checkout", "--", mutant.file, cwd=SRC)


def prepare_worktree(rev):
    if os.path.isdir(SRC):
        git("checkout", "-q", "--detach", "--force", rev, cwd=SRC)
    else:
        git("worktree", "add", "-q", "--detach", SRC, rev)
    if git("status", "--porcelain", cwd=SRC):
        sys.exit(f"the worktree {SRC} is not clean")


def remove_worktree():
    if os.path.isdir(SRC):
        git("worktree", "remove", "--force", SRC)
    git("worktree", "prune")
    for kind in LADDERS:
        shutil.rmtree(os.path.join(WORK, kind), ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="mutants to run (default: all)")
    ap.add_argument("--list", action="store_true", help="print the mutants and the ladders, run nothing")
    ap.add_argument("--escape", action="store_true", help="also require each mutant to pass its `escapes`")
    ap.add_argument("--keep", action="store_true", help="keep the worktree and its builds for the next run")
    ap.add_argument("--rev", default="HEAD", help="the commit to mutate (default HEAD)")
    ap.add_argument("--jobs", type=int, default=6, help="build jobs (CUDA uses at most 4)")
    ap.add_argument("--report", default=os.path.join(WORK, "report.json"))
    a = ap.parse_args()

    by_name = {m.name: m for m in MUTANTS}
    unknown = [n for n in a.names if n not in by_name]
    if unknown:
        sys.exit(f"unknown mutants: {', '.join(unknown)}; see --list")
    selected = [by_name[n] for n in a.names] if a.names else MUTANTS
    for m in selected:  # the record must name rungs that exist
        rungs = {c.name for c in LADDERS[m.build]}
        assert m.caught_by in rungs and set(m.escapes) <= rungs, m.name
    if a.list:
        for kind, ladder in LADDERS.items():
            print(f"{kind} ladder: " + ", ".join(f"{c.name} ({c.layer})" for c in ladder))
        for m in MUTANTS:
            print(f"{m.name:20} {m.build:4} {m.caught_by:24} {m.file}: {m.what}"
                  + (f"; escapes {', '.join(m.escapes)}" if m.escapes else ""))
        return 0

    os.makedirs(LOGS, exist_ok=True)
    lock = open(os.path.join(WORK, ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another verify/mutants.py run holds build/mutants/.lock")
    rev = git("rev-parse", a.rev)
    if git("status", "--porcelain", "--untracked-files=no") and a.rev == "HEAD":
        print("note: the main tree has uncommitted changes; the mutants run on HEAD without them")
    t_run = time.monotonic()
    out = {"rev": rev, "started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "bounds": BOUND,
           "load_start": load(), "foreign_load_start": foreign_load(),
           "ladders": {k: [{"check": c.name, "layer": c.layer, "args": list(c.args), "profiled": c.profiled}
                           for c in v] for k, v in LADDERS.items()},
           "baseline": {}, "mutants": {}}
    report_tmp = os.path.join(WORK, "check.json")
    prepare_worktree(rev)
    builds = {k: Build(k, a.jobs if k == "cpu" else min(a.jobs, 4)) for k in LADDERS}
    bad = 0
    try:
        for kind, ladder in LADDERS.items():
            mine = [m for m in selected if m.build == kind]
            if not mine:
                continue
            build = builds[kind]
            # The baseline: the unmutated tree passes every rung up to the deepest recorded catch.
            depth = max(next(i for i, c in enumerate(ladder) if c.name == m.caught_by) for m in mine)
            log = os.path.join(LOGS, f"baseline-{kind}.log")
            open(log, "w").close()
            base = []
            for check in ladder[:depth + 1]:
                r = run_check(check, build, log, report_tmp)
                base.append(r)
                print(f"baseline {kind:4} {check.name:24} "
                      + (r["error"] if "error" in r else "FAIL" if r["caught"] else "pass") + f" ({r.get('seconds', 0):.1f} s)",
                      flush=True)
                if "error" in r or r["caught"]:
                    out["baseline"][kind] = base
                    raise SystemExit(f"the unmutated {kind} build fails {check.name}; see {log}")
            out["baseline"][kind] = base
            for m in mine:
                log = os.path.join(LOGS, f"{m.name}.log")
                open(log, "w").close()
                t0, b0 = time.monotonic(), build.build_seconds
                rec = {"file": m.file, "old": m.old, "new": m.new, "build": kind, "what": m.what, "origin": m.origin,
                       "expected": m.caught_by, "load_before": load()}
                line, why = apply(m)
                build.built.clear()
                if line is None:
                    rec.update(status="BAD", why=why)
                else:
                    rec["line"] = line
                    rungs = []
                    for check in ladder:
                        r = run_check(check, build, log, report_tmp)
                        rungs.append(r)
                        if "error" in r or r["caught"]:
                            break
                    rec["rungs"] = [{k: r[k] for k in ("check", "caught", "seconds", "error") if k in r} for r in rungs]
                    last = rungs[-1]
                    if "error" in last:
                        rec.update(status="BAD", why=last["error"])
                    elif not last["caught"]:
                        rec["status"] = "ESCAPED"
                    else:
                        rec.update(status="CAUGHT" if last["check"] == m.caught_by else "MOVED",
                                   caught_by=last["check"], layer=last["layer"], part=last["part"], rc=last["rc"],
                                   check_seconds=round(last["seconds"], 1), counterexample=last["counterexample"])
                    if a.escape and m.escapes and rec["status"] == "CAUGHT":
                        esc = {}
                        for name in m.escapes:
                            r = run_check(next(c for c in ladder if c.name == name), build, log, report_tmp)
                            esc[name] = {k: r[k] for k in ("caught", "seconds", "error", "part") if k in r}
                            if "error" in r or r["caught"]:
                                rec["status"] = "NOT ESCAPED"
                        rec["escapes"] = esc
                    revert(m)
                rec.update(seconds=round(time.monotonic() - t0, 1), build_seconds=round(build.build_seconds - b0, 1),
                           load_after=load())
                out["mutants"][m.name] = rec
                bad += rec["status"] != "CAUGHT"
                cx = rec.get("counterexample") or {}
                n = cx.get("edges")
                size = "" if n is None else f", {n} edge" + ("" if n == 1 else "s")
                tail = (f" by {rec['caught_by']} ({rec['layer']}, {rec['part']}{size}) in {rec['check_seconds']} s"
                        if "caught_by" in rec else f": {rec.get('why', 'no rung failed')}")
                esc = rec.get("escapes")
                if esc:
                    tail += "; escapes " + ", ".join(
                        f"{k} {'ERROR' if 'error' in v else 'FAILS' if v.get('caught') else 'passes'}" for k, v in esc.items())
                print(f"{rec['status']:11} {m.name:20}{tail} [{rec['seconds']} s with builds]", flush=True)
    finally:
        out.update(seconds=round(time.monotonic() - t_run, 1), load_end=load(),
                   finished=time.strftime("%Y-%m-%d %H:%M:%S %z"))
        out["build_seconds"] = {k: round(b.build_seconds, 1) for k, b in builds.items()}
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
            f.write("\n")
        if os.path.exists(report_tmp):
            os.remove(report_tmp)
        if not a.keep:
            remove_worktree()
    caught = sum(r["status"] == "CAUGHT" for r in out["mutants"].values())
    print(f"{caught} of {len(selected)} mutants caught where recorded ({out['seconds']:.0f} s); report {a.report}")
    return 1 if bad or caught != len(selected) else 0


if __name__ == "__main__":
    sys.exit(main())
