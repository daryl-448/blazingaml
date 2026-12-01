#pragma once
// T4 of SPEC v3 §4.1, checked in L2 (§4.3): the contracts of the index primitives
// (include/blz/primitives.hpp) on the index that GraphIndex builds, each against a naive definition
// over the edge list, for every graph of an exhaustive bound, both self-loop modes, both directions.
#include <array>
#include <cstdint>
#include <string>

#include "graph/exhaustive.hpp"
#include "graph/index.hpp"

namespace blz {

// Each contract, in the terms of x's list in one direction: the edges e with src e = x (out) or
// dst e = x (in), in eid order, without self-loops under SelfLoops::drop; an entry's neighbour is
// the other endpoint. Queries take every node x (and y), every timestamp of the graph and its
// neighbours t - 1 and t + 1 as time bounds (plus INT64_MIN, the generated code's "no lower bound",
// and kNoUpper), and every eid 0..m plus kAnyEid as the eid bound.
enum class Contract {
  list,               // off, nbr, ts, eid: x's entries are x's list
  prev_same,          // the previous entry of x's list with the same neighbour, or -1
  range,              // range(x, lo, hi, e): the entries with lo <= ts <= hi and eid <= e, contiguous
  head_range,         // head_range(x, hi, e): the same from x's first entry, no lower bound
  distinct_first,     // distinct_first(j, lo): no entry in [lo, j) has j's neighbour
  distinct_first_ts,  // distinct_first_ts(j, lo): no earlier entry with j's neighbour has ts >= lo
  pair_exists,        // pair_exists(x, y, lo, hi, e): the earliest ts of an entry with neighbour y in those bounds, or kNoTs
  pair_latest,        // pair_latest(x, y, lo, hi, e): the latest one, or kNoTs
  // Slab SCC filter (include/blz/slab_scc.hpp, SPEC v3 §5.3 H1, H14): slab_floor_div, build_slab_runs,
  // slab_edge_range, slab_run_of, and SlabSccScratch::build + V-cert on every window delta = 1..t at
  // trigger slab widths W = delta and SlabSccCache::default_width(delta): runs partition [0, m) by
  // floor(ts / W), slab_edge_range equals [k * W - delta, (k + 1) * W) exactly, labels are monotone
  // on every slab edge, and comp[u] == comp[v] iff u and v are mutually reachable in the slab graph
  // (on every non-loop slab edge).
  slab_scc,
  // SG fallback degree-2 filter primitives (include/blz/primitives.hpp, SPEC v3 §5.3 H2):
  // PCsrView::degree and TCsrView::has_two_distinct against exact distinct neighbour counts on
  // every list subrange.
  sg_deg2,
  // SG trigger marks (include/blz/sg_marks.hpp, SPEC v3 §5.3 H11): sg_mark_sweep, both tests, every
  // pair of trigger and window list directions, the windows 1..t and three trigger ranges, against
  // each trigger's window counted from the edge list; marks outside the trigger lists stay 1.
  sg_marks,
  // Parallel bucketed index builder (src/graph/index.cpp, SPEC v3 §5.5 H8): every T-CSR and P-CSR
  // array and bytes() from IndexBuild::parallel is byte-identical to IndexBuild::serial.
  parallel_build,
  // Batched row scatter (include/blz/row_scatter.hpp, SPEC v3 §5.3 H12): putting each list entry's
  // row of three eid ranges in list order, as a sweep does, leaves every row a plain store per
  // entry leaves, and the rows of no entry unchanged; each range alone (full buffers) and with 512
  // unused rows after it (part-full buffers at the last flush).
  row_scatter,
  // SG binding bits (GraphView::in_src_deg2 and next_set_bit in include/blz/sg_marks.hpp, SPEC v3
  // §5.3 H13): bit j is set iff in-list position j's source has two or more distinct out-neighbours
  // in the graph, for the serial and the parallel builder, and the bits past the in-lists are 0;
  // next_set_bit(bits, j, hi) is the first set position in [j, hi), or hi, for every [j, hi) of each
  // in-list, and j for null bits. Once per run, the same on 4-word patterns that cross words.
  sg_bits,
};
inline constexpr std::size_t kContracts = 14;
const char* contract_name(Contract c);

struct IndexContracts {
  std::uint64_t graphs = 0;
  std::array<std::uint64_t, kContracts> checks{};      // queries compared, per contract
  std::array<std::uint64_t, kContracts> violations{};  // of them, answers that differ
  std::uint64_t slab_scc_filtered = 0;  // path hit of `slab_scc`: non-loop triggers with comp[V] != comp[U]
  // The first violation of the graph with the smallest index, in the code's terms; with no graph's,
  // first_graph stays UINT64_MAX and `first` is sg_bits' word-pattern check's, if it has one.
  std::uint64_t first_graph = UINT64_MAX;
  std::string first;
};

// Graph g (canonical index `id`) in self-loop mode `mode`, both directions, `slab_scc` at the
// windows 1..windows: adds its checks and violations to `res`, and describes its first violation if res has
// none yet.
void check_index_contracts(const EdgeList& g, std::uint64_t id, SelfLoops mode, std::int32_t windows,
                           IndexContracts& res);
// Every graph of `gs` in both self-loop modes, in parallel over graphs.
IndexContracts check_index_contracts(const ExhaustiveGraphs& gs);

}  // namespace blz
