#pragma once
// The CPU sweep driver (SPEC v2 §7.1, D-29; SPEC v3 §5.3 H3), host only. The generated OpenMP
// driver of a pattern planned as a sweep (a fan or degree count over the trigger's own list) calls
// sweep_count.
//
// For node x, the entries of x's list in the count's direction are exactly the triggers whose
// src (out-lists) or dst (in-lists) is x, and their windows are positions [lo_j, hi_j) of that
// same list, with both ends non-decreasing in j:
//   - hi_j = the first position with ts > t_j (timestamp visibility, SPEC v3 R3);
//   - lo_j = the first position with ts >= lower(t_j), as range() finds it, capped at hi_j.
// So one forward pass keeps the window's count as entries enter and leave: an edge count (or
// hi - lo directly when TrivialKeep holds, H3 range-rank), or for a distinct count, per-neighbour
// counts in a per-thread dense array plus a distinct counter. Every entry j' in [j, hi) has
// ts == t_j and shares the same window [lo, hi) and count (H3 tie-skip).
// Emit receives (x, l.nbr[j], t, count, sink) directly from the sequential list arrays without
// random reads of g.src[e], g.dst[e] or g.ts[e]. When BlockOut::zeroed holds for a contiguous
// single-column count block, RowSink writes row[0] directly without a read-modify-write, and when
// BlockOut::batch also holds, the rows go through RowScatter (H12) instead of one store each. The
// dense array is cleared by walking the last window, so a list costs O(length).
#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include "blz/primitives.hpp"
#include "blz/registry.hpp"
#include "blz/row_scatter.hpp"

namespace blz {

// Lists of at least kHeavySweepLen entries are scheduled first (longest first, one per dynamic
// task) so mega-hubs never trail the parallel region; shorter lists follow in node order with no
// O(n) order vector or O(longest) bucket array.
inline constexpr std::uint32_t kHeavySweepLen = 4096;
inline constexpr int kLightSweepChunk = 64;

// The sweep over list direction l of g, under timestamp visibility. lower(t) is the
// window's inclusive lower bound for a trigger at time t, keep(x, y) whether entry y of x's list
// enters the count (the element filters), and emit(x, nbr, t, count, sink) runs trigger e's
// filters and emit. Distinct: count distinct neighbours, else entries. TrivialKeep: keep(x, y) is
// identically true, so !Distinct uses the range-rank count hi - lo directly. Uses the current
// OpenMP thread count; returns the emits lost to saturation.
template <bool Distinct, bool TrivialKeep = false, class Lower, class Keep, class Emit>
std::uint64_t sweep_count(const GraphView& g, const TCsrView& l, const BlockOut& out, Lower lower, Keep keep,
                          Emit emit, SweepStats* stats = nullptr) {
  std::vector<std::uint32_t> heavy;
  for (std::uint32_t x = 0; x < g.n; ++x)
    if (l.off[x + 1] - l.off[x] >= kHeavySweepLen) heavy.push_back(x);
  std::sort(heavy.begin(), heavy.end(), [&](std::uint32_t a, std::uint32_t b) {
    const std::uint32_t la = l.off[a + 1] - l.off[a], lb = l.off[b + 1] - l.off[b];
    return la != lb ? la > lb : a < b;
  });
  const std::int64_t heavy_n = std::int64_t(heavy.size());
  std::uint64_t saturated = 0, direct_writes = 0, tie_skipped = 0, range_rank_rows = 0;
  const bool direct = out.zeroed && out.count && !out.rows && out.nbins == 1;
  std::optional<RowScatter> scatter;  // H12: the direct stores of a batched block
  if (direct && out.batch) scatter.emplace(out.data, out.last - out.first);

  const auto run_all = [&](auto direct_tag, auto batch_tag) {
    constexpr bool kDirect = decltype(direct_tag)::value;
    constexpr bool kBatch = decltype(batch_tag)::value;
    static_assert(kDirect || !kBatch);
    std::uint32_t* const data = out.data;
    const std::uint64_t first = out.first, last = out.last;
    [[maybe_unused]] const bool all_selected = kDirect && first == 0 && last == g.m;
#pragma omp parallel reduction(+ : saturated, direct_writes, tie_skipped, range_rank_rows)
    {
      std::vector<std::uint32_t> seen(Distinct ? g.n : 0);  // per-neighbour counts in the window
      std::optional<RowScatter::Writer> writer;
      if constexpr (kBatch) writer.emplace(*scatter);
      // Trigger e's row, at offset r = e - first of the selected range: emit into it, directly or
      // (kBatch) through a cell that this thread's writer puts unless it stayed 0, as the row is.
      [[maybe_unused]] const auto store = [&](std::uint32_t r, std::uint32_t x, std::uint32_t nbr, std::int64_t t,
                                              std::int64_t count) {
        if constexpr (kBatch) {
          std::uint32_t cell = 0;
          RowSink sink{&cell, nullptr, 1, true, 0, 0, false, true};
          emit(x, nbr, t, count, sink);
          saturated += sink.saturated;
          if (cell != 0) writer->put(r, cell);
        } else {
          RowSink sink{data + r, nullptr, 1, true, 0, 0, false, true};
          emit(x, nbr, t, count, sink);
          saturated += sink.saturated;
        }
      };
      const auto run_node = [&](std::uint32_t x) {
        const std::uint32_t a = l.off[x], b = l.off[x + 1];
        std::uint32_t lo = a, hi = a;  // the window [lo, hi); its entries are in the state
        std::int64_t count = 0;
        if constexpr (kDirect) {
          if (all_selected) {
            direct_writes += std::uint64_t(b - a);
            if constexpr (!Distinct && TrivialKeep) range_rank_rows += std::uint64_t(b - a);
          }
        }
        for (std::uint32_t j = a; j < b;) {
          const std::int64_t t = l.ts[j];
          for (; hi < b && std::int64_t(l.ts[hi]) <= t; ++hi) {
            if constexpr (Distinct || !TrivialKeep) {
              if (keep(x, l.nbr[hi])) {
                if constexpr (Distinct) count += seen[l.nbr[hi]]++ == 0;
                else ++count;
              }
            }
          }
          const std::int64_t lo_ts = lower(t);
          for (; lo < hi && std::int64_t(l.ts[lo]) < lo_ts; ++lo) {
            if constexpr (Distinct || !TrivialKeep) {
              if (keep(x, l.nbr[lo])) {
                if constexpr (Distinct) count -= --seen[l.nbr[lo]] == 0;
                else --count;
              }
            }
          }
          if constexpr (!Distinct && TrivialKeep) count = std::int64_t(hi - lo);
          const std::uint32_t j_end = hi;
          tie_skipped += std::uint64_t(j_end - j - 1);
          if constexpr (kDirect) {
            if (all_selected) {
              for (; j < j_end; ++j) store(l.eid[j], x, l.nbr[j], t, count);
            } else {
              for (; j < j_end; ++j) {
                const std::uint32_t e = l.eid[j];
                if (e < first || e >= last) continue;
                store(std::uint32_t(e - first), x, l.nbr[j], t, count);
                ++direct_writes;
                if constexpr (!Distinct && TrivialKeep) ++range_rank_rows;
              }
            }
          } else {
            for (; j < j_end; ++j) {
              const std::uint32_t e = l.eid[j];
              if (!out.selects(e)) continue;
              RowSink sink = out.sink(e);
              emit(x, l.nbr[j], t, count, sink);
              saturated += sink.saturated;
              if constexpr (!Distinct && TrivialKeep) ++range_rank_rows;
            }
          }
        }
        if constexpr (Distinct)
          for (std::uint32_t k = lo; k < hi; ++k) seen[l.nbr[k]] = 0;
      };
#pragma omp for schedule(dynamic, 1) nowait
      for (std::int64_t i = 0; i < heavy_n; ++i) run_node(heavy[std::size_t(i)]);
#pragma omp for schedule(dynamic, kLightSweepChunk) nowait
      for (std::int64_t xi = 0; xi < std::int64_t(g.n); ++xi) {
        const std::uint32_t x = std::uint32_t(xi);
        const std::uint32_t len = l.off[x + 1] - l.off[x];
        if (len > 0 && len < kHeavySweepLen) run_node(x);
      }
      if constexpr (kBatch) {
        writer->flush();
#pragma omp barrier
#pragma omp for schedule(dynamic, 1)
        for (std::int64_t p = 0; p < std::int64_t(scatter->parts()); ++p) scatter->apply(std::uint32_t(p));
      }
    }
  };

  if (scatter) run_all(std::true_type{}, std::true_type{});
  else if (direct) run_all(std::true_type{}, std::false_type{});
  else run_all(std::false_type{}, std::false_type{});
  if (scatter && !scatter->ok())
    throw std::logic_error("sweep_count: a RowScatter partition overflowed (a list holds a trigger twice)");

  if (stats) {
    stats->direct_writes += direct_writes;
    stats->tie_skipped += tie_skipped;
    stats->range_rank_rows += range_rank_rows;
    if (scatter) stats->batched_rows += direct_writes;
  }
  return saturated;
}

}  // namespace blz
