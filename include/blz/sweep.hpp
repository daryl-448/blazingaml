#pragma once
// The CPU sweep driver (SPEC v2 §7.1, D-29; SPEC v3 §5.3 H3), host only. The generated OpenMP
// driver of a pattern planned as a sweep (a fan or degree count over the trigger's own list) calls
// sweep_count.
//
// For node x, the entries of x's list in the count's direction are exactly the triggers whose
// src (out-lists) or dst (in-lists) is x, and their windows are positions [lo_j, hi_j) of that
// same list, with both ends non-decreasing in j:
//   - hi_j = j + 1 under stream visibility (eid <= e: the list is in eid order), or the first
//     position with ts > t_j under timestamp visibility;
//   - lo_j = the first position with ts >= lower(t_j), as range() finds it, capped at hi_j.
// So one forward pass keeps the window's count as entries enter and leave: an edge count (or
// hi - lo directly when TrivialKeep holds, H3 range-rank), or for a distinct count, per-neighbour
// counts in a per-thread dense array plus a distinct counter. Under timestamp visibility, every
// entry j' in [j, hi) has ts == t_j and shares the same window [lo, hi) and count (H3 tie-skip).
// Emit receives (x, l.nbr[j], t, count, sink) directly from the sequential list arrays without
// random reads of g.src[e], g.dst[e] or g.ts[e]. When BlockOut::zeroed holds for a contiguous
// single-column count block, RowSink writes row[0] directly without a read-modify-write. The dense
// array is cleared by walking the last window, so a list costs O(length).
#include <algorithm>
#include <cstdint>
#include <vector>

#include "blz/primitives.hpp"
#include "blz/registry.hpp"

namespace blz {

// Lists of at least kHeavySweepLen entries are scheduled first (longest first, one per dynamic
// task) so mega-hubs never trail the parallel region; shorter lists follow in node order with no
// O(n) order vector or O(longest) bucket array.
inline constexpr std::uint32_t kHeavySweepLen = 4096;
inline constexpr int kLightSweepChunk = 64;

// The nodes with a non-empty list in l, longest first, ties in node order (a stable counting
// sort on the length). Kept for tests and callers that need a full length order.
inline std::vector<std::uint32_t> sweep_order(const TCsrView& l, std::uint32_t n) {
  std::uint32_t longest = 0;
  for (std::uint32_t x = 0; x < n; ++x) longest = std::max(longest, l.off[x + 1] - l.off[x]);
  std::vector<std::uint32_t> start(std::size_t(longest) + 1, 0);  // bucket longest - len
  for (std::uint32_t x = 0; x < n; ++x)
    if (const std::uint32_t len = l.off[x + 1] - l.off[x]) ++start[longest - len + 1];
  for (std::size_t i = 1; i < start.size(); ++i) start[i] += start[i - 1];
  std::vector<std::uint32_t> order(start.back());
  for (std::uint32_t x = 0; x < n; ++x)
    if (const std::uint32_t len = l.off[x + 1] - l.off[x]) order[start[longest - len]++] = x;
  return order;
}

// The sweep over list direction l of g, under stream or timestamp visibility. lower(t) is the
// window's inclusive lower bound for a trigger at time t, keep(x, y) whether entry y of x's list
// enters the count (the element filters), and emit(x, nbr, t, count, sink) runs trigger e's
// filters and emit. Distinct: count distinct neighbours, else entries. TrivialKeep: keep(x, y) is
// identically true, so !Distinct uses the range-rank count hi - lo directly. Uses the current
// OpenMP thread count; returns the emits lost to saturation.
template <bool Distinct, bool TrivialKeep = false, class Lower, class Keep, class Emit>
std::uint64_t sweep_count(const GraphView& g, const TCsrView& l, bool ts_visibility, const BlockOut& out,
                          Lower lower, Keep keep, Emit emit, SweepStats* stats = nullptr) {
  std::vector<std::uint32_t> heavy;
  for (std::uint32_t x = 0; x < g.n; ++x)
    if (l.off[x + 1] - l.off[x] >= kHeavySweepLen) heavy.push_back(x);
  std::sort(heavy.begin(), heavy.end(), [&](std::uint32_t a, std::uint32_t b) {
    const std::uint32_t la = l.off[a + 1] - l.off[a], lb = l.off[b + 1] - l.off[b];
    return la != lb ? la > lb : a < b;
  });
  const std::int64_t heavy_n = std::int64_t(heavy.size());
  std::uint64_t saturated = 0, direct_writes = 0, tie_skipped = 0, range_rank_rows = 0;

  const auto run_all = [&](auto direct_tag) {
    constexpr bool kDirect = decltype(direct_tag)::value;
    std::uint32_t* const data = out.data;
    const std::uint64_t first = out.first, last = out.last;
    [[maybe_unused]] const bool all_selected = kDirect && first == 0 && last == g.m;
#pragma omp parallel reduction(+ : saturated, direct_writes, tie_skipped, range_rank_rows)
    {
      std::vector<std::uint32_t> seen(Distinct ? g.n : 0);  // per-neighbour counts in the window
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
          for (; hi < b && (ts_visibility ? std::int64_t(l.ts[hi]) <= t : hi <= j); ++hi) {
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
          const std::uint32_t j_end = ts_visibility ? hi : j + 1;
          tie_skipped += std::uint64_t(j_end - j - 1);
          if constexpr (kDirect) {
            if (all_selected) {
              for (; j < j_end; ++j) {
                RowSink sink{data + l.eid[j], nullptr, 1, true, 0, 0, false, true};
                emit(x, l.nbr[j], t, count, sink);
                saturated += sink.saturated;
              }
            } else {
              for (; j < j_end; ++j) {
                const std::uint32_t e = l.eid[j];
                if (e < first || e >= last) continue;
                RowSink sink{data + (e - first), nullptr, 1, true, 0, 0, false, true};
                emit(x, l.nbr[j], t, count, sink);
                saturated += sink.saturated;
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
#pragma omp for schedule(dynamic, kLightSweepChunk)
      for (std::int64_t xi = 0; xi < std::int64_t(g.n); ++xi) {
        const std::uint32_t x = std::uint32_t(xi);
        const std::uint32_t len = l.off[x + 1] - l.off[x];
        if (len > 0 && len < kHeavySweepLen) run_node(x);
      }
    }
  };

  if (out.zeroed && out.count && !out.rows && out.nbins == 1) run_all(std::true_type{});
  else run_all(std::false_type{});

  if (stats) {
    stats->direct_writes += direct_writes;
    stats->tie_skipped += tie_skipped;
    stats->range_rank_rows += range_rank_rows;
  }
  return saturated;
}

}  // namespace blz
