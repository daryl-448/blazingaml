#pragma once
// SG trigger marks (SPEC v3 §5.3 H11), host only. The generated <pattern>_sg_marks of a clean SG
// pattern planned with sg_marks calls sg_mark_sweep once per trigger-level test of its sg_filter
// driver: the binding scan's window is non-empty, and the fixed intersection endpoint's window
// holds two distinct neighbours. The driver skips a trigger whose mark is 0; it would emit nothing.
//
// For node x, the entries of x's list `trig` are the triggers whose src (out-lists) or dst
// (in-lists) is x, in ts order. Each one's window in x's list `win` (the same list or x's other
// one) is the positions [lo, hi) of `win`, both ends non-decreasing over trig's entries:
//   - hi = the first position with ts > t (timestamp visibility, SPEC v3 R3);
//   - lo = the first position with ts >= lower(t), as range() finds it, capped at hi.
// So one forward pass per node gives every trigger's window, as sweep_count's does (sweep.hpp).
// The window holds two distinct neighbours iff d >= lo, for d the last position below hi - 1 whose
// neighbour differs from position hi - 1's (or -1): d moves to hi - 1 when the entering neighbour
// differs from the last one, and stays put when it repeats it.
//
// SG binding bits (SPEC v3 §5.3 H13). The sg_filter driver's binding scan of X.in rejects a source S
// with pout.degree(S) < 2 before any window test. GraphIndex keeps that test per in-list position
// (GraphView::in_src_deg2), and the scan of a pattern planned with sg_bits visits only the set
// positions, with next_set_bit, so it never loads the entries it would reject.
#include <bit>
#include <cstdint>

#include "blz/primitives.hpp"

namespace blz {

// The first position in [j, hi) whose bit is set in `bits`, or hi; j itself when `bits` is null, so
// a scan without bits visits every position.
inline std::uint32_t next_set_bit(const std::uint64_t* bits, std::uint32_t j, std::uint32_t hi) {
  if (!bits) return j;
  for (std::uint64_t k = j; k < hi; k = (k | 63) + 1)  // 64-bit, so the word step never wraps
    if (const std::uint64_t x = bits[k >> 6] >> (k & 63)) {
      const std::uint64_t s = k + std::uint64_t(std::countr_zero(x));
      return s < hi ? std::uint32_t(s) : hi;
    }
  return hi;
}

inline constexpr int kSgMarkChunk = 64;

// marks[e - first] = 0 when the test fails (TwoDistinct: the window holds two distinct neighbours;
// else: it is non-empty), for every trigger e in [first, last) with an entry in `trig`; the other
// marks stay as they are. An eid has one entry in the out-lists and one in the in-lists, so a pass
// writes each mark at most once, from one thread. Only stores, no loads, reach `marks`: a pass
// costs no read of a random byte. lower(t) is the window's inclusive lower bound for a trigger at
// time t, non-decreasing in t.
template <bool TwoDistinct, class Lower>
void sg_mark_sweep(const GraphView& g, const TCsrView& trig, const TCsrView& win, Lower lower, std::uint32_t first,
                   std::uint32_t last, std::uint8_t* marks) {
#pragma omp parallel for schedule(dynamic, kSgMarkChunk)
  for (std::int64_t xi = 0; xi < std::int64_t(g.n); ++xi) {
    const std::uint32_t x = std::uint32_t(xi);
    const std::uint32_t a = trig.off[x], b = trig.off[x + 1];
    const std::uint32_t wa = win.off[x], wb = win.off[x + 1];
    std::uint32_t lo = wa, hi = wa;
    std::int64_t d = -1;
    for (std::uint32_t j = a; j < b; ++j) {
      const std::int64_t t = trig.ts[j];
      for (; hi < wb && std::int64_t(win.ts[hi]) <= t; ++hi)
        if constexpr (TwoDistinct)
          if (hi > wa && win.nbr[hi - 1] != win.nbr[hi]) d = hi - 1;
      const std::int64_t lts = lower(t);
      while (lo < hi && std::int64_t(win.ts[lo]) < lts) ++lo;
      const bool pass = TwoDistinct ? d >= std::int64_t(lo) : lo < hi;
      const std::uint32_t r = trig.eid[j] - first;  // wraps past last - first below first
      if (!pass && r < last - first) marks[r] = 0;
    }
  }
}

}  // namespace blz
