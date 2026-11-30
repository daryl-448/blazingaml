#include "graph/index.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace blz {

namespace {

// Stable sort of packed `(nbr << 32) | pos` keys by `nbr` (input is already strictly ascending in
// `pos`). Uses std::sort for small lists and 4-pass 8-bit LSD radix sort on `nbr` for large lists
// (>= 2048 entries) so mega-hubs sort in O(d).
void sort_nbr_pos(std::vector<std::uint64_t>& keys, std::vector<std::uint64_t>& tmp) {
  const std::size_t d = keys.size();
  if (d <= 1) return;
  if (d < 2048) {
    std::sort(keys.begin(), keys.end());
    return;
  }
  tmp.resize(d);
  std::uint64_t* src = keys.data();
  std::uint64_t* dst = tmp.data();
  std::uint32_t or_nbr = 0;
  for (std::size_t i = 0; i < d; ++i) or_nbr |= std::uint32_t(src[i] >> 32);
  for (int shift = 32; shift < 64; shift += 8) {
    if (((or_nbr >> (shift - 32)) & 0xffu) == 0) continue;
    std::uint32_t cnt[256] = {};
    for (std::size_t i = 0; i < d; ++i) ++cnt[(src[i] >> shift) & 0xffu];
    std::uint32_t pos = 0;
    for (int b = 0; b < 256; ++b) {
      const std::uint32_t c = cnt[b];
      cnt[b] = pos;
      pos += c;
    }
    for (std::size_t i = 0; i < d; ++i) dst[cnt[(src[i] >> shift) & 0xffu]++] = src[i];
    std::swap(src, dst);
  }
  if (src != keys.data()) std::memcpy(keys.data(), src, d * sizeof(std::uint64_t));
}

std::uint64_t fnv1a_update(std::uint64_t h, const void* data, std::size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ULL;
  return h;
}

}  // namespace

GraphIndex::GraphIndex(std::span<const std::uint32_t> src, std::span<const std::uint32_t> dst,
                       std::span<const std::int32_t> ts, std::uint64_t n, SelfLoops self_loops, IndexBuild mode) {
  const std::uint64_t m = src.size();
  if (dst.size() != m || ts.size() != m) throw std::invalid_argument("index: src/dst/ts sizes differ");
  // Positions are u32 and prev_same is i32 (SPEC §5).
  if (m >= std::uint64_t(std::numeric_limits<std::int32_t>::max()))
    throw std::invalid_argument("index: too many edges for i32 positions");
  if (n >= std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("index: too many nodes");

  const bool use_par =
      mode == IndexBuild::parallel ||
      (mode == IndexBuild::auto_select && m >= kParallelIndexEdges && !omp_in_parallel() && omp_get_max_threads() > 1);

  if (use_par) {
    bool bad_node = false, bad_ts = false;
#pragma omp parallel for schedule(static) reduction(| : bad_node, bad_ts)
    for (std::int64_t ei = 0; ei < std::int64_t(m); ++ei) {
      const std::uint64_t e = std::uint64_t(ei);
      if (src[e] >= n || dst[e] >= n) bad_node = true;
      if (e > 0 && ts[e] < ts[e - 1]) bad_ts = true;
    }
    if (bad_node) throw std::invalid_argument("index: node id >= n");
    if (bad_ts) throw std::invalid_argument("index: ts not sorted (SPEC §3.3)");
    build_dir_parallel(out_, pout_, src, dst, ts, n, self_loops);
    build_dir_parallel(in_, pin_, dst, src, ts, n, self_loops);
    built_parallel_ = true;
  } else {
    for (std::uint64_t e = 0; e < m; ++e) {
      if (src[e] >= n || dst[e] >= n) throw std::invalid_argument("index: node id >= n");
      if (e > 0 && ts[e] < ts[e - 1]) throw std::invalid_argument("index: ts not sorted (SPEC §3.3)");
    }
    build_tcsr_serial(out_, src, dst, ts, n, self_loops);
    build_tcsr_serial(in_, dst, src, ts, n, self_loops);
    build_pcsr_serial(pout_, out_, n);
    build_pcsr_serial(pin_, in_, n);
    built_parallel_ = false;
  }

  view_.m = std::uint32_t(m);
  view_.n = std::uint32_t(n);
  view_.src = src.data();
  view_.dst = dst.data();
  view_.ts = ts.data();
  auto tv = [](const TCsr& t) {
    return TCsrView{t.off.get(), t.nbr.get(), t.ts.get(), t.eid.get(), t.prev_same.get()};
  };
  auto pv = [](const PCsr& p) {
    return PCsrView{p.off.get(), p.nbr.get(), p.run.get(), p.run_ts.get(), p.run_eid.get()};
  };
  view_.out = tv(out_);
  view_.in = tv(in_);
  view_.pout = pv(pout_);
  view_.pin = pv(pin_);

  // SG binding bits (SPEC v3 §5.3 H13): bit j iff in-list position j's source has pout.degree >= 2.
  const std::uint64_t words = (in_.len + 63) / 64;
  in_src_deg2_ = std::make_unique_for_overwrite<std::uint64_t[]>(words);
#pragma omp parallel for schedule(static) if (use_par)
  for (std::int64_t k = 0; k < std::int64_t(words); ++k) {
    const std::uint64_t j0 = std::uint64_t(k) * 64, j1 = std::min(in_.len, j0 + 64);
    std::uint64_t x = 0;
    for (std::uint64_t j = j0; j < j1; ++j) x |= std::uint64_t(view_.pout.degree(view_.in.nbr[j]) >= 2) << (j - j0);
    in_src_deg2_[std::size_t(k)] = x;
  }
  view_.in_src_deg2 = in_src_deg2_.get();
}

// Counting sort of the edges by `key` (src for out-lists, dst for in-lists). Edges are visited in
// eid order, so every list is sorted by eid, hence by ts.
void GraphIndex::build_tcsr_serial(TCsr& t, std::span<const std::uint32_t> key, std::span<const std::uint32_t> nbr,
                                   std::span<const std::int32_t> ts, std::uint64_t n, SelfLoops self_loops) {
  const std::uint64_t m = key.size();
  const bool drop = self_loops == SelfLoops::drop;
  t.n = n;
  t.off = std::make_unique<std::uint32_t[]>(n + 1);
  for (std::uint64_t e = 0; e < m; ++e)
    if (!drop || key[e] != nbr[e]) ++t.off[key[e] + 1];
  std::partial_sum(t.off.get(), t.off.get() + n + 1, t.off.get());
  const std::uint64_t len = t.off[n];
  t.len = len;
  t.nbr = std::make_unique_for_overwrite<std::uint32_t[]>(std::max<std::uint64_t>(len, 1));
  t.eid = std::make_unique_for_overwrite<std::uint32_t[]>(std::max<std::uint64_t>(len, 1));
  t.ts = std::make_unique_for_overwrite<std::int32_t[]>(std::max<std::uint64_t>(len, 1));
  t.prev_same = std::make_unique_for_overwrite<std::int32_t[]>(std::max<std::uint64_t>(len, 1));
  std::vector<std::uint32_t> cursor(t.off.get(), t.off.get() + n);
  for (std::uint64_t e = 0; e < m; ++e) {
    if (drop && key[e] == nbr[e]) continue;
    const std::uint32_t j = cursor[key[e]]++;
    t.nbr[j] = nbr[e];
    t.eid[j] = std::uint32_t(e);
    t.ts[j] = ts[e];
  }
  // prev_same: the previous position in the same list with the same neighbour. `owner[y]` is the
  // list in which `last[y]` was recorded, so the n-sized arrays need no reset between lists.
  std::vector<std::uint32_t> owner(n, std::numeric_limits<std::uint32_t>::max());
  std::vector<std::int32_t> last(n, -1);
  for (std::uint32_t x = 0; x < n; ++x)
    for (std::uint32_t j = t.off[x]; j < t.off[x + 1]; ++j) {
      const std::uint32_t y = t.nbr[j];
      t.prev_same[j] = owner[y] == x ? last[y] : -1;
      owner[y] = x;
      last[y] = std::int32_t(j);
    }
}

// Per node, its T-CSR list regrouped by neighbour: the distinct neighbours sorted by id, each with
// its run of (ts, eid) in eid order. A node's runs occupy the same positions [off[x], off[x+1])
// as its T-CSR list.
void GraphIndex::build_pcsr_serial(PCsr& p, const TCsr& t, std::uint64_t n) {
  const std::uint64_t m = t.len;
  p.n = n;
  p.len = m;
  p.off = std::make_unique<std::uint32_t[]>(n + 1);
  for (std::uint32_t x = 0; x < n; ++x) {
    std::uint32_t distinct = 0;
    for (std::uint32_t j = t.off[x]; j < t.off[x + 1]; ++j) distinct += t.prev_same[j] < 0;
    p.off[x + 1] = p.off[x] + distinct;
  }
  const std::uint32_t pairs = p.off[n];
  p.pairs = pairs;
  p.nbr = std::make_unique_for_overwrite<std::uint32_t[]>(std::max<std::uint32_t>(pairs, 1));
  p.run = std::make_unique_for_overwrite<std::uint32_t[]>(std::uint64_t(pairs) + 1);
  p.run_ts = std::make_unique_for_overwrite<std::int32_t[]>(std::max<std::uint64_t>(m, 1));
  p.run_eid = std::make_unique_for_overwrite<std::uint32_t[]>(std::max<std::uint64_t>(m, 1));
  p.run[pairs] = std::uint32_t(m);
#pragma omp parallel
  {
    std::vector<std::uint32_t> pos;
#pragma omp for schedule(dynamic, 1024)
    for (std::int64_t xi = 0; xi < std::int64_t(n); ++xi) {
      const std::uint32_t x = std::uint32_t(xi);
      const std::uint32_t a = t.off[x], b = t.off[x + 1];
      pos.resize(b - a);
      std::iota(pos.begin(), pos.end(), a);
      // Stable: within a neighbour, positions (eids) stay increasing.
      std::stable_sort(pos.begin(), pos.end(), [&](std::uint32_t i, std::uint32_t j) { return t.nbr[i] < t.nbr[j]; });
      std::uint32_t pair = p.off[x];
      for (std::uint32_t k = 0; k < pos.size(); ++k) {
        const std::uint32_t j = pos[k];
        if (k == 0 || t.nbr[j] != t.nbr[pos[k - 1]]) {
          p.nbr[pair] = t.nbr[j];
          p.run[pair] = a + k;
          ++pair;
        }
        p.run_ts[a + k] = t.ts[j];
        p.run_eid[a + k] = t.eid[j];
      }
    }
  }
}

// Parallel bucketed T-CSR + fused prev_same and P-CSR builder (SPEC v3 §5.5 H8), byte-identical
// to build_tcsr_serial + build_pcsr_serial. Runs inside one OpenMP parallel region so actual_nt
// is fixed across Pass 1 (per-thread bucket counts) and Pass 2 (order-preserving scatter into a
// compact AoS edge buffer), even under nested parallelism. Pass 3 processes each node bucket in
// L2/L3 cache (heaviest buckets first), computing T-CSR, prev_same and P-CSR runs together.
void GraphIndex::build_dir_parallel(TCsr& t, PCsr& p, std::span<const std::uint32_t> key,
                                    std::span<const std::uint32_t> nbr, std::span<const std::int32_t> ts,
                                    std::uint64_t n, SelfLoops self_loops) {
  const std::uint64_t m = key.size();
  const bool drop = self_loops == SelfLoops::drop;
  t.n = n;
  p.n = n;

  // Power-of-two bucket width W so B <= 128 (fits in L1 DTLB during Pass 2 and L2 during Pass 3).
  std::uint32_t shift = 0;
  while ((n >> shift) > 128) ++shift;
  const std::uint64_t W = std::uint64_t(1) << shift;
  const std::uint32_t B = n == 0 ? 1u : std::uint32_t((n + W - 1) >> shift);

  struct RawEdge {
    std::uint32_t key, nbr, eid;
    std::int32_t ts;
  };
  struct PairEntry {
    std::uint32_t nbr, run;
  };

  int actual_nt = 1;
  std::vector<std::uint32_t> bcnt, boff, toff, bucket_order, b_pair_cnt, b_poff;
  std::vector<std::vector<PairEntry>> b_pairs(B);
  std::unique_ptr<RawEdge[]> buf;
  std::uint64_t len = 0;

  // An exception inside the region (an allocation, say) must reach the caller, not
  // std::terminate: each guarded step catches it, the later steps are skipped while every thread
  // still meets each barrier, and the first exception is rethrown once the team has joined.
  std::atomic<bool> failed{false};
  std::exception_ptr failure;
  const auto guarded = [&](auto&& step) {
    if (failed.load(std::memory_order_relaxed)) return;
    try {
      step();
    } catch (...) {
#pragma omp critical(blz_index_build_failure)
      if (!failure) failure = std::current_exception();
      failed.store(true, std::memory_order_relaxed);
    }
  };

#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
#pragma omp single
    guarded([&] {
      actual_nt = nt;
      bcnt.assign(std::size_t(nt) * B, 0);
      boff.assign(B + 1, 0);
      toff.assign(std::size_t(nt) * B, 0);
    });

    // Pass 1: count non-loop edges per (thread, node bucket) in contiguous eid slices.
    const std::uint64_t e0 = (m * std::uint64_t(tid)) / std::uint64_t(actual_nt);
    const std::uint64_t e1 = (m * std::uint64_t(tid + 1)) / std::uint64_t(actual_nt);
    guarded([&] {
      std::uint32_t* const my_cnt = bcnt.data() + std::size_t(tid) * B;
      if (drop) {
        for (std::uint64_t e = e0; e < e1; ++e)
          if (key[e] != nbr[e]) ++my_cnt[key[e] >> shift];
      } else {
        for (std::uint64_t e = e0; e < e1; ++e) ++my_cnt[key[e] >> shift];
      }
    });
#pragma omp barrier

#pragma omp single
    guarded([&] {
      std::uint32_t running = 0;
      for (std::uint32_t b = 0; b < B; ++b) {
        boff[b] = running;
        for (int th = 0; th < actual_nt; ++th) {
          toff[std::size_t(th) * B + b] = running;
          running += bcnt[std::size_t(th) * B + b];
        }
      }
      boff[B] = running;
      len = running;
      t.len = len;
      p.len = len;
      buf = std::make_unique_for_overwrite<RawEdge[]>(std::max<std::uint64_t>(len, 1));
    });

    // Pass 2: scatter edges into bucketed AoS buffer; thread-major offsets preserve exact eid order.
    guarded([&] {
      std::vector<std::uint32_t> cur(B);
      for (std::uint32_t b = 0; b < B; ++b) cur[b] = toff[std::size_t(tid) * B + b];
      if (drop) {
        for (std::uint64_t e = e0; e < e1; ++e) {
          const std::uint32_t k = key[e], y = nbr[e];
          if (k != y) buf[cur[k >> shift]++] = {k, y, std::uint32_t(e), ts[e]};
        }
      } else {
        for (std::uint64_t e = e0; e < e1; ++e) {
          const std::uint32_t k = key[e];
          buf[cur[k >> shift]++] = {k, nbr[e], std::uint32_t(e), ts[e]};
        }
      }
    });
#pragma omp barrier

#pragma omp single
    guarded([&] {
      t.off = std::make_unique_for_overwrite<std::uint32_t[]>(n + 1);
      t.nbr = std::make_unique_for_overwrite<std::uint32_t[]>(std::max<std::uint64_t>(len, 1));
      t.eid = std::make_unique_for_overwrite<std::uint32_t[]>(std::max<std::uint64_t>(len, 1));
      t.ts = std::make_unique_for_overwrite<std::int32_t[]>(std::max<std::uint64_t>(len, 1));
      t.prev_same = std::make_unique_for_overwrite<std::int32_t[]>(std::max<std::uint64_t>(len, 1));
      t.off[n] = std::uint32_t(len);

      p.off = std::make_unique_for_overwrite<std::uint32_t[]>(n + 1);
      p.run_ts = std::make_unique_for_overwrite<std::int32_t[]>(std::max<std::uint64_t>(len, 1));
      p.run_eid = std::make_unique_for_overwrite<std::uint32_t[]>(std::max<std::uint64_t>(len, 1));

      bucket_order.resize(B);
      std::iota(bucket_order.begin(), bucket_order.end(), 0u);
      std::sort(bucket_order.begin(), bucket_order.end(), [&](std::uint32_t a, std::uint32_t b) {
        return (boff[a + 1] - boff[a]) > (boff[b + 1] - boff[b]);
      });
      b_pair_cnt.assign(B, 0);
    });

    // Pass 3: per bucket (heaviest first), L2-hot counting sort into T-CSR + fused prev_same & P-CSR.
    std::vector<std::uint32_t> cnt, bcur;
    std::vector<std::uint64_t> keys, tmp;
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t bi = 0; bi < std::int64_t(B); ++bi) guarded([&] {
      const std::uint32_t b = bucket_order[std::size_t(bi)];
      const std::uint64_t x_lo64 = std::uint64_t(b) << shift;
      const std::uint64_t x_hi64 = std::min<std::uint64_t>(n, x_lo64 + W);
      const std::uint32_t x_lo = std::uint32_t(x_lo64);
      const std::uint32_t wn = std::uint32_t(x_hi64 - x_lo64);
      const std::uint32_t e_a = boff[b], e_b = boff[b + 1];
      cnt.assign(wn, 0);
      for (std::uint32_t i = e_a; i < e_b; ++i) ++cnt[buf[i].key - x_lo];
      bcur.resize(wn);
      std::uint32_t off_run = e_a;
      for (std::uint32_t lx = 0; lx < wn; ++lx) {
        t.off[x_lo + lx] = off_run;
        bcur[lx] = off_run;
        off_run += cnt[lx];
      }
      for (std::uint32_t i = e_a; i < e_b; ++i) {
        const RawEdge& re = buf[i];
        const std::uint32_t j = bcur[re.key - x_lo]++;
        t.nbr[j] = re.nbr;
        t.eid[j] = re.eid;
        t.ts[j] = re.ts;
      }
      auto& bp = b_pairs[b];
      bp.clear();
      bp.reserve(std::min<std::uint32_t>(e_b - e_a, std::max<std::uint32_t>(wn, 64u)));
      for (std::uint32_t lx = 0; lx < wn; ++lx) {
        const std::uint32_t x = x_lo + lx;
        const std::uint32_t a = t.off[x];
        const std::uint32_t end = (lx + 1 < wn) ? t.off[x + 1] : e_b;
        const std::uint32_t d = end - a;
        p.off[x] = std::uint32_t(bp.size());  // bucket-local offset; Pass 4 adds bucket base
        if (d == 0) continue;
        if (d == 1) {
          t.prev_same[a] = -1;
          p.run_ts[a] = t.ts[a];
          p.run_eid[a] = t.eid[a];
          bp.push_back({t.nbr[a], a});
          continue;
        }
        keys.resize(d);
        for (std::uint32_t k = 0; k < d; ++k)
          keys[k] = (std::uint64_t(t.nbr[a + k]) << 32) | std::uint64_t(a + k);
        sort_nbr_pos(keys, tmp);
        std::uint32_t prev_y = 0, prev_j = 0;
        for (std::uint32_t k = 0; k < d; ++k) {
          const std::uint32_t y = std::uint32_t(keys[k] >> 32);
          const std::uint32_t j = std::uint32_t(keys[k]);
          if (k == 0 || y != prev_y) {
            t.prev_same[j] = -1;
            bp.push_back({y, a + k});
          } else {
            t.prev_same[j] = std::int32_t(prev_j);
          }
          prev_y = y;
          prev_j = j;
          p.run_ts[a + k] = t.ts[j];
          p.run_eid[a + k] = t.eid[j];
        }
      }
      b_pair_cnt[b] = std::uint32_t(bp.size());
    });

#pragma omp single
    guarded([&] {
      buf.reset();  // free temporary edge buffer before allocating P-CSR pair arrays
      b_poff.assign(B + 1, 0);
      for (std::uint32_t b = 0; b < B; ++b) b_poff[b + 1] = b_poff[b] + b_pair_cnt[b];
      const std::uint32_t pairs = b_poff[B];
      p.pairs = pairs;
      p.nbr = std::make_unique_for_overwrite<std::uint32_t[]>(std::max<std::uint32_t>(pairs, 1));
      p.run = std::make_unique_for_overwrite<std::uint32_t[]>(std::uint64_t(pairs) + 1);
      p.off[n] = pairs;
      p.run[pairs] = std::uint32_t(len);
    });

    // Pass 4: finalize global p.off and copy each bucket's distinct pairs into p.nbr / p.run.
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t bi = 0; bi < std::int64_t(B); ++bi) guarded([&] {
      const std::uint32_t b = std::uint32_t(bi);
      const std::uint32_t base = b_poff[b];
      const std::uint64_t x_lo64 = std::uint64_t(b) << shift;
      const std::uint64_t x_hi64 = std::min<std::uint64_t>(n, x_lo64 + W);
      for (std::uint64_t x = x_lo64; x < x_hi64; ++x) p.off[x] += base;
      const auto& bp = b_pairs[b];
      for (std::size_t i = 0; i < bp.size(); ++i) {
        p.nbr[base + i] = bp[i].nbr;
        p.run[base + i] = bp[i].run;
      }
    });
  }
  if (failure) std::rethrow_exception(failure);
}

bool GraphIndex::arrays_equal(const GraphIndex& o) const {
  if (view_.n != o.view_.n || view_.m != o.view_.m) return false;
  auto eq_t = [](const TCsr& a, const TCsr& b) {
    if (a.n != b.n || a.len != b.len) return false;
    if (std::memcmp(a.off.get(), b.off.get(), (a.n + 1) * sizeof(std::uint32_t)) != 0) return false;
    if (a.len == 0) return true;
    return std::memcmp(a.nbr.get(), b.nbr.get(), a.len * sizeof(std::uint32_t)) == 0 &&
           std::memcmp(a.eid.get(), b.eid.get(), a.len * sizeof(std::uint32_t)) == 0 &&
           std::memcmp(a.ts.get(), b.ts.get(), a.len * sizeof(std::int32_t)) == 0 &&
           std::memcmp(a.prev_same.get(), b.prev_same.get(), a.len * sizeof(std::int32_t)) == 0;
  };
  auto eq_p = [](const PCsr& a, const PCsr& b) {
    if (a.n != b.n || a.pairs != b.pairs || a.len != b.len) return false;
    if (std::memcmp(a.off.get(), b.off.get(), (a.n + 1) * sizeof(std::uint32_t)) != 0) return false;
    if (a.pairs > 0 && std::memcmp(a.nbr.get(), b.nbr.get(), a.pairs * sizeof(std::uint32_t)) != 0) return false;
    if (std::memcmp(a.run.get(), b.run.get(), (a.pairs + 1) * sizeof(std::uint32_t)) != 0) return false;
    if (a.len == 0) return true;
    return std::memcmp(a.run_ts.get(), b.run_ts.get(), a.len * sizeof(std::int32_t)) == 0 &&
           std::memcmp(a.run_eid.get(), b.run_eid.get(), a.len * sizeof(std::uint32_t)) == 0;
  };
  return eq_t(out_, o.out_) && eq_t(in_, o.in_) && eq_p(pout_, o.pout_) && eq_p(pin_, o.pin_);
}

std::uint64_t GraphIndex::arrays_fnv1a() const {
  std::uint64_t h = 14695981039346656037ULL;
  h = fnv1a_update(h, &view_.n, sizeof(view_.n));
  h = fnv1a_update(h, &view_.m, sizeof(view_.m));
  for (const TCsr* t : {&out_, &in_}) {
    h = fnv1a_update(h, t->off.get(), (t->n + 1) * sizeof(std::uint32_t));
    if (t->len > 0) {
      h = fnv1a_update(h, t->nbr.get(), t->len * sizeof(std::uint32_t));
      h = fnv1a_update(h, t->eid.get(), t->len * sizeof(std::uint32_t));
      h = fnv1a_update(h, t->ts.get(), t->len * sizeof(std::int32_t));
      h = fnv1a_update(h, t->prev_same.get(), t->len * sizeof(std::int32_t));
    }
  }
  for (const PCsr* p : {&pout_, &pin_}) {
    h = fnv1a_update(h, p->off.get(), (p->n + 1) * sizeof(std::uint32_t));
    if (p->pairs > 0) h = fnv1a_update(h, p->nbr.get(), p->pairs * sizeof(std::uint32_t));
    h = fnv1a_update(h, p->run.get(), (p->pairs + 1) * sizeof(std::uint32_t));
    if (p->len > 0) {
      h = fnv1a_update(h, p->run_ts.get(), p->len * sizeof(std::int32_t));
      h = fnv1a_update(h, p->run_eid.get(), p->len * sizeof(std::uint32_t));
    }
  }
  return h;
}

std::uint64_t GraphIndex::bytes() const {
  std::uint64_t b = 0;
  for (const TCsr* t : {&out_, &in_})
    b += (t->n + 1) * sizeof(std::uint32_t) + t->len * (sizeof(std::uint32_t) * 2 + sizeof(std::int32_t) * 2);
  for (const PCsr* p : {&pout_, &pin_})
    b += (p->n + 1) * sizeof(std::uint32_t) + p->pairs * sizeof(std::uint32_t) + (p->pairs + 1) * sizeof(std::uint32_t) +
         p->len * (sizeof(std::uint32_t) + sizeof(std::int32_t));
  return b + (in_.len + 63) / 64 * sizeof(std::uint64_t);
}

}  // namespace blz
