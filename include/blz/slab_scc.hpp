#pragma once
// Slab SCC filter for clean cycle patterns (SPEC v3 §5.3 H1, §4.4): host-only structure that the
// generated <pattern>_cpu driver (in <stem>_cpu.cpp) uses on CPU.
//
// Cut time into trigger slabs of width W (SlabSccCache::default_width: 2 * delta, delta = p.span)
// using int64 floor division: slab(t) = floor(t / W). For a trigger e = (u -> v) at time t in slab
// k = slab(t), every edge in the clean window (t - delta, t] and the trigger edge itself have
// timestamp in [k * W - delta, (k + 1) * W). Because the edge stream is sorted by ts, those edges
// form a single contiguous eid range [e_lo, e_hi) in the stream. At W = delta this is
// [(k - 1) * delta, (k + 1) * delta), slabs k - 1 and k.
//
// For each slab graph G_k = [e_lo, e_hi), we compute SCC labels `comp[0..n-1]` in reverse
// topological order via core-compacted iterative Tarjan SCC (nodes with out-degree 0 get 0; nodes
// with in-degree 0 get UINT32_MAX; nodes with both in- and out-edges but no core-to-core edges get
// 1; core SCCs get 2..num_sccs+1). Every built slab is certified on every slab edge (V-cert):
// comp[dst] <= comp[src]. Under monotone labels, every vertex on any closed walk in G_k has the
// same label, so comp[u] != comp[v] skips the trigger and comp[c] != comp[u] skips binding c.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>

#include "blz/primitives.hpp"

namespace blz {

// Floor division floor(t / w) for w > 0, exact for negative t (C++ `/` truncates toward zero).
inline std::int64_t slab_floor_div(std::int64_t t, std::int64_t w) {
  const std::int64_t q = t / w;
  const std::int64_t r = t % w;
  return r < 0 ? q - 1 : q;
}

// Maximal contiguous eid run [begin, end) of edges sharing slab id = slab_floor_div(ts[e], width).
struct SlabRun {
  std::int64_t id = 0;
  std::uint32_t begin = 0, end = 0;
};

// V-cert failure (SPEC v3 §4.4): a slab edge violates comp[dst] <= comp[src]. Aborts the run.
struct SlabCertError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Path-hit and timing counters for the slab SCC filter (SPEC v3 §4.4 item 6).
struct SlabSccStats {
  std::uint64_t triggers_filtered = 0;
  std::uint64_t bindings_filtered = 0;
  std::uint64_t slabs_built = 0;
  double build_seconds = 0;
};

// Partition [0, g.m) into non-empty slab runs of width `width` in O(S log m) via binary search over
// sorted g.ts.
inline std::vector<SlabRun> build_slab_runs(const GraphView& g, std::int64_t width) {
  std::vector<SlabRun> runs;
  if (g.m == 0 || width <= 0) return runs;
  std::uint32_t pos = 0;
  while (pos < g.m) {
    const std::int64_t t0 = std::int64_t(g.ts[pos]);
    const std::int64_t k = slab_floor_div(t0, width);
    std::uint32_t nxt = g.m;
    // Upper timestamp boundary of slab k is (k + 1) * width. Avoid int64 overflow for huge widths.
    const std::int64_t t_last = std::int64_t(g.ts[g.m - 1]);
    if (slab_floor_div(t_last, width) > k) {
      const std::int64_t hi_ts = (k + 1) * width;
      std::uint32_t a = pos + 1, b = g.m;
      while (a < b) {
        const std::uint32_t mid = a + (b - a) / 2;
        if (std::int64_t(g.ts[mid]) < hi_ts) a = mid + 1;
        else b = mid;
      }
      nxt = a;
    }
    runs.push_back({k, pos, nxt});
    pos = nxt;
  }
  return runs;
}

// Contiguous eid range [e_lo, e_hi) of slab graph G_k = { e' : ts[e'] in [k * width - span, (k + 1) * width) }
// for run r of build_slab_runs(g, width), k = runs[r].id: e_lo is the first eid with ts >= k * width - span.
inline std::pair<std::uint32_t, std::uint32_t> slab_edge_range(const GraphView& g, const std::vector<SlabRun>& runs,
                                                               std::size_t r, std::int64_t width, std::int64_t span) {
  const std::uint32_t e_hi = runs[r].end;
  // k * width is 0 or -width when width > |ts| for a ts of run r, else at most 2^32 in size, so it
  // fits; the halo start saturates (precondition: span > 0).
  constexpr std::int64_t kMin = std::numeric_limits<std::int64_t>::min();
  const std::int64_t k_ts = runs[r].id * width;
  const std::int64_t lo_ts = k_ts < kMin + span ? kMin : k_ts - span;
  std::uint32_t a = 0, b = runs[r].begin;
  while (a < b) {
    const std::uint32_t mid = a + (b - a) / 2;
    if (std::int64_t(g.ts[mid]) < lo_ts) a = mid + 1;
    else b = mid;
  }
  return {a, e_hi};
}

// Index of the SlabRun in [lo, hi) containing eid `e` (precondition: e in [runs[lo].begin, runs[hi-1].end)).
inline std::size_t slab_run_of_range(const std::vector<SlabRun>& runs, std::size_t lo, std::size_t hi,
                                     std::uint32_t e) {
  std::size_t a = lo, b = hi;
  while (a < b) {
    const std::size_t mid = a + (b - a) / 2;
    if (runs[mid].end <= e) a = mid + 1;
    else b = mid;
  }
  return a;
}

// Index of the SlabRun containing eid `e` (precondition: e < g.m and runs covers [0, g.m)).
inline std::size_t slab_run_of(const std::vector<SlabRun>& runs, std::uint32_t e) {
  return slab_run_of_range(runs, 0, runs.size(), e);
}

// V-cert (SPEC v3 §4.4): verify comp[dst] <= comp[src] on every edge e in [e_lo, e_hi).
// Throws SlabCertError on any violation, aborting the run before rows are delivered.
inline void verify_slab_scc_cert(const GraphView& g, std::uint32_t e_lo, std::uint32_t e_hi,
                                 std::span<const std::uint32_t> comp, std::int64_t slab_id) {
  for (std::uint32_t e = e_lo; e < e_hi; ++e) {
    const std::uint32_t u = g.src[e], v = g.dst[e];
    if (comp[v] > comp[u]) {
      throw SlabCertError("slab SCC certificate failed on slab " + std::to_string(slab_id) + ", eid " +
                          std::to_string(e) + " (" + std::to_string(u) + "->" + std::to_string(v) +
                          "): comp[dst]=" + std::to_string(comp[v]) + " > comp[src]=" + std::to_string(comp[u]));
    }
  }
}

// Reusable per-worker scratch for core-compacted iterative Tarjan SCC. Work per slab is O(|E_k|).
struct SlabSccScratch {
  struct Frame {
    std::uint32_t u, j;
  };
  std::vector<std::uint8_t> flags;
  std::vector<std::uint32_t> touched, local_id, core_deg, core_off, core_cur, core_adj;
  std::vector<std::uint32_t> disc, low, scc, tarjan_stack;
  std::vector<Frame> dfs_stack;

  explicit SlabSccScratch(std::uint32_t n) : flags(n, 0), local_id(n, 0) {}

  // Computes reverse-topological SCC labels for slab graph [e_lo, e_hi) into `comp` (size g.n),
  // clearing only the endpoints touched by the previous slab [prev_lo, prev_hi), then runs V-cert.
  void build(const GraphView& g, std::uint32_t e_lo, std::uint32_t e_hi, std::int64_t slab_id,
             std::vector<std::uint32_t>& comp, std::uint32_t& prev_lo, std::uint32_t& prev_hi) {
    if (comp.size() != g.n) {
      comp.assign(g.n, 0u);
    } else if (g.n >= 4096u && (prev_hi - prev_lo) > g.n / 4u) {
      std::fill(comp.begin(), comp.end(), 0u);
    } else {
      for (std::uint32_t e = prev_lo; e < prev_hi; ++e) {
        comp[g.src[e]] = 0u;
        comp[g.dst[e]] = 0u;
      }
    }
    prev_lo = e_lo;
    prev_hi = e_hi;

    // Pass 1: mark out-incident (bit 0) and in-incident (bit 1) nodes on non-loop slab edges,
    // recording each touched vertex once for O(|V_touched|) label writeback and flag reset.
    touched.clear();
    for (std::uint32_t e = e_lo; e < e_hi; ++e) {
      const std::uint32_t u = g.src[e], v = g.dst[e];
      if (u == v) continue;
      const std::uint8_t fu = flags[u];
      if (fu == 0u) touched.push_back(u);
      if ((fu & 1u) == 0u) flags[u] = std::uint8_t(fu | 1u);
      const std::uint8_t fv = flags[v];
      if (fv == 0u) touched.push_back(v);
      if ((fv & 2u) == 0u) flags[v] = std::uint8_t(fv | 2u);
    }

    // Pass 2: compact core nodes participating in core-to-core edges and count their out-degrees.
    std::uint32_t nc = 0;
    core_deg.clear();
    for (std::uint32_t e = e_lo; e < e_hi; ++e) {
      const std::uint32_t u = g.src[e], v = g.dst[e];
      if (u == v) continue;
      if ((flags[u] & 3u) != 3u || (flags[v] & 3u) != 3u) continue;
      if (flags[u] == 3u) {
        flags[u] = 7u;
        local_id[u] = nc++;
        core_deg.push_back(0u);
      }
      if (flags[v] == 3u) {
        flags[v] = 7u;
        local_id[v] = nc++;
        core_deg.push_back(0u);
      }
      ++core_deg[local_id[u]];
    }

    // Pass 3 + Iterative Tarjan SCC on compacted core 0..nc-1.
    if (nc > 0) {
      core_off.resize(std::size_t(nc) + 1);
      core_off[0] = 0u;
      for (std::uint32_t i = 0; i < nc; ++i) core_off[i + 1] = core_off[i] + core_deg[i];
      core_cur.assign(core_off.begin(), core_off.end() - 1);
      core_adj.resize(core_off[nc]);
      for (std::uint32_t e = e_lo; e < e_hi; ++e) {
        const std::uint32_t u = g.src[e], v = g.dst[e];
        if (u == v) continue;
        if (flags[u] == 7u && flags[v] == 7u) core_adj[core_cur[local_id[u]]++] = local_id[v];
      }

      disc.assign(nc, 0u);
      low.assign(nc, 0u);
      scc.assign(nc, 0u);
      tarjan_stack.clear();
      dfs_stack.clear();
      std::uint32_t timer = 0, scc_id = 0;
      for (std::uint32_t start = 0; start < nc; ++start) {
        if (disc[start] != 0u) continue;
        disc[start] = low[start] = ++timer;
        tarjan_stack.push_back(start);
        dfs_stack.push_back({start, core_off[start]});
        while (!dfs_stack.empty()) {
          Frame& f = dfs_stack.back();
          const std::uint32_t u = f.u;
          if (f.j < core_off[u + 1]) {
            const std::uint32_t w = core_adj[f.j++];
            if (disc[w] == 0u) {
              disc[w] = low[w] = ++timer;
              tarjan_stack.push_back(w);
              dfs_stack.push_back({w, core_off[w]});
            } else if (scc[w] == 0u) {
              if (disc[w] < low[u]) low[u] = disc[w];
            }
          } else {
            dfs_stack.pop_back();
            if (low[u] == disc[u]) {
              ++scc_id;
              for (;;) {
                const std::uint32_t w = tarjan_stack.back();
                tarjan_stack.pop_back();
                scc[w] = scc_id;
                if (w == u) break;
              }
            }
            if (!dfs_stack.empty()) {
              const std::uint32_t p = dfs_stack.back().u;
              if (low[u] < low[p]) low[p] = low[u];
            }
          }
        }
      }
    }

    // Pass 4: write global labels and reset flags back to 0 in O(|V_touched|).
    for (const std::uint32_t x : touched) {
      const std::uint8_t f = flags[x];
      flags[x] = 0u;
      if (f == 1u) comp[x] = UINT32_MAX;          // source (out-only): >= every target
      else if (f == 3u) comp[x] = 1u;             // core node with no core-to-core edges
      else if (f == 7u) comp[x] = scc[local_id[x]] + 1u;  // core SCC id in [2, nc + 1]
      // f == 2u (sink): comp[x] is already 0u from the clear step.
    }

    // Pass 5 (V-cert): check label monotonicity on every edge of slab graph G_k.
    verify_slab_scc_cert(g, e_lo, e_hi, comp, slab_id);
  }
};

// Bounded-memory rolling-batch cache of slab SCC labels, shared across chunks of a block run so
// every slab touched by the trigger selection is built at most once.
class SlabSccCache {
 public:
  // Memory (SPEC v3 §5.3 H9, §4.4; measured peak RSS in D-111):
  //   - Cached label arrays (`slots_`): capped at `comp_budget` (default 256 MiB, <= 64 slots),
  //     so `slots_` holds at most `max(comp_budget, 4 * g.n)` bytes.
  //   - Per-thread scratch (`scratches_`): at most `kLargeGraphMaxThreads` (6, the physical core
  //     count on the local Ryzen 5 3600; profiling showed SMT 7..12 threads thrash L3/DRAM and
  //     slow Tarjan) when `g.n > 262,144`. Each scratch's payload is `5 * g.n` bytes fixed
  //     (`flags` + `local_id`) plus `4 * |V_touched| + 36 * nc + 4 * |E_core|` dynamic (loose
  //     worst case `45 * g.n + 4 * max|E_k|` per thread if every vertex enters the core); the
  //     vectors keep their capacity across slabs, so the allocation can exceed the payload.
  //   - At HI-Medium (`n = 2,077,023`, 7.92 MiB/slab, 6 threads, W = 2 * span): <= 32 slots
  //     (253.5 MiB labels; 14 slots / 110.9 MiB on clean_default, 3 slots / 23.8 MiB on clean_wc)
  //     + one scratch per thread, 42.5 MiB (clean_default) or 75.1 MiB (clean_wc) after the
  //     largest graph in a serial build (build/p16/attempts/h14a/limiter_profile.txt).
  static constexpr std::uint64_t kDefaultCompBudget = 256ULL << 20;
  static constexpr std::size_t kMaxBatchSlots = 64;
  static constexpr int kLargeGraphMaxThreads = 6;
  // Trigger slab width W = kWidthSpans * span (SPEC v3 §5.3 H14, D-116). Each edge lies in the graph
  // of its own slab and, within span of the next slab's start, in that one's too: about
  // (1 + 1 / kWidthSpans) * m edges labelled instead of 2 * m at W = span. Of 1 to 4, only 2 beat 1
  // on all five E19 CPU workloads; 3 and 4 put clean_wc's dense weeks in one graph.
  static constexpr std::int64_t kWidthSpans = 2;
  static std::int64_t default_width(std::int64_t span) {
    constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
    return span > kMax / kWidthSpans ? kMax : kWidthSpans * span;
  }

  // `width` > 0 overrides default_width(span) (tests and the T4 contract).
  SlabSccCache(const GraphView& g, std::int64_t span, std::uint32_t trig_first = 0,
               std::uint32_t trig_last = UINT32_MAX, std::uint64_t comp_budget = kDefaultCompBudget,
               std::int64_t width = 0)
      : g_(g), span_(span), width_(width > 0 ? width : default_width(span)), runs_(build_slab_runs(g, width_)) {
    if (runs_.empty()) return;
    const std::uint32_t last = std::min(trig_last, g.m);
    if (trig_first >= last) {
      run_first_ = run_last_ = 0;
      return;
    }
    run_first_ = slab_run_of(runs_, trig_first);
    run_last_ = slab_run_of(runs_, last - 1) + 1;
    const std::uint64_t per_slab = std::max<std::uint64_t>(std::uint64_t(g.n) * sizeof(std::uint32_t), 1);
    const std::size_t by_mem = std::size_t(std::max<std::uint64_t>(1, comp_budget / per_slab));
    batch_cap_ = std::min<std::size_t>({by_mem, kMaxBatchSlots, run_last_ - run_first_});
  }

  const std::vector<SlabRun>& runs() const { return runs_; }
  std::int64_t span() const { return span_; }
  std::int64_t width() const { return width_; }
  std::size_t batch_cap() const { return batch_cap_; }
  int max_threads_used() const { return max_threads_used_; }
  std::uint64_t slabs_built() const { return slabs_built_; }
  double build_seconds() const { return build_seconds_; }

  // Ensures slab run `r` is resident in the active batch [batch_lo_, batch_hi_).
  void ensure_batch(std::size_t r) {
    if (r < batch_lo_ || r >= batch_hi_) {
      const std::size_t end =
          r < run_last_ ? std::min(r + batch_cap_, run_last_) : std::min(r + batch_cap_, runs_.size());
      build_batch(r, end);
    }
  }
  std::size_t batch_lo() const { return batch_lo_; }
  std::size_t batch_hi() const { return batch_hi_; }
  const std::uint32_t* slot_labels(std::size_t r) const { return slots_[r - batch_lo_].comp.data(); }

  // Returns the certified comp[0..g.n-1] pointer for slab run `r`, building a parallel batch on miss.
  const std::uint32_t* labels(std::size_t r) {
    ensure_batch(r);
    return slot_labels(r);
  }

 private:
  struct Slot {
    std::vector<std::uint32_t> comp;
    std::uint32_t prev_lo = 0, prev_hi = 0;
  };

  void build_batch(std::size_t lo, std::size_t hi) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t count = hi - lo;
    if (slots_.size() < count) slots_.resize(count);
    std::uint64_t total_edges = 0;
    std::vector<std::size_t> order(count);
    std::iota(order.begin(), order.end(), std::size_t(0));
    std::vector<std::pair<std::uint32_t, std::uint32_t>> range(count);
    for (std::size_t i = 0; i < count; ++i) {
      range[i] = slab_edge_range(g_, runs_, lo + i, width_, span_);
      total_edges += range[i].second - range[i].first;
    }
    // Dispatch heaviest slabs first (LPT) so a late large slab does not create a barrier tail.
    if (count > 1) {
      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const std::uint32_t ea = range[a].second - range[a].first, eb = range[b].second - range[b].first;
        return ea != eb ? ea > eb : a < b;
      });
    }
    // Cap worker scratch threads for large graphs to avoid SMT L3/DRAM thrashing and bound RSS;
    // run single-threaded on tiny graphs or inside an outer parallel region (e.g. L2 fuzz_diff).
    const int max_t = omp_in_parallel() ? 1 : omp_get_max_threads();
    const int cap_t = g_.n > 262144u ? kLargeGraphMaxThreads : max_t;
    const int nthreads = (count <= 1 || total_edges < 16384u || max_t <= 1) ? 1 : std::min({max_t, cap_t, int(count)});

    if (scratches_.size() < std::size_t(nthreads)) scratches_.resize(std::size_t(nthreads));

    int actual_threads = 1;
    std::exception_ptr err;
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
    {
      const int tid = nthreads > 1 ? omp_get_thread_num() : 0;
      if (tid == 0) actual_threads = omp_get_num_threads();
      SlabSccScratch* scratch = scratches_[std::size_t(tid)].get();
      if (!scratch) {
        try {
          scratches_[std::size_t(tid)] = std::make_unique<SlabSccScratch>(g_.n);
          scratch = scratches_[std::size_t(tid)].get();
        } catch (...) {
#pragma omp critical
          if (!err) err = std::current_exception();
        }
      }
#pragma omp for schedule(dynamic, 1)
      for (std::int64_t idx = 0; idx < std::int64_t(count); ++idx) {
        if (!scratch) continue;
        try {
          const std::size_t i = order[std::size_t(idx)];
          const std::size_t r = lo + i;
          const auto [e_lo, e_hi] = range[i];
          Slot& sl = slots_[i];
          scratch->build(g_, e_lo, e_hi, runs_[r].id, sl.comp, sl.prev_lo, sl.prev_hi);
        } catch (...) {
          scratch = nullptr;  // a throw mid-build leaves this scratch dirty
#pragma omp critical
          if (!err) err = std::current_exception();
        }
      }
    }
    if (actual_threads > max_threads_used_) max_threads_used_ = actual_threads;
    if (err) {
      batch_lo_ = batch_hi_ = 0;
      scratches_.clear();
      std::rethrow_exception(err);
    }
    batch_lo_ = lo;
    batch_hi_ = hi;
    slabs_built_ += count;
    build_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  GraphView g_;
  std::int64_t span_ = 0, width_ = 0;
  std::vector<SlabRun> runs_;
  std::size_t run_first_ = 0, run_last_ = 0, batch_cap_ = 1;
  std::size_t batch_lo_ = 0, batch_hi_ = 0;
  std::vector<Slot> slots_;
  std::vector<std::unique_ptr<SlabSccScratch>> scratches_;
  int max_threads_used_ = 0;
  std::uint64_t slabs_built_ = 0;
  double build_seconds_ = 0;
};

// Calls `fn(b_lo, b_hi, group)` once per loaded slab batch [b_lo, b_hi) covering `triggers`.
// Zero-copy when `triggers` is ascending (Schedule::dynamic); stable bucket grouping by slab
// run when not (Schedule::sorted). Lets the caller launch one OpenMP parallel region per batch
// instead of per slab.
template <class Fn>
inline void for_each_slab_batch(SlabSccCache& cache, std::span<const std::uint32_t> triggers, Fn&& fn) {
  const auto& runs = cache.runs();
  if (triggers.empty() || runs.empty()) return;
  bool ascending = true;
  for (std::size_t i = 1; i < triggers.size(); ++i) {
    if (triggers[i] < triggers[i - 1]) {
      ascending = false;
      break;
    }
  }
  if (ascending) {
    std::size_t pos = 0;
    while (pos < triggers.size()) {
      const std::size_t r0 = slab_run_of(runs, triggers[pos]);
      cache.ensure_batch(r0);
      const std::size_t b_lo = cache.batch_lo();
      const std::size_t b_hi = cache.batch_hi();
      const std::uint32_t end_eid = runs[b_hi - 1].end;
      std::size_t a = pos + 1, b = triggers.size();
      while (a < b) {
        const std::size_t mid = a + (b - a) / 2;
        if (triggers[mid] < end_eid) a = mid + 1;
        else b = mid;
      }
      fn(b_lo, b_hi, triggers.subspan(pos, a - pos));
      pos = a;
    }
    return;
  }
  // Non-monotonic (Schedule::sorted): stable counting sort by slab run index, then dispatch per batch.
  const std::size_t S = runs.size();
  std::vector<std::size_t> off(S + 1, 0);
  std::vector<std::uint32_t> trig_run(triggers.size());
  for (std::size_t i = 0; i < triggers.size(); ++i) {
    const std::size_t r = slab_run_of(runs, triggers[i]);
    trig_run[i] = std::uint32_t(r);
    ++off[r + 1];
  }
  for (std::size_t r = 0; r < S; ++r) off[r + 1] += off[r];
  std::vector<std::size_t> cur(off.begin(), off.end() - 1);
  std::vector<std::uint32_t> grouped(triggers.size());
  for (std::size_t i = 0; i < triggers.size(); ++i) grouped[cur[trig_run[i]]++] = triggers[i];
  std::size_t r0 = 0;
  while (r0 < S) {
    while (r0 < S && off[r0] == off[r0 + 1]) ++r0;
    if (r0 == S) break;
    cache.ensure_batch(r0);
    const std::size_t b_lo = cache.batch_lo();
    const std::size_t b_hi = cache.batch_hi();
    const std::size_t lo_off = off[r0];
    const std::size_t hi_off = off[b_hi];
    fn(b_lo, b_hi, std::span<const std::uint32_t>(grouped.data() + lo_off, hi_off - lo_off));
    r0 = b_hi;
  }
}

}  // namespace blz
