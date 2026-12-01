// SPEC v3 §5.3 H1, H14, §4.4: slab SCC filter for clean tcyc on CPU. Covers int64 floor division
// including negative timestamps and INT32 extremes, slab run partitioning and eid ranges at trigger
// slab widths W = delta (H1's ranges and labels, byte for byte) and W > delta (the naive ts filter
// [k * W - delta, (k + 1) * W)), V-cert label monotonicity aborting on a planted split component,
// planner recognition, hand-checked clean tcyc parity with and without the filter, rows at every
// width on fuzz graphs, and path hits.
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <omp.h>
#include <string>
#include <vector>

#include "blz/slab_scc.hpp"
#include "graph/fuzz_gen.hpp"
#include "graph/index.hpp"
#include "ir/ir.hpp"
#include "oracle/clean_oracle.hpp"
#include "runtime/cpu_backend.hpp"
#include "runtime/profile.hpp"

using namespace blz;

namespace {

struct Graph {
  std::vector<std::uint32_t> src, dst;
  std::vector<std::int32_t> ts;
  std::uint32_t n = 0;
  explicit Graph(const std::vector<std::array<std::int32_t, 3>>& edges) {
    for (const auto& [s, d, t] : edges) {
      src.push_back(std::uint32_t(s));
      dst.push_back(std::uint32_t(d));
      ts.push_back(t);
      n = std::max(n, std::uint32_t(std::max(s, d)) + 1);
    }
  }
};

std::string src_path(const std::string& rel) { return std::string(BLZ_SOURCE_DIR) + "/" + rel; }

const PatternInfo* clean_tcyc_pat() {
  for (const PatternInfo& p : registered_patterns())
    if (std::string(p.name) == "clean_tcyc") return &p;
  FAIL("clean_tcyc not registered");
  return nullptr;
}

// H1's slab_edge_range (before H14, at W = delta): slabs k - 1 and k, from the runs alone.
std::pair<std::uint32_t, std::uint32_t> h1_edge_range(const std::vector<SlabRun>& runs, std::size_t r) {
  const std::uint32_t e_lo = (r > 0 && runs[r - 1].id == runs[r].id - 1) ? runs[r - 1].begin : runs[r].begin;
  return {e_lo, runs[r].end};
}

// The eids with ts in [k * width - span, (k + 1) * width), as [first, last) from a scan of every edge;
// REQUIREs that they are contiguous.
std::pair<std::uint32_t, std::uint32_t> naive_edge_range(const GraphView& g, std::int64_t k, std::int64_t width,
                                                         std::int64_t span) {
  std::uint32_t lo = g.m, hi = 0;
  for (std::uint32_t e = 0; e < g.m; ++e) {
    const std::int64_t t = g.ts[e];
    if (t >= k * width - span && t < (k + 1) * width) {
      REQUIRE((lo == g.m || hi == e));
      lo = std::min(lo, e);
      hi = e + 1;
    }
  }
  return {lo, hi};
}

}  // namespace

TEST_CASE("slab_scc: floor division matches mathematical floor on negative, zero and extreme int32 timestamps") {
  const std::int64_t ws[] = {1, 2, 3, 7, 86400, INT32_MAX};
  const std::int64_t ts[] = {INT32_MIN, std::int64_t(INT32_MIN) + 1, -10, -4, -3, -2, -1, 0, 1, 2, 3, 4, 10,
                             std::int64_t(INT32_MAX) - 1, INT32_MAX};
  for (const std::int64_t w : ws) {
    for (const std::int64_t t : ts) {
      const std::int64_t k = slab_floor_div(t, w);
      CHECK(k * w <= t);
      CHECK(t < (k + 1) * w);
    }
  }
  CHECK(slab_floor_div(-1, 3) == -1);
  CHECK(slab_floor_div(-3, 3) == -1);
  CHECK(slab_floor_div(-4, 3) == -2);
  CHECK(slab_floor_div(0, 3) == 0);
  CHECK(slab_floor_div(2, 3) == 0);
  CHECK(slab_floor_div(3, 3) == 1);
}

TEST_CASE("slab_scc: runs, eid ranges and negative-timestamp slab containment") {
  // Edges straddling 0 and negative slab boundaries with delta = 3:
  // slab -2: [-6, -3) -> e0 (-5), e1 (-4)
  // slab -1: [-3, 0)  -> e2 (-2)
  // slab  0: [0, 3)   -> e3 (0), e4 (2)
  // slab  2: [6, 9)   -> e5 (7) (gap at slab 1!)
  const Graph g({{0, 1, -5}, {1, 2, -4}, {2, 0, -2}, {0, 1, 0}, {1, 0, 2}, {3, 4, 7}});
  const GraphIndex idx(g.src, g.dst, g.ts, g.n, SelfLoops::drop);
  const std::vector<SlabRun> runs = build_slab_runs(idx.view(), 3);
  REQUIRE(runs.size() == 4);
  CHECK(runs[0].id == -2);
  CHECK(runs[0].begin == 0);
  CHECK(runs[0].end == 2);
  CHECK(runs[1].id == -1);
  CHECK(runs[1].begin == 2);
  CHECK(runs[1].end == 3);
  CHECK(runs[2].id == 0);
  CHECK(runs[2].begin == 3);
  CHECK(runs[2].end == 5);
  CHECK(runs[3].id == 2);
  CHECK(runs[3].begin == 5);
  CHECK(runs[3].end == 6);

  // Slab -1 covers [-6, 0): runs 0 and 1 -> [0, 3).
  CHECK(slab_edge_range(idx.view(), runs, 1, 3, 3) == std::pair<std::uint32_t, std::uint32_t>{0, 3});
  // Slab 0 covers [-3, 3): runs 1 and 2 -> [2, 5).
  CHECK(slab_edge_range(idx.view(), runs, 2, 3, 3) == std::pair<std::uint32_t, std::uint32_t>{2, 5});
  // Slab 2 has no slab 1 before it: [5, 6) only.
  CHECK(slab_edge_range(idx.view(), runs, 3, 3, 3) == std::pair<std::uint32_t, std::uint32_t>{5, 6});

  // Width 6, delta 3: slab -1 = [-6, 0) holds e0..e2, slab 0 = [0, 6) e3, e4, slab 1 = [6, 12) e5.
  const std::vector<SlabRun> wide = build_slab_runs(idx.view(), 6);
  REQUIRE(wide.size() == 3);
  CHECK((wide[0].id == -1 && wide[0].begin == 0 && wide[0].end == 3));
  CHECK((wide[1].id == 0 && wide[1].begin == 3 && wide[1].end == 5));
  CHECK((wide[2].id == 1 && wide[2].begin == 5 && wide[2].end == 6));
  // G_-1 covers [-9, 0), G_0 [-3, 6) from e2 (-2), G_1 [3, 12) from e5 (7), past the gap.
  CHECK(slab_edge_range(idx.view(), wide, 0, 6, 3) == std::pair<std::uint32_t, std::uint32_t>{0, 3});
  CHECK(slab_edge_range(idx.view(), wide, 1, 6, 3) == std::pair<std::uint32_t, std::uint32_t>{2, 5});
  CHECK(slab_edge_range(idx.view(), wide, 2, 6, 3) == std::pair<std::uint32_t, std::uint32_t>{5, 6});
}

TEST_CASE("slab_scc: width delta gives H1's ranges and labels byte for byte; wider widths the naive ts filter") {
  // Fuzz graphs of both settings with their timestamps spread by 3 and shifted below 0, so slabs
  // straddle 0 and some are empty (gaps), at windows 1..5 and the graph's own.
  std::uint64_t graphs = 0, ranges = 0, gaps = 0, labels = 0;
  for (const FuzzSetting setting : {FuzzSetting::dense, FuzzSetting::sparse})
    for (std::uint64_t seed = 0; seed < 60; ++seed) {
      FuzzGraph fg = fuzz_graph(seed, setting);
      for (std::int32_t& t : fg.ts) t = 3 * t - 50;
      const GraphIndex idx(fg.src, fg.dst, fg.ts, fg.n, SelfLoops::drop);
      const GraphView g = idx.view();
      ++graphs;
      for (const std::int64_t span : {std::int64_t(1), std::int64_t(2), std::int64_t(3), std::int64_t(5),
                                      std::int64_t(fg.window)})
        for (const std::int64_t c : {1, 2, 3, 4}) {
          const std::int64_t width = c * span;
          const std::vector<SlabRun> runs = build_slab_runs(g, width);
          SlabSccCache cache(g, span, 0, g.m, SlabSccCache::kDefaultCompBudget, width);
          REQUIRE(cache.width() == width);
          for (std::size_t r = 0; r < runs.size(); ++r) {
            INFO("seed " << seed << ", span " << span << ", width " << width << ", run " << r);
            const auto got = slab_edge_range(g, runs, r, width, span);
            CHECK(got == naive_edge_range(g, runs[r].id, width, span));
            ++ranges;
            if (r > 0 && runs[r - 1].id + 1 < runs[r].id) ++gaps;
            if (c != 1) continue;
            REQUIRE(got == h1_edge_range(runs, r));
            SlabSccScratch sc(g.n);
            std::vector<std::uint32_t> want;
            std::uint32_t plo = 0, phi = 0;
            sc.build(g, got.first, got.second, runs[r].id, want, plo, phi);
            CHECK(std::memcmp(cache.labels(r), want.data(), g.n * sizeof(std::uint32_t)) == 0);
            ++labels;
          }
        }
    }
  CHECK(graphs == 120);
  CHECK(ranges > 0);
  CHECK(gaps > 0);
  CHECK(labels > 0);
}

TEST_CASE("slab_scc: the default trigger slab width is twice the window, saturating") {
  CHECK(SlabSccCache::default_width(1) == 2);
  CHECK(SlabSccCache::default_width(86400) == 172800);
  CHECK(SlabSccCache::default_width(INT32_MAX) == 2 * std::int64_t(INT32_MAX));
  CHECK(SlabSccCache::default_width(std::numeric_limits<std::int64_t>::max()) ==
        std::numeric_limits<std::int64_t>::max());
  const Graph g({{0, 1, -5}, {1, 0, 7}});
  const GraphIndex idx(g.src, g.dst, g.ts, g.n, SelfLoops::drop);
  CHECK(SlabSccCache(idx.view(), 3).width() == 6);
  CHECK(SlabSccCache(idx.view(), 3, 0, UINT32_MAX, SlabSccCache::kDefaultCompBudget, 4).width() == 4);
}

TEST_CASE("slab_scc: V-cert rejects a planted split component and aborts the run") {
  // 3-cycle 0 -> 1 -> 2 -> 0: any split label violates comp[dst] <= comp[src] on some edge.
  const Graph g({{0, 1, 0}, {1, 2, 1}, {2, 0, 2}});
  const GraphIndex idx(g.src, g.dst, g.ts, g.n, SelfLoops::drop);
  // Valid monotone labels (all equal on the cycle): passes.
  const std::vector<std::uint32_t> good = {2, 2, 2};
  CHECK_NOTHROW(verify_slab_scc_cert(idx.view(), 0, 3, good, 0));
  // Planted break: split node 2 out of the cycle's SCC -> edge 1->2 or 2->0 must fail V-cert.
  const std::vector<std::uint32_t> split_low = {2, 2, 1};   // 2->0 has comp[0]=2 > comp[2]=1
  const std::vector<std::uint32_t> split_high = {2, 2, 3};  // 1->2 has comp[2]=3 > comp[1]=2
  CHECK_THROWS_AS(verify_slab_scc_cert(idx.view(), 0, 3, split_low, 0), SlabCertError);
  CHECK_THROWS_AS(verify_slab_scc_cert(idx.view(), 0, 3, split_high, 0), SlabCertError);
}

TEST_CASE("slab_scc: planner enables it on clean_tcyc only") {
  const ir::Pattern ct = ir::compile_file(src_path("patterns/clean/clean_tcyc.yaml"));
  CHECK(ct.plan.slab_scc);
  CHECK(ct.plan.slab_scc_start == "V");
  CHECK(ct.plan.slab_scc_target == "U");
  for (const char* other : {"clean_lcyc", "clean_tchain", "clean_sg_gather", "clean_sg_ord", "clean_fan_out",
                            "clean_gs"}) {
    INFO(other);
    CHECK_FALSE(ir::compile_file(src_path(std::string("patterns/clean/") + other + ".yaml")).plan.slab_scc);
  }
}

TEST_CASE("slab_scc: hand-checked clean tcyc rows match oracle with negative timestamps and dead-end branches") {
  // Cycle 0 -> 1 -> 2 -> 0 crossing negative slab boundary (-4 -> -2, delta = 3), plus dead-end
  // branch 1 -> 3 and trigger 4 -> 5 in different SCCs.
  const Graph g({
      {1, 2, -4},  // eid 0 (slab -2)
      {1, 3, -3},  // eid 1 (slab -1): dead-end binding from 1, filtered at binding check
      {2, 0, -2},  // eid 2 (slab -1)
      {0, 1, -2},  // eid 3 (slab -1): closes 3-cycle 1->2->0->1 at t = -2 (window (-5, -2])
      {4, 5, -2},  // eid 4 (slab -1): root-filtered trigger
      {1, 0, -2},  // eid 5 (slab -1): 2-cycle with 0->1
  });
  const std::vector<std::uint32_t> bins = {2, 3, 4};
  const BlockParams bp{3, bins};
  std::vector<std::uint32_t> want(g.src.size() * bins.size(), 0);
  CleanOracle({g.src, g.dst, g.ts, g.n}).mine(Block::tcyc, bp, 10, 0, g.src.size(), want.data());
  const GraphIndex idx(g.src, g.dst, g.ts, g.n, SelfLoops::drop);
  const PatternInfo* pat = clean_tcyc_pat();
  TriggerSel all;
  all.last = g.src.size();
  for (const bool use_slab : {false, true}) {
    for (const Schedule s : {Schedule::dynamic, Schedule::sorted}) {
      BlockParams p = bp;
      p.slab_scc = use_slab;
      std::vector<std::uint32_t> got(g.src.size() * bins.size(), 0);
      const CpuBlockTiming tm = mine_cpu(idx.view(), std::span(&pat, 1), p, all, s, got.data());
      INFO("slab_scc=" << use_slab << " schedule=" << schedule_name(s));
      CHECK(got == want);
      if (use_slab) {
        CHECK(tm.slab_triggers_filtered > 0);
        CHECK(tm.slab_bindings_filtered > 0);
      }
    }
  }
}

TEST_CASE("slab_scc: sparse-time fuzz graphs filter triggers and bindings with zero row diffs") {
  const PatternInfo* pat = clean_tcyc_pat();
  const std::vector<std::uint32_t> bins = {2, 3, 4, 5, 6, 7, 8, 9, 10};
  std::uint64_t trig_filt = 0, bind_filt = 0;
  for (std::uint64_t seed = 0; seed < 200; ++seed) {
    const FuzzGraph fg = fuzz_graph(seed, FuzzSetting::sparse);
    const GraphIndex idx(fg.src, fg.dst, fg.ts, fg.n, SelfLoops::drop);
    const std::uint64_t m = fg.src.size();
    BlockParams plain{fg.window, bins}, filt{fg.window, bins};
    plain.slab_scc = false;
    filt.slab_scc = true;
    TriggerSel all;
    all.last = m;
    std::vector<std::uint32_t> r_plain(m * bins.size(), 0), r_filt(m * bins.size(), 0);
    mine_cpu(idx.view(), std::span(&pat, 1), plain, all, Schedule::dynamic, r_plain.data());
    const CpuBlockTiming tm =
        mine_cpu(idx.view(), std::span(&pat, 1), filt, all, Schedule::dynamic, r_filt.data());
    REQUIRE(r_filt == r_plain);
    trig_filt += tm.slab_triggers_filtered;
    bind_filt += tm.slab_bindings_filtered;
  }
  CHECK(trig_filt > 0);
  CHECK(bind_filt > 0);
}

TEST_CASE("slab_scc: rows at trigger slab widths delta to 4 * delta equal the plain rows on fuzz graphs") {
  const PatternInfo* pat = clean_tcyc_pat();
  const std::vector<std::uint32_t> bins = {2, 3, 4, 5, 6, 7, 8, 9, 10};
  std::uint64_t trig_filt[4] = {}, bind_filt[4] = {}, multi_slab = 0;
  for (const FuzzSetting setting : {FuzzSetting::dense, FuzzSetting::sparse})
    for (std::uint64_t seed = 0; seed < 100; ++seed) {
      const FuzzGraph fg = fuzz_graph(seed, setting);
      const GraphIndex idx(fg.src, fg.dst, fg.ts, fg.n, SelfLoops::drop);
      const GraphView g = idx.view();
      const std::uint64_t m = fg.src.size();
      BlockParams plain{fg.window, bins}, filt{fg.window, bins};
      plain.slab_scc = false;
      TriggerSel all;
      all.last = m;
      std::vector<std::uint32_t> want(m * bins.size(), 0);
      mine_cpu(g, std::span(&pat, 1), plain, all, Schedule::dynamic, want.data());
      for (std::int64_t c = 1; c <= 4; ++c) {
        INFO(fuzz_setting_name(setting) << " seed " << seed << ", width " << c << " * " << fg.window);
        SlabSccCache cache(g, fg.window, 0, g.m, SlabSccCache::kDefaultCompBudget, c * fg.window);
        if (c == 2 && cache.runs().size() > 1) ++multi_slab;
        std::vector<std::uint32_t> got(m * bins.size(), 0);
        const CpuBlockTiming tm = mine_cpu(g, std::span(&pat, 1), filt, all, Schedule::dynamic, got.data(), &cache);
        REQUIRE(got == want);
        trig_filt[c - 1] += tm.slab_triggers_filtered;
        bind_filt[c - 1] += tm.slab_bindings_filtered;
      }
    }
  for (int c = 0; c < 4; ++c) {
    CHECK(trig_filt[c] > 0);
    CHECK(bind_filt[c] > 0);
  }
  CHECK(multi_slab > 0);
}

TEST_CASE("slab_scc: multi-slab multi-thread batch schedule is byte-identical to single-slab single-thread") {
  // Deterministic 12-slab graph with uneven slab sizes (exercising LPT reordering) and >16,384
  // edges per multi-slab batch so SlabSccCache takes the multi-thread path. Vertices change role
  // across slabs (source/cycle -> sink/untouched) so slot reuse catches stale-clear bugs.
  constexpr std::uint32_t n = 2048;
  constexpr std::int64_t span = 100;
  constexpr std::size_t kSlabs = 12;
  const std::array<std::uint32_t, kSlabs> slab_edges = {
      800, 5200, 1200, 900, 1500, 4600, 700, 3800, 1100, 900, 4400, 600};

  std::vector<std::uint32_t> src, dst;
  std::vector<std::int32_t> ts;
  std::uint64_t rng = 0x9e3779b97f4a7c15ULL;
  auto next_u32 = [&]() -> std::uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return std::uint32_t(rng);
  };
  for (std::size_t s = 0; s < kSlabs; ++s) {
    const std::int32_t base_t = std::int32_t(s) * std::int32_t(span);
    const std::uint32_t cnt = slab_edges[s];
    for (std::uint32_t k = 0; k < cnt; ++k) {
      std::uint32_t u = 0, v = 0;
      if (k < 60) {
        // Planted role-flip edges: in even slabs 0..29 are sources (u -> 30+u); in odd slabs they
        // become sinks (60+u -> u) so stale labels from a prior batch break monotonicity or labels.
        const std::uint32_t a = k % 30u;
        if ((s & 1u) == 0u) {
          u = a;
          v = 30u + a;
        } else {
          u = 60u + a;
          v = a;
        }
      } else if (k < 180) {
        // Planted cycles of length 3..6 spanning slab-local vertex ranges.
        const std::uint32_t base = 100u + std::uint32_t(s) * 120u;
        const std::uint32_t clen = 3u + (k % 4u);
        const std::uint32_t off = (k - 60u) % 100u;
        u = (base + off) % n;
        v = (base + (off + 1u) % clen + (off / clen) * clen) % n;
      } else {
        u = next_u32() % n;
        v = next_u32() % n;
        if (u == v) v = (v + 1u) % n;
      }
      src.push_back(u);
      dst.push_back(v);
      ts.push_back(base_t + std::int32_t((k * (span - 1)) / std::max(cnt, 1u)));
    }
  }

  const GraphIndex idx(src, dst, ts, n, SelfLoops::drop);
  const GraphView g = idx.view();

  // Production schedules on a fixed team, so OMP_NUM_THREADS=1 or a dynamic team cannot shrink it to one.
  struct OmpTeam {
    int n = omp_get_max_threads(), dyn = omp_get_dynamic();
    OmpTeam() {
      omp_set_dynamic(0);
      omp_set_num_threads(4);
    }
    ~OmpTeam() {
      omp_set_num_threads(n);
      omp_set_dynamic(dyn);
    }
  };

  // At H1's width (12 slabs) and the default width (6 slabs of two H1 slabs each, H14).
  for (const std::int64_t width : {span, SlabSccCache::default_width(span)}) {
    INFO("width " << width);
    const std::vector<SlabRun> runs = build_slab_runs(g, width);
    const std::size_t slabs = runs.size();
    REQUIRE(slabs == (width == span ? kSlabs : kSlabs / 2));

    // Fresh per-slab reference (no slot reuse, single-threaded).
    std::vector<std::vector<std::uint32_t>> fresh_ref(slabs);
    for (std::size_t r = 0; r < slabs; ++r) {
      SlabSccScratch sc(g.n);
      const auto [e_lo, e_hi] = slab_edge_range(g, runs, r, width, span);
      std::uint32_t plo = 0, phi = 0;
      sc.build(g, e_lo, e_hi, runs[r].id, fresh_ref[r], plo, phi);
    }

    // Old-style schedule: 1 slab per batch, 1 thread.
    SlabSccCache serial_cache(g, span, 0, g.m, /*comp_budget=*/1, width);
    REQUIRE(serial_cache.batch_cap() == 1);
    std::vector<std::vector<std::uint32_t>> serial_labels(slabs);
    for (std::size_t r = 0; r < slabs; ++r) {
      const std::uint32_t* p = serial_cache.labels(r);
      serial_labels[r].assign(p, p + g.n);
      REQUIRE(std::memcmp(serial_labels[r].data(), fresh_ref[r].data(), g.n * sizeof(std::uint32_t)) == 0);
    }
    CHECK(serial_cache.max_threads_used() == 1);
    CHECK(serial_cache.slabs_built() == slabs);

    // Production schedule: all slabs in one parallel batch with >1 thread; the default width when
    // width is the default.
    const OmpTeam team;
    SlabSccCache prod_cache(g, span, 0, g.m, SlabSccCache::kDefaultCompBudget,
                            width == SlabSccCache::default_width(span) ? 0 : width);
    REQUIRE(prod_cache.width() == width);
    REQUIRE(prod_cache.batch_cap() == slabs);
    for (std::size_t r = 0; r < slabs; ++r) {
      const std::uint32_t* p = prod_cache.labels(r);
      REQUIRE(std::memcmp(p, serial_labels[r].data(), g.n * sizeof(std::uint32_t)) == 0);
    }
    CHECK(prod_cache.max_threads_used() > 1);
    CHECK(prod_cache.slabs_built() == slabs);

    // Rolling multi-batch parallel schedule (4 slabs per batch, slot reuse across batches).
    const std::uint64_t four_slab_budget = 4ULL * std::uint64_t(g.n) * sizeof(std::uint32_t);
    SlabSccCache rolling_cache(g, span, 0, g.m, four_slab_budget, width);
    REQUIRE(rolling_cache.batch_cap() == 4);
    for (std::size_t r = 0; r < slabs; ++r) {
      const std::uint32_t* p = rolling_cache.labels(r);
      REQUIRE(std::memcmp(p, serial_labels[r].data(), g.n * sizeof(std::uint32_t)) == 0);
    }
    CHECK(rolling_cache.max_threads_used() > 1);
    CHECK(rolling_cache.slabs_built() == slabs);
  }
}
