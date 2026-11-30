// SPEC v3 §5.3 H1, §4.4: slab SCC filter for clean tcyc on CPU. Covers int64 floor division
// including negative timestamps and INT32 extremes, slab run partitioning and eid ranges, V-cert
// label monotonicity aborting on a planted split component, planner recognition, hand-checked clean
// tcyc parity with and without the filter, and path hits on fuzz graphs.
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
  CHECK(slab_edge_range(runs, 1) == std::pair<std::uint32_t, std::uint32_t>{0, 3});
  // Slab 0 covers [-3, 3): runs 1 and 2 -> [2, 5).
  CHECK(slab_edge_range(runs, 2) == std::pair<std::uint32_t, std::uint32_t>{2, 5});
  // Slab 2 has no slab 1 before it: [5, 6) only.
  CHECK(slab_edge_range(runs, 3) == std::pair<std::uint32_t, std::uint32_t>{5, 6});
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
  const std::vector<SlabRun> runs = build_slab_runs(g, span);
  REQUIRE(runs.size() == kSlabs);

  // Fresh per-slab reference (no slot reuse, single-threaded).
  std::vector<std::vector<std::uint32_t>> fresh_ref(kSlabs);
  for (std::size_t r = 0; r < kSlabs; ++r) {
    SlabSccScratch sc(g.n);
    const auto [e_lo, e_hi] = slab_edge_range(runs, r);
    std::uint32_t plo = 0, phi = 0;
    sc.build(g, e_lo, e_hi, runs[r].id, fresh_ref[r], plo, phi);
  }

  // Old-style schedule: 1 slab per batch, 1 thread.
  SlabSccCache serial_cache(g, span, 0, g.m, /*comp_budget=*/1);
  REQUIRE(serial_cache.batch_cap() == 1);
  std::vector<std::vector<std::uint32_t>> serial_labels(kSlabs);
  for (std::size_t r = 0; r < kSlabs; ++r) {
    const std::uint32_t* p = serial_cache.labels(r);
    serial_labels[r].assign(p, p + g.n);
    REQUIRE(std::memcmp(serial_labels[r].data(), fresh_ref[r].data(), g.n * sizeof(std::uint32_t)) == 0);
  }
  CHECK(serial_cache.max_threads_used() == 1);
  CHECK(serial_cache.slabs_built() == kSlabs);

  // Production default schedule: all slabs in one parallel batch with >1 thread, on a fixed team
  // so OMP_NUM_THREADS=1 or a dynamic team cannot shrink it to one.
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
  } const team;
  SlabSccCache prod_cache(g, span, 0, g.m);
  REQUIRE(prod_cache.batch_cap() == kSlabs);
  for (std::size_t r = 0; r < kSlabs; ++r) {
    const std::uint32_t* p = prod_cache.labels(r);
    REQUIRE(std::memcmp(p, serial_labels[r].data(), g.n * sizeof(std::uint32_t)) == 0);
  }
  CHECK(prod_cache.max_threads_used() > 1);
  CHECK(prod_cache.slabs_built() == kSlabs);

  // Rolling multi-batch parallel schedule (4 slabs per batch, 3 batches, slot reuse across batches).
  const std::uint64_t four_slab_budget = 4ULL * std::uint64_t(g.n) * sizeof(std::uint32_t);
  SlabSccCache rolling_cache(g, span, 0, g.m, four_slab_budget);
  REQUIRE(rolling_cache.batch_cap() == 4);
  for (std::size_t r = 0; r < kSlabs; ++r) {
    const std::uint32_t* p = rolling_cache.labels(r);
    REQUIRE(std::memcmp(p, serial_labels[r].data(), g.n * sizeof(std::uint32_t)) == 0);
  }
  CHECK(rolling_cache.max_threads_used() > 1);
  CHECK(rolling_cache.slabs_built() == kSlabs);
}
