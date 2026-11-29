// SPEC v3 §5.3 H1, §4.4: slab SCC filter for clean tcyc on CPU. Covers int64 floor division
// including negative timestamps and INT32 extremes, slab run partitioning and eid ranges, V-cert
// label monotonicity aborting on a planted split component, planner recognition, hand-checked clean
// tcyc parity with and without the filter, and path hits on fuzz graphs.
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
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
  // The filter needs the clean rules (the loop-free index, R1-R3): the same spec without
  // `family: clean` is not planned for it.
  std::string legacy = ir::read_text_file(src_path("patterns/clean/clean_tcyc.yaml"));
  legacy.erase(legacy.find("family: clean\n"), std::string("family: clean\n").size());
  CHECK_FALSE(ir::compile_text(legacy, "tcyc_no_family.yaml").plan.slab_scc);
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
