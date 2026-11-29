// The generated CPU backend (SPEC §7.4): the registry, determinism (§8) and lcyc's work limit
// against the clean oracle. AC1's fast share, clean_all against the clean oracle on fuzz graphs,
// is test_clean.cpp's.
#include <catch2/catch_test_macros.hpp>
#include <set>
#include <string>
#include <vector>

#include <omp.h>

#include "graph/fuzz_gen.hpp"
#include "graph/index.hpp"
#include "oracle/clean_oracle.hpp"
#include "runtime/cpu_backend.hpp"
#include "runtime/profile.hpp"

using namespace blz;

namespace {

// Block b with every registered pattern of the block, triggers [first, last).
std::vector<std::uint32_t> mine(const GraphIndex& idx, Block b, const BlockParams& p, std::uint64_t first,
                                std::uint64_t last, Schedule s = Schedule::dynamic) {
  static const Profile reg = clean_registry_profile();
  TriggerSel sel;
  sel.spec = "range";
  sel.first = first;
  sel.last = last;
  std::vector<std::uint32_t> out((last - first) * block_cols(p), 0);
  mine_cpu(idx.view(), reg.find(b)->patterns, p, sel, s, out.data());
  return out;
}

// A run's rows, or the eid of the trigger that stopped it (SPEC v2 §8 S3).
struct Outcome {
  std::vector<std::uint32_t> rows;
  std::uint64_t aborted = UINT64_MAX;
  bool operator==(const Outcome&) const = default;
};

template <class F>
Outcome outcome(F&& f) {
  Outcome o;
  try {
    o.rows = f();
  } catch (const WorkLimitExceeded& e) {
    o.aborted = e.eid;
  }
  return o;
}

}  // namespace

TEST_CASE("registry: the clean library's thirteen patterns, one block each, sg from two") {
  std::set<std::string> names;
  for (const PatternInfo& p : registered_patterns()) {
    CHECK(is_clean(p));
    names.insert(p.name);
  }
  CHECK(names == std::set<std::string>{"clean_deg_in", "clean_deg_out", "clean_fan_in", "clean_fan_oneway_out",
                                       "clean_fan_out", "clean_fan_total", "clean_gs", "clean_lcyc",
                                       "clean_sg_gather", "clean_sg_ord", "clean_sg_scatter", "clean_tchain",
                                       "clean_tcyc"});
  const Profile reg = clean_registry_profile();
  for (Block b : kAllBlocks) CHECK(reg.find(b) != nullptr);
  CHECK(reg.find(Block::sg)->patterns.size() == 2);
  CHECK(compiled_k_max() == 10);
  // A count block takes the patterns that emit once per trigger, at the root (SPEC v3 R7).
  for (const PatternInfo& p : registered_patterns()) {
    const std::string n = p.name;
    const bool counts = n.find("fan") != std::string::npos || n.find("deg") != std::string::npos || n.ends_with("gs");
    INFO(n);
    CHECK(p.one_instance == counts);
  }
}

// SPEC §8: rows do not depend on the trigger range, the thread count or the schedule.
TEST_CASE("cpu backend rows do not depend on the trigger range, threads or schedule") {
  for (std::uint64_t seed = 0; seed < 40; ++seed) {
    const FuzzGraph fg = fuzz_graph(seed);
    const GraphIndex idx(fg.src, fg.dst, fg.ts, fg.n, SelfLoops::drop);
    const std::uint64_t m = fg.src.size(), mid = m / 3;
    const BlockParams p{fg.window, {2, 3, 4, 5, 6, 8}};
    for (Block b : kAllBlocks) {
      if (b == Block::lcyc) continue;  // needs a work limit: the next test
      omp_set_num_threads(1);
      const auto one = mine(idx, b, p, 0, m);
      omp_set_num_threads(4);
      CHECK(mine(idx, b, p, 0, m) == one);
      CHECK(mine(idx, b, p, 0, m, Schedule::sorted) == one);
      const auto tail = mine(idx, b, p, mid, m, Schedule::sorted);
      CHECK(std::equal(tail.begin(), tail.end(), one.begin() + std::ptrdiff_t(mid * p.bins.size())));
    }
  }
  omp_set_num_threads(omp_get_num_procs());
}

// SPEC v3 R11: lcyc's rows equal the clean oracle's, and a run over the work limit stops with the
// same eid, the smallest over the limit, whatever the thread count, the schedule or the range.
TEST_CASE("lcyc: rows or the smallest eid over the work limit equal the oracle's, any range, threads or schedule") {
  const std::vector<std::uint32_t> bins = {2, 3, 4, 5, 6, 7, 8, 9, 10};
  int stopped = 0;
  for (std::uint64_t seed = 0; seed < 40; ++seed) {
    const FuzzGraph fg = fuzz_graph(seed);
    const GraphIndex idx(fg.src, fg.dst, fg.ts, fg.n, SelfLoops::drop);
    const CleanOracle o({fg.src, fg.dst, fg.ts, fg.n});
    const std::uint64_t m = fg.src.size(), mid = m / 3;
    BlockParams p{fg.window, bins};
    p.work_limit = 20'000;
    const Outcome want = outcome([&] {
      std::vector<std::uint32_t> out(m * bins.size(), 0);
      o.mine(Block::lcyc, p, 10, 0, m, out.data());
      return out;
    });
    stopped += want.aborted != UINT64_MAX;
    for (int threads : {1, 4}) {
      omp_set_num_threads(threads);
      for (Schedule s : {Schedule::dynamic, Schedule::sorted}) {
        INFO("seed " << seed << " threads " << threads << " " << schedule_name(s));
        CHECK(outcome([&] { return mine(idx, Block::lcyc, p, 0, m, s); }) == want);
      }
    }
    const Outcome tail = outcome([&] { return mine(idx, Block::lcyc, p, mid, m, Schedule::sorted); });
    INFO("seed " << seed << " tail");
    if (want.aborted == UINT64_MAX)
      CHECK((tail.aborted == UINT64_MAX &&
             std::equal(tail.rows.begin(), tail.rows.end(), want.rows.begin() + std::ptrdiff_t(mid * bins.size()))));
    else if (want.aborted >= mid)
      CHECK(tail.aborted == want.aborted);
  }
  omp_set_num_threads(omp_get_num_procs());
  CHECK(stopped > 0);  // the limit is hit on some graphs and not on others
  CHECK(stopped < 30);
}
