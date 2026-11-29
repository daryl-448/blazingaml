// The generated CUDA backend (SPEC §7.5): launchers, trigger ranges and determinism (§8) against
// the CPU backend, each with every trigger on the heavy kernel, mixed, and every trigger on the
// light kernel; lcyc's work limit; bucketing. AC1's fast share and the metamorphic tests on
// clean_all are test_clean_cuda.cpp's. Built only with BLZ_ENABLE_CUDA; needs a GPU.
#include <catch2/catch_test_macros.hpp>
#include <string>
#include <vector>

#include "graph/fuzz_gen.hpp"
#include "graph/index.hpp"
#include "runtime/cpu_backend.hpp"
#include "runtime/cuda_backend.hpp"
#include "runtime/profile.hpp"

using namespace blz;

namespace {

constexpr std::uint32_t kThresholds[] = {0, 2, kAllLight};  // all heavy, mixed, all light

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

// Every registered pattern of block b.
std::span<const PatternInfo* const> patterns(Block b) {
  static const Profile reg = clean_registry_profile();
  return reg.find(b)->patterns;
}

std::vector<std::uint32_t> mine_gpu(CudaMiner& miner, const DeviceGraph& dg, Block b, const BlockParams& p,
                                    std::uint64_t first, std::uint64_t last, std::uint32_t h) {
  std::vector<std::uint32_t> out((last - first) * block_cols(p), 0xdeadbeef);
  miner.mine(dg, patterns(b), p, first, last, h, out.data());
  return out;
}

std::vector<std::uint32_t> mine_host(const GraphIndex& idx, Block b, const BlockParams& p) {
  TriggerSel all;
  all.last = idx.view().m;
  std::vector<std::uint32_t> out(all.last * block_cols(p), 0);
  mine_cpu(idx.view(), patterns(b), p, all, Schedule::dynamic, out.data());
  return out;
}

}  // namespace

TEST_CASE("cuda: the registry has launchers for every pattern") {
  REQUIRE(cuda_built());
  for (const PatternInfo& p : registered_patterns()) {
    INFO(p.name);
    CHECK(p.cuda != nullptr);
    CHECK(p.cuda_bucket != nullptr);
  }
}

// SPEC §8: CUDA rows equal the CPU's, for any trigger range and threshold, and repeat exactly. On
// an index without self-loops (SPEC v3 R1) too, whose lists are shorter than m.
TEST_CASE("cuda backend rows equal the cpu backend's for any trigger range and threshold") {
  CudaMiner miner;
  for (std::uint64_t seed = 100; seed < 130; ++seed)
    for (const SelfLoops sl : {SelfLoops::keep, SelfLoops::drop}) {
      const FuzzGraph fg = fuzz_graph(seed);
      const GraphIndex idx(fg.src, fg.dst, fg.ts, fg.n, sl);
      const DeviceGraph dg(idx.view());
      const std::uint64_t m = fg.src.size(), mid = m / 3;
      const BlockParams p{fg.window, {2, 3, 4, 5, 6, 8}};
      for (Block b : kAllBlocks) {
        if (b == Block::lcyc) continue;  // needs a work limit: the next test
        const std::vector<std::uint32_t> cpu = mine_host(idx, b, p);
        for (std::uint32_t h : kThresholds) {
          INFO("seed " << seed << " drop " << (sl == SelfLoops::drop) << " " << block_name(b) << " H=" << h);
          CHECK(mine_gpu(miner, dg, b, p, 0, m, h) == cpu);
          CHECK(mine_gpu(miner, dg, b, p, 0, m, h) == cpu);
          const auto tail = mine_gpu(miner, dg, b, p, mid, m, h);
          CHECK(std::equal(tail.begin(), tail.end(), cpu.begin() + std::ptrdiff_t(mid * p.bins.size())));
          CHECK(mine_gpu(miner, dg, b, p, mid, mid, h).empty());
        }
      }
    }
}

// SPEC v3 R11: lcyc's CUDA rows equal the CPU's at every threshold, and a run over the work limit
// stops with the CPU's eid, the smallest over the limit.
TEST_CASE("lcyc: cuda rows or the smallest eid over the work limit equal the cpu's, every threshold") {
  CudaMiner miner;
  const std::vector<std::uint32_t> bins = {2, 3, 4, 5, 6, 7, 8, 9, 10};
  int stopped = 0;
  for (std::uint64_t seed = 0; seed < 40; ++seed) {
    const FuzzGraph fg = fuzz_graph(seed);
    const GraphIndex idx(fg.src, fg.dst, fg.ts, fg.n, SelfLoops::drop);
    const DeviceGraph dg(idx.view());
    const std::uint64_t m = fg.src.size();
    BlockParams p{fg.window, bins};
    p.work_limit = 20'000;
    const Outcome want = outcome([&] { return mine_host(idx, Block::lcyc, p); });
    stopped += want.aborted != UINT64_MAX;
    for (std::uint32_t h : kThresholds) {
      INFO("seed " << seed << " H=" << h);
      CHECK(outcome([&] { return mine_gpu(miner, dg, Block::lcyc, p, 0, m, h); }) == want);
    }
  }
  CHECK(stopped > 0);
  CHECK(stopped < 30);
}

// Bucketing: every trigger goes to exactly one kernel, once per pattern of the block.
TEST_CASE("cuda bucketing sends every trigger to one kernel per pattern") {
  std::vector<std::uint32_t> src(40, 1), dst(40, 2);
  std::vector<std::int32_t> ts(40);
  for (int i = 0; i < 40; ++i) ts[std::size_t(i)] = i;
  const GraphIndex idx(src, dst, ts, 3, SelfLoops::drop);  // 40 parallel edges 1 -> 2, one second apart
  const DeviceGraph dg(idx.view());
  CudaMiner miner;
  std::vector<std::uint32_t> out(40, 0);
  for (std::uint32_t h : {0u, 10u, kAllLight}) {
    const CudaBlockTiming deg = miner.mine(dg, patterns(Block::deg_in), {1000, {2}}, 0, 40, h, out.data());
    CHECK(deg.light + deg.heavy == 40);
    CHECK(deg.heavy == (h == 0 ? 40 : h == 10 ? 31 : 0));  // trigger e's window holds e + 1 edges
    CHECK(out[0] == 0);
    CHECK(out[39] == 1);
    const CudaBlockTiming sg = miner.mine(dg, patterns(Block::sg), {1000, {2}}, 0, 40, h, out.data());
    CHECK(sg.light + sg.heavy == 80);  // clean_sg_gather and clean_sg_scatter
  }
}
