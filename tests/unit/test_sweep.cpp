// The sweep lowering (SPEC v2 §7.1, D-29) and the ablation helpers (§7.2): the sweep drivers of
// the library's fan and degree patterns against their per-trigger plan (<pattern>_trigger, the
// body CUDA runs) as count rows (SPEC v3 R7) on the loop-free index (R1), for trigger ranges and
// samples, and sweep_count against the §5.3 primitives on lists with ties, repeated neighbours
// and self-loops, under both visibilities; and the batched row scatter (SPEC v3 §5.3 H12).
#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include <omp.h>

#include "blz/ablation.hpp"
#include "blz/row_scatter.hpp"
#include "blz/sweep.hpp"
#include "clean_deg_in.hpp"
#include "clean_deg_out.hpp"
#include "clean_fan_in.hpp"
#include "clean_fan_out.hpp"
#include "graph/fuzz_gen.hpp"
#include "graph/index.hpp"
#include "runtime/triggers.hpp"

using namespace blz;

namespace {

// A dense multigraph in stream order: few nodes and few distinct timestamps, so lists are long,
// with many ties and repeated neighbours, and some self-loops.
struct Graph {
  std::vector<std::uint32_t> src, dst;
  std::vector<std::int32_t> ts;
  std::uint32_t n = 0;
};

Graph dense_graph(std::uint64_t seed) {
  std::uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
  auto next = [&] {
    s ^= s >> 12, s ^= s << 25, s ^= s >> 27;
    return s * 2685821657736338717ull;
  };
  Graph g;
  g.n = 2 + std::uint32_t(next() % 6);
  const std::uint32_t m = 1 + std::uint32_t(next() % 300);
  std::int32_t t = 0;
  for (std::uint32_t i = 0; i < m; ++i) {
    t += std::int32_t(next() % 3);  // steps of 0, 1 or 2: many ties
    g.src.push_back(std::uint32_t(next() % g.n));
    g.dst.push_back(std::uint32_t(next() % g.n));
    g.ts.push_back(t);
  }
  return g;
}

// A count pattern (SPEC v3 R7) on the loop-free index (R1), under timestamp visibility (R3).
struct Pattern {
  const char* name;
  void (*cpu)(const GraphView&, const Params&, std::span<const std::uint32_t>, BlockOut&, int);
  void (*trigger)(const GraphView&, const Params&, std::uint32_t, RowSink&);
};

const Pattern kPatterns[] = {
    {"clean_fan_in", &gen::clean_fan_in_cpu, &gen::clean_fan_in_trigger<RowSink>},
    {"clean_fan_out", &gen::clean_fan_out_cpu, &gen::clean_fan_out_trigger<RowSink>},
    {"clean_deg_in", &gen::clean_deg_in_cpu, &gen::clean_deg_in_trigger<RowSink>},
    {"clean_deg_out", &gen::clean_deg_out_cpu, &gen::clean_deg_out_trigger<RowSink>},
};

// Rows of the selected triggers: by the sweep driver, and by the per-trigger plan. `batch`: into
// zeroed rows through RowScatter (H12; a range only).
std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>> both(const Pattern& pat, const GraphView& g,
                                                                       const Params& params, const TriggerSel& sel,
                                                                       bool batch = false) {
  std::vector<std::uint32_t> sweep(sel.rows(), 0), each(sel.rows(), 0);
  BlockOut out{sweep.data(), sel.first, nullptr, 1, true, 0, sel.sampled ? sel.eids.data() : nullptr,
               sel.sampled ? sel.eids.size() : 0, sel.last};
  out.zeroed = out.batch = batch;
  pat.cpu(g, params, {}, out, 1);
  for (std::uint64_t r = 0; r < sel.rows(); ++r) {
    RowSink sink{each.data() + r, nullptr, 1, true};
    pat.trigger(g, params, sel.eid(r), sink);
  }
  return {sweep, each};
}

}  // namespace

TEST_CASE("sweep: the library's fan and degree patterns are planned as sweeps") {
  for (const PatternInfo& p : registered_patterns()) {
    const std::string name = p.name;
    const bool fan_deg = name == "clean_fan_in" || name == "clean_fan_out" || name == "clean_deg_in" ||
                         name == "clean_deg_out";
    INFO(name);
    CHECK(p.cpu_sweep == fan_deg);
  }
  CHECK(disabled_optimizations().empty());
}

TEST_CASE("sweep: the drivers equal the per-trigger plan, every window, ranges and samples") {
  // A few threads: the fast suite runs tests in parallel, and the lists are short.
  const int threads = omp_get_max_threads();
  int graphs = 0;
  for (std::uint64_t seed = 0; seed < 300; ++seed) {
    const Graph dg = dense_graph(seed);
    const FuzzGraph fg = fuzz_graph(seed);
    for (int which = 0; which < 2; ++which) {
      const auto& src = which ? fg.src : dg.src;
      const auto& dst = which ? fg.dst : dg.dst;
      const auto& ts = which ? fg.ts : dg.ts;
      const std::uint32_t n = which ? fg.n : dg.n;
      const GraphIndex loop_free(src, dst, ts, n, SelfLoops::drop);
      const std::uint64_t m = src.size();
      std::vector<TriggerSel> sels;
      sels.push_back(select_triggers("all", m, {}));
      sels.push_back(select_triggers("range:" + std::to_string(m / 3) + ":" + std::to_string(m - m / 4), m, {}));
      sels.push_back(select_triggers("sample:30:" + std::to_string(seed), m, {}));
      ++graphs;
      for (std::int64_t span : {std::int64_t(0), std::int64_t(1), std::int64_t(3), std::int64_t(which ? fg.window : 25),
                                std::int64_t(1) << 40})
        for (const Pattern& pat : kPatterns)
          for (const TriggerSel& sel : sels)
            for (int t : {1, 3})
              for (const bool batch : {false, true}) {
                if (batch && sel.sampled) continue;
                omp_set_num_threads(t);
                const auto [sweep, each] = both(pat, loop_free.view(), Params{span}, sel, batch);
                INFO(pat.name << " seed " << seed << (which ? " fuzz" : " dense") << " span " << span << " triggers "
                              << sel.spec << " threads " << t << (batch ? " batched" : ""));
                REQUIRE(sweep == each);
              }
    }
  }
  omp_set_num_threads(threads);
  CHECK(graphs == 600);
}

TEST_CASE("sweep: sweep_count equals the primitives with a closed bound and a neighbour filter") {
  const std::vector<std::uint32_t> kBins = {2, 3, 4, 6, 9};
  const int threads = omp_get_max_threads();
  omp_set_num_threads(2);
  for (std::uint64_t seed = 0; seed < 200; ++seed) {
    const Graph dg = dense_graph(seed + 1000);
    const GraphIndex index(dg.src, dg.dst, dg.ts, dg.n);
    const GraphView& g = index.view();
    const std::uint64_t m = dg.src.size();
    const std::uint32_t nb = std::uint32_t(kBins.size());
    for (std::int64_t span : {0, 2, 7}) {
      const auto lower = [&](std::int64_t t) { return t - span; };  // closed
      const auto keep = [](std::uint32_t, std::uint32_t y) { return y % 3 != 1; };
      for (bool distinct : {false, true}) {
        std::vector<std::uint32_t> got(m * nb, 0), want(m * nb, 0);
        BlockOut out{got.data(), 0, kBins.data(), nb, false, 0, nullptr, 0, m};
        const auto emit = [](std::uint32_t, std::uint32_t, std::int64_t, std::int64_t c, RowSink& s) {
          s.emit(c + 1, 2);
        };  // a size other than the count
        if (distinct) sweep_count<true>(g, g.in, out, lower, keep, emit);
        else sweep_count<false>(g, g.in, out, lower, keep, emit);
        for (std::uint32_t e = 0; e < m; ++e) {
          const std::int64_t t = g.ts[e];
          const Range r = g.in.range(g.dst[e], t - span, t, kAnyEid);
          const auto k = [](std::uint32_t y) { return y % 3 != 1; };
          const std::int64_t c = distinct ? count_distinct(g.in, r, k) : count_edges(g.in, r, k);
          RowSink s{want.data() + e * nb, kBins.data(), nb};
          s.emit(c + 1, 2);
        }
        INFO("seed " << seed << " span " << span << " distinct " << distinct);
        REQUIRE(got == want);
      }
    }
  }
  omp_set_num_threads(threads);
}

TEST_CASE("sweep: a direct store into a zeroed count row equals adding into it for negative sizes too (H3)") {
  for (const std::int64_t size : {std::int64_t(-3), std::int64_t(-1), std::int64_t(0), std::int64_t(1), std::int64_t(5),
                                  std::int64_t(UINT32_MAX), std::int64_t(UINT32_MAX) + 1}) {
    std::uint32_t added = 0, stored = 0;
    RowSink add{&added, nullptr, 1, true};
    RowSink store{&stored, nullptr, 1, true, 0, 0, false, true};
    add.emit(size, 0);
    store.emit(size, 0);
    CHECK(stored == added);
    CHECK(store.saturated == add.saturated);
  }
}

TEST_CASE("sweep: heavy nodes (>= kHeavySweepLen) and direct zeroed writes equal per-trigger (H3)") {
  const std::uint32_t n = 128;
  const std::uint32_t hub = 100;
  std::vector<std::uint32_t> src, dst;
  std::vector<std::int32_t> ts;
  const std::uint32_t heavy_edges = kHeavySweepLen + 150;
  for (std::uint32_t i = 0; i < heavy_edges; ++i) {
    src.push_back(hub);
    dst.push_back((i % (n - 1)) + (i % (n - 1) >= hub ? 1u : 0u));
    ts.push_back(std::int32_t(i / 3));  // 3-way timestamp ties
  }
  for (std::uint32_t i = 0; i < 400; ++i) {
    src.push_back(i % 20);
    dst.push_back(hub);
    ts.push_back(std::int32_t(heavy_edges / 3 + i / 2));
  }
  const GraphIndex loop_free(src, dst, ts, n, SelfLoops::drop);
  const std::uint64_t m = src.size();
  const TriggerSel all = select_triggers("all", m, {});
  const TriggerSel rng = select_triggers("range:500:" + std::to_string(m - 300), m, {});
  // A fixed team of 4 threads (H12: their buffers fill and flush concurrently), whatever the limit.
  const int threads = omp_get_max_threads();
  omp_set_num_threads(4);
  for (const Pattern& pat : kPatterns) {
    for (const TriggerSel& sel : {all, rng}) {
      for (const bool batch : {false, true}) {
        SweepStats stats;
        Params p{50};
        p.sweep_stats = &stats;
        std::vector<std::uint32_t> got(sel.rows(), 0), want(sel.rows(), 0);
        BlockOut out{got.data(), sel.first, nullptr, 1, true, 0, nullptr, 0, sel.last};
        out.zeroed = true;
        out.batch = batch;
        pat.cpu(loop_free.view(), p, {}, out, 1);
        for (std::uint64_t r = 0; r < sel.rows(); ++r) {
          RowSink sink{want.data() + r, nullptr, 1, true};
          pat.trigger(loop_free.view(), Params{50}, sel.eid(r), sink);
        }
        INFO(pat.name << " " << sel.spec << (batch ? " batched" : ""));
        REQUIRE(got == want);
        CHECK(stats.direct_writes == sel.rows());
        CHECK(stats.batched_rows == (batch ? sel.rows() : 0));
        CHECK(stats.tie_skipped > 0);
        if (std::string_view(pat.name).find("deg") != std::string_view::npos)
          CHECK(stats.range_rank_rows == sel.rows());
      }
    }
  }
  omp_set_num_threads(threads);
}

TEST_CASE("sweep: RowScatter leaves each put row its value and the rest unchanged, on 4 threads (H12)") {
  const int threads = omp_get_max_threads();
  omp_set_num_threads(4);
  std::uint64_t s = 7;
  const auto next = [&] {
    s ^= s >> 12, s ^= s << 25, s ^= s >> 27;
    return s * 2685821657736338717ull;
  };
  for (const std::uint32_t rows : {0u, 1u, 5u, 64u, 1000u, 70'000u, 300'000u}) {
    // Every third row stays unput; the others are put once, in a random order split across threads.
    std::vector<std::uint32_t> order;
    for (std::uint32_t r = 0; r < rows; ++r)
      if (r % 3 != 2) order.push_back(r);
    for (std::size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[next() % i]);
    std::vector<std::uint32_t> got(rows, 9), want(rows, 9);
    for (const std::uint32_t r : order) want[r] = r * 7 + 1;
    RowScatter scatter(got.data(), rows);
#pragma omp parallel
    {
      RowScatter::Writer w(scatter);
#pragma omp for schedule(dynamic, 97)
      for (std::int64_t i = 0; i < std::int64_t(order.size()); ++i) w.put(order[std::size_t(i)], order[std::size_t(i)] * 7 + 1);
      w.flush();
#pragma omp barrier
#pragma omp for schedule(dynamic, 1)
      for (std::int64_t p = 0; p < std::int64_t(scatter.parts()); ++p) scatter.apply(std::uint32_t(p));
    }
    INFO("rows " << rows << " shift " << RowScatter::part_shift(rows));
    CHECK(scatter.ok());
    REQUIRE(got == want);
  }
  CHECK(RowScatter::part_shift(31'898'238) == 17);  // HI-Medium: 244 partitions of 2^17 rows
  // A row put twice overflows its partition: nothing is written and ok() is false.
  for (const std::uint32_t rows : {1u, 40u, 5000u}) {
    std::vector<std::uint32_t> got(rows, 9);
    RowScatter scatter(got.data(), rows);
    {
      RowScatter::Writer w(scatter);
      for (std::uint32_t r = 0; r < rows; ++r) w.put(r, 1);
      w.put(rows - 1, 2);
      w.flush();
    }
    for (std::uint32_t p = 0; p < scatter.parts(); ++p) scatter.apply(p);
    INFO("rows " << rows);
    CHECK(!scatter.ok());
    CHECK(got == std::vector<std::uint32_t>(rows, 9));
  }
  omp_set_num_threads(threads);
}

TEST_CASE("ablation: DistinctSet inserts each id once and clears in O(size)") {
  DistinctSet ds;
  std::set<std::uint32_t> ref;
  std::uint64_t s = 7;
  for (int round = 0; round < 50; ++round) {
    ds.clear();
    ref.clear();
    const int k = round % 7 == 0 ? 5000 : 40;
    for (int i = 0; i < k; ++i) {
      s = s * 6364136223846793005ull + 1442695040888963407ull;
      std::uint32_t y = std::uint32_t(s >> 33) % (round % 2 ? 100 : 1000000);
      if (i % 11 == 0) y = UINT32_MAX - 1 - y % 100;  // large ids too; UINT32_MAX is never a node id
      CHECK(ds.insert(y) == ref.insert(y).second);
    }
    CHECK(ds.size() == ref.size());
  }
}
