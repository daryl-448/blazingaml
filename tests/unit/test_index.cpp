// T-CSR / P-CSR construction and every §5.3 primitive against naive scans (SPEC §13.1), on fuzz
// graphs: random multigraphs with ties, parallel edges and self-loops.
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <map>
#include <set>
#include <vector>

#include "blz/sg_marks.hpp"
#include "graph/fuzz_gen.hpp"
#include "graph/index.hpp"

using namespace blz;

namespace {

struct Lcg {
  std::uint64_t s;
  std::uint32_t below(std::uint32_t k) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return std::uint32_t((s >> 33) % k);
  }
};

// The naive list of x in one direction: (nbr, ts, eid) of its edges, in eid order.
struct Entry {
  std::uint32_t nbr;
  std::int32_t ts;
  std::uint32_t eid;
};
// `drop`: without the self-loops (SelfLoops::drop, SPEC v3 R1).
std::vector<Entry> naive_list(const FuzzGraph& g, std::uint32_t x, bool out, bool drop = false) {
  std::vector<Entry> l;
  for (std::uint32_t e = 0; e < g.src.size(); ++e)
    if ((out ? g.src[e] : g.dst[e]) == x && !(drop && g.src[e] == g.dst[e]))
      l.push_back({out ? g.dst[e] : g.src[e], g.ts[e], e});
  return l;
}

std::uint64_t self_loops(const FuzzGraph& g) {
  std::uint64_t k = 0;
  for (std::uint32_t e = 0; e < g.src.size(); ++e) k += g.src[e] == g.dst[e];
  return k;
}

bool in_bounds(const Entry& en, std::int64_t lo, std::int64_t hi, std::uint32_t max_eid) {
  return en.ts >= lo && en.ts <= hi && en.eid <= max_eid;
}

}  // namespace

// Under SelfLoops::drop the lists are the same without the self-loops, and m stays the stream's.
TEST_CASE("index: T-CSR lists are the eid-ordered incident edges, prev_same links equal neighbours") {
  for (std::uint64_t seed = 0; seed < 200; ++seed)
    for (const SelfLoops sl : {SelfLoops::keep, SelfLoops::drop}) {
      const bool drop = sl == SelfLoops::drop;
      const FuzzGraph fg = fuzz_graph(seed);
      const GraphIndex idx(fg.src, fg.dst, fg.ts, fg.n, sl);
      const GraphView& g = idx.view();
      REQUIRE(g.m == fg.src.size());
      for (bool out : {true, false}) {
        const TCsrView& t = out ? g.out : g.in;
        REQUIRE(t.off[fg.n] == fg.src.size() - (drop ? self_loops(fg) : 0));
        for (std::uint32_t x = 0; x < fg.n; ++x) {
          const auto want = naive_list(fg, x, out, drop);
          REQUIRE(t.off[x + 1] - t.off[x] == want.size());
          for (std::uint32_t k = 0; k < want.size(); ++k) {
            const std::uint32_t j = t.off[x] + k;
            INFO("seed " << seed << " drop " << drop << " x " << x << " k " << k);
            CHECK(t.nbr[j] == want[k].nbr);
            CHECK(t.ts[j] == want[k].ts);
            CHECK(t.eid[j] == want[k].eid);
            std::int32_t prev = -1;
            for (std::uint32_t q = 0; q < k; ++q)
              if (want[q].nbr == want[k].nbr) prev = std::int32_t(t.off[x] + q);
            CHECK(t.prev_same[j] == prev);
          }
        }
      }
    }
}

TEST_CASE("index: P-CSR holds each node's distinct neighbours by id, each with its eid-ordered run") {
  for (std::uint64_t seed = 0; seed < 200; ++seed)
    for (const SelfLoops sl : {SelfLoops::keep, SelfLoops::drop}) {
      const bool drop = sl == SelfLoops::drop;
      const FuzzGraph fg = fuzz_graph(seed);
      const GraphIndex idx(fg.src, fg.dst, fg.ts, fg.n, sl);
      for (bool out : {true, false}) {
        const PCsrView& p = out ? idx.view().pout : idx.view().pin;
        REQUIRE(p.run[p.off[fg.n]] == fg.src.size() - (drop ? self_loops(fg) : 0));
        for (std::uint32_t x = 0; x < fg.n; ++x) {
          std::map<std::uint32_t, std::vector<Entry>> want;
          for (const Entry& en : naive_list(fg, x, out, drop)) want[en.nbr].push_back(en);
          REQUIRE(p.off[x + 1] - p.off[x] == want.size());
          if (drop) CHECK(p.pair_exists(x, x, INT64_MIN, kNoUpper, kAnyEid) == kNoTs);
          std::uint32_t pair = p.off[x];
          for (const auto& [y, run] : want) {
            INFO("seed " << seed << " drop " << drop << " x " << x << " y " << y);
            CHECK(p.nbr[pair] == y);
            REQUIRE(p.run[pair + 1] - p.run[pair] == run.size());
            for (std::uint32_t k = 0; k < run.size(); ++k) {
              CHECK(p.run_ts[p.run[pair] + k] == run[k].ts);
              CHECK(p.run_eid[p.run[pair] + k] == run[k].eid);
            }
            ++pair;
          }
        }
      }
    }
}

TEST_CASE("primitives: range, distinct_first, pair_exists, pair_latest and the counts equal naive scans") {
  Lcg r{7};
  for (std::uint64_t seed = 0; seed < 300; ++seed) {
    const FuzzGraph fg = fuzz_graph(seed);
    const GraphIndex idx(fg.src, fg.dst, fg.ts, fg.n);
    const GraphView& g = idx.view();
    const std::int32_t T = fg.ts.back() + 1;
    for (int q = 0; q < 100; ++q) {
      const bool out = r.below(2) == 0;
      const TCsrView& t = out ? g.out : g.in;
      const PCsrView& pc = out ? g.pout : g.pin;
      const std::uint32_t x = r.below(fg.n);
      const std::int64_t lo = std::int64_t(r.below(std::uint32_t(T) + 4)) - 2;
      const std::int64_t hi = r.below(4) == 0 ? kNoUpper : lo + std::int64_t(r.below(std::uint32_t(T) + 2)) - 1;
      // kAnyEid: no eid bound (timestamp visibility, SPEC v2 §6.1).
      const std::uint32_t max_eid = r.below(5) == 0 ? kAnyEid : r.below(std::uint32_t(fg.src.size()) + 1);
      INFO("seed " << seed << " out " << out << " x " << x << " lo " << lo << " hi " << hi << " eid<= " << max_eid);
      const auto list = naive_list(fg, x, out);

      // range: exactly the entries within the bounds, as one contiguous run of x's list.
      const Range rg = t.range(x, lo, hi, max_eid);
      REQUIRE(rg.lo >= t.off[x]);
      REQUIRE(rg.hi <= t.off[x + 1]);
      REQUIRE(rg.lo <= rg.hi);
      std::uint32_t inside = 0;
      for (std::uint32_t k = 0; k < list.size(); ++k) {
        const bool want = in_bounds(list[k], lo, hi, max_eid);
        const std::uint32_t j = t.off[x] + k;
        CHECK(want == (j >= rg.lo && j < rg.hi));
        inside += want;
      }
      CHECK(rg.size() == inside);

      // distinct_first: each neighbour once, at its earliest in-range witness.
      std::map<std::uint32_t, std::int32_t> earliest;
      for (const Entry& en : list)
        if (in_bounds(en, lo, hi, max_eid) && !earliest.count(en.nbr)) earliest[en.nbr] = en.ts;
      std::map<std::uint32_t, std::int32_t> got;
      for (std::uint32_t j = rg.lo; j < rg.hi; ++j)
        if (t.distinct_first(j, rg.lo)) {
          CHECK(!got.count(t.nbr[j]));
          got[t.nbr[j]] = t.ts[j];
        }
      CHECK(got == earliest);

      // count_distinct / count_edges, excluding one node.
      const std::uint32_t skip = r.below(fg.n);
      std::uint32_t edges = 0;
      for (const Entry& en : list) edges += in_bounds(en, lo, hi, max_eid) && en.nbr != skip;
      auto keep = [&](std::uint32_t y) { return y != skip; };
      CHECK(count_edges(t, rg, keep) == edges);
      CHECK(count_distinct(t, rg, keep) == earliest.size() - earliest.count(skip));

      // pair_exists: the earliest in-bounds edge between x and y in this direction.
      for (std::uint32_t y = 0; y < fg.n; ++y) {
        std::int64_t want = kNoTs;
        for (const Entry& en : list)
          if (en.nbr == y && in_bounds(en, lo, hi, max_eid)) {
            want = en.ts;
            break;
          }
        CHECK(pc.pair_exists(x, y, lo, hi, max_eid) == want);
        // pair_latest (SPEC v2 §6.2): the latest in-bounds edge.
        std::int64_t latest = kNoTs;
        for (const Entry& en : list)
          if (en.nbr == y && in_bounds(en, lo, hi, max_eid)) latest = en.ts;
        CHECK(pc.pair_latest(x, y, lo, hi, max_eid) == latest);
      }
    }
  }
}

TEST_CASE("index: rejects an unsorted stream and out-of-range node ids") {
  const std::vector<std::uint32_t> src = {0, 1}, dst = {1, 0};
  const std::vector<std::int32_t> ts = {5, 4};
  for (IndexBuild m : {IndexBuild::serial, IndexBuild::parallel}) {
    CHECK_THROWS_AS(GraphIndex(src, dst, ts, 2, SelfLoops::keep, m), std::invalid_argument);
    const std::vector<std::int32_t> ok = {4, 5};
    CHECK_THROWS_AS(GraphIndex(src, dst, ok, 1, SelfLoops::keep, m), std::invalid_argument);
    CHECK_NOTHROW(GraphIndex(src, dst, ok, 2, SelfLoops::keep, m));
  }
}

TEST_CASE("index: parallel builder is byte-identical to serial on fuzz graphs, sparse-time, hubs and edge cases (H8)") {
  // Edge cases: empty graph (n=0, m=0), empty with nodes, and all-self-loops under drop.
  {
    const std::vector<std::uint32_t> empty_u;
    const std::vector<std::int32_t> empty_t;
    for (std::uint64_t n : {std::uint64_t(0), std::uint64_t(5)}) {
      const GraphIndex s(empty_u, empty_u, empty_t, n, SelfLoops::drop, IndexBuild::serial);
      const GraphIndex p(empty_u, empty_u, empty_t, n, SelfLoops::drop, IndexBuild::parallel);
      REQUIRE(p.built_parallel());
      REQUIRE(s.arrays_equal(p));
      REQUIRE(s.arrays_fnv1a() == p.arrays_fnv1a());
      REQUIRE(s.bytes() == p.bytes());
    }
    const std::vector<std::uint32_t> sl_u = {0, 2, 2, 1};
    const std::vector<std::int32_t> sl_t = {0, 1, 1, 2};
    for (SelfLoops sl : {SelfLoops::keep, SelfLoops::drop}) {
      const GraphIndex s(sl_u, sl_u, sl_t, 4, sl, IndexBuild::serial);
      const GraphIndex p(sl_u, sl_u, sl_t, 4, sl, IndexBuild::parallel);
      REQUIRE(p.built_parallel());
      REQUIRE(s.arrays_equal(p));
      REQUIRE(s.arrays_fnv1a() == p.arrays_fnv1a());
      REQUIRE(s.bytes() == p.bytes());
    }
  }
  // Dense and sparse fuzz graphs, both self-loop modes.
  for (std::uint64_t seed = 0; seed < 200; ++seed) {
    for (FuzzSetting st : {FuzzSetting::dense, FuzzSetting::sparse}) {
      const FuzzGraph fg = fuzz_graph(seed, st);
      for (SelfLoops sl : {SelfLoops::keep, SelfLoops::drop}) {
        const GraphIndex s(fg.src, fg.dst, fg.ts, fg.n, sl, IndexBuild::serial);
        const GraphIndex p(fg.src, fg.dst, fg.ts, fg.n, sl, IndexBuild::parallel);
        INFO("seed " << seed << " sparse " << (st == FuzzSetting::sparse) << " drop " << (sl == SelfLoops::drop));
        REQUIRE(p.built_parallel());
        REQUIRE(s.arrays_equal(p));
        REQUIRE(s.arrays_fnv1a() == p.arrays_fnv1a());
        REQUIRE(s.bytes() == p.bytes());
      }
    }
  }
  // Large hub (>= 2048 edges) with multi-byte node ids (n = 70,000) to exercise LSD radix sort and B > 1.
  {
    const std::uint32_t n = 70000;
    const std::uint32_t hub = 65537;
    std::vector<std::uint32_t> src, dst;
    std::vector<std::int32_t> ts;
    Lcg r{42};
    for (std::uint32_t i = 0; i < 9000; ++i) {
      const std::uint32_t u = (i % 3 == 0) ? hub : r.below(n);
      const std::uint32_t v = (i % 5 == 0) ? hub : r.below(n);
      src.push_back(u);
      dst.push_back(v);
      ts.push_back(std::int32_t(i / 4));
    }
    for (SelfLoops sl : {SelfLoops::keep, SelfLoops::drop}) {
      const GraphIndex s(src, dst, ts, n, sl, IndexBuild::serial);
      const GraphIndex p(src, dst, ts, n, sl, IndexBuild::parallel);
      REQUIRE(p.built_parallel());
      REQUIRE(s.arrays_equal(p));
      REQUIRE(s.arrays_fnv1a() == p.arrays_fnv1a());
      REQUIRE(s.bytes() == p.bytes());
    }
  }
}

// SG binding bits (SPEC v3 §5.3 H13): bit j of in_src_deg2 is set iff in.nbr[j] has >= 2 distinct
// out-neighbours, counted naively from the stream; the padding past in.off[n] is 0; both builders
// agree; and next_set_bit over the bits gives the naive first set position of every [j, hi).
TEST_CASE("index: SG binding bits are the in-list sources' out-degree test, from both builders (H13)") {
  const auto check = [](const std::vector<std::uint32_t>& src, const std::vector<std::uint32_t>& dst,
                        const std::vector<std::int32_t>& ts, std::uint64_t n, SelfLoops sl) {
    std::vector<std::set<std::uint32_t>> outs(n);
    for (std::size_t e = 0; e < src.size(); ++e)
      if (!(sl == SelfLoops::drop && src[e] == dst[e])) outs[src[e]].insert(dst[e]);
    for (IndexBuild b : {IndexBuild::serial, IndexBuild::parallel}) {
      const GraphIndex idx(src, dst, ts, n, sl, b);
      const GraphView& g = idx.view();
      const std::uint32_t len = g.in.off[n];
      REQUIRE(g.in_src_deg2 != nullptr);
      for (std::uint32_t j = 0; j < (len + 63) / 64 * 64; ++j) {
        const bool bit = (g.in_src_deg2[j / 64] >> (j % 64)) & 1;
        INFO("j " << j << " len " << len << " parallel " << (b == IndexBuild::parallel));
        REQUIRE(bit == (j < len && outs[g.in.nbr[j]].size() >= 2));
      }
      for (std::uint32_t x = 0; x < n; ++x) {
        const std::uint32_t a = g.in.off[x], z = g.in.off[x + 1];
        std::vector<std::uint32_t> next(z - a + 1, z);  // next[j - a]: the first set position >= j in x's list, or z
        for (std::uint32_t j = z; j-- > a;) next[j - a] = outs[g.in.nbr[j]].size() >= 2 ? j : next[j + 1 - a];
        for (std::uint32_t hi = a; hi <= z; ++hi)
          for (std::uint32_t j = a; j <= hi; ++j) {
            REQUIRE(next_set_bit(g.in_src_deg2, j, hi) == std::min(next[j - a], hi));
            REQUIRE(next_set_bit(nullptr, j, hi) == j);
          }
      }
    }
  };
  for (std::uint64_t seed = 0; seed < 200; ++seed)
    for (FuzzSetting st : {FuzzSetting::dense, FuzzSetting::sparse}) {
      const FuzzGraph fg = fuzz_graph(seed, st);
      for (SelfLoops sl : {SelfLoops::keep, SelfLoops::drop}) check(fg.src, fg.dst, fg.ts, fg.n, sl);
    }
  // A hub's in-list spans many words; most other sources have one out-edge, so the bits are mixed.
  const std::uint32_t n = 5000, hub = 4097;
  std::vector<std::uint32_t> src, dst;
  std::vector<std::int32_t> ts;
  Lcg r{7};
  for (std::uint32_t i = 0; i < 3000; ++i) {
    src.push_back(i % 7 == 0 ? r.below(40) : r.below(n));
    dst.push_back(i % 2 == 0 ? hub : r.below(n));
    ts.push_back(std::int32_t(i / 3));
  }
  for (SelfLoops sl : {SelfLoops::keep, SelfLoops::drop}) check(src, dst, ts, n, sl);
}
