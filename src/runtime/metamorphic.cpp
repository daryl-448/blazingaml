#include "runtime/metamorphic.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

#include "graph/fuzz_gen.hpp"
#include "graph/index.hpp"
#include "oracle/clean_oracle.hpp"
#include "runtime/clean_vstats.hpp"
#include "runtime/cpu_backend.hpp"
#include "runtime/cuda_backend.hpp"
#include "runtime/fusion.hpp"

namespace blz {

namespace {

struct Rng {  // splitmix64, as in graph/fuzz_gen.cpp
  std::uint64_t s;
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  std::uint64_t below(std::uint64_t k) { return next() % k; }
};

struct Graph {
  std::vector<std::uint32_t> src, dst;
  std::vector<std::int32_t> ts;
  std::uint32_t n = 0;
  std::vector<double> amount;  // vstats only
  std::uint64_t m() const { return src.size(); }
};

using BlockBins = std::array<std::vector<std::uint32_t>, kAllBlocks.size()>;

// A graph's rows on one backend, rows[r][block] for run r: the oracle and cpu have one run, cuda one
// per light/heavy threshold (runs[r]). A block that reached the work limit in
// some run is limited: inconclusive (SPEC v3 R11), its rows are not compared.
struct Mined {
  std::vector<std::array<std::vector<std::uint32_t>, kAllBlocks.size()>> rows;
  std::array<bool, kAllBlocks.size()> limited{};
  std::vector<double> vs;  // the profile's vstats, once: they have no threshold
  std::uint64_t vs_sides = 0;
  CpuBlockTiming cpu;  // the cpu backend's filter counters, summed over the blocks
};

Mined mine_all(const Graph& g, const Profile& prof, Backend be, std::int32_t window, const BlockBins& bins,
               std::uint64_t work_limit, std::span<const std::uint32_t> runs, CudaMiner* miner) {
  const std::uint64_t m = g.m();
  std::optional<CleanOracle> oracle;
  std::optional<GraphIndex> index;
  std::optional<DeviceGraph> dg;
  if (be == Backend::oracle) oracle.emplace(EdgeStream{g.src, g.dst, g.ts, g.n}, g.amount);
  else index.emplace(g.src, g.dst, g.ts, g.n, SelfLoops::drop);
  if (miner) dg.emplace(index->view());
  TriggerSel all;
  all.last = m;
  Mined out;
  if (prof.vstats) {
    out.vs.resize(m * kVstatsCols);
    if (oracle) {
      oracle->vstats(window, 0, m, out.vs.data());
    } else {
      CleanVstats cv(index->view(), g.amount, window, dg ? &*dg : nullptr);
      cv.rows(all, out.vs.data());
      out.vs_sides = cv.sides();
    }
  }
  out.rows.resize(runs.size());
  if (be == Backend::cpu) {
    // Group matching SG+sg_ord blocks into CPU fused units (SPEC v3 §5.3 H10) so metamorphic runs
    // exercise the fused path and record its path hits.
    std::vector<ProfileBlock> pbs;
    pbs.reserve(prof.blocks.size());
    for (const ProfileBlock& pb : prof.blocks) {
      ProfileBlock q = pb;
      q.params = BlockParams{window, bins[int(pb.block)]};
      q.params.work_limit = work_limit;
      pbs.push_back(std::move(q));
    }
    std::vector<const ProfileBlock*> ptrs;
    ptrs.reserve(pbs.size());
    for (const ProfileBlock& pb : pbs) ptrs.push_back(&pb);
    const std::vector<MiningUnit> units = cpu_units(ptrs, true);
    for (const MiningUnit& u : units) {
      if (u.fusion) {
        const std::size_t nslots = u.blocks.size();
        std::vector<const BlockParams*> pp(nslots);
        std::vector<std::uint32_t*> outs(nslots);
        for (std::size_t sl = 0; sl < nslots; ++sl) {
          const ProfileBlock& pb = *u.blocks[sl];
          std::vector<std::uint32_t>& r = out.rows[0][int(pb.block)];
          r.assign(m * block_cols(pb.params), 0);
          pp[sl] = &pb.params;
          outs[sl] = r.data();
        }
        const CpuFusedTiming ft =
            mine_cpu_fused(index->view(), *u.fusion, pp, u.extra, all, Schedule::dynamic, outs);
        out.cpu.sg_triggers_filtered += ft.fused.sg_triggers_filtered;
        out.cpu.sg_bindings_filtered += ft.fused.sg_bindings_filtered;
        out.cpu.sg_marks_skipped += ft.fused.sg_marks_skipped;
        out.cpu.sg_bits_skipped += ft.fused.sg_bits_skipped;
        out.cpu.cpu_fuse_triggers += ft.fused.cpu_fuse_triggers;
        out.cpu.cpu_fuse_bindings += ft.fused.cpu_fuse_bindings;
        for (const CpuBlockTiming& st : ft.slots) {
          out.cpu.sg_triggers_filtered += st.sg_triggers_filtered;
          out.cpu.sg_bindings_filtered += st.sg_bindings_filtered;
          out.cpu.sg_marks_skipped += st.sg_marks_skipped;
          out.cpu.sg_bits_skipped += st.sg_bits_skipped;
        }
        continue;
      }
      const ProfileBlock& pb = *u.blocks.front();
      std::vector<std::uint32_t>& r = out.rows[0][int(pb.block)];
      r.assign(m * block_cols(pb.params), 0);
      try {
        const CpuBlockTiming ti =
            mine_cpu(index->view(), pb.patterns, pb.params, all, Schedule::dynamic, r.data(), nullptr, true);
        out.cpu.slab_triggers_filtered += ti.slab_triggers_filtered;
        out.cpu.slab_bindings_filtered += ti.slab_bindings_filtered;
        out.cpu.sg_triggers_filtered += ti.sg_triggers_filtered;
        out.cpu.sg_bindings_filtered += ti.sg_bindings_filtered;
        out.cpu.sg_marks_skipped += ti.sg_marks_skipped;
        out.cpu.sg_bits_skipped += ti.sg_bits_skipped;
        out.cpu.sweep_direct_writes += ti.sweep_direct_writes;
        out.cpu.sweep_tie_skipped += ti.sweep_tie_skipped;
        out.cpu.sweep_range_rank_rows += ti.sweep_range_rank_rows;
      } catch (const WorkLimitExceeded&) {
        out.limited[int(pb.block)] = true;
      }
    }
    return out;
  }
  for (std::size_t t = 0; t < runs.size(); ++t)
    for (const ProfileBlock& pb : prof.blocks) {
      BlockParams p{window, bins[int(pb.block)]};
      p.work_limit = work_limit;
      std::vector<std::uint32_t>& r = out.rows[t][int(pb.block)];
      r.assign(m * block_cols(p), 0);
      try {
        switch (be) {
          case Backend::oracle:
            // check_profile_backend holds for the profiles under test, so an sg block of one pattern
            // is the order-relaxation bound, the gather role alone (the oracle's sg is both roles).
            if (pb.block == Block::sg && pb.patterns.size() == 1) oracle->mine_sg_gather(p, 0, m, r.data());
            else oracle->mine(pb.block, p, prof.k_max, 0, m, r.data());
            break;
          case Backend::cpu:
            break;
          case Backend::cuda: miner->mine(*dg, pb.patterns, p, 0, m, runs[t], r.data()); break;
        }
      } catch (const WorkLimitExceeded&) {
        out.limited[int(pb.block)] = true;
      }
    }
  return out;
}

}  // namespace

const char* meta_test_name(MetaTest t) {
  switch (t) {
    case MetaTest::prefix_closure: return "prefix_closure";
    case MetaTest::relabeling: return "relabeling";
    case MetaTest::time_shift: return "time_shift";
    case MetaTest::order_relaxation: return "order_relaxation";
    case MetaTest::tie_permutation: return "tie_permutation";
    case MetaTest::duplicate_uvt: return "duplicate_uvt";
  }
  return "?";
}

// Tie permutation and duplicate (u, v, t) (SPEC v3 R3a, R3b): a trigger at t sees exactly the edges
// with t' <= t, so every window is fixed by the timestamps, and every clean rule reads only the
// (u, v, t) of the trigger and of its window edges, never the eid order inside a timestamp.
bool meta_test_applies(MetaTest t, const Profile& prof) {
  return t != MetaTest::order_relaxation || prof.find(Block::sg_ord) != nullptr;
}

MetamorphicResult metamorphic(const Profile& prof, Backend be, std::uint64_t s0, std::uint64_t s1,
                              std::span<const std::uint32_t> bins, std::span<const std::uint32_t> thresholds,
                              std::uint64_t work_limit, FuzzSetting setting) {
  check_profile_backend(prof, be);
  const bool gpu = be == Backend::cuda;
  if (gpu && thresholds.empty()) throw std::invalid_argument("metamorphic: cuda needs thresholds");
  const std::vector<std::uint32_t> runs = gpu ? std::vector<std::uint32_t>(thresholds.begin(), thresholds.end())
                                              : std::vector<std::uint32_t>{0};
  BlockBins block_bins;
  for (const ProfileBlock& pb : prof.blocks) try {
      block_bins[int(pb.block)] = fuzz_bins(pb, bins);
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument(std::string("metamorphic: ") + e.what());
    }
  // Order relaxation: clean_sg_gather alone (SPEC v3 R6), at sg_ord's window and bins, mined by the
  // same backend.
  std::optional<Profile> gather;
  BlockBins gather_bins;
  if (meta_test_applies(MetaTest::order_relaxation, prof)) {
    const PatternInfo* sg_gather = nullptr;
    for (const PatternInfo& pi : registered_patterns())
      if (std::string_view(pi.name) == "clean_sg_gather") sg_gather = &pi;
    if (!sg_gather) throw std::runtime_error("metamorphic: order relaxation needs the pattern clean_sg_gather");
    gather = prof;
    gather->blocks = {ProfileBlock{Block::sg, {sg_gather}, prof.find(Block::sg_ord)->params, prof.file}};
    gather->vstats.reset();
    gather_bins[int(Block::sg)] = block_bins[int(Block::sg_ord)];
  }
  MetamorphicResult res;
  std::optional<CudaMiner> miner;
  if (gpu) miner.emplace();

  auto one_graph = [&](std::uint64_t seed, MetamorphicResult& out) {
    const FuzzGraph fg = fuzz_graph(seed, setting);
    Graph base{fg.src, fg.dst, fg.ts, fg.n, fuzz_amounts(seed, fg.src.size())};
    const std::uint64_t m = base.m();
    CudaMiner* mp = miner ? &*miner : nullptr;
    const Mined want = mine_all(base, prof, be, fg.window, block_bins, work_limit, runs, mp);
    // R11: a block the base graph limits is inconclusive for this graph, so the transformed graphs
    // leave it out.
    std::array<bool, kAllBlocks.size()> limited = want.limited;
    Profile live = prof;
    std::erase_if(live.blocks, [&](const ProfileBlock& pb) { return limited[int(pb.block)]; });
    const auto mine = [&](const Graph& g, const Profile& p, const BlockBins& bb) {
      return mine_all(g, p, be, fg.window, bb, work_limit, runs, mp);
    };
    Rng rng{seed ^ 0x6d657461ULL};  // "meta"
    bool bad = false;
    // Rows of `got` vs the base's, for every block the base completed: got's eid e < rows is the
    // base's eid base_of[e], or e without `base_of`.
    auto compare = [&](MetaTest test, const Mined& got, std::uint64_t rows,
                       const std::vector<std::uint64_t>* base_of = nullptr) {
      for (std::size_t t = 0; t < want.rows.size(); ++t)
        for (const ProfileBlock& pb : live.blocks) {
          if (want.limited[int(pb.block)] || got.limited[int(pb.block)]) {
            limited[int(pb.block)] = true;
            continue;
          }
          const auto& w = want.rows[t][int(pb.block)];
          const auto& g = got.rows[t][int(pb.block)];
          const std::size_t nb = block_cols(block_bins[int(pb.block)]);
          for (std::uint64_t e = 0; e < rows; ++e)
            if (!std::equal(g.begin() + std::ptrdiff_t(e * nb), g.begin() + std::ptrdiff_t((e + 1) * nb),
                            w.begin() + std::ptrdiff_t((base_of ? (*base_of)[e] : e) * nb))) {
              ++out.mismatched_rows[int(test)][int(pb.block)];
              bad = true;
            }
          out.rows_compared[int(test)] += rows;
        }
      if (!live.vstats) return;
      for (std::uint64_t e = 0; e < rows; ++e)
        if (std::memcmp(got.vs.data() + e * kVstatsCols, want.vs.data() + (base_of ? (*base_of)[e] : e) * kVstatsCols,
                        kVstatsCols * sizeof(double)) != 0) {
          ++out.vstats_mismatched_rows[int(test)];
          bad = true;
        }
      out.rows_compared[int(test)] += rows;
    };

    for (int cut = 0; cut < 2; ++cut) {
      std::uint64_t k = 1 + rng.below(m - 1);  // m >= 5
      while (k < m && base.ts[k] == base.ts[k - 1]) ++k;
      Graph pre{{base.src.begin(), base.src.begin() + std::ptrdiff_t(k)},
                {base.dst.begin(), base.dst.begin() + std::ptrdiff_t(k)},
                {base.ts.begin(), base.ts.begin() + std::ptrdiff_t(k)},
                base.n,
                {base.amount.begin(), base.amount.begin() + std::ptrdiff_t(k)}};
      compare(MetaTest::prefix_closure, mine(pre, live, block_bins), k);
    }

    std::vector<std::uint32_t> perm(base.n);
    std::iota(perm.begin(), perm.end(), 0u);
    for (std::uint32_t i = base.n - 1; i > 0; --i) std::swap(perm[i], perm[rng.below(i + 1)]);
    Graph rel = base;
    for (std::uint64_t e = 0; e < m; ++e) {
      rel.src[e] = perm[base.src[e]];
      rel.dst[e] = perm[base.dst[e]];
    }
    compare(MetaTest::relabeling, mine(rel, live, block_bins), m);

    const std::int32_t shift = std::int32_t(1 + rng.below(std::uint64_t(1) << 30));
    Graph sh = base;
    for (auto& t : sh.ts) t += shift;
    compare(MetaTest::time_shift, mine(sh, live, block_bins), m);

    if (gather) {
      // Per row, sg_ordered's instances (the sum over its bins) are at most sg_gather's: ordering
      // only removes sources and intermediates (SPEC v2 §3.4). Bins are not compared.
      const Mined g = mine(base, *gather, gather_bins);
      const std::size_t nb = block_cols(gather_bins[int(Block::sg)]);
      for (std::size_t t = 0; t < want.rows.size(); ++t) {
        const auto& ord = want.rows[t][int(Block::sg_ord)];
        const auto& all = g.rows[t][int(Block::sg)];
        for (std::uint64_t e = 0; e < m; ++e) {
          const auto at = std::ptrdiff_t(e * nb);
          if (std::accumulate(ord.begin() + at, ord.begin() + at + std::ptrdiff_t(nb), std::uint64_t(0)) >
              std::accumulate(all.begin() + at, all.begin() + at + std::ptrdiff_t(nb), std::uint64_t(0))) {
            ++out.mismatched_rows[int(MetaTest::order_relaxation)][int(Block::sg_ord)];
            bad = true;
          }
        }
        out.rows_compared[int(MetaTest::order_relaxation)] += m;
      }
    }

    {
      // SPEC v3 R3a: a seeded shuffle of the edges inside each timestamp, each row moving with its
      // edge: the shuffled graph's eid e is the base's base_of[e].
      std::vector<std::uint64_t> base_of(m);
      std::iota(base_of.begin(), base_of.end(), std::uint64_t(0));
      for (std::uint64_t a = 0, b; a < m; a = b) {
        for (b = a + 1; b < m && base.ts[b] == base.ts[a];) ++b;
        for (std::uint64_t i = b - 1; i > a; --i) std::swap(base_of[i], base_of[a + rng.below(i - a + 1)]);
      }
      Graph tie = base;
      for (std::uint64_t e = 0; e < m; ++e) {
        tie.src[e] = base.src[base_of[e]];
        tie.dst[e] = base.dst[base_of[e]];
        tie.amount[e] = base.amount[base_of[e]];
      }
      compare(MetaTest::tie_permutation, mine(tie, live, block_bins), m, &base_of);
    }

    {
      // SPEC v3 R3b: an edge whose (u, v, t) an earlier edge has gets that edge's row, in every block.
      std::map<std::tuple<std::uint32_t, std::uint32_t, std::int32_t>, std::uint64_t> first;
      std::vector<std::pair<std::uint64_t, std::uint64_t>> dups;  // (eid, the first eid with its (u, v, t))
      for (std::uint64_t e = 0; e < m; ++e) {
        const auto [it, fresh] = first.try_emplace({base.src[e], base.dst[e], base.ts[e]}, e);
        if (!fresh) dups.emplace_back(e, it->second);
      }
      const auto t = std::size_t(MetaTest::duplicate_uvt);
      for (std::size_t r = 0; r < want.rows.size(); ++r)
        for (const ProfileBlock& pb : live.blocks) {
          const auto& w = want.rows[r][int(pb.block)];
          const std::size_t nb = block_cols(block_bins[int(pb.block)]);
          for (const auto& [e, f] : dups)
            if (!std::equal(w.begin() + std::ptrdiff_t(e * nb), w.begin() + std::ptrdiff_t((e + 1) * nb),
                            w.begin() + std::ptrdiff_t(f * nb))) {
              ++out.mismatched_rows[t][int(pb.block)];
              bad = true;
            }
          out.rows_compared[t] += dups.size();
        }
      if (prof.vstats) {
        for (const auto& [e, f] : dups)
          if (std::memcmp(want.vs.data() + e * kVstatsCols, want.vs.data() + f * kVstatsCols,
                          kVstatsCols * sizeof(double)) != 0) {
            ++out.vstats_mismatched_rows[t];
            bad = true;
          }
        out.rows_compared[t] += dups.size();
      }
    }

    ++out.graphs;
    out.edges += m;
    out.hits += fuzz_hits(fg);
    out.vstats_sides += want.vs_sides;
    out.filtered.slab_triggers += want.cpu.slab_triggers_filtered;
    out.filtered.slab_bindings += want.cpu.slab_bindings_filtered;
    out.filtered.sg_triggers += want.cpu.sg_triggers_filtered;
    out.filtered.sg_bindings += want.cpu.sg_bindings_filtered;
    out.filtered.sg_marks_skipped += want.cpu.sg_marks_skipped;
    out.filtered.sg_bits_skipped += want.cpu.sg_bits_skipped;
    out.filtered.sweep_direct_writes += want.cpu.sweep_direct_writes;
    out.filtered.sweep_tie_skipped += want.cpu.sweep_tie_skipped;
    out.filtered.sweep_range_rank_rows += want.cpu.sweep_range_rank_rows;
    out.filtered.cpu_fuse_triggers += want.cpu.cpu_fuse_triggers;
    out.filtered.cpu_fuse_bindings += want.cpu.cpu_fuse_bindings;
    for (std::uint64_t e = 0; e < want.vs.size() / kVstatsCols; ++e)
      out.vstats_nonzero_rows += std::any_of(want.vs.begin() + std::ptrdiff_t(e * kVstatsCols),
                                             want.vs.begin() + std::ptrdiff_t((e + 1) * kVstatsCols),
                                             [](double x) { return x != 0; });
    for (const ProfileBlock& pb : live.blocks)
      out.nonzero_rows[int(pb.block)] += nonzero_rows(want.rows[0][int(pb.block)], block_cols(block_bins[int(pb.block)]));
    for (std::size_t b = 0; b < limited.size(); ++b) out.limited_graphs[b] += limited[b];
    if (bad) out.bad_seeds.push_back(seed);
  };

  if (gpu) {
    for (std::uint64_t seed = s0; seed < s1; ++seed) one_graph(seed, res);
  } else {
    // Parallel over seeds; the oracle's and the drivers' own parallel loops run nested, i.e. on
    // one thread each.
#pragma omp parallel
    {
      MetamorphicResult local;
#pragma omp for schedule(dynamic, 4)
      for (std::int64_t si = std::int64_t(s0); si < std::int64_t(s1); ++si) one_graph(std::uint64_t(si), local);
#pragma omp critical
      {
        res.graphs += local.graphs;
        res.edges += local.edges;
        res.hits += local.hits;
        res.vstats_nonzero_rows += local.vstats_nonzero_rows;
        res.vstats_sides += local.vstats_sides;
        res.filtered.slab_triggers += local.filtered.slab_triggers;
        res.filtered.slab_bindings += local.filtered.slab_bindings;
        res.filtered.sg_triggers += local.filtered.sg_triggers;
        res.filtered.sg_bindings += local.filtered.sg_bindings;
        res.filtered.sg_marks_skipped += local.filtered.sg_marks_skipped;
        res.filtered.sg_bits_skipped += local.filtered.sg_bits_skipped;
        res.filtered.sweep_direct_writes += local.filtered.sweep_direct_writes;
        res.filtered.sweep_tie_skipped += local.filtered.sweep_tie_skipped;
        res.filtered.sweep_range_rank_rows += local.filtered.sweep_range_rank_rows;
        res.filtered.cpu_fuse_triggers += local.filtered.cpu_fuse_triggers;
        res.filtered.cpu_fuse_bindings += local.filtered.cpu_fuse_bindings;
        for (std::size_t b = 0; b < kAllBlocks.size(); ++b) {
          res.limited_graphs[b] += local.limited_graphs[b];
          res.nonzero_rows[b] += local.nonzero_rows[b];
        }
        for (std::size_t t = 0; t < kMetaTests.size(); ++t) {
          res.rows_compared[t] += local.rows_compared[t];
          res.vstats_mismatched_rows[t] += local.vstats_mismatched_rows[t];
          for (std::size_t b = 0; b < kAllBlocks.size(); ++b) res.mismatched_rows[t][b] += local.mismatched_rows[t][b];
        }
        res.bad_seeds.insert(res.bad_seeds.end(), local.bad_seeds.begin(), local.bad_seeds.end());
      }
    }
  }
  std::sort(res.bad_seeds.begin(), res.bad_seeds.end());
  return res;
}

}  // namespace blz
