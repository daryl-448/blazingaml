#include "runtime/cpu_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "blz/slab_scc.hpp"

namespace blz {

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

const ConstInfo* find_const(const PatternInfo& p, const char* name) {
  for (const ConstInfo& c : p.consts)
    if (std::strcmp(c.name, name) == 0) return &c;
  return nullptr;
}

}  // namespace

const char* schedule_name(Schedule s) { return s == Schedule::sorted ? "sorted" : "dynamic"; }

Schedule parse_schedule(const std::string& s) {
  if (s == "dynamic") return Schedule::dynamic;
  if (s == "sorted") return Schedule::sorted;
  throw std::runtime_error("--schedule must be dynamic or sorted, got '" + s + "'");
}

int compiled_k_max() {
  int k = -1;
  for (const PatternInfo& p : registered_patterns())
    if (const ConstInfo* c = find_const(p, "K_MAX")) {
      if (k >= 0 && k != c->value) throw std::runtime_error("patterns were compiled with different K_MAX values");
      k = int(c->value);
    }
  if (k < 0) throw std::runtime_error("no registered pattern declares K_MAX");
  return k;
}

CpuBlockTiming mine_cpu(const GraphView& g, std::span<const PatternInfo* const> pats, const BlockParams& p,
                        const TriggerSel& sel, Schedule schedule, std::uint32_t* out,
                        SlabSccCache* slab_cache, bool zeroed_out) {
  if (pats.empty()) throw std::runtime_error("mine_cpu: no pattern to run");
  if (sel.first > sel.last || sel.last > g.m) throw std::invalid_argument("mine_cpu: bad trigger range");
  for (std::uint32_t e : sel.eids)
    if (e < sel.first || e >= sel.last) throw std::invalid_argument("mine_cpu: sample eid outside its range");
  SlabSccStats slab_stats;
  SgFilterStats sg_stats;
  SweepStats sweep_stats;
  const Params params{p.window, p.work_limit, p.slab_scc, slab_cache, &slab_stats,
                      p.sg_filter, &sg_stats, &sweep_stats};
  BlockOut bo{out, sel.first, p.bins.data(), block_cols(p), p.bins.empty(), 0,
              sel.sampled ? sel.eids.data() : nullptr, sel.sampled ? sel.eids.size() : 0, sel.last};
  bo.zeroed = zeroed_out && bo.count && !sel.sampled && pats.size() == 1 && pats[0]->one_instance && pats[0]->cpu_sweep;
  CpuBlockTiming timing;
  const std::size_t count = sel.rows();
  const bool need_triggers =
      std::any_of(pats.begin(), pats.end(), [](const PatternInfo* pat) { return !pat->cpu_sweep; });
  std::vector<std::uint32_t> triggers(need_triggers ? count : 0);
  std::vector<std::uint32_t> work(need_triggers && schedule == Schedule::sorted ? count : 0);
  bool listed = false;  // `triggers` holds the eid-order list
  for (const PatternInfo* pat : pats) {
    auto t0 = Clock::now();
    if (pat->cpu_sweep) {
      // The sweep plan (SPEC v2 §7.1) walks every node's list in its own order: no trigger order.
    } else if (schedule == Schedule::dynamic) {
      if (!listed) {
        if (sel.sampled) std::copy(sel.eids.begin(), sel.eids.end(), triggers.begin());
        else std::iota(triggers.begin(), triggers.end(), std::uint32_t(sel.first));
        listed = true;
      }
    } else {
      // Descending work, ties in eid order: a stable counting sort on the work estimate (a
      // window size, so at most m).
      std::uint32_t max_work = 0;
#pragma omp parallel for schedule(static) reduction(max : max_work)
      for (std::int64_t i = 0; i < std::int64_t(count); ++i) {
        work[std::size_t(i)] = pat->work(g, params, sel.eid(std::uint64_t(i)));
        max_work = std::max(max_work, work[std::size_t(i)]);
      }
      std::vector<std::uint64_t> start(std::size_t(max_work) + 2, 0);  // by max_work - work
      for (std::uint32_t w : work) ++start[max_work - w + 1];
      std::partial_sum(start.begin(), start.end(), start.begin());
      for (std::size_t i = 0; i < count; ++i) triggers[start[max_work - work[i]]++] = sel.eid(i);
    }
    timing.schedule_seconds += since(t0);
    auto t1 = Clock::now();
    pat->cpu(g, params, triggers, bo, schedule == Schedule::sorted ? kSortedChunk : kDynamicChunk);
    timing.loop_seconds += since(t1);
    if (bo.aborted != UINT64_MAX)
      throw WorkLimitExceeded(std::string("cpu, pattern ") + pat->name, bo.aborted, p.work_limit);
    if (pat->cpu_sweep) timing.sweep_seconds += since(t1);
  }
  timing.saturated = bo.saturated;
  timing.slab_triggers_filtered = slab_stats.triggers_filtered;
  timing.slab_bindings_filtered = slab_stats.bindings_filtered;
  timing.slab_built = slab_stats.slabs_built;
  timing.slab_build_seconds = slab_stats.build_seconds;
  timing.sg_triggers_filtered = sg_stats.triggers_filtered;
  timing.sg_bindings_filtered = sg_stats.bindings_filtered;
  timing.sweep_direct_writes = sweep_stats.direct_writes;
  timing.sweep_tie_skipped = sweep_stats.tie_skipped;
  timing.sweep_range_rank_rows = sweep_stats.range_rank_rows;
  return timing;
}

CpuFusedTiming mine_cpu_fused(const GraphView& g, const FusionInfo& f, std::span<const BlockParams* const> params,
                              std::span<const std::vector<const PatternInfo*>> extra, const TriggerSel& sel,
                              Schedule schedule, std::span<std::uint32_t* const> outs) {
  if (!f.cpu) throw std::invalid_argument("mine_cpu_fused: not a CPU fusion");
  if (params.size() != 2 || outs.size() != 2 || extra.size() != 2)
    throw std::invalid_argument("mine_cpu_fused: expected 2 slots");
  if (sel.first > sel.last || sel.last > g.m) throw std::invalid_argument("mine_cpu_fused: bad trigger range");
  for (std::uint32_t e : sel.eids)
    if (e < sel.first || e >= sel.last) throw std::invalid_argument("mine_cpu_fused: sample eid outside its range");

  const std::size_t count = sel.rows();
  const auto make_bo = [&](std::size_t sl) {
    const BlockParams& bp = *params[sl];
    return BlockOut{outs[sl], sel.first, bp.bins.data(), block_cols(bp), bp.bins.empty(), 0,
                    sel.sampled ? sel.eids.data() : nullptr, sel.sampled ? sel.eids.size() : 0, sel.last};
  };
  BlockOut bo0 = make_bo(0);
  BlockOut bo1 = make_bo(1);

  SgFilterStats fused_sg_stats;
  CpuFuseStats fuse_stats;
  const Params fp{params[0]->window, params[0]->work_limit, false, nullptr, nullptr,
                  params[0]->sg_filter, &fused_sg_stats, nullptr, &fuse_stats};

  CpuFusedTiming res;
  res.slots.resize(2);
  std::vector<std::uint32_t> triggers(count);
  std::vector<std::uint32_t> work(schedule == Schedule::sorted ? count : 0);

  const auto build_order = [&](const PatternInfo* pat) {
    if (schedule == Schedule::dynamic) {
      if (sel.sampled) std::copy(sel.eids.begin(), sel.eids.end(), triggers.begin());
      else std::iota(triggers.begin(), triggers.end(), std::uint32_t(sel.first));
      return;
    }
    std::uint32_t max_work = 0;
#pragma omp parallel for schedule(static) reduction(max : max_work)
    for (std::int64_t i = 0; i < std::int64_t(count); ++i) {
      work[std::size_t(i)] = pat->work(g, fp, sel.eid(std::uint64_t(i)));
      max_work = std::max(max_work, work[std::size_t(i)]);
    }
    std::vector<std::uint64_t> start(std::size_t(max_work) + 2, 0);
    for (std::uint32_t w : work) ++start[max_work - w + 1];
    std::partial_sum(start.begin(), start.end(), start.begin());
    for (std::size_t i = 0; i < count; ++i) triggers[start[max_work - work[i]]++] = sel.eid(i);
  };

  const int chunk = schedule == Schedule::sorted ? kSortedChunk : kDynamicChunk;
  auto t0 = Clock::now();
  build_order(f.members[0]);
  res.fused.schedule_seconds = since(t0);
  auto t1 = Clock::now();
  f.cpu(g, fp, triggers, bo0, bo1, chunk);
  res.fused.loop_seconds = since(t1);
  res.fused.sg_triggers_filtered = fused_sg_stats.triggers_filtered;
  res.fused.sg_bindings_filtered = fused_sg_stats.bindings_filtered;
  res.fused.cpu_fuse_triggers = fuse_stats.triggers;
  res.fused.cpu_fuse_bindings = fuse_stats.bindings;
  res.fused.cpu_fuse_seconds = res.fused.schedule_seconds + res.fused.loop_seconds;
  res.slots[0].saturated = bo0.saturated;
  res.slots[1].saturated = bo1.saturated;

  // Run each slot's unfused remainder patterns (e.g. clean_sg_scatter into slot 0).
  for (std::size_t sl = 0; sl < 2; ++sl) {
    if (extra[sl].empty()) continue;
    BlockOut& bo = sl == 0 ? bo0 : bo1;
    const std::uint64_t sat_before = bo.saturated;
    SgFilterStats sg_stats;
    SweepStats sweep_stats;
    const BlockParams& bp = *params[sl];
    const Params ep{bp.window, bp.work_limit, bp.slab_scc, nullptr, nullptr, bp.sg_filter, &sg_stats, &sweep_stats};
    for (const PatternInfo* pat : extra[sl]) {
      auto ts0 = Clock::now();
      if (!pat->cpu_sweep && schedule == Schedule::sorted) {
        std::uint32_t max_work = 0;
#pragma omp parallel for schedule(static) reduction(max : max_work)
        for (std::int64_t i = 0; i < std::int64_t(count); ++i) {
          work[std::size_t(i)] = pat->work(g, ep, sel.eid(std::uint64_t(i)));
          max_work = std::max(max_work, work[std::size_t(i)]);
        }
        std::vector<std::uint64_t> start(std::size_t(max_work) + 2, 0);
        for (std::uint32_t w : work) ++start[max_work - w + 1];
        std::partial_sum(start.begin(), start.end(), start.begin());
        for (std::size_t i = 0; i < count; ++i) triggers[start[max_work - work[i]]++] = sel.eid(i);
      }
      res.slots[sl].schedule_seconds += since(ts0);
      auto ts1 = Clock::now();
      pat->cpu(g, ep, triggers, bo, chunk);
      res.slots[sl].loop_seconds += since(ts1);
      if (bo.aborted != UINT64_MAX)
        throw WorkLimitExceeded(std::string("cpu, pattern ") + pat->name, bo.aborted, bp.work_limit);
      if (pat->cpu_sweep) res.slots[sl].sweep_seconds += since(ts1);
    }
    res.slots[sl].saturated += bo.saturated - sat_before;
    res.slots[sl].sg_triggers_filtered += sg_stats.triggers_filtered;
    res.slots[sl].sg_bindings_filtered += sg_stats.bindings_filtered;
    res.slots[sl].sweep_direct_writes += sweep_stats.direct_writes;
    res.slots[sl].sweep_tie_skipped += sweep_stats.tie_skipped;
    res.slots[sl].sweep_range_rank_rows += sweep_stats.range_rank_rows;
  }
  return res;
}

}  // namespace blz
