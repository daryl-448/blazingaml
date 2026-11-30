#include "runtime/cpu_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <optional>
#include <new>
#include <stdexcept>

#include <sys/mman.h>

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

void SgMarkCache::Free::operator()(std::uint8_t* p) const {
  if (bytes >= kMapBytes)
    ::munmap(p, bytes);
  else
    delete[] p;
}

const std::uint8_t* SgMarkCache::marks(const GraphView& g, const PatternInfo& pat, const Params& p) {
  for (const Built& b : built_)
    if (b.pat == &pat) {
      if (b.span != p.span) throw std::logic_error("SgMarkCache: one pattern at two windows");
      return b.marks.get();
    }
  const auto t0 = Clock::now();
  // The generated function fills them. A moved unique_ptr keeps its memory, so the pointers handed
  // out stay valid as built_ grows.
  const std::size_t bytes = std::max<std::size_t>(last_ - first_, 1);
  std::uint8_t* m;
  if (bytes >= kMapBytes) {
    void* v = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (v == MAP_FAILED) throw std::bad_alloc();
    m = static_cast<std::uint8_t*>(v);
  } else {
    m = new std::uint8_t[bytes];
  }
  Built& b = built_.emplace_back(Built{&pat, p.span, {m, Free{bytes}}});
  pat.cpu_sg_marks(g, p, first_, last_, b.marks.get());
  build_s_ += since(t0);
  return b.marks.get();
}

CpuBlockTiming mine_cpu(const GraphView& g, std::span<const PatternInfo* const> pats, const BlockParams& p,
                        const TriggerSel& sel, Schedule schedule, std::uint32_t* out,
                        SlabSccCache* slab_cache, bool zeroed_out, SgMarkCache* sg_marks) {
  if (pats.empty()) throw std::runtime_error("mine_cpu: no pattern to run");
  if (sel.first > sel.last || sel.last > g.m) throw std::invalid_argument("mine_cpu: bad trigger range");
  for (std::uint32_t e : sel.eids)
    if (e < sel.first || e >= sel.last) throw std::invalid_argument("mine_cpu: sample eid outside its range");
  // SG trigger marks (SPEC v3 §5.3 H11): a contiguous selection's, from the caller's cache or our own.
  const bool marks_on = p.sg_filter && p.sg_marks && !sel.sampled && sel.first < sel.last;
  if (marks_on && sg_marks && (sel.first < sg_marks->first() || sel.last > sg_marks->last()))
    throw std::invalid_argument("mine_cpu: the SG marks do not cover the trigger range");
  std::optional<SgMarkCache> own_marks;
  if (marks_on && !sg_marks) sg_marks = &own_marks.emplace(std::uint32_t(sel.first), std::uint32_t(sel.last));
  const std::uint64_t marks_built0 = sg_marks ? sg_marks->built() : 0;
  const double marks_s0 = sg_marks ? sg_marks->build_seconds() : 0;
  SlabSccStats slab_stats;
  SgFilterStats sg_stats;
  SweepStats sweep_stats;
  Params params{p.window, p.work_limit, p.slab_scc, slab_cache, &slab_stats,
                p.sg_filter, &sg_stats, &sweep_stats};
  params.sg_bits = p.sg_bits;
  BlockOut bo{out, sel.first, p.bins.data(), block_cols(p), p.bins.empty(), 0,
              sel.sampled ? sel.eids.data() : nullptr, sel.sampled ? sel.eids.size() : 0, sel.last};
  bo.zeroed = zeroed_out && bo.count && !sel.sampled && pats.size() == 1 && pats[0]->one_instance && pats[0]->cpu_sweep;
  bo.batch = bo.zeroed && sel.rows() >= p.sweep_batch_rows;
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
    Params pp = params;
    if (marks_on && pat->cpu_sg_marks) {
      pp.sg_marks = sg_marks->marks(g, *pat, params);
      pp.sg_marks_first = sg_marks->first();
    }
    pat->cpu(g, pp, triggers, bo, schedule == Schedule::sorted ? kSortedChunk : kDynamicChunk);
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
  timing.sg_marks_skipped = sg_stats.marks_skipped;
  timing.sg_bits_skipped = sg_stats.bits_skipped;
  if (sg_marks) {
    timing.sg_marks_built = sg_marks->built() - marks_built0;
    timing.sg_marks_seconds = sg_marks->build_seconds() - marks_s0;
  }
  timing.sweep_direct_writes = sweep_stats.direct_writes;
  timing.sweep_tie_skipped = sweep_stats.tie_skipped;
  timing.sweep_range_rank_rows = sweep_stats.range_rank_rows;
  timing.sweep_batched_rows = sweep_stats.batched_rows;
  return timing;
}

CpuFusedTiming mine_cpu_fused(const GraphView& g, const FusionInfo& f, std::span<const BlockParams* const> params,
                              std::span<const std::vector<const PatternInfo*>> extra, const TriggerSel& sel,
                              Schedule schedule, std::span<std::uint32_t* const> outs, SgMarkCache* sg_marks) {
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
  Params fp{params[0]->window, params[0]->work_limit, false, nullptr, nullptr,
            params[0]->sg_filter, &fused_sg_stats, nullptr, &fuse_stats};
  fp.sg_bits = params[0]->sg_bits;
  // SG trigger marks (SPEC v3 §5.3 H11): the fusion's members share the trigger tests (sg_pair_match),
  // so the first member's marks serve the fused pass. The cache also serves the slots' extra patterns.
  const BlockParams& p0 = *params[0];
  const bool marks_on = p0.sg_filter && p0.sg_marks && !sel.sampled && sel.first < sel.last;
  if (marks_on && sg_marks && (sel.first < sg_marks->first() || sel.last > sg_marks->last()))
    throw std::invalid_argument("mine_cpu_fused: the SG marks do not cover the trigger range");
  std::optional<SgMarkCache> own_marks;
  if (marks_on && !sg_marks) sg_marks = &own_marks.emplace(std::uint32_t(sel.first), std::uint32_t(sel.last));
  const std::uint64_t marks_built0 = sg_marks ? sg_marks->built() : 0;
  const double marks_s0 = sg_marks ? sg_marks->build_seconds() : 0;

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
  if (marks_on && f.members[0]->cpu_sg_marks) {
    fp.sg_marks = sg_marks->marks(g, *f.members[0], fp);
    fp.sg_marks_first = sg_marks->first();
  }
  f.cpu(g, fp, triggers, bo0, bo1, chunk);
  res.fused.loop_seconds = since(t1);
  res.fused.sg_triggers_filtered = fused_sg_stats.triggers_filtered;
  res.fused.sg_bindings_filtered = fused_sg_stats.bindings_filtered;
  res.fused.sg_marks_skipped = fused_sg_stats.marks_skipped;
  res.fused.sg_bits_skipped = fused_sg_stats.bits_skipped;
  if (sg_marks) {
    res.fused.sg_marks_built = sg_marks->built() - marks_built0;
    res.fused.sg_marks_seconds = sg_marks->build_seconds() - marks_s0;
  }
  res.fused.cpu_fuse_triggers = fuse_stats.triggers;
  res.fused.cpu_fuse_bindings = fuse_stats.bindings;
  res.fused.cpu_fuse_seconds = res.fused.schedule_seconds + res.fused.loop_seconds;
  // Each slot's unfused patterns (clean_sg_scatter in sg's slot) add to that slot's rows.
  for (std::size_t sl = 0; sl < 2; ++sl)
    if (!extra[sl].empty())
      res.slots[sl] = mine_cpu(g, extra[sl], *params[sl], sel, schedule, outs[sl], nullptr, false, sg_marks);
  res.slots[0].saturated += bo0.saturated;
  res.slots[1].saturated += bo1.saturated;
  return res;
}

}  // namespace blz
