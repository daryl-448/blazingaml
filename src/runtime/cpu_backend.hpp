#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "blz/registry.hpp"
#include "runtime/features.hpp"
#include "runtime/triggers.hpp"

namespace blz {

// Trigger order for the OpenMP drivers (SPEC §7.4).
enum class Schedule {
  dynamic,  // eid order, schedule(dynamic, kDynamicChunk)
  sorted,   // descending work estimate (ties by eid), schedule(dynamic, kSortedChunk)
};
inline constexpr int kDynamicChunk = 256;
inline constexpr int kSortedChunk = 16;
const char* schedule_name(Schedule s);
Schedule parse_schedule(const std::string& s);

// The K_MAX the library was compiled with (the const of the patterns that declare it).
int compiled_k_max();

struct CpuBlockTiming {
  double schedule_seconds = 0;  // trigger list, plus the work estimates and sort for `sorted`
  double loop_seconds = 0;      // the drivers' trigger loops
  double sweep_seconds = 0;     // the part of loop_seconds spent in sweep drivers (SPEC v2 §7.1)
  std::uint64_t saturated = 0;
  std::uint64_t slab_triggers_filtered = 0;  // SPEC v3 §5.3 H1 path-hit counters
  std::uint64_t slab_bindings_filtered = 0;
  std::uint64_t slab_built = 0;
  double slab_build_seconds = 0;
  std::uint64_t sg_triggers_filtered = 0;    // SPEC v3 §5.3 H2 path-hit counters
  std::uint64_t sg_bindings_filtered = 0;
  std::uint64_t sweep_direct_writes = 0;     // SPEC v3 §5.3 H3 path-hit counters
  std::uint64_t sweep_tie_skipped = 0;
  std::uint64_t sweep_range_rank_rows = 0;
  std::uint64_t cpu_fuse_triggers = 0;       // SPEC v3 §5.3 H10 path-hit counters
  std::uint64_t cpu_fuse_bindings = 0;
  double cpu_fuse_seconds = 0;               // shared fused pass time (recorded on both fused blocks)
};

// Mines one block with the patterns `pats` (a profile's list for the block, SPEC v2 §3.1; their
// emits are summed) under timestamp visibility (SPEC v3 R3) for the triggers `sel`, adding into
// `out` (sel.rows() rows of block_cols(p) columns, zeroed by the caller; row r belongs to
// sel.eid(r)); p without bins is a count block (SPEC v3 R7). Uses the current OpenMP
// thread count. Throws if `pats` is empty. A pattern planned as a sweep (SPEC v2 §7.1) ignores
// `schedule`: it walks every list entry, so its cost does not shrink with a trigger sample.
// When `zeroed_out` is true, the caller guarantees `out` starts all zero, so a single-pattern
// one_instance count block may write directly without reading row[0] first (H3).
CpuBlockTiming mine_cpu(const GraphView& g, std::span<const PatternInfo* const> pats, const BlockParams& p,
                        const TriggerSel& sel, Schedule schedule, std::uint32_t* out,
                        SlabSccCache* slab_cache = nullptr, bool zeroed_out = false);

// CPU SG-pair fusion (SPEC v3 §5.3 H10): runs `f.cpu` once over `sel` into `outs[0]` and `outs[1]`,
// then runs each slot's unfused remainder patterns `extra[s]` (e.g. clean_sg_scatter into outs[0]).
// Callers gate equal window and equal sg_filter via mining_units() (fusion.cpp).
struct CpuFusedTiming {
  CpuBlockTiming fused;               // the shared fused pass (schedule + loop + sg_filter + cpu_fuse stats)
  std::vector<CpuBlockTiming> slots;  // per slot: saturation from fused pass + remainder patterns' timings/stats
};
CpuFusedTiming mine_cpu_fused(const GraphView& g, const FusionInfo& f, std::span<const BlockParams* const> params,
                              std::span<const std::vector<const PatternInfo*>> extra, const TriggerSel& sel,
                              Schedule schedule, std::span<std::uint32_t* const> outs);

}  // namespace blz
