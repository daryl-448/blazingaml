#pragma once
#include <cstdint>
#include <memory>
#include <span>

#include "blz/primitives.hpp"

namespace blz {

// Whether the index holds self-loops (SPEC v3 R1): `drop` leaves every edge u -> u out of both
// T-CSRs and both P-CSRs, so no pattern can scan, probe or count one. The edge arrays (and m, the
// trigger domain) are the stream's either way. Every backend mines on `drop`; `keep` is the
// builders' other mode, which T4 checks too (blz index-contracts).
enum class SelfLoops { keep, drop };

// Builder path selector (SPEC v3 §5.5 H8): `auto_select` runs the parallel bucketed builder once
// m >= kParallelIndexEdges outside an existing OpenMP parallel region, and falls back to the
// serial builder on tiny graphs. `serial` and `parallel` force a path for byte-identity checks.
enum class IndexBuild { auto_select, serial, parallel };
inline constexpr std::uint64_t kParallelIndexEdges = 8192;

// Owns the T-CSR and P-CSR arrays of both directions (SPEC §5.1, §5.2), built once from an edge
// stream in stream order, and the SG binding bits over the in-lists (SPEC v3 §5.3 H13), and exposes
// them as a GraphView. The edge arrays themselves are not
// copied: the view points into `src`, `dst` and `ts`, which must outlive the index. A list's
// length is off[n] of its direction: m, less the self-loops under SelfLoops::drop.
class GraphIndex {
 public:
  GraphIndex(std::span<const std::uint32_t> src, std::span<const std::uint32_t> dst,
             std::span<const std::int32_t> ts, std::uint64_t n, SelfLoops self_loops = SelfLoops::keep,
             IndexBuild mode = IndexBuild::auto_select);
  GraphIndex(const GraphIndex&) = delete;
  GraphIndex& operator=(const GraphIndex&) = delete;

  const GraphView& view() const { return view_; }
  std::uint64_t bytes() const;  // index arrays and the SG binding bits only
  bool built_parallel() const { return built_parallel_; }

  // Byte-for-byte equality of every T-CSR and P-CSR array (both directions), and FNV-1a over those
  // exact bytes (SPEC v3 §5.5 H8 producer-identity check).
  bool arrays_equal(const GraphIndex& other) const;
  std::uint64_t arrays_fnv1a() const;

 private:
  struct TCsr {
    std::unique_ptr<std::uint32_t[]> off, nbr, eid;
    std::unique_ptr<std::int32_t[]> ts, prev_same;
    std::uint64_t n = 0, len = 0;
  };
  struct PCsr {
    std::unique_ptr<std::uint32_t[]> off, nbr, run, run_eid;
    std::unique_ptr<std::int32_t[]> run_ts;
    std::uint64_t n = 0, pairs = 0, len = 0;
  };
  static void build_tcsr_serial(TCsr& t, std::span<const std::uint32_t> key, std::span<const std::uint32_t> nbr,
                                std::span<const std::int32_t> ts, std::uint64_t n, SelfLoops self_loops);
  static void build_pcsr_serial(PCsr& p, const TCsr& t, std::uint64_t n);
  static void build_dir_parallel(TCsr& t, PCsr& p, std::span<const std::uint32_t> key,
                                 std::span<const std::uint32_t> nbr, std::span<const std::int32_t> ts,
                                 std::uint64_t n, SelfLoops self_loops);

  TCsr out_, in_;
  PCsr pout_, pin_;
  std::unique_ptr<std::uint64_t[]> in_src_deg2_;  // GraphView::in_src_deg2 (SPEC v3 §5.3 H13)
  GraphView view_;
  bool built_parallel_ = false;
};

}  // namespace blz
