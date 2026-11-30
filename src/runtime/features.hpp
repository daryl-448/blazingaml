#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace blz {

// Output blocks: the six v1 blocks in GFP column order (SPEC §4.2), then sg_ord (SPEC v2 §6.3),
// which GFP does not have, lcyc (GFP's lc-cycle, SPEC v2 §8 S3), fan_oneway_out and fan_total,
// the features of the set ops difference and union (SPEC v2 §8 S4), and tchain and gs, the
// typologies of SPEC v2 §8 S5 (temporal chains, gather-scatter).
enum class Block { fan_in, fan_out, deg_in, deg_out, sg, tcyc, sg_ord, lcyc, fan_oneway_out, fan_total, tchain, gs };
inline constexpr std::array<Block, 12> kAllBlocks = {
    Block::fan_in, Block::fan_out, Block::deg_in, Block::deg_out,         Block::sg,        Block::tcyc,
    Block::sg_ord, Block::lcyc,    Block::fan_oneway_out, Block::fan_total, Block::tchain, Block::gs};
std::string_view block_name(Block b);
std::optional<Block> parse_block(std::string_view name);

// The blocks whose v1/v2 window was closed (t' >= t - delta): SG, tcyc, sg_ord, lcyc and tchain.
// The clean rules open every window (SPEC v3 R2); E16's quirk Q3 closes these again.
inline bool closed_lower_bound(Block b) {
  return b == Block::sg || b == Block::tcyc || b == Block::sg_ord || b == Block::lcyc || b == Block::tchain;
}

// The per-trigger work limit of lcyc (SPEC v2 §8 S3): bindings one trigger may make before the
// run stops with that trigger's eid. Every backend counts the same bindings, so they all stop on
// the same triggers. No other block counts work.
inline constexpr std::uint64_t kDefaultWorkLimit = 100'000'000;

// The selected rows from which a CPU sweep count block's direct stores go through RowScatter (SPEC
// v3 §5.3 H12): 2^23 rows, 32 MiB of uint32 counts, the size of the Ryzen 5 3600's L3. Below it
// the rows stay in cache and one store each is faster (HI-Small, 5.1M rows: 0.030 s against 0.035 s
// for a fan and a degree block).
inline constexpr std::uint64_t kSweepBatchRows = std::uint64_t(1) << 23;

struct BlockParams {
  std::int32_t window = 0;           // delta, seconds (> 0)
  std::vector<std::uint32_t> bins;   // strictly increasing, last bin open-ended
  std::uint64_t work_limit = kDefaultWorkLimit;
  bool slab_scc = true;      // the CPU's slab SCC filter (SPEC v3 §5.3 H1): on by default for clean tcyc
  bool sg_filter = true;     // the CPU's SG degree-2 filter (SPEC v3 §5.3 H2): on by default for clean sg / sg_ord
  bool sg_marks = true;      // under sg_filter, the CPU's SG trigger marks (SPEC v3 §5.3 H11) for a contiguous selection
  bool sg_bits = true;       // under sg_filter, the CPU's SG binding bits (SPEC v3 §5.3 H13)
  // The CPU sweep's batched row scatter (SPEC v3 §5.3 H12) from this many selected rows: 0 always,
  // UINT64_MAX never.
  std::uint64_t sweep_batch_rows = kSweepBatchRows;
};

// A block's columns: a count block (SPEC v3 R7, no bins) has one, the count; a histogram block one
// per bin.
inline std::uint32_t block_cols(std::span<const std::uint32_t> bins) {
  return bins.empty() ? 1u : std::uint32_t(bins.size());
}
inline std::uint32_t block_cols(const BlockParams& p) { return block_cols(p.bins); }

// The rows of `rows` (`cols` columns each) with a nonzero column: path-hit evidence (SPEC v3 §4.4).
inline std::uint64_t nonzero_rows(std::span<const std::uint32_t> rows, std::size_t cols) {
  std::uint64_t n = 0;
  for (std::size_t at = 0; at + cols <= rows.size(); at += cols)
    n += std::any_of(rows.begin() + std::ptrdiff_t(at), rows.begin() + std::ptrdiff_t(at + cols),
                     [](std::uint32_t c) { return c != 0; });
  return n;
}

// Thrown when a trigger exceeds the work limit (SPEC v2 §8 S3). `eid` is the smallest such
// trigger among those that ran (a driver skips the triggers it has not started yet).
struct WorkLimitExceeded : std::runtime_error {
  WorkLimitExceeded(const std::string& where, std::uint64_t eid, std::uint64_t limit);
  std::uint64_t eid, limit;
};

// Minimum instance size of every pattern (SPEC §4.2).
inline constexpr std::uint64_t kMinInstanceSize = 2;

// The bin an instance of `size` falls in, or -1 if it is dropped (size < 2 or size < b_0).
inline int bin_index(std::span<const std::uint32_t> bins, std::uint64_t size) {
  if (size < kMinInstanceSize || bins.empty() || size < bins[0]) return -1;
  int i = int(bins.size()) - 1;
  while (size < bins[i]) --i;
  return i;
}

// Saturating increment (SPEC §4.2). Returns true if the counter was already saturated.
inline bool add_saturating(std::uint32_t& c) {
  if (c == UINT32_MAX) return true;
  ++c;
  return false;
}

// "<block>[b_i,b_{i+1})" ... "<block>[b_last,inf)" (SPEC §4.2); "<block>" for a count block (no bins).
std::vector<std::string> column_names(Block b, std::span<const std::uint32_t> bins);

}  // namespace blz
