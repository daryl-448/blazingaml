#include "runtime/features.hpp"

#include <stdexcept>

namespace blz {

std::string_view block_name(Block b) {
  static constexpr std::array<std::string_view, kAllBlocks.size()> names = {
      "fan_in", "fan_out", "deg_in", "deg_out", "sg", "tcyc", "sg_ord", "lcyc", "fan_oneway_out", "fan_total", "tchain", "gs"};
  return names[int(b)];
}

WorkLimitExceeded::WorkLimitExceeded(const std::string& where, std::uint64_t eid_, std::uint64_t limit_)
    : std::runtime_error(where + ": trigger eid " + std::to_string(eid_) + " exceeded the work limit of " +
                         std::to_string(limit_) + " bindings (SPEC v2 §8 S3); the run stops, no row is truncated; "
                         "raise it with --work-limit"),
      eid(eid_),
      limit(limit_) {}

std::optional<Block> parse_block(std::string_view name) {
  for (Block b : kAllBlocks)
    if (block_name(b) == name) return b;
  return std::nullopt;
}

std::vector<std::string> column_names(Block b, std::span<const std::uint32_t> bins) {
  std::vector<std::string> out;
  const std::string base(block_name(b));
  if (bins.empty()) return {base};  // a count block's one column (SPEC v3 R7)
  for (std::size_t i = 0; i < bins.size(); ++i) {
    const std::string hi = i + 1 < bins.size() ? std::to_string(bins[i + 1]) : "inf";
    out.push_back(base + "[" + std::to_string(bins[i]) + "," + hi + ")");
  }
  return out;
}

}  // namespace blz
