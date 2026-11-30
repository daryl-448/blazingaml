#pragma once
// Which of a profile's blocks a backend mines together: CUDA scan fusions (SPEC v2 §8 S7, blzc
// --fuse) and CPU SG-pair fusions (SPEC v3 §5.3 H10).
#include <span>
#include <string>
#include <vector>

#include "blz/registry.hpp"
#include "runtime/profile.hpp"

namespace blz {

// One mining unit (CPU or CUDA): a fusion's blocks, or one block whose patterns run one after
// another (unfused). For a partial-block CPU fusion (e.g. clean_sg_gather + clean_sg_ord, where
// sg also runs clean_sg_scatter), `extra[s]` holds slot s's remaining patterns in profile order.
struct MiningUnit {
  const FusionInfo* fusion = nullptr;                  // null: unfused
  std::vector<const ProfileBlock*> blocks;             // fused: slot s's block at s; unfused: the one block
  std::vector<std::vector<const PatternInfo*>> extra;  // per slot: patterns of blocks[s] not covered by `fusion`
  std::vector<std::size_t> profile_order;              // slot indices in the order they appeared in `blocks`
  std::string name() const;                            // the fusion's name, or the block's
};
using CudaUnit = MiningUnit;

// The units of `blocks` (a run's selection, in profile order) for `backend`.
// - On CUDA with `fuse`: a CUDA fusion (`!f.cpu`) applies when `blocks` holds, for each slot, a
//   block whose patterns are exactly that slot's members (in any order).
// - On CPU with `fuse`: a CPU fusion (`f.cpu != nullptr`) applies when `blocks` holds, for each
//   slot, a block whose patterns contain that slot's members, and every slot has the same window
//   and the same `sg_filter` setting. Unfused patterns of each slot stay in `extra[s]`.
// Fusions are tried in `fusions` order, and a block joins at most one. Every other block is a unit
// of its own. Units are ordered by their first block's position in `blocks`.
std::vector<MiningUnit> mining_units(std::span<const ProfileBlock* const> blocks, Backend backend, bool fuse,
                                     std::span<const FusionInfo> fusions = registered_fusions());

std::vector<CudaUnit> cuda_units(std::span<const ProfileBlock* const> blocks, bool fuse,
                                 std::span<const FusionInfo> fusions = registered_fusions());

std::vector<MiningUnit> cpu_units(std::span<const ProfileBlock* const> blocks, bool fuse = true,
                                  std::span<const FusionInfo> fusions = registered_fusions());

}  // namespace blz
