#include "runtime/fusion.hpp"

#include <algorithm>
#include <numeric>

namespace blz {

std::string MiningUnit::name() const {
  return fusion ? std::string(fusion->name) : std::string(block_name(blocks.front()->block));
}

std::vector<MiningUnit> mining_units(std::span<const ProfileBlock* const> blocks, Backend backend, bool fuse,
                                     std::span<const FusionInfo> fusions) {
  std::vector<bool> used(blocks.size(), false);
  std::vector<std::pair<std::size_t, MiningUnit>> units;  // (first block's position, unit)
  const auto sorted = [](std::vector<const PatternInfo*> v) {
    std::sort(v.begin(), v.end());
    return v;
  };
  const bool try_fuse = fuse && (backend == Backend::cuda || backend == Backend::cpu);
  for (const FusionInfo& f : try_fuse ? fusions : std::span<const FusionInfo>{}) {
    const bool is_cpu = f.cpu != nullptr;
    if ((backend == Backend::cpu) != is_cpu) continue;
    std::uint32_t nslots = 0;
    for (std::uint32_t s : f.slots) nslots = std::max(nslots, s + 1);
    std::vector<std::size_t> at(nslots, blocks.size());  // slot -> position in blocks
    std::vector<std::vector<const PatternInfo*>> extra(nslots);
    bool all = true;
    for (std::uint32_t s = 0; s < nslots && all; ++s) {
      std::vector<const PatternInfo*> want;
      for (std::size_t k = 0; k < f.members.size(); ++k)
        if (f.slots[k] == s) want.push_back(f.members[k]);
      want = sorted(want);
      for (std::size_t i = 0; i < blocks.size() && at[s] == blocks.size(); ++i) {
        if (used[i]) continue;
        if (!is_cpu) {
          if (sorted(blocks[i]->patterns) == want) at[s] = i;
        } else {
          // CPU fusion (SPEC v3 §5.3 H10): the block must contain every pattern of slot s; any
          // other patterns of the block (e.g. clean_sg_scatter) stay in extra[s].
          std::vector<const PatternInfo*> rem;
          std::vector<const PatternInfo*> matched;
          for (const PatternInfo* p : blocks[i]->patterns) {
            if (std::binary_search(want.begin(), want.end(), p)) matched.push_back(p);
            else rem.push_back(p);
          }
          if (sorted(matched) == want) {
            at[s] = i;
            extra[s] = std::move(rem);
          }
        }
      }
      all = at[s] != blocks.size();
    }
    if (!all) continue;
    // Two slots of one fusion must resolve to distinct blocks.
    bool distinct = true;
    for (std::size_t s = 0; s < nslots && distinct; ++s)
      for (std::size_t t = s + 1; t < nslots; ++t)
        if (at[s] == at[t]) distinct = false;
    if (!distinct) continue;
    if (is_cpu) {
      bool compat = true;
      for (std::size_t s = 1; s < nslots; ++s) {
        if (blocks[at[s]]->params.window != blocks[at[0]]->params.window) compat = false;
        if (blocks[at[s]]->params.sg_filter != blocks[at[0]]->params.sg_filter) compat = false;
      }
      if (!compat) continue;
    }
    MiningUnit u{&f, {}, std::move(extra), {}};
    u.profile_order.resize(nslots);
    std::iota(u.profile_order.begin(), u.profile_order.end(), std::size_t(0));
    std::sort(u.profile_order.begin(), u.profile_order.end(),
              [&](std::size_t a, std::size_t b) { return at[a] < at[b]; });
    for (std::size_t i : at) {
      used[i] = true;
      u.blocks.push_back(blocks[i]);
    }
    units.emplace_back(*std::min_element(at.begin(), at.end()), std::move(u));
  }
  for (std::size_t i = 0; i < blocks.size(); ++i)
    if (!used[i]) units.emplace_back(i, MiningUnit{nullptr, {blocks[i]}, {}, {0}});
  std::stable_sort(units.begin(), units.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<MiningUnit> out;
  for (auto& [pos, u] : units) out.push_back(std::move(u));
  return out;
}

std::vector<CudaUnit> cuda_units(std::span<const ProfileBlock* const> blocks, bool fuse,
                                 std::span<const FusionInfo> fusions) {
  return mining_units(blocks, Backend::cuda, fuse, fusions);
}

std::vector<MiningUnit> cpu_units(std::span<const ProfileBlock* const> blocks, bool fuse,
                                  std::span<const FusionInfo> fusions) {
  return mining_units(blocks, Backend::cpu, fuse, fusions);
}

}  // namespace blz
