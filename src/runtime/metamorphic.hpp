#pragma once
// Metamorphic tests (SPEC v2 §3.4): transformations of a fuzz graph (§13.3 of v1) under which
// every row must stay the same. They catch semantic mistakes that backend parity cannot, because
// every backend would share them.
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "graph/fuzz_gen.hpp"
#include "runtime/profile.hpp"

namespace blz {

// The tests of §3.4, and SPEC v3 R3's tie permutation and duplicate (u, v, t).
enum class MetaTest {
  prefix_closure,
  relabeling,
  time_shift,
  visibility_invariance,
  order_relaxation,
  tie_permutation,
  duplicate_uvt
};
inline constexpr std::array<MetaTest, 7> kMetaTests = {
    MetaTest::prefix_closure,   MetaTest::relabeling,      MetaTest::time_shift,   MetaTest::visibility_invariance,
    MetaTest::order_relaxation, MetaTest::tie_permutation, MetaTest::duplicate_uvt};
const char* meta_test_name(MetaTest t);

// Whether test `t` runs for `prof` on `backend`: visibility invariance needs a legacy profile with
// a tcyc or tchain block (every backend runs both visibilities since P10); order relaxation needs an
// sg_ord block; tie permutation and duplicate (u, v, t) need timestamp visibility (SPEC v3 R3).
bool meta_test_applies(MetaTest t, const Profile& prof, Backend backend);

struct MetamorphicResult {
  std::uint64_t graphs = 0, edges = 0;
  // [test][block]: rows that differ from the untransformed graph's, summed over the graphs (and,
  // for prefix closure, over its cuts; for cuda and the hybrid, over the runs).
  std::array<std::array<std::uint64_t, kAllBlocks.size()>, kMetaTests.size()> mismatched_rows{};
  // [test]: rows compared, summed the same way.
  std::array<std::uint64_t, kMetaTests.size()> rows_compared{};
  // [block]: graphs where the block reached the work limit on the base or a transformed graph, so
  // none of its rows were compared (SPEC v3 R11: inconclusive).
  std::array<std::uint64_t, kAllBlocks.size()> limited_graphs{};
  // Path hit (SPEC v3 §4.4 item 6): what the graphs exercise, and per block the untransformed
  // graphs' nonzero rows (the first run's, where the block completed).
  FuzzHits hits;
  std::array<std::uint64_t, kAllBlocks.size()> nonzero_rows{};
  // vstats (a profile with them, SPEC v3 R8): [test] rows that differ in any bit (rows_compared
  // counts them too); the untransformed graphs' nonzero rows and the distinct sides the backend
  // computed for them (the oracle: none).
  std::array<std::uint64_t, kMetaTests.size()> vstats_mismatched_rows{};
  std::uint64_t vstats_nonzero_rows = 0, vstats_sides = 0;
  // cpu: path-hit counters for H1 (slab SCC), H2 (SG filter) and H3 (sweep fast paths) on the
  // untransformed graphs (SPEC v3 §4.4 item 6).
  struct {
    std::uint64_t slab_triggers = 0, slab_bindings = 0, sg_triggers = 0, sg_bindings = 0;
    std::uint64_t sweep_direct_writes = 0, sweep_tie_skipped = 0, sweep_range_rank_rows = 0;
  } filtered;
  std::vector<std::uint64_t> bad_seeds;  // ascending
};

// Runs every test on the graphs of seeds [s0, s1) in `setting` (fuzz_gen.hpp: dense or sparse-time,
// SPEC v3 §4.4), for every block of `prof` with its patterns
// and k_max, each graph's own window, and fuzz_bins() (`bins`, each block's own bins when `bins` is
// empty, none for a count block), on one backend: the profile's oracle (ProfileOracle: the clean
// oracle for a clean profile), or a generated backend on the profile's index (Profile::self_loops):
// cpu, cuda once per light/heavy threshold in `thresholds`, the hybrid (sorted schedule, pruning on
// its CPU side) once per pair of a threshold and a CPU threshold in `cpu_thresholds`. Every run has
// `work_limit`; a block that reaches it on a graph is left out of that graph's tests. Per graph:
//   - prefix closure: mining the first k edges gives the same rows for them as mining the whole
//     graph, at two cuts k drawn from the seed (under timestamp visibility, k is moved forward
//     to the next timestamp boundary);
//   - relabeling: a seeded permutation of the node ids leaves every row unchanged;
//   - time shift: adding a seeded constant in [1, 2^30] to every timestamp leaves every row
//     unchanged;
//   - visibility invariance (legacy profiles: a clean one's visibility is fixed, SPEC v3 R3): tcyc
//     and tchain mined under the other visibility (stream <-> timestamp) give the same rows (SPEC
//     v2 §6.1, §8 S5);
//   - order relaxation: per row, sg_ord's instance count (the sum over its bins) is at most that
//     of sg_gather (clean_sg_gather for a clean profile, SPEC v3 R6) mined alone at sg_ord's
//     window and bins, by the same backend (SPEC v2 §6.3);
//   - tie permutation (SPEC v3 R3a): a seeded shuffle of the edges inside each timestamp, each row
//     moving with its edge, leaves every row unchanged;
//   - duplicate (u, v, t) (SPEC v3 R3b): edges with the same (u, v, t) have the same row in every
//     block (rows_compared counts the edges after the first of each such group, per block).
// A profile with vstats has them in every test but visibility invariance and order relaxation, at
// each graph's window with fuzz_amounts(seed), which move with their edges (prefix closure keeps
// the prefix's, tie permutation permutes them). Ages are differences of timestamps, so the time
// shift leaves them exact.
// check_profile_backend(prof, backend) must hold; this throws otherwise.
MetamorphicResult metamorphic(const Profile& prof, Backend backend, std::uint64_t s0, std::uint64_t s1,
                              std::span<const std::uint32_t> bins, std::span<const std::uint32_t> thresholds,
                              std::span<const std::uint32_t> cpu_thresholds = {},
                              std::uint64_t work_limit = kDefaultWorkLimit, FuzzSetting setting = FuzzSetting::dense);

}  // namespace blz
