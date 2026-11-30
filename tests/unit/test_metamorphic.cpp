// Metamorphic tests (SPEC v2 §3.4, §10, SPEC v3 R3): the fast share. AC-V3-1's runs
// (bench/ac_v3_1.sh) are the full suite.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <string>
#include <vector>

#include "runtime/fuzz_diff.hpp"
#include "runtime/metamorphic.hpp"
#include "runtime/profile.hpp"

using namespace blz;

namespace {

void check_clean(const MetamorphicResult& r, std::uint64_t graphs, const Profile& prof) {
  CHECK(r.graphs == graphs);
  CHECK(r.bad_seeds.empty());
  for (MetaTest t : kMetaTests) {
    INFO(meta_test_name(t));
    CHECK((r.rows_compared[int(t)] > 0) == meta_test_applies(t, prof));
    for (std::uint64_t n : r.mismatched_rows[int(t)]) CHECK(n == 0);
    CHECK(r.vstats_mismatched_rows[int(t)] == 0);
  }
}

}  // namespace

// clean_all enables every clean pattern (SPEC v3 §4.4). At this work limit lcyc reaches it on some
// graphs, which are inconclusive for lcyc (R11), and completes on the others.
TEST_CASE("metamorphic: clean_all on the clean oracle and cpu, lcyc limited on some graphs (SPEC v3 F6, R11)") {
  const Profile clean = load_profile(std::string(BLZ_SOURCE_DIR) + "/configs/profiles/clean_all.yaml");
  for (Backend b : {Backend::oracle, Backend::cpu}) {
    INFO(backend_name(b));
    const MetamorphicResult r = metamorphic(clean, b, 0, 60, {}, {}, 100'000);
    check_clean(r, 60, clean);
    CHECK(r.limited_graphs[int(Block::lcyc)] > 0);
    CHECK(r.limited_graphs[int(Block::lcyc)] < 30);
    for (const ProfileBlock& pb : clean.blocks)
      if (pb.block != Block::lcyc) CHECK(r.limited_graphs[int(pb.block)] == 0);
    // The sparse-time setting (SPEC v3 §4.4), every block with nonzero rows (path hit).
    const MetamorphicResult sp = metamorphic(clean, b, 0, 500, {}, {}, kDefaultWorkLimit, FuzzSetting::sparse);
    check_clean(sp, 500, clean);
    for (const ProfileBlock& pb : clean.blocks) {
      INFO(block_name(pb.block));
      CHECK(sp.limited_graphs[int(pb.block)] == 0);
      CHECK(sp.nonzero_rows[int(pb.block)] > 0);
    }
    CHECK(sp.vstats_nonzero_rows > 0);
    CHECK((sp.vstats_sides > 0) == (b == Backend::cpu));  // the oracle computes per row
    CHECK((sp.filtered.sg_marks_skipped > 0) == (b == Backend::cpu));  // H11's path hit
    CHECK((sp.filtered.sg_bits_skipped > 0) == (b == Backend::cpu));   // H13's path hit
  }
}

// R8's vstats in every test but order relaxation: each row once per
// graph per test on top of the pattern blocks' (prefix closure: per cut).
TEST_CASE("metamorphic: a clean profile's vstats are compared in every test that applies") {
  Profile all = load_profile(std::string(BLZ_SOURCE_DIR) + "/configs/profiles/clean_all.yaml");
  std::erase_if(all.blocks, [](const ProfileBlock& pb) { return pb.block != Block::fan_in; });
  Profile none = all;
  none.vstats.reset();
  const MetamorphicResult with = metamorphic(all, Backend::cpu, 0, 40, {}, {});
  const MetamorphicResult without = metamorphic(none, Backend::cpu, 0, 40, {}, {});
  for (MetaTest t : {MetaTest::relabeling, MetaTest::time_shift, MetaTest::tie_permutation})
    CHECK(with.rows_compared[int(t)] == 2 * without.rows_compared[int(t)]);
  CHECK(with.rows_compared[int(MetaTest::prefix_closure)] == 2 * without.rows_compared[int(MetaTest::prefix_closure)]);
  CHECK(with.rows_compared[int(MetaTest::duplicate_uvt)] == 2 * without.rows_compared[int(MetaTest::duplicate_uvt)]);
  CHECK(without.rows_compared[int(MetaTest::duplicate_uvt)] > 0);
  CHECK(with.vstats_nonzero_rows > 0);
  CHECK(without.vstats_nonzero_rows == 0);
}

TEST_CASE("metamorphic: every row of every block is compared") {
  // Every registered block but lcyc (which may reach its work limit), without vstats.
  Profile p = clean_registry_profile();
  std::erase_if(p.blocks, [](const ProfileBlock& pb) { return pb.block == Block::lcyc; });
  p.vstats.reset();
  const MetamorphicResult r = metamorphic(p, Backend::oracle, 0, 20, std::vector<std::uint32_t>{2}, {});
  const std::uint64_t blocks = p.blocks.size();
  CHECK(r.graphs == 20);
  CHECK(r.rows_compared[int(MetaTest::relabeling)] == r.edges * blocks);
  CHECK(r.rows_compared[int(MetaTest::time_shift)] == r.edges * blocks);
  // Two cuts per graph, each shorter than the graph.
  CHECK(r.rows_compared[int(MetaTest::prefix_closure)] > 0);
  CHECK(r.rows_compared[int(MetaTest::prefix_closure)] < 2 * r.edges * blocks);
}

TEST_CASE("metamorphic: E404 for a profile the backend cannot run") {
  Profile p = clean_registry_profile();
  for (ProfileBlock& pb : p.blocks)
    if (pb.block == Block::sg) pb.patterns.resize(1);
  CHECK_THROWS_WITH(metamorphic(p, Backend::oracle, 0, 1, {}, {}),
                    Catch::Matchers::ContainsSubstring("E404: the clean oracle computes block sg"));
}
