// SPEC v2 §8 S7, multi-pattern fusion: blzc's fusion plan (plan_fusions, emit_fused_cuda) and the
// runtime's choice of fused units (cuda_units). The fused kernels' rows are test_pack_fuse.cpp's.
#include <catch2/catch_test_macros.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "codegen/codegen.hpp"
#include "runtime/fusion.hpp"
#include "runtime/profile.hpp"

using namespace blz;

namespace {

std::vector<ir::Pattern> library(const std::vector<std::string>& names) {
  std::vector<ir::Pattern> out;
  for (const std::string& n : names)
    out.push_back(ir::compile_file(std::string(BLZ_SOURCE_DIR) + "/patterns/clean/" + n + ".yaml"));
  return out;
}

const PatternInfo* pattern(const std::string& name) {
  for (const PatternInfo& p : registered_patterns())
    if (p.name == name) return &p;
  FAIL("no pattern " << name);
  return nullptr;
}

std::vector<std::string> names(const std::vector<CudaUnit>& units) {
  std::vector<std::string> out;
  for (const CudaUnit& u : units) out.push_back(u.name());
  return out;
}

}  // namespace

TEST_CASE("fusion: blzc fuses sweep-shaped members over one list into one scan (D-46)") {
  const auto pats = library({"clean_fan_in", "clean_deg_in", "clean_fan_out", "clean_deg_out"});
  const auto fs = codegen::plan_fusions(pats, {{"clean_fan_in", "clean_deg_in"}, {"clean_deg_out", "clean_fan_out"}});
  REQUIRE(fs.size() == 2);
  CHECK(fs[0].id == "clean_fan_in__clean_deg_in");
  CHECK(fs[0].name == "clean_fan_in+clean_deg_in");
  CHECK(fs[0].members == std::vector<std::size_t>{0, 1});
  CHECK(fs[0].slots == std::vector<std::uint32_t>{0, 1});
  CHECK(fs[0].first_scans == std::vector<std::string>{"dst.in", "dst.in"});
  CHECK(fs[1].name == "clean_deg_out+clean_fan_out");  // --fuse order
  CHECK(fs[1].first_scans == std::vector<std::string>{"src.out", "src.out"});

  const std::vector<std::string> stems = {"clean_fan_in", "clean_deg_in", "clean_fan_out", "clean_deg_out"};
  const std::string scan = codegen::emit_fused_cuda(fs[0], pats).text;
  CHECK(scan.find("fused_clean_fan_in__clean_deg_in_trigger(g, p, e, lane, cuda::kWarpSize, out);") != std::string::npos);
  CHECK(scan.find("g.in.distinct_first(j, m0_lo) && m0_keep(y)) ++m0_i_n;") != std::string::npos);  // fan_in: distinct
  CHECK(scan.find("if (j >= m1_lo && m1_keep(y)) ++m1_i_n;") != std::string::npos);                  // deg_in: edges
  CHECK(scan.find("}(sinks[1]);") != std::string::npos);

  const std::string reg = codegen::emit_registry(pats, stems, fs).text;
  CHECK(reg.find("\"clean_fan_in+clean_deg_in\"") != std::string::npos);
  CHECK(reg.find("std::span<const FusionInfo> registered_fusions() { return kFusions; }") != std::string::npos);
}

TEST_CASE("fusion: blzc rejects bad --fuse groups") {
  const auto pats = library({"clean_fan_in", "clean_deg_in", "clean_fan_out", "clean_sg_gather", "clean_sg_scatter",
                             "clean_lcyc"});
  const auto rejects = [&](const std::vector<std::vector<std::string>>& groups, const std::string& why) {
    try {
      codegen::plan_fusions(pats, groups);
      FAIL("accepted");
    } catch (const std::runtime_error& e) {
      INFO(e.what());
      CHECK(std::string(e.what()).find(why) != std::string::npos);
    }
  };
  rejects({{"clean_fan_in"}}, "a fusion has 2 to 4 patterns");
  rejects({{"clean_fan_in", "nope"}}, "no pattern named 'nope'");
  rejects({{"clean_fan_in", "clean_deg_in"}, {"clean_deg_in", "clean_lcyc"}}, "'clean_deg_in' is already in a fusion");
  rejects({{"clean_fan_in", "clean_lcyc"}}, "work_limit: true");
  // sg_gather and sg_scatter scan X.in and Y.out with binding stages: not one sweep (D-46).
  rejects({{"clean_sg_gather", "clean_sg_scatter"}}, "'clean_sg_gather' is not a count over one trigger list");
  rejects({{"clean_fan_in", "clean_fan_out"}}, "'clean_fan_out' scans src.out, 'clean_fan_in' scans dst.in");
}

TEST_CASE("fusion: cuda_units fuses exactly the blocks whose patterns are a fusion's slots") {
  if (registered_fusions().empty()) SKIP("built without blzc --fuse");
  const Profile prof = load_profile(std::string(BLZ_SOURCE_DIR) + "/configs/profiles/clean_default.yaml");
  std::vector<const ProfileBlock*> all;
  for (const ProfileBlock& b : prof.blocks) all.push_back(&b);
  CHECK(names(cuda_units(all, false)) ==
        std::vector<std::string>{"fan_in", "fan_out", "deg_in", "deg_out", "sg", "sg_ord", "tcyc"});
  const auto fused = cuda_units(all, true);
  CHECK(names(fused) ==
        std::vector<std::string>{"clean_fan_in+clean_deg_in", "clean_fan_out+clean_deg_out", "sg", "sg_ord", "tcyc"});
  // Each fused unit's blocks are in slot order: slot s writes blocks[s].
  CHECK(fused[0].blocks == std::vector<const ProfileBlock*>{prof.find(Block::fan_in), prof.find(Block::deg_in)});
  CHECK(fused[1].blocks == std::vector<const ProfileBlock*>{prof.find(Block::fan_out), prof.find(Block::deg_out)});

  // A selection without a fusion's partner block stays unfused; the order is the selection's.
  const std::vector<const ProfileBlock*> some = {prof.find(Block::deg_out), prof.find(Block::fan_in), prof.find(Block::fan_out)};
  CHECK(names(cuda_units(some, true)) == std::vector<std::string>{"clean_fan_out+clean_deg_out", "fan_in"});

  // A block with other patterns than the slot's members is not the slot's block.
  ProfileBlock fan_in = *prof.find(Block::fan_in);
  fan_in.patterns = {pattern("clean_fan_in"), pattern("clean_fan_total")};
  CHECK(names(cuda_units(std::vector<const ProfileBlock*>{&fan_in, prof.find(Block::deg_in)}, true)) ==
        std::vector<std::string>{"fan_in", "deg_in"});
}

TEST_CASE("fusion: blzc auto-detects CPU SG+sg_ord fusion and refuses drifted specs (SPEC v3 §5.3 H10)") {
  const auto pats = library({"clean_sg_gather", "clean_sg_ord", "clean_sg_scatter"});
  const auto fs = codegen::plan_cpu_fusions(pats);
  REQUIRE(fs.size() == 1);
  CHECK(fs[0].cpu);
  CHECK(fs[0].id == "clean_sg_gather__clean_sg_ord");
  CHECK(fs[0].name == "clean_sg_gather+clean_sg_ord");
  CHECK(fs[0].members == std::vector<std::size_t>{0, 1});
  CHECK(fs[0].slots == std::vector<std::uint32_t>{0, 1});

  const std::string code = codegen::emit_fused_cpu(fs, pats).text;
  CHECK(code.find("fused_clean_sg_gather__clean_sg_ord_cpu(") != std::string::npos);
  CHECK(code.find("fused_clean_sg_gather__clean_sg_ord_trigger_sg_filter(") != std::string::npos);
  CHECK(code.find("out0.emit(len_I_u, 2);") != std::string::npos);
  CHECK(code.find("out1.emit(len_I_o, 2);") != std::string::npos);

  // If sg_ord drifts from sg's gather in any way but its order constraint, blzc emits no CPU
  // fusion. Each drift keeps both plans eligible for the degree-2 filter, so only the structural
  // comparison can refuse it.
  const std::string ord_text =
      ir::read_text_file(std::string(BLZ_SOURCE_DIR) + "/patterns/clean/clean_sg_ord.yaml");
  const auto drifted = [&](const std::string& from, const std::string& to) {
    std::string s = ord_text;
    const auto pos = s.find(from);
    REQUIRE(pos != std::string::npos);
    s.replace(pos, from.size(), to);
    const ir::Pattern o = ir::compile_text(s, "drifted.yaml");
    REQUIRE(o.plan.sg_deg2);
    return o;
  };
  REQUIRE(pats[0].plan.sg_deg2);
  const std::string order = "constraints:\n      - skip_if: \"e2.t > e3.t\"";
  CHECK(codegen::plan_cpu_fusions({pats[0], drifted("skip_if: \"S == W\"", "skip_if: \"S == X\"")}).empty());
  CHECK(codegen::plan_cpu_fusions({pats[0], drifted(order, "constraints: []")}).empty());

  // With --disable find_start, no CPU fusion is emitted.
  const auto off_u = ir::compile_file(std::string(BLZ_SOURCE_DIR) + "/patterns/clean/clean_sg_gather.yaml", {},
                                      ir::parse_disable("find_start"));
  const auto off_o = ir::compile_file(std::string(BLZ_SOURCE_DIR) + "/patterns/clean/clean_sg_ord.yaml", {},
                                      ir::parse_disable("find_start"));
  CHECK(codegen::plan_cpu_fusions({off_u, off_o}).empty());
  CHECK(codegen::emit_fused_cpu({}, {off_u, off_o}).text.find("no CPU fusions") != std::string::npos);
}

TEST_CASE("fusion: cpu_units fuses sg and sg_ord iff windows and sg_filter match (SPEC v3 §5.3 H10)") {
  if (!disabled_optimizations().empty()) SKIP("CPU fusion is off in --disable builds");
  const Profile prof = load_profile(std::string(BLZ_SOURCE_DIR) + "/configs/profiles/clean_default.yaml");
  std::vector<const ProfileBlock*> all;
  for (const ProfileBlock& b : prof.blocks) all.push_back(&b);

  // Off: unfused.
  CHECK(names(cpu_units(all, false)) ==
        std::vector<std::string>{"fan_in", "fan_out", "deg_in", "deg_out", "sg", "sg_ord", "tcyc"});

  // On with equal windows and sg_filter: sg + sg_ord fuse, keeping clean_sg_scatter in extra[0].
  const auto fused = cpu_units(all, true);
  CHECK(names(fused) ==
        std::vector<std::string>{"fan_in", "fan_out", "deg_in", "deg_out", "clean_sg_gather+clean_sg_ord", "tcyc"});
  const MiningUnit& u = fused[4];
  REQUIRE(u.fusion != nullptr);
  REQUIRE(u.fusion->cpu != nullptr);
  CHECK(u.blocks == std::vector<const ProfileBlock*>{prof.find(Block::sg), prof.find(Block::sg_ord)});
  CHECK(u.extra.size() == 2);
  CHECK(u.extra[0] == std::vector<const PatternInfo*>{pattern("clean_sg_scatter")});
  CHECK(u.extra[1].empty());

  // The streams keep the selection's order, so the pair fuses only when adjacent in slot order.
  CHECK(names(cpu_units(std::vector<const ProfileBlock*>{prof.find(Block::sg_ord), prof.find(Block::sg)}, true)) ==
        std::vector<std::string>{"sg_ord", "sg"});
  CHECK(names(cpu_units(std::vector<const ProfileBlock*>{prof.find(Block::sg), prof.find(Block::tcyc),
                                                         prof.find(Block::sg_ord)},
                        true)) == std::vector<std::string>{"sg", "tcyc", "sg_ord"});

  // Different windows: must not fuse.
  ProfileBlock sg_diff_w = *prof.find(Block::sg);
  sg_diff_w.params.window += 1;
  CHECK(names(cpu_units(std::vector<const ProfileBlock*>{&sg_diff_w, prof.find(Block::sg_ord)}, true)) ==
        std::vector<std::string>{"sg", "sg_ord"});

  // Different sg_filter: must not fuse.
  ProfileBlock sg_diff_f = *prof.find(Block::sg);
  sg_diff_f.params.sg_filter = !sg_diff_f.params.sg_filter;
  CHECK(names(cpu_units(std::vector<const ProfileBlock*>{&sg_diff_f, prof.find(Block::sg_ord)}, true)) ==
        std::vector<std::string>{"sg", "sg_ord"});

  // Only one of the two selected: must not fuse.
  CHECK(names(cpu_units(std::vector<const ProfileBlock*>{prof.find(Block::sg)}, true)) ==
        std::vector<std::string>{"sg"});
}
