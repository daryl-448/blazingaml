// Semantic profiles (SPEC v2 §3.1, SPEC v3 §3.2): the loader, the profile id, E403 at load and
// E404 per backend.
#include <catch2/catch_test_macros.hpp>
#include <string>
#include <vector>

#include "blz/registry.hpp"
#include "runtime/profile.hpp"

using namespace blz;

namespace {

const std::string kSrc = BLZ_SOURCE_DIR;
const std::string kClean = "family: clean\nvisibility: timestamp\ncredit: trigger\nk_max: 10\n";

std::string error_of(const std::string& yaml, std::span<const PatternInfo> reg = registered_patterns()) {
  try {
    parse_profile(yaml, "p.yaml", reg);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "ok";
}

std::string backend_error(const Profile& p, Backend b) {
  try {
    check_profile_backend(p, b);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "ok";
}

// A minimal profile with the given body after `blocks:` (the first block is on line 8).
std::string profile(const std::string& blocks, const std::string& head = kClean) {
  return "version: 2\nprofile: t\n" + head + "blocks:\n" + blocks;
}

}  // namespace

TEST_CASE("profiles: the committed profiles load, with their ids (SPEC v2 §3.1, SPEC v3 AC-V3-0)") {
  const Profile d = load_profile(kSrc + "/configs/profiles/clean_default.yaml");
  CHECK(d.name == "clean_default");
  // The ids the profiles had before the legacy family was retired (D-108): canonical() still
  // hashes `visibility: timestamp` and `family: clean`.
  CHECK(d.id() == "abbd3459e1336a69");
  CHECK(load_profile(kSrc + "/configs/profiles/clean_all.yaml").id() == "1687128491d0e283");
  CHECK(load_profile(kSrc + "/configs/profiles/clean_e16.yaml").id() == "e4a517e1a417f72e");
  CHECK(load_profile(kSrc + "/configs/profiles/clean_e16_q8.yaml").id() == "c4bb497f30e6c36b");
  CHECK(load_profile(kSrc + "/configs/profiles/clean_wc_hi_small.yaml").id() == "d46576bd06654fdf");

  REQUIRE(d.blocks.size() == 7);
  const std::vector<Block> order = {Block::fan_in, Block::fan_out, Block::deg_in, Block::deg_out,
                                    Block::sg,     Block::sg_ord,  Block::tcyc};
  for (std::size_t i = 0; i < order.size(); ++i) CHECK(d.blocks[i].block == order[i]);
  const ProfileBlock* sg = d.find(Block::sg);
  REQUIRE(sg != nullptr);
  REQUIRE(sg->patterns.size() == 2);
  CHECK(std::string(sg->patterns[0]->name) == "clean_sg_gather");
  CHECK(std::string(sg->patterns[1]->name) == "clean_sg_scatter");
  CHECK(sg->params.window == 21600);
  CHECK(sg->params.bins.size() == 10);
  CHECK(d.find(Block::tcyc)->params.bins.size() == 9);
  CHECK(d.find(Block::fan_in)->params.bins.empty());  // a count block (R7)

  const auto r = d.resolved();
  CHECK(r["profile"] == "clean_default");
  CHECK(r["blocks"]["sg"]["patterns"][0]["spec_sha256"].get<std::string>().size() == 64);
  CHECK(r["block_order"].size() == 7);
  CHECK(r["credit"] == "trigger");
  CHECK(r["visibility"] == "timestamp");
  CHECK(r["family"] == "clean");
  // The canonical form leaves out the labels.
  const auto c = d.canonical();
  CHECK_FALSE(c.contains("profile"));
  CHECK(c["credit"] == "trigger");
  CHECK(c["visibility"] == "timestamp");
  CHECK(c["family"] == "clean");
  CHECK(c["blocks"]["fan_in"]["bins"] == nlohmann::json::array());

  // Every block runs on every backend.
  for (const char* name : {"clean_default", "clean_wc_hi_small", "clean_all"}) {
    INFO(name);
    const Profile p = load_profile(kSrc + "/configs/profiles/" + name + ".yaml");
    for (Backend b : {Backend::oracle, Backend::cpu, Backend::cuda}) CHECK(backend_error(p, b) == "ok");
  }
}

TEST_CASE("profiles: the id follows every semantic field and the block order") {
  const std::string fan = "  fan_in: {patterns: [clean_fan_in], window: 86400, bins: [2, 3]}\n";
  const std::string deg = "  deg_in: {patterns: [clean_deg_in], window: 86400, bins: [2, 3]}\n";
  const std::string base = parse_profile(profile(fan + deg), "a.yaml").id();
  // The name and the file are labels.
  std::string renamed = profile(fan + deg);
  renamed.replace(renamed.find("profile: t"), 10, "profile: other");
  CHECK(parse_profile(renamed, "b.yaml").id() == base);
  CHECK(parse_profile(profile(deg + fan), "a.yaml").id() != base);
  CHECK(parse_profile(profile(fan), "a.yaml").id() != base);
  CHECK(parse_profile(profile("  fan_in: {patterns: [clean_fan_in], window: 86400, bins: [2, 4]}\n" + deg), "a.yaml").id() !=
        base);
  CHECK(parse_profile(profile("  fan_in: {patterns: [clean_fan_in], window: 3600, bins: [2, 3]}\n" + deg), "a.yaml").id() !=
        base);
  CHECK(parse_profile(profile("  fan_in: {patterns: [clean_fan_in], window: 86400}\n" + deg), "a.yaml").id() != base);
  CHECK(parse_profile(profile(fan + deg, "family: clean\nvisibility: timestamp\ncredit: trigger\nk_max: 12\n"),
                      "a.yaml")
            .id() != base);
  // A changed spec changes the id: the patterns enter it by their spec's SHA-256.
  std::vector<PatternInfo> reg(registered_patterns().begin(), registered_patterns().end());
  for (PatternInfo& pi : reg)
    if (std::string(pi.name) == "clean_fan_in") pi.spec_sha256 = "0000000000000000000000000000000000000000000000000000000000000000";
  CHECK(parse_profile(profile(fan + deg), "a.yaml", reg).id() != base);
}

TEST_CASE("profiles: E403 at load, with the file, line and column (SPEC v3 §3.2, R3, R7)") {
  CHECK(error_of(profile("  fan_in: {patterns: [fan_inn], window: 86400, bins: [2]}\n")) ==
        "p.yaml:8:23: error E403: unknown pattern 'fan_inn': no compiled pattern has this name");
  CHECK(error_of(profile("  fan_in: {patterns: [clean_fan_out], window: 86400, bins: [2]}\n")) ==
        "p.yaml:8:23: error E403: pattern 'clean_fan_out' (patterns/clean/clean_fan_out.yaml) emits into block "
        "'fan_out', not 'fan_in'");
  // A profile has timestamp visibility (R3), as every clean pattern pins it (E207).
  for (const PatternInfo& pi : registered_patterns()) CHECK(std::string(pi.visibility) == "timestamp");
  CHECK(error_of(profile("  fan_in: {patterns: [clean_fan_in], window: 86400}\n",
                         "family: clean\nvisibility: stream\ncredit: trigger\nk_max: 10\n")) ==
        "p.yaml:4:13: error E403: a clean profile has visibility: timestamp (SPEC v3 R3), found 'stream'");
  // Only clean patterns: a registry entry of another family is refused.
  std::vector<PatternInfo> reg(registered_patterns().begin(), registered_patterns().end());
  for (PatternInfo& pi : reg)
    if (std::string(pi.name) == "clean_fan_in") pi.family = "legacy";
  CHECK(error_of(profile("  fan_in: {patterns: [clean_fan_in], window: 86400}\n"), reg) ==
        "p.yaml:8:23: error E403: pattern 'clean_fan_in' (patterns/clean/clean_fan_in.yaml) is not a clean pattern "
        "(SPEC v3 §3.2)");
  // A count block holds one_instance patterns only.
  CHECK(error_of(profile("  sg: {patterns: [clean_sg_gather], window: 21600}\n")) ==
        "p.yaml:8:19: error E403: pattern 'clean_sg_gather' (patterns/clean/clean_sg_gather.yaml) can emit more than one "
        "instance per trigger, so block sg needs bins: a count block (no bins, SPEC v3 R7) takes only patterns with at "
        "most one emit, at the root");
}

TEST_CASE("profiles: schema errors carry the location") {
  const std::string fan = "  fan_in: {patterns: [clean_fan_in], window: 86400, bins: [2]}\n";
  CHECK(error_of("version: 3\n") == "p.yaml:1:10: a profile has version: 2, found 3");
  CHECK(error_of(profile(fan) + "extra: 1\n") == "p.yaml:9:1: unknown key 'extra' in the profile");
  CHECK(error_of(profile("  fan_in: {patterns: [clean_fan_in], window: 86400, bins: [3, 2]}\n")) ==
        "p.yaml:8:63: fan_in: bins must be strictly increasing");
  CHECK(error_of(profile("  fan_in: {patterns: [clean_fan_in], window: 0, bins: [2]}\n")) ==
        "p.yaml:8:46: fan_in: window must be > 0");
  CHECK(error_of(profile("  fan_inx: {patterns: [clean_fan_in], window: 1, bins: [2]}\n")) ==
        "p.yaml:8:3: unknown block 'fan_inx'");
  CHECK(error_of(profile("  fan_in: {patterns: [clean_fan_in, clean_fan_in], window: 1, bins: [2]}\n")) ==
        "p.yaml:8:37: fan_in: pattern 'clean_fan_in' is listed twice");
  CHECK(error_of(profile(fan, "family: tidy\nvisibility: timestamp\ncredit: trigger\nk_max: 10\n")) ==
        "p.yaml:3:9: family must be clean (SPEC v3 §3.2), found 'tidy'");
  CHECK(error_of(profile(fan, "visibility: timestamp\ncredit: trigger\nk_max: 10\n")).find("needs 'family'") !=
        std::string::npos);
  CHECK(error_of(profile(fan, "family: clean\nvisibility: timestamp\ncredit: participants\nk_max: 10\n")) ==
        "p.yaml:5:9: credit must be trigger, found 'participants'");
  CHECK(error_of(profile(fan, "family: clean\nvisibility: timestamp\ncredit: trigger\nbatch: {size: 4}\nk_max: 10\n")) ==
        "p.yaml:6:1: unknown key 'batch' in the profile");
  CHECK(error_of(profile(fan, "family: clean\nvisibility: timestamp\ncredit: trigger\nk_max: 1\n")) ==
        "p.yaml:6:8: k_max must be >= 2");
  CHECK(error_of("version: 2\nprofile: 1x\n").find("p.yaml:2:10: 'profile' must be an identifier") == 0);
  CHECK(error_of("version: 2\nprofile: t\nfamily: clean\n").find("needs 'visibility'") != std::string::npos);
}

TEST_CASE("profiles: E404 names the backend and the profile key") {
  // The clean oracle (SPEC v3 F6) computes sg as clean_sg_gather + clean_sg_scatter; one of them
  // alone is a different block.
  const Profile half =
      parse_profile(profile("  sg: {patterns: [clean_sg_gather], window: 21600, bins: [2]}\n"), "p.yaml");
  CHECK(backend_error(half, Backend::oracle) ==
        "p.yaml:8:3: error E404: the clean oracle computes block sg as the patterns [clean_sg_gather, "
        "clean_sg_scatter] together; it cannot run another pattern list");
  CHECK(backend_error(half, Backend::cpu) == "ok");
  // clean_tcyc was compiled with K_MAX = 10; the patterns that declare no K_MAX run at any k_max.
  const std::string k12 = "family: clean\nvisibility: timestamp\ncredit: trigger\nk_max: 12\n";
  const Profile tc =
      parse_profile(profile("  tcyc: {patterns: [clean_tcyc], window: 86400, bins: [2]}\n", k12), "p.yaml");
  CHECK(backend_error(tc, Backend::oracle) == "ok");
  CHECK(backend_error(tc, Backend::cpu) ==
        "p.yaml:6:8: error E404: the cpu backend cannot run k_max: 12: pattern 'clean_tcyc' "
        "(patterns/clean/clean_tcyc.yaml) was compiled with K_MAX = 10");
  CHECK(backend_error(parse_profile(profile("  fan_in: {patterns: [clean_fan_in], window: 86400}\n", k12), "p.yaml"),
                      Backend::cpu) == "ok");
}

TEST_CASE("profiles: vstats, the vertex statistics (SPEC v3 R8)") {
  const std::string fan = "  fan_in: {patterns: [clean_fan_in], window: 86400}\n";
  const Profile plain = parse_profile(profile(fan), "c.yaml");
  const Profile vs = parse_profile(profile(fan, kClean + "vstats: {window: 3600}\n"), "c.yaml");
  CHECK_FALSE(plain.vstats);
  REQUIRE(vs.vstats);
  CHECK(vs.vstats->window == 3600);
  CHECK(vs.vstats->loc == "c.yaml:7:9");
  // Only a profile with vstats hashes it, so every other id stays.
  CHECK_FALSE(plain.canonical().contains("vstats"));
  CHECK(vs.canonical()["vstats"] == nlohmann::json{{"window", 3600}});
  CHECK(vs.resolved()["vstats"] == nlohmann::json{{"window", 3600}});
  CHECK(vs.id() != plain.id());
  CHECK(parse_profile(profile(fan, kClean + "vstats: {window: 7200}\n"), "c.yaml").id() != vs.id());
  for (Backend b : {Backend::oracle, Backend::cpu, Backend::cuda}) CHECK(backend_error(vs, b) == "ok");

  CHECK(error_of(profile(fan, kClean + "vstats: 3600\n")) == "p.yaml:7:9: vstats must be a map: {window: <seconds>}");
  CHECK(error_of(profile(fan, kClean + "vstats: {}\n")) == "p.yaml:7:9: vstats needs 'window'");
  CHECK(error_of(profile(fan, kClean + "vstats: {window: 0}\n")) == "p.yaml:7:18: vstats: window must be > 0");
  CHECK(error_of(profile(fan, kClean + "vstats: {window: 1, lower: open}\n")) ==
        "p.yaml:7:21: unknown key 'lower' in vstats");
  CHECK(error_of(profile(fan, kClean + "vstats: {window: x}\n")) == "p.yaml:7:18: vstats window has the wrong type ('x')");
  // clean_default has none (§3.3).
  CHECK_FALSE(load_profile(kSrc + "/configs/profiles/clean_default.yaml").vstats);
}

TEST_CASE("profiles: clean_registry_profile is every registered block with the compiled K_MAX") {
  const Profile c = clean_registry_profile();
  CHECK(c.k_max == 10);
  REQUIRE(c.blocks.size() == kAllBlocks.size());  // lcyc too (SPEC v3 §4.4)
  for (std::size_t i = 0; i < kAllBlocks.size(); ++i) CHECK(c.blocks[i].block == kAllBlocks[i]);
  CHECK(c.find(Block::sg)->patterns.size() == 2);
  CHECK(std::string(c.find(Block::sg_ord)->patterns.at(0)->name) == "clean_sg_ord");
  CHECK(c.find(Block::fan_in)->params.bins.empty());
  for (const ProfileBlock& pb : c.blocks)
    for (const PatternInfo* pi : pb.patterns) CHECK(is_clean(*pi));
  CHECK(c.vstats);
  CHECK(backend_error(c, Backend::cpu) == "ok");
}
