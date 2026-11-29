#pragma once
// Semantic profiles (SPEC v2 §3.1): everything that determines feature values, in one file.
// A profile is `configs/profiles/<name>.yaml` (`version: 2`, `family: clean`, SPEC v3 §3.2). The
// profile id is content-derived and identifies the semantics, not the build.
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "blz/registry.hpp"
#include "runtime/features.hpp"

namespace blz {

// The backends a profile can be run on (E404 names them).
enum class Backend { oracle, cpu, cuda };
const char* backend_name(Backend b);
Backend parse_backend(const std::string& s);

struct ProfileBlock {
  Block block;
  std::vector<const PatternInfo*> patterns;  // in listed order; their emits are summed
  BlockParams params;  // no bins: a count block (SPEC v3 R7), clean profiles only
  std::string loc;  // "<file>:<line>:<col>" of the block's key
};

// R8's vertex statistics in a clean profile (`vstats: {window: W}`, SPEC v3 §3.2): one float64
// block of kVstatsCols columns, vstats.npy.
struct ProfileVstats {
  std::int32_t window = 0;
  std::string loc;  // "<file>:<line>:<col>" of the value
};

struct Profile {
  std::string file;  // the file it was loaded from
  std::string name;  // `profile:`
  int k_max = 10;
  std::vector<ProfileBlock> blocks;  // output order = listed order
  std::optional<ProfileVstats> vstats;
  std::string k_max_loc;  // "<file>:<line>:<col>" of the value

  const ProfileBlock* find(Block b) const;
  // The resolved profile: name, semantics, block order, each block's patterns (name, spec file,
  // spec SHA-256), window and bins, and the vstats window.
  nlohmann::json resolved() const;
  // What the id hashes (§3.1): visibility, credit, k_max, every block's window, bins and patterns
  // (each replaced by its spec's SHA-256), `block_order`, `family`, and `vstats` when the profile
  // has it. The name and file are labels and are left out.
  nlohmann::json canonical() const;
  // The first 16 hex digits of SHA-256 over canonical().dump() (sorted keys, no whitespace).
  std::string id() const;
};

// Loads a profile, resolving pattern names against `registry`. Throws std::runtime_error
// "<file>:<line>:<col>: <message>" on a schema error, and with "error E403: " (§3.1) when the
// profile names an unknown pattern, lists a pattern under a block it does not emit into, or breaks
// a clean rule (SPEC v3 §3.2): visibility: timestamp, only clean patterns, and a block without bins
// (a count block, R7) has only one_instance patterns.
Profile load_profile(const std::string& path, std::span<const PatternInfo> registry = registered_patterns());
Profile parse_profile(std::string_view yaml_text, const std::string& file,
                      std::span<const PatternInfo> registry = registered_patterns());

// Every block that a registered clean pattern emits into, in GFP order, with those patterns, lcyc
// included (SPEC v3 §4.4: a clean test profile enables every pattern), k_max = the compiled K_MAX,
// and vstats. Windows and bins are left empty: fuzz graphs bring their own. The default of
// `blz fuzz-diff` and `blz metamorphic` without --profile.
Profile clean_registry_profile(std::span<const PatternInfo> registry = registered_patterns());

// A block's bins on fuzz graphs (fuzz-diff, metamorphic): none for a count block, else `bins`,
// or the block's own when `bins` is empty; throws std::invalid_argument if that leaves none. A
// count block (SPEC v3 R7) is a block without bins whose patterns are all one_instance: every
// such block of clean_registry_profile(), whatever `bins` says.
std::vector<std::uint32_t> fuzz_bins(const ProfileBlock& pb, std::span<const std::uint32_t> bins);

// The start-up check of a profile against a backend (§3.1, §6.4 of v2). Throws
// "<file>:<line>:<col>: error E404: ..." when the backend cannot run the profile:
//   - oracle: a block whose patterns are not the set the clean oracle (SPEC v3 §3.2) implements for
//     it (it computes each block's definition directly);
//   - cpu, cuda: a k_max other than the compiled K_MAX of a listed pattern that declares it.
void check_profile_backend(const Profile& p, Backend b);

}  // namespace blz
