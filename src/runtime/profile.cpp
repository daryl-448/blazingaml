#include "runtime/profile.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

#include "common/sha256.hpp"

namespace blz {

namespace {

std::string at(const std::string& file, const YAML::Mark& m) {
  if (m.is_null() || m.line < 0) return file;
  return file + ":" + std::to_string(m.line + 1) + ":" + std::to_string(m.column + 1);
}

[[noreturn]] void fail(const std::string& loc, const std::string& msg) { throw std::runtime_error(loc + ": " + msg); }
[[noreturn]] void fail_code(const std::string& loc, const char* code, const std::string& msg) {
  throw std::runtime_error(loc + ": error " + code + ": " + msg);
}

const ConstInfo* find_const(const PatternInfo& p, const char* name) {
  for (const ConstInfo& c : p.consts)
    if (std::strcmp(c.name, name) == 0) return &c;
  return nullptr;
}

bool is_ident(const std::string& s) {
  if (s.empty() || !(std::isalpha((unsigned char)s[0]) || s[0] == '_')) return false;
  return std::all_of(s.begin(), s.end(), [](char c) { return std::isalnum((unsigned char)c) || c == '_'; });
}

// The patterns whose definitions the clean oracle (SPEC v3 §3.2) computes for each block.
std::vector<std::string> oracle_patterns(Block b) {
  switch (b) {
    case Block::fan_in: return {"clean_fan_in"};
    case Block::fan_out: return {"clean_fan_out"};
    case Block::deg_in: return {"clean_deg_in"};
    case Block::deg_out: return {"clean_deg_out"};
    case Block::sg: return {"clean_sg_gather", "clean_sg_scatter"};
    case Block::tcyc: return {"clean_tcyc"};
    case Block::sg_ord: return {"clean_sg_ord"};
    case Block::lcyc: return {"clean_lcyc"};
    case Block::fan_oneway_out: return {"clean_fan_oneway_out"};
    case Block::fan_total: return {"clean_fan_total"};
    case Block::tchain: return {"clean_tchain"};
    case Block::gs: return {"clean_gs"};
  }
  return {};
}

std::string read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// A scalar of `node` as T, or a located error naming `what`.
template <class T>
T scalar_as(const YAML::Node& node, const std::string& file, const std::string& what) {
  if (!node.IsScalar()) fail(at(file, node.Mark()), what + " must be a scalar");
  try {
    return node.as<T>();
  } catch (const YAML::Exception&) {
    fail(at(file, node.Mark()), what + " has the wrong type ('" + node.Scalar() + "')");
  }
}

void check_keys(const YAML::Node& map, const std::string& file, std::initializer_list<const char*> allowed,
                const std::string& where) {
  std::set<std::string> seen;
  for (auto kv : map) {
    const std::string k = scalar_as<std::string>(kv.first, file, "a key of " + where);
    if (std::none_of(allowed.begin(), allowed.end(), [&](const char* a) { return k == a; }))
      fail(at(file, kv.first.Mark()), "unknown key '" + k + "' in " + where);
    if (!seen.insert(k).second) fail(at(file, kv.first.Mark()), "duplicate key '" + k + "' in " + where);
  }
}

YAML::Node required(const YAML::Node& map, const char* key, const std::string& file, const std::string& where) {
  const YAML::Node n = map[key];
  if (!n) fail(at(file, map.Mark()), where + " needs '" + key + "'");
  return n;
}

BlockParams read_params(const YAML::Node& blk, const std::string& file, const std::string& bname) {
  BlockParams bp;
  const YAML::Node w = required(blk, "window", file, "block " + bname);
  bp.window = scalar_as<std::int32_t>(w, file, bname + " window");
  if (bp.window <= 0) fail(at(file, w.Mark()), bname + ": window must be > 0");
  const YAML::Node bins = blk["bins"];
  if (!bins) return bp;  // a count block (SPEC v3 R7); parse_v2 checks where one may be
  if (!bins.IsSequence() || bins.size() == 0) fail(at(file, bins.Mark()), bname + ": bins must be a non-empty list");
  for (const YAML::Node& b : bins) {
    const auto v = scalar_as<std::int64_t>(b, file, bname + " bin");
    if (v < 0 || v > UINT32_MAX) fail(at(file, b.Mark()), bname + ": a bin must be in [0, 2^32)");
    if (!bp.bins.empty() && std::uint32_t(v) <= bp.bins.back())
      fail(at(file, b.Mark()), bname + ": bins must be strictly increasing");
    bp.bins.push_back(std::uint32_t(v));
  }
  return bp;
}

const PatternInfo* find_pattern(std::span<const PatternInfo> registry, const std::string& name) {
  for (const PatternInfo& p : registry)
    if (name == p.name) return &p;
  return nullptr;
}

Profile parse_v2(const YAML::Node& root, const std::string& file, std::span<const PatternInfo> registry) {
  check_keys(root, file, {"version", "profile", "family", "visibility", "credit", "k_max", "vstats", "blocks"},
             "the profile");
  Profile p;
  p.file = file;
  const YAML::Node name = required(root, "profile", file, "the profile");
  p.name = scalar_as<std::string>(name, file, "'profile'");
  if (!is_ident(p.name)) fail(at(file, name.Mark()), "'profile' must be an identifier, found '" + p.name + "'");

  const YAML::Node fam = required(root, "family", file, "the profile");
  const auto f = scalar_as<std::string>(fam, file, "'family'");
  if (f != "clean") fail(at(file, fam.Mark()), "family must be clean (SPEC v3 §3.2), found '" + f + "'");

  // Every clean pattern pins visibility: timestamp (E207), so the profile's must be that too.
  const YAML::Node vis = required(root, "visibility", file, "the profile");
  const auto v = scalar_as<std::string>(vis, file, "'visibility'");
  if (v != "timestamp")
    fail_code(at(file, vis.Mark()), "E403", "a clean profile has visibility: timestamp (SPEC v3 R3), found '" + v + "'");

  const YAML::Node cr = required(root, "credit", file, "the profile");
  const auto c = scalar_as<std::string>(cr, file, "'credit'");
  if (c != "trigger") fail(at(file, cr.Mark()), "credit must be trigger, found '" + c + "'");

  const YAML::Node km = required(root, "k_max", file, "the profile");
  p.k_max_loc = at(file, km.Mark());
  p.k_max = scalar_as<int>(km, file, "'k_max'");
  if (p.k_max < 2) fail(p.k_max_loc, "k_max must be >= 2");

  if (const YAML::Node vs = root["vstats"]) {
    const std::string loc = at(file, vs.Mark());
    if (!vs.IsMap()) fail(loc, "vstats must be a map: {window: <seconds>}");
    check_keys(vs, file, {"window"}, "vstats");
    const YAML::Node w = required(vs, "window", file, "vstats");
    const auto window = scalar_as<std::int32_t>(w, file, "vstats window");
    if (window <= 0) fail(at(file, w.Mark()), "vstats: window must be > 0");
    p.vstats = ProfileVstats{window, loc};
  }

  const YAML::Node blocks = required(root, "blocks", file, "the profile");
  if (!blocks.IsMap() || blocks.size() == 0) fail(at(file, blocks.Mark()), "'blocks' must be a non-empty map");
  std::set<std::string> seen;
  for (auto kv : blocks) {
    const std::string bname = scalar_as<std::string>(kv.first, file, "a block name");
    const std::string bloc = at(file, kv.first.Mark());
    const auto b = parse_block(bname);
    if (!b) fail(bloc, "unknown block '" + bname + "'");
    if (!seen.insert(bname).second) fail(bloc, "duplicate block '" + bname + "'");
    const YAML::Node blk = kv.second;
    if (!blk.IsMap()) fail(at(file, blk.Mark()), "block " + bname + " must be a map");
    check_keys(blk, file, {"patterns", "window", "bins"}, "block " + bname);
    ProfileBlock pb{*b, {}, read_params(blk, file, bname), bloc};
    const YAML::Node pats = required(blk, "patterns", file, "block " + bname);
    if (!pats.IsSequence() || pats.size() == 0)
      fail(at(file, pats.Mark()), bname + ": patterns must be a non-empty list");
    for (const YAML::Node& pn : pats) {
      const auto pname = scalar_as<std::string>(pn, file, bname + " pattern");
      const std::string ploc = at(file, pn.Mark());
      const PatternInfo* pi = find_pattern(registry, pname);
      if (!pi) fail_code(ploc, "E403", "unknown pattern '" + pname + "': no compiled pattern has this name");
      if (bname != pi->block)
        fail_code(ploc, "E403", "pattern '" + pname + "' (" + pi->file + ") emits into block '" + pi->block +
                                    "', not '" + bname + "'");
      if (std::find(pb.patterns.begin(), pb.patterns.end(), pi) != pb.patterns.end())
        fail(ploc, bname + ": pattern '" + pname + "' is listed twice");
      if (!is_clean(*pi))
        fail_code(ploc, "E403", "pattern '" + pname + "' (" + pi->file + ") is not a clean pattern (SPEC v3 §3.2)");
      if (pb.params.bins.empty() && !pi->one_instance)
        fail_code(ploc, "E403", "pattern '" + pname + "' (" + pi->file + ") can emit more than one instance per "
                                    "trigger, so block " + bname + " needs bins: a count block (no bins, SPEC v3 R7) "
                                    "takes only patterns with at most one emit, at the root");
      pb.patterns.push_back(pi);
    }
    p.blocks.push_back(std::move(pb));
  }
  return p;
}

}  // namespace

const char* backend_name(Backend b) {
  return b == Backend::oracle ? "oracle" : b == Backend::cpu ? "cpu" : "cuda";
}
Backend parse_backend(const std::string& s) {
  if (s == "oracle") return Backend::oracle;
  if (s == "cpu") return Backend::cpu;
  if (s == "cuda") return Backend::cuda;
  throw std::runtime_error("unknown backend '" + s + "' (oracle, cpu, cuda)");
}

const ProfileBlock* Profile::find(Block b) const {
  for (const ProfileBlock& pb : blocks)
    if (pb.block == b) return &pb;
  return nullptr;
}

nlohmann::json Profile::resolved() const {
  nlohmann::json order = nlohmann::json::array(), out = nlohmann::json::object();
  for (const ProfileBlock& pb : blocks) {
    const std::string bname(block_name(pb.block));
    order.push_back(bname);
    nlohmann::json pats = nlohmann::json::array();
    for (const PatternInfo* pi : pb.patterns)
      pats.push_back({{"name", pi->name}, {"spec", pi->file}, {"spec_sha256", pi->spec_sha256}});
    out[bname] = {{"patterns", pats}, {"window", pb.params.window}, {"bins", pb.params.bins}};
  }
  nlohmann::json r = {{"version", 2}, {"profile", name}, {"visibility", "timestamp"}, {"credit", "trigger"},
                      {"k_max", k_max},  {"block_order", order}, {"blocks", out},         {"family", "clean"}};
  if (vstats) r["vstats"] = {{"window", vstats->window}};
  return r;
}

nlohmann::json Profile::canonical() const {
  nlohmann::json order = nlohmann::json::array(), out = nlohmann::json::object();
  for (const ProfileBlock& pb : blocks) {
    const std::string bname(block_name(pb.block));
    order.push_back(bname);
    nlohmann::json pats = nlohmann::json::array();
    for (const PatternInfo* pi : pb.patterns) pats.push_back(pi->spec_sha256);
    out[bname] = {{"patterns", pats}, {"window", pb.params.window}, {"bins", pb.params.bins}};
  }
  nlohmann::json c = {{"visibility", "timestamp"}, {"credit", "trigger"},     {"k_max", k_max},
                      {"blocks", out},              {"block_order", order}, {"family", "clean"}};
  if (vstats) c["vstats"] = {{"window", vstats->window}};
  return c;
}

std::string Profile::id() const {
  const std::string text = canonical().dump();
  return to_hex(sha256(text.data(), text.size())).substr(0, 16);
}

Profile parse_profile(std::string_view yaml_text, const std::string& file, std::span<const PatternInfo> registry) {
  YAML::Node loaded;
  try {
    loaded = YAML::Load(std::string(yaml_text));
  } catch (const YAML::Exception& e) {
    throw std::runtime_error(file + ": " + e.what());
  }
  const YAML::Node& root = loaded;  // const: operator[] must not insert keys
  if (!root.IsMap()) fail(file, "top level must be a map");
  const int version = scalar_as<int>(required(root, "version", file, "the profile"), file, "'version'");
  if (version != 2) fail(at(file, root["version"].Mark()), "a profile has version: 2, found " + std::to_string(version));
  return parse_v2(root, file, registry);
}

Profile load_profile(const std::string& path, std::span<const PatternInfo> registry) {
  return parse_profile(read_text(path), path, registry);
}

Profile clean_registry_profile(std::span<const PatternInfo> registry) {
  Profile p;
  p.file = "(registry)";
  p.name = "clean_registry";
  p.k_max_loc = p.file;
  for (const PatternInfo& pi : registry)
    if (const ConstInfo* k = find_const(pi, "K_MAX"); k && is_clean(pi)) p.k_max = int(k->value);
  for (Block b : kAllBlocks) {
    ProfileBlock pb{b, {}, {}, p.file};
    for (const PatternInfo& pi : registry)
      if (block_name(b) == pi.block && is_clean(pi)) pb.patterns.push_back(&pi);
    if (!pb.patterns.empty()) p.blocks.push_back(std::move(pb));
  }
  p.vstats = ProfileVstats{0, p.file};
  return p;
}

std::vector<std::uint32_t> fuzz_bins(const ProfileBlock& pb, std::span<const std::uint32_t> bins) {
  const bool count = pb.params.bins.empty() &&
                     std::all_of(pb.patterns.begin(), pb.patterns.end(), [](const PatternInfo* pi) { return pi->one_instance; });
  if (count) return {};
  std::vector<std::uint32_t> v = bins.empty() ? pb.params.bins : std::vector<std::uint32_t>(bins.begin(), bins.end());
  if (v.empty()) throw std::invalid_argument("block " + std::string(block_name(pb.block)) + " has no bins");
  return v;
}

void check_profile_backend(const Profile& p, Backend b) {
  const std::string be = backend_name(b);
  if (b == Backend::oracle) {
    for (const ProfileBlock& pb : p.blocks) {
      std::vector<std::string> got, want = oracle_patterns(pb.block);
      for (const PatternInfo* pi : pb.patterns) got.push_back(pi->name);
      std::sort(got.begin(), got.end());
      std::sort(want.begin(), want.end());
      if (got != want) {
        std::string w;
        for (const auto& s : want) w += (w.empty() ? "" : ", ") + s;
        fail_code(pb.loc, "E404",
                  "the clean oracle computes block " + std::string(block_name(pb.block)) + " as the patterns [" +
                      w + "] together; it cannot run another pattern list");
      }
    }
    return;
  }
  for (const ProfileBlock& pb : p.blocks)
    for (const PatternInfo* pi : pb.patterns)
      if (const ConstInfo* k = find_const(*pi, "K_MAX"); k && k->value != p.k_max)
        fail_code(p.k_max_loc, "E404",
                  "the " + be + " backend cannot run k_max: " + std::to_string(p.k_max) + ": pattern '" + pi->name +
                      "' (" + pi->file + ") was compiled with K_MAX = " + std::to_string(k->value));
}

}  // namespace blz
