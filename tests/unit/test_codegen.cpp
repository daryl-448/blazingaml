// Code generation (SPEC §6.7): timestamp visibility (SPEC v3 R3), and duplicate pattern names
// across specs (E102). The generated text itself is covered by the blzc_snapshots test.
#include <catch2/catch_test_macros.hpp>
#include <string>
#include <vector>

#include "codegen/codegen.hpp"

using namespace blz;

namespace {

const std::string kFan =
    "version: 1\n"
    "pattern: fan_in\n"
    "block: fan_in\n"
    "window: {span: delta_fan, lower: open}\n"
    "family: clean\n"
    "visibility: timestamp\n"
    "trigger: {edge: e0, src: U, dst: V}\n"
    "constraints: [{skip_if: \"U == V\"}]\n"
    "stages:\n"
    "  - {id: in_nbrs, op: count, src: V.in, edge: e1, element: X, output: n,\n"
    "     constraints: [{skip_if: \"X == V\"}], emit: {size: n}}\n";


}  // namespace

TEST_CASE("codegen: every range ends at ts <= t, whatever its eid (SPEC v3 R3)") {
  const auto fs = codegen::emit_cpu(ir::compile_text(kFan, "a.yaml"), "a");
  CHECK(fs.size() == 2);
  CHECK(fs[0].text.find("const std::uint32_t vis_e = kAnyEid;") != std::string::npos);
  CHECK(fs[0].text.find("const std::int64_t vis_t = t;") != std::string::npos);
  for (const auto& f : fs) CHECK(f.text.find("ts_visibility") == std::string::npos);
}

TEST_CASE("codegen: two specs defining one pattern name are E102") {
  const ir::Pattern a = ir::compile_text(kFan, "a.yaml");
  const ir::Pattern b = ir::compile_text(kFan, "b.yaml");
  try {
    codegen::emit_registry({a, b}, {"a", "b"});
    FAIL("accepted");
  } catch (const dsl::CompileError& e) {
    CHECK(e.code() == "E102");
    CHECK(e.loc().file == "b.yaml");
    CHECK(e.loc().line == 2);
  }
}

TEST_CASE("codegen: blzc --disable variants are CPU-only and listed in the registry (SPEC v2 §7.2)") {
  const ir::Pattern full = ir::compile_text(kFan, "a.yaml");
  const ir::Pattern off = ir::compile_text(kFan, "a.yaml", {}, ir::parse_disable("find_start,sweep"));
  CHECK(codegen::emit_cuda(full, "a").text.find("#error") == std::string::npos);
  CHECK(codegen::emit_cuda(off, "a").text.find("#error \"blzc --disable variants are CPU-only") != std::string::npos);
  CHECK(codegen::emit_registry({full}, {"a"}).text.find("disabled_optimizations() { return {}; }") != std::string::npos);
  const std::string reg = codegen::emit_registry({off}, {"a"}).text;
  CHECK(reg.find("constexpr const char* kDisabled[] = {\"find_start\", \"sweep\"};") != std::string::npos);
  // The sweep plan replaces the OpenMP driver; --disable sweep restores v1's.
  CHECK(codegen::emit_cpu(full, "a")[1].text.find("sweep_count<true, false>(g, g.in, rows") != std::string::npos);
  CHECK(codegen::emit_cpu(off, "a")[1].text.find("#pragma omp parallel for schedule(dynamic, chunk)") != std::string::npos);
}
