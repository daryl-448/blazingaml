#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "dsl/ast.hpp"

// The pattern IR (SPEC §7.2): resolved, type-checked, constraints classified (§6.4) and planned
// (§7.3). The backends (P4, P5) read only this.
namespace blz::ir {

using dsl::Dir;
using dsl::Expr;
using dsl::Family;
using dsl::IntEnv;
using dsl::Loc;
using dsl::Mult;
using dsl::Op;
using dsl::Visibility;

inline constexpr int kMaxDepth = 16;  // binding levels after expansion (E301)

// One bound on a scanned edge's timestamp. In `Operand::lo`: ts > expr (strict) or ts >= expr.
// In `Operand::hi`: ts < expr (strict) or ts <= expr.
struct TimeBound {
  Expr expr;
  bool strict = false;
  bool from_window = false;  // the window's lower bound, added to every scan (§6.4)
  Loc loc;
};

// How an operand's neighbour list is read (planner, §7.3).
enum class Access {
  scan_distinct,  // T-CSR scan, distinct-first: each neighbour once, with its earliest witness (or,
                  // for `witness: latest`, its latest one from a P-CSR probe; SPEC v2 §8 S5)
  scan_edges,     // T-CSR scan, every edge
  probe,          // P-CSR probe for one node: the earliest witness within the bounds, or none
  intersect,      // one side of an intersection: scanned or probed, chosen per trigger at runtime
};

// A neighbour list X.dir read through edge variable `edge`.
struct Operand {
  std::string node;  // X
  Dir dir = Dir::out;
  std::string edge;
  std::vector<TimeBound> lo, hi;  // as written plus the window bound
  // Planner: the same bounds normalized to inclusive form (strict lower x -> x + 1, strict upper
  // x -> x - 1, timestamps being integers) and deduplicated. The scan range is
  // ts >= max(lo_incl), ts <= min(hi_incl), plus the visibility bound (a runtime parameter,
  // SPEC v2 §6.1: eid <= e or ts <= t).
  std::vector<Expr> lo_incl, hi_incl;
  Access access = Access::scan_distinct;
};

struct Emit {
  Expr size;
  std::int64_t min_size = 2;  // already max(min_size, 2) (§6.6)
  Loc loc;
};

// An order constraint between the two scanned edges of an intersection (SPEC v2 §6.2, D-27):
// `skip_if: a.t <skip> b.t`, with a the src operand's edge and b the dst operand's (a constraint
// written the other way round is flipped). It is existential: element y is kept when some pair
// of witnesses (one on each operand, each within its own bounds) does not satisfy it, which is
// `ext_a(a) <keep> ext_b(b)` over the earliest (min) or latest (max) witness of each operand.
struct Order {
  std::string a, b;               // the edge variables of operands[0] and operands[1]
  Expr::Cmp skip = Expr::Cmp::ge;  // lt, le, gt or ge
  bool a_latest = false, b_latest = false;  // which witness: latest (max) or earliest (min)
  Expr::Cmp keep = Expr::Cmp::lt;
  Loc loc;
};

struct Stage {
  std::string id;
  Op op = Op::for_all;
  Loc loc;
  bool binding = false;            // opens a loop level (for_all, intersection with dst_var)
  std::vector<Operand> operands;   // intersection, union, difference: {src side, dst side}; otherwise one
  std::string bind_var;            // binding stages: the node variable bound per iteration
  std::string output_var;          // count: the int; check intersection, union, difference: the set
  std::string element_var;         // check stages: the per-element node (own constraints only)
  std::string probe_node;          // exists: the node looked for
  Mult multiplicity = Mult::distinct;  // for_all, count
  bool latest_witness = false;     // distinct for_all: bind with the latest witness (SPEC v2 §8 S5)
  std::vector<Expr> filters;       // node filters (§6.4): skip the element / binding if any holds
  std::optional<Order> order;      // intersection: at most one order constraint (SPEC v2 §6.2)
  bool gate = false;               // check stages: later stages run only if the check passed
  std::optional<Emit> emit;
  std::vector<std::string> exports;  // names later stages may use
  // Planner.
  bool materialize = false;        // check intersection, union, difference: false when the set is used only via len()
  std::vector<std::string> notes;  // planner decisions, emitted as comments by the backends
};

// A loop level: the binding stage that opens it (none for the root) and the check stages that
// run once per binding, in spec order. Level i + 1 is nested inside level i.
struct Level {
  std::optional<Stage> binding;
  std::vector<Stage> checks;
};

// The optimizations `blzc --disable` can switch off (SPEC v2 §7.2, E11). All on by default.
struct Opts {
  bool find_start = true;      // off: scans start at the list head, the window's lower bound is a per-entry skip
  bool distinct_first = true;  // off: distinct neighbours come from a per-thread hash set cleared per scan
  bool degree_order = true;    // off: an intersection always scans its src operand and probes dst
  bool count_only = true;      // off: a set used only through len() is materialized, then counted
  bool sweep = true;           // off: fan and degree keep the per-trigger plan (SPEC v2 §7.1)
};
// "find_start,sweep" -> Opts; an unknown name throws std::invalid_argument. "" disables nothing.
Opts parse_disable(std::string_view list);
// The disabled optimizations, in the order of the list above.
std::vector<std::string> disabled_names(const Opts& o);

struct Plan {
  int depth = 0;               // number of binding levels
  std::string work_stage;      // the first scan; its window size is the work estimate (§7.4)
  int work_operand = 0;
  std::string split_stage;     // CUDA heavy kernel: the scan split across the warp (§7.5)
  bool split_raw_count = false;  // no binding stage: lanes sum raw counts, lane 0 emits once
  // CPU sweep plan (SPEC v2 §7.1, D-29): sweep_stage is the pattern's only stage, a root count
  // over the trigger's src.out or dst.in. The OpenMP driver walks every node's list once.
  bool sweep = false;
  std::string sweep_stage;
  // Reachability pruning (SPEC v2 §8 S6, D-43), planned for a chain pattern: every emit below the
  // root needs a temporal walk from the bound node to `reach_target` with strictly increasing
  // times, all in the window and before t. The CPU driver then runs <pattern>_trigger_reach when
  // Params::reach_prune is set: one backward search per trigger from the target (at most
  // reach_hops hops, edges in [reach_lo, t - 1]) gives each node its latest departure time, and a
  // binding whose node cannot depart after its hop's time is cut. CUDA never prunes.
  bool reach = false;
  std::string reach_target;    // the node every closing probe looks for (a trigger node)
  int reach_hops = 0;          // depth + 1: the first scan's node, then one hop per binding level
  Expr reach_lo;               // the window's inclusive lower bound
  // Slab SCC filter (SPEC v3 §5.3 H1), planned for clean cycle patterns without a work limit:
  // every emit closes a directed cycle from `slab_scc_start` to `slab_scc_target` in the window,
  // so every vertex of the cycle has the same SCC label in the trigger's slab graph G_k.
  bool slab_scc = false;
  std::string slab_scc_start;   // trigger node that starts the cycle walk (V)
  std::string slab_scc_target;  // trigger node every closing probe looks for (U)
  // Fallback degree-2 filter for clean SG patterns (SPEC v3 §5.3 H2): skip triggers whose fixed
  // intersection endpoint has < 2 distinct window neighbours, and bindings where either endpoint
  // has < 2 distinct window neighbours excluding the other.
  bool sg_deg2 = false;
  bool sg_fixed_is_a = false;   // true: operands[0] is the trigger-fixed side; false: operands[1]
  std::string sg_fixed_node;    // trigger node fixed across bindings (W in gather/ord, S in scatter)
  Dir sg_fixed_dir = Dir::in;   // direction of fixed operand
  std::string sg_var_node;      // bound node (S in gather/ord, W in scatter)
  Dir sg_var_dir = Dir::out;    // direction of varying operand
  Opts opts;                   // the optimizations this plan was made with
  std::vector<std::string> notes;
};

struct Pattern {
  std::string name, block, file;
  std::string spec_sha256;     // hex SHA-256 of the spec file's text (registry, SPEC v2 §3.1)
  Loc name_loc, block_loc, visibility_loc;  // visibility_loc.line == 0: the spec has no `visibility:`
  std::string span_param;      // runtime int parameter: the window span (the block's window)
  bool lower_open = false;
  Visibility visibility = Visibility::stream;  // the pin, when visibility_loc.line > 0 (SPEC v2 §6.1)
  Family family = Family::legacy;  // SPEC v3 §3.2; a clean spec has an open lower bound and pins timestamp
  // At most one instance per trigger: the pattern has at most one emit, and it is a root check's
  // (no emit sits under a binding stage). Only such patterns may fill a count block (SPEC v3 R7).
  bool one_instance = false;
  // `work_limit: true` (SPEC v2 §8 S3): every binding counts against Params::work_limit; past it
  // the trigger stops and its sink is marked aborted, which the runtime turns into an error.
  bool work_limit = false;
  std::string e0, src_var, dst_var;
  IntEnv consts;
  std::vector<Expr> trigger_filters;
  std::vector<Level> levels;   // levels[0] is the root
  Plan plan;

  const Stage* find_stage(std::string_view id) const;
};

// Resolve, type-check and classify (§7.1 steps 3–5, 7): E102, E103, E201–E205, E301; and, for a
// `family: clean` spec (SPEC v3 §3.2), E206 when its window's lower bound is not open (R2) and
// E207 when it does not pin visibility: timestamp (R3).
Pattern lower(const dsl::Spec& spec);

// Planner (§7.3): access paths, effective bounds, work estimate, warp split, the CPU sweep plan
// (SPEC v2 §7.1), notes. `opts` switches optimizations off (SPEC v2 §7.2).
void plan(Pattern& p, const Opts& opts = {});

// Human-readable IR, deterministic (tests/specs/ir/ and `blzc --dump-ir`).
std::string dump(const Pattern& p);

// The front end, steps 1–7: parse, expand (with const overrides), schema-check, lower, plan.
dsl::YNode expand_text(std::string_view text, const std::string& file, const IntEnv& overrides = {});
Pattern compile_text(std::string_view text, const std::string& file, const IntEnv& overrides = {},
                     const Opts& opts = {});
Pattern compile_file(const std::string& path, const IntEnv& overrides = {}, const Opts& opts = {});
std::string read_text_file(const std::string& path);

}  // namespace blz::ir
