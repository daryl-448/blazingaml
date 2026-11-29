// Planner (SPEC §7.3). Every decision is also recorded as a note, which the backends emit as a
// comment in the generated code.
#include <algorithm>
#include <optional>
#include <set>
#include <stdexcept>

#include "ir/ir.hpp"

namespace blz::ir {

namespace {

using dsl::Sym;
using dsl::Ty;

Expr int_lit(std::int64_t v, const Loc& loc) {
  Expr e;
  e.k = Expr::K::Int;
  e.ival = v;
  e.ty = Ty::int_;
  e.loc = loc;
  return e;
}

// x + d (d = +1 or -1), folded into a trailing integer literal when x has one:
// (h.t + 1) - 1 -> h.t, (t - 5) + 1 -> t - 4, t + 1 -> t + 1.
Expr shift(const Expr& x, int d) {
  if ((x.k == Expr::K::Add || x.k == Expr::K::Sub) && x.kids[1].k == Expr::K::Int) {
    const std::int64_t c = (x.k == Expr::K::Add ? x.kids[1].ival : -x.kids[1].ival) + d;
    if (c == 0) return x.kids[0];
    Expr e = x;
    e.k = c > 0 ? Expr::K::Add : Expr::K::Sub;
    e.kids[1] = int_lit(c > 0 ? c : -c, x.loc);
    return e;
  }
  Expr e;
  e.k = d > 0 ? Expr::K::Add : Expr::K::Sub;
  e.ty = x.ty;
  e.loc = x.loc;
  e.kids = {x, int_lit(1, x.loc)};
  return e;
}

std::vector<Expr> inclusive(const std::vector<TimeBound>& bounds, bool lower) {
  std::vector<Expr> out;
  std::set<std::string> seen;
  for (const TimeBound& b : bounds) {
    Expr e = b.strict ? shift(b.expr, lower ? +1 : -1) : b.expr;
    if (seen.insert(to_string(e)).second) out.push_back(std::move(e));
  }
  return out;
}

const char* dir_name(Dir d) { return d == Dir::in ? "in" : "out"; }

std::string list_of(const std::vector<Expr>& xs) {
  std::string s;
  for (const Expr& x : xs) s += (s.empty() ? "" : ", ") + to_string(x);
  return s;
}

// Visibility is a runtime parameter (SPEC v2 §6.1, D-22): the range end is chosen once per trigger.
std::string range_note(const Operand& o, const std::string& e0) {
  std::string s = o.edge + " in " + o.node + "." + dir_name(o.dir) + ": ts >= ";
  s += o.lo_incl.size() == 1 ? to_string(o.lo_incl[0]) : "max(" + list_of(o.lo_incl) + ")";
  if (!o.hi_incl.empty())
    s += ", ts <= " + (o.hi_incl.size() == 1 ? to_string(o.hi_incl[0]) : "min(" + list_of(o.hi_incl) + ")");
  s += ", visible: eid <= eid(" + e0 + ") (stream) or ts <= t (timestamp), set once per trigger";
  if (!o.hi_incl.empty()) s += "; the upper bounds fold into the range end (no per-element break)";
  return s;
}

void plan_stage(Stage& st, const Pattern& p, const Opts& opts) {
  for (Operand& o : st.operands) {
    o.lo_incl = inclusive(o.lo, true);
    o.hi_incl = inclusive(o.hi, false);
  }
  switch (st.op) {
    case Op::for_all: {
      Operand& o = st.operands[0];
      o.access = st.multiplicity == Mult::distinct ? Access::scan_distinct : Access::scan_edges;
      st.notes.push_back(st.multiplicity == Mult::distinct
                             ? "scan T-CSR " + o.node + "." + dir_name(o.dir) +
                                   " distinct-first: each " + st.bind_var + " once, " + o.edge +
                                   (st.latest_witness
                                        ? " = its latest witness in range (witness: latest, SPEC v2 §8 S5): "
                                          "a P-CSR pair_latest probe per binding"
                                        : " = its earliest witness in range")
                             : "scan T-CSR " + o.node + "." + dir_name(o.dir) + ": every edge binds " +
                                   st.bind_var);
      break;
    }
    case Op::count: {
      Operand& o = st.operands[0];
      o.access = st.multiplicity == Mult::distinct ? Access::scan_distinct : Access::scan_edges;
      st.notes.push_back("scan T-CSR " + o.node + "." + dir_name(o.dir) +
                         (st.multiplicity == Mult::distinct ? " distinct-first" : ", every edge") +
                         "; " + st.output_var + " = number of elements that pass the filters (count only)");
      break;
    }
    case Op::exists: {
      Operand& o = st.operands[0];
      o.access = Access::probe;
      st.notes.push_back("probe P-CSR " + o.node + "." + dir_name(o.dir) + " for " + st.probe_node +
                         ": two binary searches; " + o.edge + " = the earliest witness in range");
      break;
    }
    case Op::intersection: {
      for (Operand& o : st.operands) o.access = Access::intersect;
      const Operand& a = st.operands[0];
      const Operand& b = st.operands[1];
      st.notes.push_back("intersection " + a.node + "." + dir_name(a.dir) + " ∩ " + b.node + "." +
                         dir_name(b.dir) +
                         " over distinct nodes: per trigger, scan the side with the smaller window "
                         "(T-CSR, distinct-first) and probe the other (P-CSR)");
      if (!opts.degree_order)
        st.notes.push_back("degree_order disabled (SPEC v2 §7.2): always scan " + a.node + "." + dir_name(a.dir) +
                           " and probe " + b.node + "." + dir_name(b.dir));
      if (st.order) {
        // Which witness each side needs, and where it comes from (SPEC v2 §6.2).
        const Order& r = *st.order;
        auto ext = [](bool latest, const std::string& e) { return std::string(latest ? "max(" : "min(") + e + ")"; };
        auto from = [&](bool latest, bool scanned) {
          return std::string(latest ? "P-CSR pair_latest" : scanned ? "the scanned entry (distinct-first)" : "the probe (pair_exists)") +
                 (latest && scanned ? " on the scanned side" : latest ? " (the probe)" : "");
        };
        st.notes.push_back("order constraint: skip_if " + r.a + ".t " + dsl::cmp_text(r.skip) + " " + r.b +
                           ".t (existential over witness pairs), so an element is kept when " + ext(r.a_latest, r.a) +
                           " " + dsl::cmp_text(r.keep) + " " + ext(r.b_latest, r.b));
        st.notes.push_back("order witnesses: scanning " + a.node + "." + dir_name(a.dir) + ", " + ext(r.a_latest, r.a) +
                           " = " + from(r.a_latest, true) + " and " + ext(r.b_latest, r.b) + " = " +
                           from(r.b_latest, false) + "; scanning " + b.node + "." + dir_name(b.dir) + ", " +
                           ext(r.b_latest, r.b) + " = " + from(r.b_latest, true) + " and " + ext(r.a_latest, r.a) +
                           " = " + from(r.a_latest, false));
      }
      if (st.binding) {
        st.notes.push_back("binds " + st.bind_var + " once per common neighbour" +
                           (st.order ? std::string("; its edges are not exported (no single witness)") : ""));
      } else {
        // The type system only lets a set appear inside len().
        st.materialize = !opts.count_only;
        st.notes.push_back(opts.count_only
                               ? "no materialization: " + st.output_var + " is used only through len(), so " +
                                     "the common neighbours that pass the filters are counted"
                               : "count_only disabled (SPEC v2 §7.2): " + st.output_var +
                                     " is materialized into a per-thread vector, then counted");
      }
      break;
    }
    case Op::union_:
    case Op::difference: {
      // SPEC v2 §8 S4: both reuse the intersection's scan and probe. A difference is not
      // symmetric, so its scanned side is fixed; a union scans both sides.
      Operand& a = st.operands[0];
      Operand& b = st.operands[1];
      const std::string as = a.node + "." + dir_name(a.dir), bs = b.node + "." + dir_name(b.dir);
      a.access = Access::scan_distinct;
      b.access = st.op == Op::union_ ? Access::scan_distinct : Access::probe;
      st.notes.push_back(
          st.op == Op::difference
              ? "difference " + as + " \\ " + bs + " over distinct nodes: scan " + as +
                    " (T-CSR, distinct-first) and keep the elements whose probe of " + bs +
                    " (P-CSR) finds no edge; the scanned side is fixed (a difference is not symmetric)"
              : "union " + as + " ∪ " + bs + " over distinct nodes, as |" + as + "| + |" + bs + " \\ " + as +
                    "|: count " + as + " (T-CSR, distinct-first), then scan " + bs +
                    " (T-CSR, distinct-first) and keep the elements whose probe of " + as + " (P-CSR) finds no edge");
      st.materialize = !opts.count_only;
      st.notes.push_back(opts.count_only
                             ? "no materialization: " + st.output_var + " is used only through len(), so " +
                                   "the elements that pass the filters are counted"
                             : "count_only disabled (SPEC v2 §7.2): " + st.output_var +
                                   " is materialized into a per-thread vector, then counted");
      break;
    }
  }
  for (const Operand& o : st.operands) st.notes.push_back(range_note(o, p.e0));
  const bool scans = st.op != Op::exists;
  if (scans && !opts.find_start)
    st.notes.push_back("find_start disabled (SPEC v2 §7.2): each scan starts at the list head; the window's "
                       "lower bound is a per-entry skip");
  const bool distinct = st.op == Op::intersection || st.multiplicity == Mult::distinct;
  if (scans && distinct && !opts.distinct_first)
    st.notes.push_back("distinct_first disabled (SPEC v2 §7.2): distinct neighbours come from a per-thread hash "
                       "set, cleared per scan");
  if (st.gate) st.notes.push_back("gate: later stages run only when this check passes");
}

// Whether e mentions only literals, constants and the nodes in `nodes` (an element filter of
// the sweep plan, SPEC v2 §7.1 condition 2).
bool only_nodes(const Expr& e, const std::set<std::string>& nodes) {
  switch (e.k) {
    case Expr::K::Int: return true;
    case Expr::K::Name:
      return e.sym == Sym::constant || (e.sym == Sym::node && nodes.count(e.name) != 0);
    case Expr::K::EdgeT:
    case Expr::K::Len: return false;
    default:
      for (const Expr& k : e.kids)
        if (!only_nodes(k, nodes)) return false;
      return true;
  }
}

// Whether e mentions only literals, constants and the count output `out` (§7.1 condition 3).
bool only_output(const Expr& e, const std::string& out) {
  switch (e.k) {
    case Expr::K::Int: return true;
    case Expr::K::Name: return e.sym == Sym::constant || (e.sym == Sym::int_var && e.name == out);
    case Expr::K::EdgeT:
    case Expr::K::Len: return false;
    default:
      for (const Expr& k : e.kids)
        if (!only_output(k, out)) return false;
      return true;
  }
}

// The sweep plan's recognition (SPEC v2 §7.1): the pattern's only stage is a root count over the
// trigger's src.out or dst.in (so that list's entries are exactly the triggers whose src, or
// dst, is that node), bounded by the window alone, whose element filters see only the element,
// that node and constants, and whose emit sees only the count. As implemented (P11): one stage.
const Stage* sweep_stage(const Pattern& p) {
  if (p.levels.size() != 1 || p.levels[0].checks.size() != 1) return nullptr;
  const Stage& s = p.levels[0].checks[0];
  if (s.op != Op::count) return nullptr;
  const Operand& o = s.operands[0];
  if (!((o.node == p.src_var && o.dir == Dir::out) || (o.node == p.dst_var && o.dir == Dir::in))) return nullptr;
  if (!o.hi.empty() || o.lo.size() != 1 || !o.lo[0].from_window) return nullptr;
  std::set<std::string> nodes = {o.node};
  if (!s.element_var.empty()) nodes.insert(s.element_var);
  for (const Expr& f : s.filters)
    if (!only_nodes(f, nodes)) return nullptr;
  if (s.emit && !only_output(s.emit->size, s.output_var)) return nullptr;
  return &s;
}

// Reachability pruning (SPEC v2 §8 S6, D-43). Bound shapes, after normalization to inclusive form:
// `t - c` with c >= 1 (an upper bound before the trigger) and `x.t + c` with c >= 1 (a lower bound
// strictly after edge x).
bool is_trigger_time(const Expr& e, const std::string& e0) {
  return (e.k == Expr::K::Name && e.sym == Sym::trig_time) || (e.k == Expr::K::EdgeT && e.name == e0);
}
bool before_t(const Operand& o, const std::string& e0) {
  for (const Expr& x : o.hi_incl)
    if (x.k == Expr::K::Sub && is_trigger_time(x.kids[0], e0) && x.kids[1].k == Expr::K::Int && x.kids[1].ival >= 1)
      return true;
  return false;
}
bool after_edge(const Operand& o, const std::string& edge) {
  for (const Expr& x : o.lo_incl)
    if (x.k == Expr::K::Add && x.kids[0].k == Expr::K::EdgeT && x.kids[0].name == edge &&
        x.kids[1].k == Expr::K::Int && x.kids[1].ival >= 1)
      return true;
  return false;
}
std::optional<Expr> window_lo(const Operand& o) {
  for (const TimeBound& b : o.lo)
    if (b.from_window) return b.strict ? shift(b.expr, +1) : b.expr;
  return std::nullopt;
}

// Whether p is a chain pattern (D-43), and if so its reach target. Every level below the root
// binds with a for_all over the previous level's node (a trigger node X for level 1), out-going,
// with each hop strictly after the one before it and before t; every check below the root is an
// exists probe of that level's node's out-list for one trigger node U != X, strictly after the
// level's hop and before t; no binding emits; no work limit. Then every emit below the root
// closes a temporal walk to U, so a binding whose node has no such walk departing after its hop
// can be cut without changing any row. Root checks are untouched.
std::optional<std::string> chain_target(const Pattern& p) {
  if (p.work_limit || p.levels.size() < 2) return std::nullopt;
  std::string target, prev_node, prev_edge;
  for (std::size_t i = 1; i < p.levels.size(); ++i) {
    const Stage& b = *p.levels[i].binding;
    if (b.op != Op::for_all || b.latest_witness || b.emit) return std::nullopt;
    const Operand& o = b.operands[0];
    if (o.dir != Dir::out || !before_t(o, p.e0) || !window_lo(o)) return std::nullopt;
    if (i == 1) {
      if (o.node != p.src_var && o.node != p.dst_var) return std::nullopt;
    } else if (o.node != prev_node || !after_edge(o, prev_edge)) {
      return std::nullopt;
    }
    for (const Stage& c : p.levels[i].checks) {
      if (c.op != Op::exists) return std::nullopt;
      const Operand& q = c.operands[0];
      if (q.node != b.bind_var || q.dir != Dir::out || !before_t(q, p.e0) || !after_edge(q, o.edge))
        return std::nullopt;
      if (target.empty()) target = c.probe_node;
      if (c.probe_node != target) return std::nullopt;
    }
    prev_node = b.bind_var;
    prev_edge = o.edge;
  }
  const std::string& x = p.levels[1].binding->operands[0].node;
  if (target.empty() || (target != p.src_var && target != p.dst_var) || target == x) return std::nullopt;
  return target;
}

// Whether p is a clean cycle pattern eligible for the slab SCC filter (SPEC v3 §5.3 H1):
// clean family (open window (t - delta, t], timestamp visibility, loop-free index), no work_limit
// (lcyc is excluded), every root check (if any) is an exists probe along start.out -> target in
// the window, every level >= 1 binds via for_all out from the previous node (start at level 1) in
// the window with no binding emit, and every check below root probes bind_var.out -> target in the
// window. Then every emit closes a directed cycle through target -> start -> ... -> target inside
// the trigger's slab graph G_k, so every vertex on the cycle shares target's SCC label.
struct CycleEndpoints {
  std::string start, target;
};
std::optional<CycleEndpoints> slab_scc_cycle(const Pattern& p) {
  if (p.family != dsl::Family::clean || p.work_limit || p.levels.size() < 2) return std::nullopt;
  const Stage& first_bind = *p.levels[1].binding;
  if (first_bind.op != Op::for_all) return std::nullopt;
  const std::string& start = first_bind.operands[0].node;
  if (start != p.dst_var) return std::nullopt;
  const std::string& target = p.src_var;
  // Every root check must probe start.out -> target within the window (e.g. close_2).
  for (const Stage& c : p.levels[0].checks) {
    if (c.op != Op::exists || c.probe_node != target) return std::nullopt;
    const Operand& q = c.operands[0];
    if (q.node != start || q.dir != Dir::out || !window_lo(q)) return std::nullopt;
  }
  std::string prev_node = start;
  for (std::size_t i = 1; i < p.levels.size(); ++i) {
    const Stage& b = *p.levels[i].binding;
    if (b.op != Op::for_all || b.latest_witness || b.emit) return std::nullopt;
    const Operand& o = b.operands[0];
    if (o.dir != Dir::out || o.node != prev_node || !window_lo(o)) return std::nullopt;
    for (const Stage& c : p.levels[i].checks) {
      if (c.op != Op::exists || c.probe_node != target) return std::nullopt;
      const Operand& q = c.operands[0];
      if (q.node != b.bind_var || q.dir != Dir::out || !window_lo(q)) return std::nullopt;
    }
    prev_node = b.bind_var;
  }
  return CycleEndpoints{start, target};
}

bool expr_trigger_static(const Expr& e, const std::string& e0) {
  if (e.k == Expr::K::EdgeT && e.name != e0) return false;
  if (e.k == Expr::K::Len) return false;
  if (e.k == Expr::K::Name && (e.sym == Sym::node || e.sym == Sym::int_var)) return false;
  for (const Expr& k : e.kids)
    if (!expr_trigger_static(k, e0)) return false;
  return true;
}

bool operand_trigger_static(const Operand& o, const std::string& e0) {
  for (const Expr& x : o.lo_incl)
    if (!expr_trigger_static(x, e0)) return false;
  for (const Expr& x : o.hi_incl)
    if (!expr_trigger_static(x, e0)) return false;
  return true;
}

// Whether p is a clean SG pattern eligible for the fallback degree-2 filter (SPEC v3 §5.3 H2):
// clean family (loop-free index, open window, timestamp visibility), no work_limit, not a count
// block, two levels (root empty, level 1 binds distinct neighbours of one trigger node and runs
// a single intersection check emitting len(I) with min_size >= 2 between the other trigger node
// and the bound node, both with trigger-static bounds). An order constraint (clean_sg_ord) only
// shrinks I, so the same degree-2 conditions stay necessary for |I| >= 2.
struct SgDeg2 {
  bool fixed_is_a = false;
  std::string fixed_node, var_node;
  Dir fixed_dir = Dir::in, var_dir = Dir::out;
};
std::optional<SgDeg2> sg_deg2_plan(const Pattern& p) {
  if (p.family != dsl::Family::clean || p.work_limit || p.one_instance || p.levels.size() != 2) return std::nullopt;
  if (!p.levels[0].checks.empty() || !p.levels[1].binding || p.levels[1].checks.size() != 1) return std::nullopt;
  const Stage& bind = *p.levels[1].binding;
  if (bind.op != Op::for_all || bind.multiplicity != Mult::distinct || bind.latest_witness || bind.emit)
    return std::nullopt;
  const std::string& scan_node = bind.operands[0].node;
  if (scan_node != p.src_var && scan_node != p.dst_var) return std::nullopt;
  const std::string& fixed = scan_node == p.src_var ? p.dst_var : p.src_var;
  const Stage& isect = p.levels[1].checks[0];
  if (isect.op != Op::intersection || isect.binding || !isect.filters.empty() || !isect.emit) return std::nullopt;
  if (isect.emit->min_size < 2 || isect.emit->size.k != Expr::K::Len || isect.emit->size.name != isect.output_var)
    return std::nullopt;
  const Operand& a = isect.operands[0];
  const Operand& b = isect.operands[1];
  if (!operand_trigger_static(a, p.e0) || !operand_trigger_static(b, p.e0)) return std::nullopt;
  if (a.node == fixed && b.node == bind.bind_var) return SgDeg2{true, a.node, b.node, a.dir, b.dir};
  if (b.node == fixed && a.node == bind.bind_var) return SgDeg2{false, b.node, a.node, b.dir, a.dir};
  return std::nullopt;
}

template <class F>
void for_each_stage(Pattern& p, F&& f) {
  for (Level& lv : p.levels) {
    if (lv.binding) f(*lv.binding);
    for (Stage& s : lv.checks) f(s);
  }
}

}  // namespace

Opts parse_disable(std::string_view list) {
  Opts o;
  for (std::size_t i = 0; !list.empty() && i <= list.size();) {
    const std::size_t j = std::min(list.find(',', i), list.size());
    const std::string_view name = list.substr(i, j - i);
    if (name == "find_start") o.find_start = false;
    else if (name == "distinct_first") o.distinct_first = false;
    else if (name == "degree_order") o.degree_order = false;
    else if (name == "count_only") o.count_only = false;
    else if (name == "sweep") o.sweep = false;
    else
      throw std::invalid_argument("unknown optimization '" + std::string(name) +
                                  "' (expected find_start, distinct_first, degree_order, count_only or sweep)");
    i = j + 1;
  }
  return o;
}

std::vector<std::string> disabled_names(const Opts& o) {
  std::vector<std::string> v;
  if (!o.find_start) v.push_back("find_start");
  if (!o.distinct_first) v.push_back("distinct_first");
  if (!o.degree_order) v.push_back("degree_order");
  if (!o.count_only) v.push_back("count_only");
  if (!o.sweep) v.push_back("sweep");
  return v;
}

void plan(Pattern& p, const Opts& opts) {
  for_each_stage(p, [&](Stage& s) { plan_stage(s, p, opts); });

  Plan& pl = p.plan;
  pl = {};
  pl.opts = opts;
  pl.depth = int(p.levels.size()) - 1;
  if (const auto off = disabled_names(opts); !off.empty()) {
    std::string list;
    for (const std::string& n : off) list += (list.empty() ? "" : ", ") + n;
    pl.notes.push_back("disabled optimizations (blzc --disable, SPEC v2 §7.2): " + list +
                       "; the CPU code only (no CUDA launchers are generated)");
  }
  const Level& root = p.levels[0];
  std::string root_ids;
  for (const Stage& s : root.checks) root_ids += (root_ids.empty() ? "" : ", ") + s.id;

  if (pl.depth > 0) {
    const Stage& first = *p.levels[1].binding;
    pl.work_stage = first.id;
    pl.split_stage = first.id;
    pl.notes.push_back("work estimate (sorted schedule, CUDA bucketing): the window size of " +
                       first.id + "." + first.operands[0].edge + " (" + first.operands[0].node + "." +
                       dir_name(first.operands[0].dir) + "), two binary searches");
    pl.notes.push_back(
        "CUDA heavy kernel: " + (root_ids.empty() ? std::string("no root checks") : "root checks " + root_ids + " on lane 0") +
        "; the lanes stride over the scan of " + first.id +
        " and each runs every stage nested in its own bindings; lane bin counts are summed across the warp");
  } else {
    const Stage* work = nullptr;
    std::string counts;
    for (const Stage& s : root.checks)
      if (s.op == Op::count) {
        if (!work) work = &s;
        counts += (counts.empty() ? "" : ", ") + s.id;
      }
    if (!work && !root.checks.empty()) work = &root.checks[0];
    if (work) {
      pl.work_stage = work->id;
      pl.notes.push_back("work estimate (sorted schedule, CUDA bucketing): the window size of " +
                         work->id + "." + work->operands[0].edge + " (" + work->operands[0].node + "." +
                         dir_name(work->operands[0].dir) + "), two binary searches");
    }
    if (!counts.empty()) {
      pl.split_stage = counts.substr(0, counts.find(','));
      pl.split_raw_count = true;
      pl.notes.push_back("CUDA heavy kernel: no binding stage; the lanes split the scan of " + counts +
                         ", the raw count is summed across the warp and lane 0 emits once "
                         "(partial counts are never binned)");
    } else {
      pl.notes.push_back("CUDA heavy kernel: no binding stage and no root count; lane 0 runs every check");
    }
  }

  if (const auto target = chain_target(p)) {
    const Operand& o = p.levels[1].binding->operands[0];
    pl.reach = true;
    pl.reach_target = *target;
    pl.reach_hops = pl.depth + 1;
    pl.reach_lo = *window_lo(o);
    pl.notes.push_back(
        "reach pruning (SPEC v2 §8 S6, D-43), CPU only, when Params::reach_prune: every emit below the root closes a "
        "temporal walk to " + *target + ", so per trigger a backward search from " + *target + " over in-lists (edges in [" +
        to_string(pl.reach_lo) + ", t - 1], at most " + std::to_string(pl.reach_hops) +
        " hops) gives each node its latest departure time; " + o.node + " must depart at or after " + o.edge +
        "'s lower bound, and a binding whose node cannot depart after its hop's time is cut");
  }

  if (const auto cyc = slab_scc_cycle(p)) {
    pl.slab_scc = true;
    pl.slab_scc_start = cyc->start;
    pl.slab_scc_target = cyc->target;
    pl.notes.push_back(
        "slab SCC filter (SPEC v3 §5.3 H1), CPU only, when Params::slab_scc: every emit closes a cycle " +
        cyc->target + " -> " + cyc->start + " -> ... -> " + cyc->target +
        " in (t - delta, t], which lies inside slab graph G_k = [(k - 1) * delta, (k + 1) * delta); skip a "
        "trigger whose endpoints have different SCC labels and any binding whose node differs from " +
        cyc->target + "'s label");
  }

  if (opts.find_start) {
    if (const auto sg = sg_deg2_plan(p)) {
      pl.sg_deg2 = true;
      pl.sg_fixed_is_a = sg->fixed_is_a;
      pl.sg_fixed_node = sg->fixed_node;
      pl.sg_fixed_dir = sg->fixed_dir;
      pl.sg_var_node = sg->var_node;
      pl.sg_var_dir = sg->var_dir;
      pl.notes.push_back(
          "SG fallback degree-2 filter (SPEC v3 §5.3 H2), CPU only, when Params::sg_filter: skip a trigger when " +
          sg->fixed_node + "." + dir_name(sg->fixed_dir) +
          " has < 2 distinct window neighbours, and skip a binding " + sg->var_node + " when " + sg->var_node + "." +
          dir_name(sg->var_dir) + " has < 2 distinct window neighbours (necessary for |I| >= 2)");
    }
  }

  if (const Stage* s = sweep_stage(p)) {
    const Operand& o = s->operands[0];
    const std::string list = o.node + "." + dir_name(o.dir);
    if (opts.sweep) {
      pl.sweep = true;
      pl.sweep_stage = s->id;
      pl.notes.push_back(
          "CPU sweep (SPEC v2 §7.1, D-29): the entries of " + list + " are the triggers whose " + o.node +
          " is that node, so one forward pass per node keeps the window of " + s->id + " as a running " +
          (s->multiplicity == Mult::distinct ? "distinct count (per-neighbour counts in a per-thread dense array)"
                                             : "edge count") +
          "; each trigger emits once; parallel over nodes, longest list first; O(m), independent of the window");
    } else {
      pl.notes.push_back("sweep disabled (SPEC v2 §7.2): the per-trigger plan over " + list);
    }
  }
}

}  // namespace blz::ir
