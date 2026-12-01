#include "graph/index_contracts.hpp"

#include <algorithm>
#include <exception>
#include <span>
#include <vector>

#include "blz/row_scatter.hpp"
#include "blz/sg_marks.hpp"
#include "blz/slab_scc.hpp"

namespace blz {

const char* contract_name(Contract c) {
  switch (c) {
    case Contract::list: return "list";
    case Contract::prev_same: return "prev_same";
    case Contract::range: return "range";
    case Contract::head_range: return "head_range";
    case Contract::distinct_first: return "distinct_first";
    case Contract::distinct_first_ts: return "distinct_first_ts";
    case Contract::pair_exists: return "pair_exists";
    case Contract::pair_latest: return "pair_latest";
    case Contract::slab_scc: return "slab_scc";
    case Contract::sg_deg2: return "sg_deg2";
    case Contract::sg_marks: return "sg_marks";
    case Contract::parallel_build: return "parallel_build";
    case Contract::row_scatter: return "row_scatter";
    case Contract::sg_bits: return "sg_bits";
  }
  return "?";
}

namespace {

std::string bound_text(std::int64_t v) {
  if (v == kNoUpper) return "kNoUpper";
  if (v == INT64_MIN) return "INT64_MIN";
  return std::to_string(v);
}
std::string eid_text(std::uint32_t e) { return e == kAnyEid ? "kAnyEid" : std::to_string(e); }
std::string ts_text(std::int64_t v) { return v == kNoTs ? "kNoTs" : std::to_string(v); }

std::string eids_text(std::span<const std::uint32_t> eids) {
  std::string s = "{";
  for (std::size_t k = 0; k < eids.size(); ++k) s += (k ? "," : "") + std::to_string(eids[k]);
  return s + "}";
}

std::string edges_text(const EdgeList& g) {
  std::string s;
  for (std::size_t e = 0; e < g.src.size(); ++e)
    s += (e ? "  " : "") + std::to_string(e) + ": " + std::to_string(g.src[e]) + "->" + std::to_string(g.dst[e]) + "@" +
         std::to_string(g.ts[e]);
  return s;
}

// One direction of one graph: the naive lists, the index's view of them, and the tally.
struct Direction {
  const EdgeList& g;
  const TCsrView& L;
  const PCsrView& P;
  bool out;
  std::vector<std::vector<std::uint32_t>> list;  // per node: its edges in eid order (the naive list)
  IndexContracts& res;
  std::uint64_t id;
  SelfLoops mode;

  std::string where() const;  // "graph 12 (n = 3; edges ...), self-loops dropped, out-lists"

  std::uint32_t nbr(std::uint32_t e) const { return out ? g.dst[e] : g.src[e]; }

  // `what` builds the violation's text, only for the first one.
  template <class What>
  void count(Contract c, bool ok, What what) {
    ++res.checks[std::size_t(c)];
    if (ok) return;
    ++res.violations[std::size_t(c)];
    if (res.first.empty()) res.first = where() + ": " + contract_name(c) + ": " + what();
  }

  // Whether r is the positions of x's list (verified by `list`) whose entries pass `in`, i.e. k with
  // in(k) are exactly a + k in [r.lo, r.hi), and r lies inside the list.
  template <class In>
  static bool same_range(Range r, std::uint32_t a, std::uint32_t len, In in) {
    if (r.lo > r.hi || r.lo < a || r.hi > a + len) return false;
    for (std::uint32_t k = 0; k < len; ++k)
      if (in(k) != (a + k >= r.lo && a + k < r.hi)) return false;
    return true;
  }

  void check() {
    const std::uint32_t n = g.n;
    const std::uint64_t m = g.src.size();
    // The query values: every timestamp and its neighbours, every eid 0..m, and the sentinels.
    std::vector<std::int64_t> ts_q;
    for (std::int32_t t : g.ts)
      for (std::int64_t d = -1; d <= 1; ++d) ts_q.push_back(std::int64_t(t) + d);
    std::sort(ts_q.begin(), ts_q.end());
    ts_q.erase(std::unique(ts_q.begin(), ts_q.end()), ts_q.end());
    std::vector<std::int64_t> lo_q = ts_q, hi_q = ts_q;
    lo_q.insert(lo_q.begin(), INT64_MIN);
    hi_q.push_back(kNoUpper);
    std::vector<std::uint32_t> eid_q;
    for (std::uint32_t e = 0; e <= m; ++e) eid_q.push_back(e);
    eid_q.push_back(kAnyEid);

    // list: the builder's arrays hold each node's list. The other contracts read positions, so a
    // node whose list is wrong is not queried further.
    std::uint64_t total = 0;
    for (const auto& l : list) total += l.size();
    bool offsets = L.off[0] == 0 && L.off[n] == total;
    for (std::uint32_t x = 0; x < n && offsets; ++x) offsets = L.off[x + 1] >= L.off[x];
    std::vector<bool> listed(n, false);
    for (std::uint32_t x = 0; x < n; ++x) {
      bool ok = offsets && L.off[x + 1] - L.off[x] == list[x].size();
      for (std::size_t k = 0; ok && k < list[x].size(); ++k) {
        const std::uint32_t j = L.off[x] + std::uint32_t(k), e = list[x][k];
        ok = L.eid[j] == e && L.nbr[j] == nbr(e) && L.ts[j] == g.ts[e];
      }
      listed[x] = ok;
      count(Contract::list, ok, [&] {
        return "node " + std::to_string(x) + "'s entries [" + std::to_string(L.off[x]) + ", " +
               std::to_string(L.off[x + 1]) + ") are not its edges " + eids_text(list[x]);
      });
    }
    for (std::uint32_t x = 0; x < n; ++x) {
      if (!listed[x]) continue;
      const std::vector<std::uint32_t>& lx = list[x];
      const std::uint32_t a = L.off[x], len = std::uint32_t(lx.size());
      const auto ts = [&](std::uint32_t k) { return std::int64_t(g.ts[lx[k]]); };
      const auto same = [&](std::uint32_t k, std::uint32_t q) { return nbr(lx[k]) == nbr(lx[q]); };
      for (std::uint32_t k = 0; k < len; ++k) {
        std::int32_t want = -1;
        for (std::uint32_t q = 0; q < k; ++q)
          if (same(q, k)) want = std::int32_t(a + q);
        count(Contract::prev_same, L.prev_same[a + k] == want, [&] {
          return "prev_same[" + std::to_string(a + k) + "] (eid " + std::to_string(lx[k]) + ") = " +
                 std::to_string(L.prev_same[a + k]) + ", want " + std::to_string(want);
        });
      }
      // range and head_range: the entries of x's list inside the bounds.
      const auto selected = [&](std::int64_t lo, std::int64_t hi, std::uint32_t me) {
        return [=, &lx, &ts](std::uint32_t k) { return ts(k) >= lo && ts(k) <= hi && lx[k] <= me; };
      };
      const auto want_text = [&](std::int64_t lo, std::int64_t hi, std::uint32_t me) {
        std::vector<std::uint32_t> w;
        for (std::uint32_t k = 0; k < len; ++k)
          if (selected(lo, hi, me)(k)) w.push_back(lx[k]);
        return "; x's list starts at " + std::to_string(a) + " and is " + eids_text(lx) + ", so want the eids " +
               eids_text(w);
      };
      for (std::int64_t hi : hi_q)
        for (std::uint32_t me : eid_q) {
          for (std::int64_t lo : lo_q) {
            const Range r = L.range(x, lo, hi, me);
            count(Contract::range, same_range(r, a, len, selected(lo, hi, me)), [&] {
              return "range(" + std::to_string(x) + ", " + bound_text(lo) + ", " + bound_text(hi) + ", " + eid_text(me) +
                     ") = [" + std::to_string(r.lo) + ", " + std::to_string(r.hi) + ")" + want_text(lo, hi, me);
            });
          }
          const Range r = L.head_range(x, hi, me);
          count(Contract::head_range, r.lo == a && same_range(r, a, len, selected(INT64_MIN, hi, me)), [&] {
            return "head_range(" + std::to_string(x) + ", " + bound_text(hi) + ", " + eid_text(me) + ") = [" +
                   std::to_string(r.lo) + ", " + std::to_string(r.hi) + ")" + want_text(INT64_MIN, hi, me);
          });
        }
      const auto bool_text = [](bool b) { return std::string(b ? "true" : "false"); };
      // distinct_first(j, lo) for every scan start lo of x's list, distinct_first_ts(j, lo_ts).
      for (std::uint32_t lo = 0; lo <= len; ++lo)
        for (std::uint32_t k = lo; k < len; ++k) {
          bool want = true;
          for (std::uint32_t q = lo; q < k; ++q) want = want && !same(q, k);
          count(Contract::distinct_first, L.distinct_first(a + k, a + lo) == want, [&] {
            return "distinct_first(" + std::to_string(a + k) + ", " + std::to_string(a + lo) + ") = " + bool_text(!want) +
                   "; x's list starts at " + std::to_string(a) + " and is " + eids_text(lx);
          });
        }
      for (std::uint32_t k = 0; k < len; ++k)
        for (std::int64_t lo : lo_q) {
          bool want = true;
          for (std::uint32_t q = 0; q < k; ++q) want = want && !(same(q, k) && ts(q) >= lo);
          count(Contract::distinct_first_ts, L.distinct_first_ts(a + k, lo) == want, [&] {
            return "distinct_first_ts(" + std::to_string(a + k) + ", " + bound_text(lo) + ") = " + bool_text(!want) +
                   "; x's list starts at " + std::to_string(a) + " and is " + eids_text(lx);
          });
        }
      // pair_exists and pair_latest for every y, those x has no edge with included.
      for (std::uint32_t y = 0; y < n; ++y)
        for (std::int64_t lo : lo_q)
          for (std::int64_t hi : hi_q)
            for (std::uint32_t me : eid_q) {
              std::int64_t earliest = kNoTs, latest = kNoTs;
              for (std::uint32_t k = 0; k < len; ++k) {
                if (nbr(lx[k]) != y || !selected(lo, hi, me)(k)) continue;
                if (earliest == kNoTs) earliest = ts(k);
                latest = ts(k);
              }
              const auto args = [&] {
                return "(" + std::to_string(x) + ", " + std::to_string(y) + ", " + bound_text(lo) + ", " + bound_text(hi) +
                       ", " + eid_text(me) + ") = ";
              };
              const std::int64_t pe = P.pair_exists(x, y, lo, hi, me), pl = P.pair_latest(x, y, lo, hi, me);
              count(Contract::pair_exists, pe == earliest,
                    [&] { return "pair_exists" + args() + ts_text(pe) + ", want " + ts_text(earliest); });
              count(Contract::pair_latest, pl == latest,
                    [&] { return "pair_latest" + args() + ts_text(pl) + ", want " + ts_text(latest); });
            }
      // sg_deg2 (SPEC v3 §5.3 H2): PCsrView::degree and TCsrView::has_two_distinct.
      {
        std::vector<std::uint32_t> all_nbrs;
        all_nbrs.reserve(len);
        for (std::uint32_t k = 0; k < len; ++k) all_nbrs.push_back(nbr(lx[k]));
        std::sort(all_nbrs.begin(), all_nbrs.end());
        all_nbrs.erase(std::unique(all_nbrs.begin(), all_nbrs.end()), all_nbrs.end());
        const std::uint32_t got_deg = P.degree(x);
        const std::uint32_t want_deg = std::uint32_t(all_nbrs.size());
        count(Contract::sg_deg2, got_deg == want_deg, [&] {
          return "degree(" + std::to_string(x) + ") = " + std::to_string(got_deg) + ", want " +
                 std::to_string(want_deg);
        });
        for (std::uint32_t lo = 0; lo <= len; ++lo)
          for (std::uint32_t hi = lo; hi <= len; ++hi) {
            std::vector<std::uint32_t> dist;
            for (std::uint32_t k = lo; k < hi; ++k) {
              const std::uint32_t y = nbr(lx[k]);
              if (std::find(dist.begin(), dist.end(), y) == dist.end()) dist.push_back(y);
            }
            const Range rg{a + lo, a + hi};
            const bool got2 = L.has_two_distinct(rg);
            const bool want2 = dist.size() >= 2;
            count(Contract::sg_deg2, got2 == want2, [&] {
              return "has_two_distinct([" + std::to_string(rg.lo) + "," + std::to_string(rg.hi) + ")) = " +
                     bool_text(got2) + ", want " + bool_text(want2);
            });
          }
      }
    }
  }

  // slab_scc (SPEC v3 §5.3 H1, H14): for windows delta = 1..t and trigger slab widths W = delta and
  // SlabSccCache::default_width(delta): slab run partition by floor(ts / W), eid ranges against
  // [k * W - delta, (k + 1) * W), label monotonicity (V-cert) and exact SCC agreement on every
  // non-loop slab edge.
  void check_slab_scc(const GraphView& v, std::int32_t windows) {
    const std::uint32_t n = g.n;
    const std::uint32_t m = std::uint32_t(g.src.size());
    SlabSccScratch scratch(n);
    std::vector<std::uint32_t> comp;
    std::uint32_t prev_lo = 0, prev_hi = 0;
    std::vector<std::uint8_t> reach(std::size_t(n) * n);
    std::vector<std::pair<std::int32_t, std::int64_t>> cases;  // (delta, W)
    for (std::int32_t delta = 1; delta <= windows; ++delta) {
      cases.emplace_back(delta, delta);
      cases.emplace_back(delta, SlabSccCache::default_width(delta));
    }
    for (const auto& [delta, width] : cases) {
      const std::string at = "delta " + std::to_string(delta) + ", width " + std::to_string(width);
      const std::vector<SlabRun> runs = build_slab_runs(v, width);
      std::string err;
      std::uint32_t cursor = 0;
      for (std::size_t r = 0; r < runs.size() && err.empty(); ++r) {
        if (runs[r].begin != cursor || runs[r].begin >= runs[r].end || runs[r].end > m)
          err = at + ": bad run " + std::to_string(r);
        else if (r > 0 && runs[r].id <= runs[r - 1].id)
          err = at + ": non-increasing slab id at run " + std::to_string(r);
        for (std::uint32_t e = runs[r].begin; e < runs[r].end && err.empty(); ++e) {
          const std::int64_t want_k = slab_floor_div(g.ts[e], width);
          if (want_k != runs[r].id || slab_run_of(runs, e) != r)
            err = at + ": eid " + std::to_string(e) + " mapped to wrong run";
        }
        cursor = runs[r].end;
      }
      if (err.empty() && cursor != m) err = at + ": runs end at " + std::to_string(cursor);
      for (std::size_t r = 0; r < runs.size() && err.empty(); ++r) {
        const auto [e_lo, e_hi] = slab_edge_range(v, runs, r, width, delta);
        const std::int64_t k = runs[r].id;
        const std::int64_t ts_lo = k * width - delta, ts_hi = (k + 1) * width;
        for (std::uint32_t e = 0; e < m && err.empty(); ++e) {
          const bool in_range = e >= e_lo && e < e_hi;
          const bool in_ts = std::int64_t(g.ts[e]) >= ts_lo && std::int64_t(g.ts[e]) < ts_hi;
          if (in_range != in_ts)
            err = at + ", slab " + std::to_string(k) + ": eid " + std::to_string(e) + " range [" +
                  std::to_string(e_lo) + "," + std::to_string(e_hi) + ") disagrees with ts [" +
                  std::to_string(ts_lo) + "," + std::to_string(ts_hi) + ")";
        }
        if (!err.empty()) break;
        try {
          scratch.build(v, e_lo, e_hi, k, comp, prev_lo, prev_hi);
        } catch (const SlabCertError& ex) {
          err = ex.what();
          break;
        }
        // Transitive closure of non-loop edges in [e_lo, e_hi) (n <= 5 at L2 bounds).
        std::fill(reach.begin(), reach.end(), std::uint8_t(0));
        for (std::uint32_t x = 0; x < n; ++x) reach[std::size_t(x) * n + x] = 1;
        for (std::uint32_t e = e_lo; e < e_hi; ++e)
          if (g.src[e] != g.dst[e]) reach[std::size_t(g.src[e]) * n + g.dst[e]] = 1;
        for (std::uint32_t mid = 0; mid < n; ++mid)
          for (std::uint32_t a = 0; a < n; ++a)
            if (reach[std::size_t(a) * n + mid])
              for (std::uint32_t b = 0; b < n; ++b)
                if (reach[std::size_t(mid) * n + b]) reach[std::size_t(a) * n + b] = 1;
        for (std::uint32_t e = e_lo; e < e_hi && err.empty(); ++e) {
          const std::uint32_t u = g.src[e], w = g.dst[e];
          if (comp[w] > comp[u])
            err = at + ", slab " + std::to_string(k) + ": monotonicity failed at eid " + std::to_string(e);
          if (u != w) {
            const bool same_scc = reach[std::size_t(u) * n + w] && reach[std::size_t(w) * n + u];
            if ((comp[u] == comp[w]) != same_scc)
              err = at + ", slab " + std::to_string(k) + ": edge " + std::to_string(e) + " (" +
                    std::to_string(u) + "->" + std::to_string(w) + ") comp eq " +
                    std::to_string(comp[u] == comp[w]) + ", want same_scc " + std::to_string(same_scc);
          }
        }
        for (std::uint32_t e = runs[r].begin; e < runs[r].end && err.empty(); ++e)
          if (g.src[e] != g.dst[e] && comp[g.src[e]] != comp[g.dst[e]]) ++res.slab_scc_filtered;
      }
      count(Contract::slab_scc, err.empty(), [&] { return err; });
    }
  }
};

// sg_marks (SPEC v3 §5.3 H11): sg_mark_sweep over the triggers of `trig_out` lists with windows in
// `win_out` lists, against a naive count per trigger: e's node x is its src (out) or dst (in), and
// its window is x's edges in the window direction (no self-loop under drop) with
// t - delta + 1 <= ts <= t. An eid in no trigger list (a dropped self-loop) keeps its mark of 1.
void check_sg_marks(const EdgeList& g, const GraphView& v, std::uint64_t id, SelfLoops mode, std::int32_t windows,
                    IndexContracts& res) {
  const std::uint32_t m = std::uint32_t(g.src.size());
  const auto listed = [&](std::uint32_t e) { return mode == SelfLoops::keep || g.src[e] != g.dst[e]; };
  const auto bool_text = [](bool b) { return std::string(b ? "true" : "false"); };
  std::vector<std::uint8_t> marks;
  for (const bool trig_out : {true, false})
    for (const bool win_out : {true, false})
      for (const bool two : {false, true})
        for (std::int32_t delta = 1; delta <= windows; ++delta)
          for (const auto [first, last] : {std::pair<std::uint32_t, std::uint32_t>{0, m}, {m > 0, m}, {0, m - (m > 0)}}) {
            const auto lower = [delta](std::int64_t t) { return t - delta + 1; };
            marks.assign(last - first, 1);
            const TCsrView& tl = trig_out ? v.out : v.in;
            const TCsrView& wl = win_out ? v.out : v.in;
            if (two) sg_mark_sweep<true>(v, tl, wl, lower, first, last, marks.data());
            else sg_mark_sweep<false>(v, tl, wl, lower, first, last, marks.data());
            for (std::uint32_t e = first; e < last; ++e) {
              bool want = true;
              if (listed(e)) {
                const std::uint32_t x = trig_out ? g.src[e] : g.dst[e];
                const std::int64_t t = g.ts[e];
                std::vector<std::uint32_t> nbrs;
                for (std::uint32_t f = 0; f < m; ++f)
                  if (listed(f) && (win_out ? g.src[f] : g.dst[f]) == x && g.ts[f] >= lower(t) && g.ts[f] <= t) {
                    const std::uint32_t y = win_out ? g.dst[f] : g.src[f];
                    if (std::find(nbrs.begin(), nbrs.end(), y) == nbrs.end()) nbrs.push_back(y);
                  }
                want = nbrs.size() >= (two ? 2u : 1u);
              }
              const bool got = marks[e - first] != 0;
              ++res.checks[std::size_t(Contract::sg_marks)];
              if (got == want) continue;
              ++res.violations[std::size_t(Contract::sg_marks)];
              if (res.first.empty())
                res.first = "graph " + std::to_string(id) + " (n = " + std::to_string(g.n) + "; edges, eid: u->v@t: " +
                            edges_text(g) + "), self-loops " + (mode == SelfLoops::drop ? "dropped" : "kept") +
                            ": sg_marks: sg_mark_sweep<" + (two ? "true" : "false") + ">(" +
                            (trig_out ? "out" : "in") + "-lists, " + (win_out ? "out" : "in") + "-lists, delta " +
                            std::to_string(delta) + ", [" + std::to_string(first) + ", " + std::to_string(last) +
                            ")) marks eid " + std::to_string(e) + " " + bool_text(got) + ", want " + bool_text(want);
            }
          }
}

// row_scatter (SPEC v3 §5.3 H12): RowScatter over the rows of eid range [first, last), each list
// entry's row (e - first) put in list order with a value of its eid, against one store per entry.
// Rows start at a sentinel no value takes, which the rows of no entry (outside the range, or a
// dropped self-loop) keep. Each range runs twice: alone, where a partition is one row and every
// put fills its buffer, and with kPad unused rows after it, where partitions of 4 rows leave the
// writer's buffers part full for its last flush; the padding must keep the sentinel.
void check_row_scatter(const EdgeList& g, const GraphView& v, std::uint64_t id, SelfLoops mode, IndexContracts& res) {
  const std::uint32_t m = std::uint32_t(g.src.size());
  constexpr std::uint32_t kSentinel = 0xA5A5A5A5u, kPad = 512;
  const auto value = [](std::uint32_t e) { return 2 * e + 1; };  // odd, never kSentinel for e < 2^31
  std::vector<std::uint32_t> got, want;
  for (const bool out : {true, false}) {
    const TCsrView& l = out ? v.out : v.in;
    for (const auto [first, last] : {std::pair<std::uint32_t, std::uint32_t>{0, m}, {m > 0, m}, {0, m - (m > 0)}})
    for (const std::uint32_t pad : {0u, kPad}) {
      got.assign(last - first + pad, kSentinel);
      want.assign(last - first, kSentinel);
      RowScatter scatter(got.data(), last - first + pad);
      {
        RowScatter::Writer w(scatter);
        for (std::uint32_t j = 0; j < l.off[g.n]; ++j)
          if (const std::uint32_t e = l.eid[j]; e >= first && e < last) {
            w.put(e - first, value(e));
            want[e - first] = value(e);
          }
        w.flush();
      }
      for (std::uint32_t p = 0; p < scatter.parts(); ++p) scatter.apply(p);
      const auto padded = got.begin() + std::ptrdiff_t(last - first);
      const bool pad_kept = std::all_of(padded, got.end(), [](std::uint32_t c) { return c == kSentinel; });
      for (std::uint32_t r = 0; r <= last - first; ++r) {  // r == last - first: the padding
        ++res.checks[std::size_t(Contract::row_scatter)];
        const bool row_ok = r < last - first ? got[r] == want[r] : pad_kept;
        if (scatter.ok() && row_ok) continue;
        ++res.violations[std::size_t(Contract::row_scatter)];
        if (res.first.empty())
          res.first = "graph " + std::to_string(id) + " (n = " + std::to_string(g.n) + "; edges, eid: u->v@t: " +
                      edges_text(g) + "), self-loops " + (mode == SelfLoops::drop ? "dropped" : "kept") +
                      ": row_scatter: " + (out ? "out" : "in") + "-lists, rows [" + std::to_string(first) + ", " +
                      std::to_string(last) + ") + " + std::to_string(pad) + " unused (shift " +
                      std::to_string(RowScatter::part_shift(last - first + pad)) + "): " +
                      (r < last - first ? "row " + std::to_string(r) + " is " + std::to_string(got[r]) + ", want " +
                                              std::to_string(want[r])
                                        : std::string("an unused row lost the sentinel")) +
                      (scatter.ok() ? "" : " (a partition overflowed)");
      }
    }
  }
}

// sg_bits (SPEC v3 §5.3 H13): each builder's GraphView::in_src_deg2 against the source's distinct
// out-neighbours counted from the edge list, the padding bits after the in-lists, and next_set_bit on
// those bits against a naive scan for every [j, hi) inside each node's in-list (hi up to the list's
// end), with null bits giving j.
void check_sg_bits(const EdgeList& g, const GraphIndex& serial, const GraphIndex& par, std::uint64_t id,
                   SelfLoops mode, IndexContracts& res) {
  const std::uint32_t m = std::uint32_t(g.src.size());
  const auto listed = [&](std::uint32_t e) { return mode == SelfLoops::keep || g.src[e] != g.dst[e]; };
  std::vector<std::uint32_t> fanout(g.n, 0);  // distinct out-neighbours per node
  for (std::uint32_t x = 0; x < g.n; ++x) {
    std::vector<std::uint32_t> nbrs;
    for (std::uint32_t e = 0; e < m; ++e)
      if (listed(e) && g.src[e] == x && std::find(nbrs.begin(), nbrs.end(), g.dst[e]) == nbrs.end())
        nbrs.push_back(g.dst[e]);
    fanout[x] = std::uint32_t(nbrs.size());
  }
  const auto fail = [&](const std::string& what) {
    ++res.violations[std::size_t(Contract::sg_bits)];
    if (res.first.empty())
      res.first = "graph " + std::to_string(id) + " (n = " + std::to_string(g.n) + "; edges, eid: u->v@t: " +
                  edges_text(g) + "), self-loops " + (mode == SelfLoops::drop ? "dropped" : "kept") +
                  ": sg_bits: " + what;
  };
  const auto bit = [](const std::uint64_t* w, std::uint64_t j) { return (w[j >> 6] >> (j & 63)) & 1; };
  for (const GraphIndex* index : {&serial, &par}) {
    const GraphView& v = index->view();
    const std::uint32_t len = v.in.off[g.n];
    const char* who = index == &serial ? "serial" : "parallel";
    for (std::uint64_t j = 0; j < (std::uint64_t(len) + 63) / 64 * 64; ++j) {
      ++res.checks[std::size_t(Contract::sg_bits)];
      const bool want = j < len && fanout[v.in.nbr[j]] >= 2;
      if (bool(bit(v.in_src_deg2, j)) != want)
        fail(std::string(who) + " builder: in_src_deg2 bit " + std::to_string(j) + " is " +
             std::to_string(bit(v.in_src_deg2, j)) + ", want " + std::to_string(want) +
             (j < len ? " (source " + std::to_string(v.in.nbr[j]) + ", " + std::to_string(fanout[v.in.nbr[j]]) +
                            " distinct out-neighbours)"
                      : " (past the in-lists)"));
    }
    for (std::uint32_t x = 0; x < g.n; ++x)
      for (std::uint32_t j = v.in.off[x]; j <= v.in.off[x + 1]; ++j)
        for (std::uint32_t hi = j; hi <= v.in.off[x + 1]; ++hi) {
          std::uint32_t want = j;
          while (want < hi && !bit(v.in_src_deg2, want)) ++want;
          res.checks[std::size_t(Contract::sg_bits)] += 2;
          if (const std::uint32_t got = next_set_bit(v.in_src_deg2, j, hi); got != want)
            fail(std::string(who) + " builder: next_set_bit(in_src_deg2, " + std::to_string(j) + ", " +
                 std::to_string(hi) + ") = " + std::to_string(got) + ", want " + std::to_string(want));
          if (const std::uint32_t got = next_set_bit(nullptr, j, hi); got != j)
            fail("next_set_bit(nullptr, " + std::to_string(j) + ", " + std::to_string(hi) + ") = " +
                 std::to_string(got) + ", want " + std::to_string(j));
        }
  }
}

std::string Direction::where() const {
  return "graph " + std::to_string(id) + " (n = " + std::to_string(g.n) + "; edges, eid: u->v@t: " + edges_text(g) +
         "), self-loops " + (mode == SelfLoops::drop ? "dropped" : "kept") + ", " + (out ? "out" : "in") + "-lists";
}

}  // namespace

void check_index_contracts(const EdgeList& g, std::uint64_t id, SelfLoops mode, std::int32_t windows,
                           IndexContracts& res) {
  const GraphIndex index(g.src, g.dst, g.ts, g.n, mode, IndexBuild::serial);
  const GraphIndex par(g.src, g.dst, g.ts, g.n, mode, IndexBuild::parallel);
  const GraphView& v = index.view();
  const bool had = !res.first.empty();
  ++res.checks[std::size_t(Contract::parallel_build)];
  if (!par.built_parallel() || !index.arrays_equal(par) || index.bytes() != par.bytes()) {
    ++res.violations[std::size_t(Contract::parallel_build)];
    if (res.first.empty())
      res.first = "graph " + std::to_string(id) + " (n = " + std::to_string(g.n) + "; edges, eid: u->v@t: " +
                  edges_text(g) + "), " + (mode == SelfLoops::drop ? "self-loops dropped" : "self-loops kept") +
                  ": parallel_build: arrays or bytes differ from serial builder";
  }
  for (const bool out : {true, false}) {
    Direction d{g, out ? v.out : v.in, out ? v.pout : v.pin, out, std::vector<std::vector<std::uint32_t>>(g.n), res,
                id, mode};
    for (std::uint32_t e = 0; e < g.src.size(); ++e)
      if (mode == SelfLoops::keep || g.src[e] != g.dst[e]) d.list[out ? g.src[e] : g.dst[e]].push_back(e);
    d.check();
    if (!out) d.check_slab_scc(v, windows);
  }
  check_sg_marks(g, v, id, mode, windows, res);
  check_row_scatter(g, v, id, mode, res);
  check_sg_bits(g, index, par, id, mode, res);
  if (!had && !res.first.empty()) res.first_graph = id;
}

// sg_bits' word-crossing half (SPEC v3 §5.3 H13), once per run: an exhaustive bound's in-lists fit in
// one word, so next_set_bit also runs on 4-word patterns (none, all, each single bit next to a word
// boundary, and pseudo-random fills of three densities) for every 0 <= j <= hi <= 256.
static void check_next_set_bit(IndexContracts& res) {
  constexpr std::uint32_t kBits = 256;
  std::vector<std::array<std::uint64_t, kBits / 64>> patterns = {{0, 0, 0, 0}, {~0ull, ~0ull, ~0ull, ~0ull}};
  for (const std::uint32_t b : {0u, 1u, 62u, 63u, 64u, 65u, 127u, 128u, 191u, 192u, 254u, 255u}) {
    std::array<std::uint64_t, kBits / 64> w{};
    w[b >> 6] = 1ull << (b & 63);
    patterns.push_back(w);
  }
  std::uint64_t s = 0x9E3779B97F4A7C15ull;
  for (const int keep : {1, 8, 32})  // a bit is set with probability keep / 64
    for (int rep = 0; rep < 4; ++rep) {
      std::array<std::uint64_t, kBits / 64> w{};
      for (std::uint32_t j = 0; j < kBits; ++j) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        if (int(s >> 58) < keep) w[j >> 6] |= 1ull << (j & 63);
      }
      patterns.push_back(w);
    }
  for (std::size_t p = 0; p < patterns.size(); ++p) {
    const std::uint64_t* w = patterns[p].data();
    for (std::uint32_t j = 0; j <= kBits; ++j)
      for (std::uint32_t hi = j; hi <= kBits; ++hi) {
        std::uint32_t want = j;
        while (want < hi && !((w[want >> 6] >> (want & 63)) & 1)) ++want;
        ++res.checks[std::size_t(Contract::sg_bits)];
        if (const std::uint32_t got = next_set_bit(w, j, hi); got != want) {
          ++res.violations[std::size_t(Contract::sg_bits)];
          if (res.first.empty())
            res.first = "sg_bits: next_set_bit on pattern " + std::to_string(p) + " (words " + std::to_string(w[0]) +
                        ", " + std::to_string(w[1]) + ", " + std::to_string(w[2]) + ", " + std::to_string(w[3]) +
                        "), [" + std::to_string(j) + ", " + std::to_string(hi) + ") = " + std::to_string(got) +
                        ", want " + std::to_string(want);
        }
      }
  }
}

IndexContracts check_index_contracts(const ExhaustiveGraphs& gs) {
  IndexContracts res;
  check_next_set_bit(res);
  std::exception_ptr error;
#pragma omp parallel
  {
    IndexContracts mine;
#pragma omp for schedule(dynamic, 256)
    for (std::int64_t i = 0; i < std::int64_t(gs.size()); ++i) try {
        const EdgeList g = gs.graph(std::uint64_t(i));
        // The first violation of this thread's smallest graph: a later graph's never replaces it.
        IndexContracts one;
        for (const SelfLoops mode : {SelfLoops::keep, SelfLoops::drop})
          check_index_contracts(g, std::uint64_t(i), mode, gs.bound().t, one);
        ++mine.graphs;
        mine.slab_scc_filtered += one.slab_scc_filtered;
        for (std::size_t c = 0; c < kContracts; ++c) {
          mine.checks[c] += one.checks[c];
          mine.violations[c] += one.violations[c];
        }
        if (!one.first.empty() && std::uint64_t(i) < mine.first_graph) {
          mine.first_graph = std::uint64_t(i);
          mine.first = one.first;
        }
      } catch (...) {
#pragma omp critical
        if (!error) error = std::current_exception();
      }
#pragma omp critical
    {
      res.graphs += mine.graphs;
      res.slab_scc_filtered += mine.slab_scc_filtered;
      for (std::size_t c = 0; c < kContracts; ++c) {
        res.checks[c] += mine.checks[c];
        res.violations[c] += mine.violations[c];
      }
      if (mine.first_graph < res.first_graph) {
        res.first_graph = mine.first_graph;
        res.first = mine.first;
      }
    }
  }
  if (error) std::rethrow_exception(error);
  return res;
}

}  // namespace blz
