// SPEC v3 H7: the chunk driver. On every backend this build has, chunks of 1, 2, 3 and more than the
// selection's rows give the rows of one chunk, for the whole stream, a range and (oracle, cpu) a
// sample, fused CUDA units included; the backends agree; and a work-limit abort (R11) leaves no
// block file. H15: a sink worker gives the inline rows and tallies, rethrows a sink's exception,
// and keeps on_block on the driver thread in block order.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "fixtures.hpp"
#include "graph/fuzz_gen.hpp"
#include "runtime/chunk_driver.hpp"
#include "runtime/profile.hpp"

using namespace blz;

namespace {

const std::string kProfiles = std::string(BLZ_SOURCE_DIR) + "/configs/profiles/";

// The profile with every window (vstats' too) at w, as a fuzz graph is mined.
Profile at_window(Profile p, std::int32_t w) {
  for (ProfileBlock& b : p.blocks) b.params.window = w;
  if (p.vstats) p.vstats->window = w;
  return p;
}

std::vector<Backend> backends() {
  if (cuda_built()) return {Backend::oracle, Backend::cpu, Backend::cuda};
  return {Backend::oracle, Backend::cpu};
}

struct Mined {
  std::map<std::string, std::vector<std::uint32_t>> u32;
  std::map<std::string, std::vector<double>> f64;
  std::vector<BlockRun> runs;
};

Mined mine(const FuzzGraph& fg, const std::vector<double>& amount, const Profile& prof, const MineOptions& o,
           const TriggerSel& sel) {
  ChunkDriver d(EdgeStream{fg.src, fg.dst, fg.ts, fg.n}, amount, prof, o);
  std::vector<const ProfileBlock*> blocks;
  for (const ProfileBlock& b : prof.blocks) blocks.push_back(&b);
  MemorySink sink;
  Mined m;
  m.runs = d.run(blocks, prof.vstats.has_value(), sel, sink);
  m.u32 = std::move(sink.u32);
  m.f64 = std::move(sink.f64);
  return m;
}

// Bit for bit: vstats rows compare as bytes.
bool same(const Mined& a, const Mined& b) {
  if (a.u32 != b.u32 || a.f64.size() != b.f64.size()) return false;
  for (const auto& [k, v] : a.f64) {
    const auto it = b.f64.find(k);
    if (it == b.f64.end() || it->second.size() != v.size() ||
        std::memcmp(v.data(), it->second.data(), v.size() * sizeof(double)) != 0)
      return false;
  }
  return true;
}

MineOptions options(Backend be) {
  MineOptions o;
  o.backend = be;
  o.heavy_threshold = 4;  // cuda: both kernels on fuzz graphs
  return o;
}

constexpr std::uint64_t kNoWorker = UINT64_MAX;  // sink_worker_rows: inline at every size

// A sink whose stream `block` throws at its `at`-th write (from 0), as a full disk would; the others
// drop their rows.
class FailingSink final : public BlockSink {
 public:
  FailingSink(std::string block, int at) : block_(std::move(block)), at_(at) {}
  std::unique_ptr<BlockStream> open(const StreamSpec& spec) override {
    return std::make_unique<Stream>(spec, spec.name == block_ ? at_ : -1);
  }

 private:
  class Stream final : public BlockStream {
   public:
    Stream(const StreamSpec& spec, int at) : BlockStream(spec), at_(at) {}

   private:
    void write(const void*, std::size_t) override {
      if (writes_++ == at_) throw std::runtime_error("write failed: " + spec().name);
    }
    void commit() override {}
    int at_, writes_ = 0;
  };
  std::string block_;
  int at_;
};

// Names each stream as it commits, under a lock: a sink worker commits while on_block runs.
class CommitLog final : public BlockSink {
 public:
  std::unique_ptr<BlockStream> open(const StreamSpec& spec) override { return std::make_unique<Stream>(spec, *this); }
  std::vector<std::string> names() {
    const std::lock_guard<std::mutex> lk(mu_);
    return names_;
  }

 private:
  class Stream final : public BlockStream {
   public:
    Stream(const StreamSpec& spec, CommitLog& log) : BlockStream(spec), log_(log) {}

   private:
    void write(const void*, std::size_t) override {}
    void commit() override {
      const std::lock_guard<std::mutex> lk(log_.mu_);
      log_.names_.push_back(spec().name);
    }
    CommitLog& log_;
  };
  std::mutex mu_;
  std::vector<std::string> names_;
};

// The fuzz graphs of the tests below: 20 to 80 edges, so a chunk of one row puts many chunks.
std::vector<FuzzGraph> small_graphs(int per_setting) {
  std::vector<FuzzGraph> out;
  for (const FuzzSetting setting : {FuzzSetting::dense, FuzzSetting::sparse})
    for (std::uint64_t seed = 0, used = 0; used < std::uint64_t(per_setting); ++seed) {
      FuzzGraph fg = fuzz_graph(seed, setting);
      if (fg.src.size() < 20 || fg.src.size() > 80) continue;
      ++used;
      out.push_back(std::move(fg));
    }
  return out;
}

}  // namespace

TEST_CASE("chunk driver: any chunk size gives one chunk's rows, on every backend and selection") {
  const std::vector<Profile> profiles = {load_profile(kProfiles + "clean_all.yaml"),
                                         load_profile(kProfiles + "clean_e16_q8.yaml")};  // fan and degree histograms
  std::uint64_t fused = 0, cpu_fused = 0, whole = 0, nonzero = 0;
  for (const Profile& base : profiles)
    for (const FuzzSetting setting : {FuzzSetting::dense, FuzzSetting::sparse})
      for (std::uint64_t seed = 0, used = 0; used < 3; ++seed) {
        const FuzzGraph fg = fuzz_graph(seed, setting);
        // Small graphs: a chunk of one row runs every block's kernels once per row.
        if (fg.src.size() < 20 || fg.src.size() > 80) continue;
        ++used;
        const Profile prof = at_window(base, fg.window);
        const std::vector<double> amount = fuzz_amounts(fg.seed, fg.src.size());
        const std::uint64_t m = fg.src.size();
        const Splits splits = compute_splits(SplitRule::legacy_hi_small, fg.ts);
        std::vector<TriggerSel> sels = {select_triggers("all", m, splits),
                                        select_triggers("range:" + std::to_string(m / 4) + ":" + std::to_string(m - m / 5), m, splits),
                                        select_triggers("sample:40:" + std::to_string(seed), m, splits)};
        std::optional<Mined> oracle_all;
        for (const Backend be : backends()) {
          for (const TriggerSel& sel : sels) {
            if (sel.sampled && be == Backend::cuda) continue;  // an eid range only
            INFO(base.name << " " << fuzz_setting_name(setting) << " seed " << seed << " " << backend_name(be) << " "
                           << sel.spec);
            MineOptions o = options(be);
            const Mined one = mine(fg, amount, prof, o, sel);  // the default chunk: more than m rows
            for (const BlockRun& r : one.runs) {
              CHECK(r.out.rows == sel.rows());
              CHECK(r.out.chunks == (sel.rows() > 0));
              whole += r.whole;
              if (be == Backend::cpu && r.fusion) ++cpu_fused;
            }
            if (be == Backend::cpu) {
              MineOptions unfused_o = o;
              unfused_o.cpu_fuse = false;
              const Mined unfused = mine(fg, amount, prof, unfused_o, sel);
              CHECK(same(unfused, one));
              for (const BlockRun& r : unfused.runs) CHECK(r.fusion == nullptr);
            }
            if (be == Backend::oracle && sel.spec == "all") oracle_all = one;
            if (sel.spec == "all") CHECK(same(one, *oracle_all));  // the backends agree
            for (const std::uint64_t chunk :
                 {std::uint64_t(1), std::uint64_t(2), std::uint64_t(3), sel.rows() + 5, ~std::uint64_t(0)}) {
              INFO("chunk " << chunk);
              o.chunk_rows = chunk;
              const Mined got = mine(fg, amount, prof, o, sel);
              CHECK(same(got, one));
              for (const BlockRun& r : got.runs) {
                CHECK(r.out.chunks == (sel.rows() == 0 ? 0 : (sel.rows() - 1) / chunk + 1));
                nonzero += r.out.instances > 0;
              }
            }
            if (be == Backend::cuda) {  // fused (SPEC v2 §8 S7) and packed, chunked too
              o.fuse = o.pack = true;
              for (const std::uint64_t chunk : {std::uint64_t(1), std::uint64_t(3), kDefaultChunkRows}) {
                o.chunk_rows = chunk;
                const Mined got = mine(fg, amount, prof, o, sel);
                CHECK(same(got, one));
                for (const BlockRun& r : got.runs) fused += r.fusion != nullptr;
              }
            }
          }
        }
      }
  CHECK((fused > 0) == cuda_built());
  CHECK((cpu_fused > 0) == disabled_optimizations().empty());
  CHECK(whole > 0);    // the cpu's sweep blocks, mined once and delivered in chunks
  CHECK(nonzero > 0);  // the rows compared are not all zero
}

TEST_CASE("chunk driver: a work-limit abort (R11) leaves no block file, at any chunk size, with a sink worker or not") {
  const Profile all = load_profile(kProfiles + "clean_all.yaml");
  // A graph whose first trigger over the limit has eid >= 3, so chunks of 1 and 2 rows reach the
  // lcyc stream before the abort.
  std::optional<FuzzGraph> g;
  std::uint64_t stop = 0;
  for (std::uint64_t seed = 0; seed < 200 && !g; ++seed) {
    const FuzzGraph fg = fuzz_graph(seed);
    MineOptions o = options(Backend::oracle);
    o.work_limit = 1;
    try {
      mine(fg, fuzz_amounts(fg.seed, fg.src.size()), at_window(all, fg.window), o,
           select_triggers("all", fg.src.size(), compute_splits(SplitRule::legacy_hi_small, fg.ts)));
    } catch (const WorkLimitExceeded& x) {
      if (x.eid >= 3) {
        g = fg;
        stop = x.eid;
      }
    }
  }
  REQUIRE(g);
  const Profile prof = at_window(all, g->window);
  const std::vector<double> amount = fuzz_amounts(g->seed, g->src.size());
  const TriggerSel sel = select_triggers("all", g->src.size(), compute_splits(SplitRule::legacy_hi_small, g->ts));
  std::vector<const ProfileBlock*> blocks;
  for (const ProfileBlock& b : prof.blocks) blocks.push_back(&b);
  const std::string dir = test_tmp("chunk_abort");
  for (const Backend be : backends())
    for (const std::uint64_t chunk : {std::uint64_t(1), std::uint64_t(2), kDefaultChunkRows})
      for (const std::uint64_t worker_rows : {kNoWorker, std::uint64_t(0)}) {
      INFO(backend_name(be) << " chunk " << chunk << (worker_rows ? " inline" : " sink worker"));
      std::filesystem::remove_all(dir);
      std::filesystem::create_directories(dir);
      MineOptions o = options(be);
      o.work_limit = 1;
      o.chunk_rows = chunk;
      o.sink_worker_rows = worker_rows;
      ChunkDriver d(EdgeStream{g->src, g->dst, g->ts, g->n}, amount, prof, o);
      NpySink sink(dir);
      std::uint64_t finished = 0;
      try {
        d.run(blocks, true, sel, sink, [&](const BlockRun&) { ++finished; });
        FAIL("no abort");
      } catch (const WorkLimitExceeded& x) {
        CHECK(x.eid == stop);
      }
      CHECK(finished == 0);
      CHECK(std::filesystem::is_empty(dir));
    }
}

TEST_CASE("chunk driver: a sink worker gives the inline rows and tallies at chunk sizes 1, 2 and 2^20 (H15)") {
  const std::vector<Profile> profiles = {load_profile(kProfiles + "clean_all.yaml"),
                                         load_profile(kProfiles + "clean_e16_q8.yaml")};  // fan and degree histograms
  std::uint64_t worker_puts = 0, compared = 0;
  for (const Profile& base : profiles)
    for (const FuzzGraph& fg : small_graphs(2)) {
      const Profile prof = at_window(base, fg.window);
      const std::vector<double> amount = fuzz_amounts(fg.seed, fg.src.size());
      const std::uint64_t m = fg.src.size();
      const Splits splits = compute_splits(SplitRule::legacy_hi_small, fg.ts);
      const std::vector<TriggerSel> sels = {
          select_triggers("all", m, splits),
          select_triggers("range:" + std::to_string(m / 4) + ":" + std::to_string(m - m / 5), m, splits),
          select_triggers("sample:40:" + std::to_string(fg.seed), m, splits)};
      std::vector<const ProfileBlock*> blocks;
      for (const ProfileBlock& b : prof.blocks) blocks.push_back(&b);
      for (const Backend be : backends())
        for (const bool fuse : {false, true}) {
          if (fuse && be != Backend::cuda) continue;
          for (const std::uint64_t chunk : {std::uint64_t(1), std::uint64_t(2), kDefaultChunkRows}) {
            MineOptions o = options(be);
            o.fuse = o.pack = fuse;
            o.chunk_rows = chunk;
            o.sink_worker_rows = kNoWorker;
            ChunkDriver inline_d(EdgeStream{fg.src, fg.dst, fg.ts, fg.n}, amount, prof, o);
            o.sink_worker_rows = 0;
            ChunkDriver worker_d(EdgeStream{fg.src, fg.dst, fg.ts, fg.n}, amount, prof, o);
            for (const TriggerSel& sel : sels) {  // one driver per mode over every selection: its buffers are reused
              if (sel.sampled && be == Backend::cuda) continue;
              INFO(base.name << " seed " << fg.seed << " n " << fg.n << " " << backend_name(be)
                             << (fuse ? " fused packed" : "") << " chunk " << chunk << " " << sel.spec);
              MemorySink a, b;
              const std::vector<BlockRun> ra = inline_d.run(blocks, true, sel, a);
              const std::vector<BlockRun> rb = worker_d.run(blocks, true, sel, b);
              CHECK(a.u32 == b.u32);
              CHECK(a.f64.size() == b.f64.size());
              for (const auto& [k, v] : a.f64)
                CHECK(std::memcmp(v.data(), b.f64.at(k).data(), v.size() * sizeof(double)) == 0);
              REQUIRE(ra.size() == rb.size());
              for (std::size_t i = 0; i < ra.size(); ++i) {
                INFO(ra[i].name);
                CHECK(rb[i].name == ra[i].name);
                CHECK(rb[i].out.fnv1a == ra[i].out.fnv1a);
                CHECK(rb[i].out.rows == sel.rows());
                CHECK(rb[i].out.chunks == ra[i].out.chunks);
                CHECK(rb[i].out.chunks == (sel.rows() == 0 ? 0 : (sel.rows() - 1) / chunk + 1));
                CHECK(rb[i].out.instances == ra[i].out.instances);
                CHECK(rb[i].out.saturated == ra[i].out.saturated);
                CHECK(ra[i].worker_puts == 0);
                CHECK(rb[i].worker_puts == rb[i].out.chunks);  // every put ran on the worker
                worker_puts += rb[i].worker_puts;
                ++compared;
              }
            }
          }
        }
    }
  CHECK(compared > 0);
  CHECK(worker_puts > 0);
}

TEST_CASE("chunk driver: a sink's exception on the worker is rethrown, and the driver then mines as before (H15)") {
  const Profile all = load_profile(kProfiles + "clean_all.yaml");
  const FuzzGraph fg = small_graphs(1).front();
  const Profile prof = at_window(all, fg.window);
  const std::vector<double> amount = fuzz_amounts(fg.seed, fg.src.size());
  const TriggerSel sel = select_triggers("all", fg.src.size(), compute_splits(SplitRule::legacy_hi_small, fg.ts));
  std::vector<const ProfileBlock*> blocks;
  for (const ProfileBlock& b : prof.blocks) blocks.push_back(&b);
  for (const Backend be : backends()) {
    MineOptions o = options(be);
    o.chunk_rows = 2;
    o.sink_worker_rows = kNoWorker;
    const Mined want = mine(fg, amount, prof, o, sel);
    REQUIRE(want.runs.size() > 3);
    const std::string failing = want.runs[3].name;  // fails at its second put
    std::vector<std::string> inline_done;
    {
      ChunkDriver d(EdgeStream{fg.src, fg.dst, fg.ts, fg.n}, amount, prof, o);
      FailingSink sink(failing, 1);
      CHECK_THROWS_WITH(d.run(blocks, true, sel, sink, [&](const BlockRun& r) { inline_done.push_back(r.name); }),
                        "write failed: " + failing);
    }
    INFO(backend_name(be) << ", failing " << failing);
    o.sink_worker_rows = 0;
    ChunkDriver d(EdgeStream{fg.src, fg.dst, fg.ts, fg.n}, amount, prof, o);
    FailingSink sink(failing, 1);
    std::vector<std::string> done;
    CHECK_THROWS_WITH(d.run(blocks, true, sel, sink, [&](const BlockRun& r) { done.push_back(r.name); }),
                      "write failed: " + failing);
    CHECK(!inline_done.empty());
    CHECK(done == inline_done);  // the blocks before the failing one, as inline
    MemorySink again;
    const std::vector<BlockRun> runs = d.run(blocks, true, sel, again);
    CHECK(again.u32 == want.u32);  // the row buffers the failure left are zero again
    CHECK(runs.size() == want.runs.size());
  }
}

TEST_CASE("chunk driver: on_block runs on the driver thread in block order, after the block's stream finished (H15)") {
  const Profile all = load_profile(kProfiles + "clean_all.yaml");
  const FuzzGraph fg = small_graphs(1).front();
  const Profile prof = at_window(all, fg.window);
  const std::vector<double> amount = fuzz_amounts(fg.seed, fg.src.size());
  const TriggerSel sel = select_triggers("all", fg.src.size(), compute_splits(SplitRule::legacy_hi_small, fg.ts));
  std::vector<const ProfileBlock*> blocks;
  for (const ProfileBlock& b : prof.blocks) blocks.push_back(&b);
  for (const Backend be : backends()) {
    std::vector<std::vector<std::string>> orders;
    for (const std::uint64_t worker_rows : {kNoWorker, std::uint64_t(0)}) {
      INFO(backend_name(be) << (worker_rows ? " inline" : " worker"));
      MineOptions o = options(be);
      o.chunk_rows = 1;
      o.sink_worker_rows = worker_rows;
      ChunkDriver d(EdgeStream{fg.src, fg.dst, fg.ts, fg.n}, amount, prof, o);
      CommitLog sink;
      std::vector<std::string> order;
      const std::thread::id driver = std::this_thread::get_id();
      const std::vector<BlockRun> runs = d.run(blocks, true, sel, sink, [&](const BlockRun& r) {
        CHECK(std::this_thread::get_id() == driver);
        CHECK(r.out.rows == sel.rows());
        const std::vector<std::string> committed = sink.names();
        CHECK(std::find(committed.begin(), committed.end(), r.name) != committed.end());
        order.push_back(r.name);
      });
      std::vector<std::string> returned;
      for (const BlockRun& r : runs) returned.push_back(r.name);
      CHECK(order == returned);
      CHECK(sink.names() == order);  // the streams commit in block order
      CHECK(order.size() == blocks.size() + 1);
      orders.push_back(order);
    }
    CHECK(orders[0] == orders[1]);
  }
}
