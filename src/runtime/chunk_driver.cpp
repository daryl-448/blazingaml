#include "runtime/chunk_driver.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

#include <omp.h>

#include "blz/slab_scc.hpp"
#include "runtime/clean_vstats.hpp"
#include "runtime/fusion.hpp"

namespace blz {

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

void add(CpuBlockTiming& a, const CpuBlockTiming& b) {
  a.schedule_seconds += b.schedule_seconds;
  a.loop_seconds += b.loop_seconds;
  a.sweep_seconds += b.sweep_seconds;
  a.saturated += b.saturated;
  a.slab_triggers_filtered += b.slab_triggers_filtered;
  a.slab_bindings_filtered += b.slab_bindings_filtered;
  a.slab_built += b.slab_built;
  a.slab_build_seconds += b.slab_build_seconds;
  a.sg_triggers_filtered += b.sg_triggers_filtered;
  a.sg_bindings_filtered += b.sg_bindings_filtered;
  a.sg_marks_skipped += b.sg_marks_skipped;
  a.sg_bits_skipped += b.sg_bits_skipped;
  a.sg_marks_built += b.sg_marks_built;
  a.sg_marks_seconds += b.sg_marks_seconds;
  a.sweep_direct_writes += b.sweep_direct_writes;
  a.sweep_tie_skipped += b.sweep_tie_skipped;
  a.sweep_range_rank_rows += b.sweep_range_rank_rows;
  a.sweep_batched_rows += b.sweep_batched_rows;
  a.cpu_fuse_triggers += b.cpu_fuse_triggers;
  a.cpu_fuse_bindings += b.cpu_fuse_bindings;
  a.cpu_fuse_seconds += b.cpu_fuse_seconds;
}

void add(CudaBlockTiming& a, const CudaBlockTiming& b) {
  a.kernel_seconds += b.kernel_seconds;
  a.bucket_seconds += b.bucket_seconds;
  a.light_seconds += b.light_seconds;
  a.heavy_seconds += b.heavy_seconds;
  a.d2h_seconds += b.d2h_seconds;
  a.pack_seconds += b.pack_seconds;
  a.widen_seconds += b.widen_seconds;
  a.d2h_width = std::max(a.d2h_width, b.d2h_width);
  a.d2h_bytes += b.d2h_bytes;
  a.wall_seconds += b.wall_seconds;
  a.light += b.light;
  a.heavy += b.heavy;
  a.saturated += b.saturated;
}

// A cache for the SG trigger marks (SPEC v3 §5.3 H11) of a CPU block run over `sel`, when one of
// `pats` has them and `p` turns them on: a contiguous selection only (a sample's marks would cost
// a whole pass for a few triggers).
std::optional<SgMarkCache> sg_mark_cache(std::span<const PatternInfo* const> pats, const BlockParams& p,
                                         const TriggerSel& sel) {
  if (!p.sg_filter || !p.sg_marks || sel.sampled || sel.first >= sel.last ||
      std::none_of(pats.begin(), pats.end(), [](const PatternInfo* pi) { return pi->cpu_sg_marks != nullptr; }))
    return std::nullopt;
  return SgMarkCache(std::uint32_t(sel.first), std::uint32_t(sel.last));
}

}  // namespace

// One stream of a run, and what its jobs did.
struct Delivery {
  std::unique_ptr<BlockStream> stream;
  StreamTally out;            // its finish's
  double seconds = 0;         // its jobs, on the thread that ran them
  double wait_seconds = 0;    // the driver's wait on them
  std::uint64_t worker_puts = 0;
  std::uint64_t last = 0;     // the number of its last job sent
};

// The sink side of one ChunkDriver::run (SPEC v3 H15): the streams' puts and finishes, in the order
// the driver sends them, numbered from 1. With a worker they run on its thread, first in first out,
// while the driver mines; without, on the driver, at send(). The two threads share only the queue
// and the counts under mu_. A put's cells belong to the worker from send() until the put has run,
// so the driver waits for that before it writes them again (ChunkDriver::next_set). A worker's
// exception ends the worker and is rethrown at the driver's next send() or wait().
class SinkPipe {
 public:
  explicit SinkPipe(bool worker) : worker_(worker) {
    if (worker) thread_ = std::thread([this] { work(); });
  }
  ~SinkPipe() { stop(); }
  SinkPipe(const SinkPipe&) = delete;
  SinkPipe& operator=(const SinkPipe&) = delete;

  bool worker() const { return worker_; }
  Delivery& open(BlockSink& sink, const StreamSpec& spec) {
    Delivery& d = streams_.emplace_back();
    d.stream = sink.open(spec);
    return d;
  }
  // Queued until send(): one put of each `chunk_cells` cells of `cells` (> 0), in order, the lost
  // emits with the first. `zero`: each put re-zeroes the cells it read (BlockStream::put_clear).
  void put(Delivery& d, std::span<std::uint32_t> cells, std::uint64_t chunk_cells, std::uint64_t saturated,
           bool zero) {
    batch_.push_back({Job::u32, &d, cells, {}, chunk_cells, saturated, zero});
  }
  void put(Delivery& d, std::span<const double> cells) { batch_.push_back({Job::f64, &d, {}, cells, 0, 0, false}); }
  void finish(Delivery& d) { batch_.push_back({Job::finish, &d, {}, {}, 0, 0, false}); }
  // Hands the queued jobs to the worker, or runs them; returns the last one's number.
  std::uint64_t send() {
    if (!worker_) {
      for (const Job& j : batch_) {
        run(j);
        j.d->last = done_ = ++sent_;
      }
      batch_.clear();
      return sent_;
    }
    {
      const std::lock_guard<std::mutex> lk(mu_);
      if (error_) std::rethrow_exception(error_);
      for (const Job& j : batch_) {
        jobs_.push_back(j);
        j.d->last = ++sent_;
      }
    }
    batch_.clear();
    work_cv_.notify_one();
    return sent_;
  }
  // Whether job `n` has run.
  bool done(std::uint64_t n) {
    const std::lock_guard<std::mutex> lk(mu_);
    return done_ >= n;
  }
  // Until job `n` has run; the time goes to the waits of `ds`, split evenly.
  void wait(std::uint64_t n, std::span<Delivery* const> ds) {
    std::unique_lock<std::mutex> lk(mu_);
    if (done_ < n && !error_) {
      const auto t0 = Clock::now();
      done_cv_.wait(lk, [&] { return done_ >= n || error_; });
      const double t = since(t0) / double(std::max<std::size_t>(ds.size(), 1));
      for (Delivery* d : ds) d->wait_seconds += t;
    }
    if (error_) std::rethrow_exception(error_);
  }
  // The jobs sent run, then the worker ends.
  void stop() {
    if (!thread_.joinable()) return;
    {
      const std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    work_cv_.notify_one();
    thread_.join();
  }

 private:
  struct Job {
    enum Kind : std::uint8_t { u32, f64, finish } kind;
    Delivery* d;
    std::span<std::uint32_t> u32_cells;
    std::span<const double> f64_cells;
    std::uint64_t chunk_cells;  // u32: the cells of each put
    std::uint64_t saturated;
    bool zero;
  };

  void run(const Job& j) {
    const auto t0 = Clock::now();
    BlockStream& s = *j.d->stream;
    std::uint64_t puts = 0;
    if (j.kind == Job::u32) {
      std::uint64_t sat = j.saturated;
      for (std::size_t c = 0; c < j.u32_cells.size(); c += j.chunk_cells, ++puts) {
        const std::span<std::uint32_t> cells =
            j.u32_cells.subspan(c, std::min<std::size_t>(j.chunk_cells, j.u32_cells.size() - c));
        if (j.zero) s.put_clear(cells, sat);
        else s.put(cells, sat);
        sat = 0;
      }
    } else if (j.kind == Job::f64) {
      s.put(j.f64_cells);
      puts = 1;
    } else {
      j.d->out = s.finish();
      j.d->stream.reset();
    }
    const double t = since(t0);
    j.d->seconds += t;
    if (!worker_) j.d->wait_seconds += t;
    else j.d->worker_puts += puts;
  }

  void work() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      work_cv_.wait(lk, [&] { return !jobs_.empty() || stop_; });
      if (jobs_.empty()) return;
      const Job j = jobs_.front();
      jobs_.pop_front();
      lk.unlock();
      try {
        run(j);
      } catch (...) {
        lk.lock();
        error_ = std::current_exception();
        jobs_.clear();
        done_cv_.notify_all();
        return;
      }
      lk.lock();
      ++done_;
      done_cv_.notify_all();
    }
  }

  const bool worker_;
  std::deque<Delivery> streams_;  // destroyed after the worker ends: unfinished ones discard their rows
  std::vector<Job> batch_;        // the driver's, until send()
  std::mutex mu_;
  std::condition_variable work_cv_, done_cv_;
  std::deque<Job> jobs_;
  std::uint64_t sent_ = 0, done_ = 0;
  std::exception_ptr error_;
  bool stop_ = false;
  std::thread thread_;
};

ChunkDriver::ChunkDriver(const EdgeStream& s, std::span<const double> amount, const Profile& prof,
                         const MineOptions& o)
    : prof_(prof), o_(o), amount_(amount) {
  const Backend be = o.backend;
  gpu_ = be == Backend::cuda;
  if (o.chunk_rows == 0) throw std::invalid_argument("--chunk-rows must be > 0");
  if ((o.fuse || o.pack) && be != Backend::cuda) throw std::runtime_error("--fuse and --pack are for the cuda backend");
  if (!quirk_ids(o.quirks).empty() && be != Backend::oracle)
    throw std::runtime_error("--quirks is for the oracle backend (SPEC v3 §3.6)");
  if (gpu_ && !cuda_built()) cuda_device();  // throws: no CUDA backend in this build
  check_profile_backend(prof, be);           // E404
  const auto t0 = Clock::now();
  if (be == Backend::oracle) oracle_.emplace(s, amount, o.quirks);
  else index_.emplace(s.src, s.dst, s.ts, s.n, SelfLoops::drop);
  build_s_ = since(t0);
  if (gpu_) {
    dev_.emplace(index_->view());
    miner_.emplace();
  }
}

ChunkDriver::~ChunkDriver() = default;

ChunkDriver::RowSet& ChunkDriver::next_set(SinkPipe& pipe) {
  RowSet& set = sets_[next_];
  if (pipe.worker()) next_ ^= 1;
  pipe.wait(set.release, set.holders);
  return set;
}

std::uint32_t* ChunkDriver::rows_buffer(RowSet& set, std::size_t slot, std::uint64_t cells) {
  if (!gpu_) {
    if (set.host.size() <= slot) set.host.resize(slot + 1);
    std::vector<std::uint32_t>& h = set.host[slot];
    if (h.size() < cells) h.resize(cells);  // zeroes the new cells; the rest are zero already
    return h.data();
  }
  if (set.pinned.size() <= slot) set.pinned.resize(slot + 1);
  std::unique_ptr<PinnedBuffer>& p = set.pinned[slot];
  if (!p || p->size() < cells) {
    p.reset();  // before the larger one is pinned
    p = std::make_unique<PinnedBuffer>(std::max<std::uint64_t>(cells, 1));
  }
  return p->data();
}

std::uint64_t ChunkDriver::row_buffer_bytes() const {
  std::uint64_t b = 0;
  for (const RowSet& set : sets_) {
    b += set.vstats.capacity() * sizeof(double);
    for (const std::vector<std::uint32_t>& h : set.host) b += h.capacity() * sizeof(std::uint32_t);
    for (const std::unique_ptr<PinnedBuffer>& p : set.pinned)
      if (p) b += p->size() * sizeof(std::uint32_t);
  }
  return b;
}

std::uint64_t ChunkDriver::mine_part(const ProfileBlock& pb, BlockRun& r, const TriggerSel& part, std::uint32_t* out,
                                     SlabSccCache* slab_cache, SgMarkCache* sg_marks) {
  const BlockParams& p = r.params;
  switch (o_.backend) {
    case Backend::oracle:
      return part.sampled ? oracle_->mine(pb.block, p, prof_.k_max, part.eids, out)
                          : oracle_->mine(pb.block, p, prof_.k_max, part.first, part.last, out);
    case Backend::cpu: {
      const CpuBlockTiming tm =
          mine_cpu(index_->view(), pb.patterns, p, part, o_.schedule, out, slab_cache, true, sg_marks);
      add(r.cpu, tm);
      return tm.saturated;
    }
    case Backend::cuda: {
      const CudaBlockTiming tm =
          miner_->mine(*dev_, pb.patterns, p, part.first, part.last, o_.heavy_threshold, out, o_.pack);
      add(r.cuda, tm);
      return tm.saturated;
    }
  }
  throw std::logic_error("mine_part: unknown backend");
}

ChunkDriver::Queued ChunkDriver::run_block(const ProfileBlock& pb, const TriggerSel& sel, BlockSink& sink,
                                           SinkPipe& pipe) {
  BlockRun r;
  r.name = std::string(block_name(pb.block));
  r.block = &pb;
  r.params = pb.params;
  r.params.work_limit = o_.work_limit;
  r.params.sg_marks = r.params.sg_marks && o_.sg_marks;
  r.params.sg_bits = r.params.sg_bits && o_.sg_bits;
  r.params.sweep_batch_rows = o_.sweep_batch_rows;
  const std::uint32_t cols = block_cols(r.params);
  const std::uint64_t rows = sel.rows();
  Delivery& d = pipe.open(sink, {r.name, Cell::u32, rows, cols});
  r.whole = o_.backend == Backend::cpu &&
            std::any_of(pb.patterns.begin(), pb.patterns.end(), [](const PatternInfo* pi) { return pi->cpu_sweep; });
  // Share one SlabSccCache across all chunks of a slab-SCC-planned block on CPU (SPEC v3 §5.3 H1)
  // so every slab touched by `sel` is built at most once; its build time is inside r.mine_seconds.
  std::optional<SlabSccCache> slab_cache;
  if (o_.backend == Backend::cpu && r.params.slab_scc && r.params.window > 0 && rows > 0 &&
      std::any_of(pb.patterns.begin(), pb.patterns.end(), [](const PatternInfo* pi) { return pi->cpu_slab_scc; })) {
    const auto ts0 = Clock::now();
    const std::uint32_t lo_eid = std::uint32_t(sel.sampled ? sel.eids.front() : sel.first);
    const std::uint32_t hi_eid = std::uint32_t(sel.sampled ? sel.eids.back() + 1u : sel.last);
    slab_cache.emplace(index_->view(), r.params.window, lo_eid, hi_eid);
    r.mine_seconds += since(ts0);
  }
  // Share each pattern's SG trigger marks (SPEC v3 §5.3 H11) across the chunks: mine_cpu builds them
  // on first use, inside r.mine_seconds.
  std::optional<SgMarkCache> sg_marks;
  if (o_.backend == Backend::cpu) sg_marks = sg_mark_cache(pb.patterns, r.params, sel);
  const std::uint64_t part_rows = r.whole ? std::max<std::uint64_t>(rows, 1) : o_.chunk_rows;
  for (std::uint64_t a = 0; a < rows; a += part_rows) {
    const std::uint64_t b = a + std::min(part_rows, rows - a);
    RowSet& set = next_set(pipe);
    std::uint32_t* buf = rows_buffer(set, 0, (b - a) * cols);
    const auto t0 = Clock::now();
    const std::uint64_t sat = mine_part(pb, r, slice(sel, a, b), buf, slab_cache ? &*slab_cache : nullptr,
                                        sg_marks ? &*sg_marks : nullptr);
    r.mine_seconds += since(t0);
    // A whole part reaches the stream in chunks of chunk_rows rows, its lost emits with the first.
    pipe.put(d, {buf, (b - a) * cols}, std::min(o_.chunk_rows, b - a) * cols, sat, !gpu_);
    set.release = pipe.send();
    set.holders.assign(1, &d);
  }
  if (slab_cache) {
    r.cpu.slab_built += slab_cache->slabs_built();
    r.cpu.slab_build_seconds += slab_cache->build_seconds();
  }
  pipe.finish(d);
  pipe.send();
  return {std::move(r), &d};
}

std::vector<ChunkDriver::Queued> ChunkDriver::run_fused(const MiningUnit& unit, const TriggerSel& sel,
                                                         BlockSink& sink, SinkPipe& pipe) {
  const std::size_t nslots = unit.blocks.size();
  const std::uint64_t rows = sel.rows();
  std::vector<BlockRun> runs(nslots);
  std::vector<const BlockParams*> params(nslots);
  std::vector<Delivery*> streams(nslots);
  for (std::size_t sl = 0; sl < nslots; ++sl) {
    BlockRun& r = runs[sl];
    r.name = std::string(block_name(unit.blocks[sl]->block));
    r.block = unit.blocks[sl];
    r.params = unit.blocks[sl]->params;
    r.params.work_limit = o_.work_limit;
    r.params.sg_marks = r.params.sg_marks && o_.sg_marks;
    r.params.sg_bits = r.params.sg_bits && o_.sg_bits;
    r.fusion = unit.fusion;
    params[sl] = &r.params;
    streams[sl] = &pipe.open(sink, {r.name, Cell::u32, rows, block_cols(r.params)});
  }
  std::vector<std::uint32_t*> outs(nslots);
  std::vector<std::uint64_t> sat(nslots, 0);
  // The CPU fusion's SG trigger marks (SPEC v3 §5.3 H11), shared by its chunks and its slots' extra
  // patterns, which have the same window (mining_units).
  std::optional<SgMarkCache> sg_marks;
  if (!gpu_) {
    std::vector<const PatternInfo*> pats(unit.fusion->members.begin(), unit.fusion->members.end());
    for (const std::vector<const PatternInfo*>& x : unit.extra) pats.insert(pats.end(), x.begin(), x.end());
    sg_marks = sg_mark_cache(pats, *params[0], sel);
  }
  for (std::uint64_t a = 0; a < rows; a += o_.chunk_rows) {
    const std::uint64_t b = a + std::min(o_.chunk_rows, rows - a);
    RowSet& set = next_set(pipe);
    for (std::size_t sl = 0; sl < nslots; ++sl) outs[sl] = rows_buffer(set, sl, (b - a) * block_cols(runs[sl].params));
    if (gpu_) {
      const auto t0 = Clock::now();
      const CudaMiner::FusedTiming ftm =
          miner_->mine_fused(*dev_, *unit.fusion, params, sel.first + a, sel.first + b, o_.heavy_threshold, outs, o_.pack);
      const double mine_s = since(t0);
      for (std::size_t sl = 0; sl < nslots; ++sl) {
        BlockRun& r = runs[sl];
        r.mine_seconds += mine_s;
        CudaBlockTiming t = ftm.group;  // the kernels and trigger counts are the fusion's
        const CudaBlockTiming& own = ftm.slots[sl];
        t.d2h_seconds = own.d2h_seconds;
        t.pack_seconds = own.pack_seconds;
        t.widen_seconds = own.widen_seconds;
        t.d2h_width = own.d2h_width;
        t.d2h_bytes = own.d2h_bytes;
        t.saturated = own.saturated;
        add(r.cuda, t);
        sat[sl] = own.saturated;
      }
    } else {
      const CpuFusedTiming ftm =
          mine_cpu_fused(index_->view(), *unit.fusion, params, unit.extra, slice(sel, a, b), o_.schedule, outs,
                         sg_marks ? &*sg_marks : nullptr);
      // Split the shared fused pass evenly across its blocks plus each block's own remainder patterns,
      // so the sum of block times stays non-overlapping; fused_seconds also records the full pass time.
      const double share_s = ftm.fused.cpu_fuse_seconds / double(nslots);
      for (std::size_t sl = 0; sl < nslots; ++sl) {
        BlockRun& r = runs[sl];
        const CpuBlockTiming& own = ftm.slots[sl];
        r.mine_seconds += share_s + own.schedule_seconds + own.loop_seconds;
        add(r.cpu, own);
        if (sl == 0) add(r.cpu, ftm.fused);
        else r.cpu.cpu_fuse_seconds += ftm.fused.cpu_fuse_seconds;
        sat[sl] = own.saturated;
      }
    }
    for (std::size_t sl = 0; sl < nslots; ++sl) {
      const std::uint64_t cells = (b - a) * block_cols(runs[sl].params);
      pipe.put(*streams[sl], {outs[sl], cells}, cells, sat[sl], !gpu_);
    }
    set.release = pipe.send();
    set.holders = streams;  // a wait for the set is split across the unit's blocks, as its mining time
  }
  std::vector<Queued> out;
  for (std::size_t sl = 0; sl < nslots; ++sl) {
    pipe.finish(*streams[sl]);
    out.emplace_back(std::move(runs[sl]), streams[sl]);
  }
  pipe.send();
  return out;
}

ChunkDriver::Queued ChunkDriver::run_vstats(const TriggerSel& sel, BlockSink& sink, SinkPipe& pipe) {
  BlockRun r;
  r.name = "vstats";
  const std::uint64_t rows = sel.rows();
  Delivery& d = pipe.open(sink, {r.name, Cell::f64, rows, std::uint32_t(kVstatsCols)});
  const std::int32_t window = prof_.vstats->window;
  auto t0 = Clock::now();
  std::optional<CleanVstats> vs;  // the CPU's or (cuda) the GPU's; the oracle has its own
  if (!oracle_) vs.emplace(index_->view(), amount_, window, gpu_ ? &*dev_ : nullptr);
  r.mine_seconds += since(t0);
  for (std::uint64_t a = 0; a < rows; a += o_.chunk_rows) {
    const std::uint64_t b = a + std::min(o_.chunk_rows, rows - a);
    const TriggerSel part = slice(sel, a, b);
    RowSet& set = next_set(pipe);
    std::vector<double>& buf = set.vstats;
    buf.resize((b - a) * kVstatsCols);
    t0 = Clock::now();
    if (vs) vs->rows(part, buf.data());
    else if (part.sampled) oracle_->vstats(window, part.eids, buf.data());
    else oracle_->vstats(window, part.first, part.last, buf.data());
    r.mine_seconds += since(t0);
    pipe.put(d, std::span<const double>(buf));
    set.release = pipe.send();
    set.holders.assign(1, &d);
  }
  pipe.finish(d);
  pipe.send();
  if (vs) r.vstats_sides = vs->sides();
  return {std::move(r), &d};
}

std::vector<BlockRun> ChunkDriver::run(std::span<const ProfileBlock* const> blocks, bool vstats,
                                       const TriggerSel& sel, BlockSink& sink,
                                       const std::function<void(const BlockRun&)>& on_block) {
  if (gpu_ && sel.sampled)
    throw std::runtime_error("--triggers sample: runs on the oracle and cpu backends (the preflight of SPEC v2 §2.5 "
                             "uses cpu); the CUDA kernels take an eid range");
  if (vstats && !prof_.vstats) throw std::runtime_error("vstats: " + prof_.file + " has no vstats (SPEC v3 R8)");
  const bool do_fuse = o_.backend == Backend::cuda ? o_.fuse : (o_.backend == Backend::cpu && o_.cpu_fuse);
  std::vector<MiningUnit> units = mining_units(blocks, o_.backend, do_fuse);
  // R11: a run that reaches the work limit aborts with no rows. lcyc is the one block that counts
  // work, so it runs first: an abort comes before any other block is mined.
  std::stable_partition(units.begin(), units.end(),
                        [](const MiningUnit& u) { return u.blocks.front()->block == Block::lcyc; });
  SinkPipe pipe(sel.rows() >= o_.sink_worker_rows);
  // The worker is one of the run's threads: the team mines with one fewer, so that no thread of the
  // run waits for a core (a worker that shared one with the team ran 1.8x slower, SPEC v3 D-117).
  struct Threads {
    int n = 0;  // the team's size to restore, once it was cut
    ~Threads() {
      if (n > 0) omp_set_num_threads(n);
    }
  } threads;
  if (const int n = omp_get_max_threads(); pipe.worker() && n > 1) {
    threads.n = n;
    omp_set_num_threads(n - 1);
  }
  for (RowSet& set : sets_) {
    set.release = 0;
    set.holders.clear();
  }
  next_ = 0;
  std::vector<BlockRun> out;
  std::deque<Queued> queued;  // in block order, each until its stream finished
  bool in_on_block = false;
  // The queued runs whose stream finished, or with `all` every one, to on_block and `out`.
  const auto deliver = [&](bool all) {
    while (!queued.empty()) {
      Delivery& d = *queued.front().second;
      if (all) pipe.wait(d.last, std::span<Delivery* const>(&queued.front().second, 1));
      else if (!pipe.done(d.last)) return;
      BlockRun r = std::move(queued.front().first);
      queued.pop_front();
      r.out = d.out;
      r.sink_seconds = d.seconds;
      r.sink_wait_seconds = d.wait_seconds;
      r.worker_puts = d.worker_puts;
      in_on_block = true;
      if (on_block) on_block(r);
      in_on_block = false;
      out.push_back(std::move(r));
    }
  };
  try {
    for (const MiningUnit& unit : units) {
      if (unit.fusion) {
        for (Queued& q : run_fused(unit, sel, sink, pipe)) queued.push_back(std::move(q));
      } else {
        queued.push_back(run_block(*unit.blocks.front(), sel, sink, pipe));
      }
      deliver(false);
    }
    if (vstats) queued.push_back(run_vstats(sel, sink, pipe));
    deliver(true);
  } catch (...) {
    // The jobs sent run first, so the blocks whose finish was sent end as they would have inline
    // (unless on_block threw), and the stream that threw, with no finish, discards its rows. The
    // host buffers may hold rows no put re-zeroed: the next run zeroes them.
    pipe.stop();
    for (RowSet& set : sets_)
      for (std::vector<std::uint32_t>& h : set.host) h.clear();
    if (!in_on_block) deliver(false);
    throw;
  }
  return out;
}

}  // namespace blz
