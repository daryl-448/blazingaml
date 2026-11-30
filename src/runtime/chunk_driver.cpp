#include "runtime/chunk_driver.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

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

std::uint32_t* ChunkDriver::rows_buffer(std::size_t slot, std::uint64_t cells) {
  if (!gpu_) {
    if (host_.size() <= slot) host_.resize(slot + 1);
    host_[slot].assign(cells, 0);
    return host_[slot].data();
  }
  if (pinned_.size() <= slot) pinned_.resize(slot + 1);
  if (!pinned_[slot] || pinned_[slot]->size() < cells) {
    pinned_[slot].reset();  // before the larger one is pinned
    pinned_[slot] = std::make_unique<PinnedBuffer>(std::max<std::uint64_t>(cells, 1));
  }
  return pinned_[slot]->data();
}

std::uint64_t ChunkDriver::row_buffer_bytes() const {
  std::uint64_t b = vstats_.capacity() * sizeof(double);
  for (const std::vector<std::uint32_t>& h : host_) b += h.capacity() * sizeof(std::uint32_t);
  for (const std::unique_ptr<PinnedBuffer>& p : pinned_)
    if (p) b += p->size() * sizeof(std::uint32_t);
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

BlockRun ChunkDriver::run_block(const ProfileBlock& pb, const TriggerSel& sel, BlockSink& sink) {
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
  std::unique_ptr<BlockStream> stream = sink.open({r.name, Cell::u32, rows, cols});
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
    std::uint32_t* buf = rows_buffer(0, (b - a) * cols);
    auto t0 = Clock::now();
    std::uint64_t sat = mine_part(pb, r, slice(sel, a, b), buf, slab_cache ? &*slab_cache : nullptr,
                                  sg_marks ? &*sg_marks : nullptr);
    r.mine_seconds += since(t0);
    t0 = Clock::now();
    for (std::uint64_t c = a; c < b; c += o_.chunk_rows) {
      const std::uint64_t e = c + std::min(o_.chunk_rows, b - c);
      stream->put(std::span<const std::uint32_t>(buf + (c - a) * cols, (e - c) * cols), sat);
      sat = 0;  // a whole part's lost emits go with its first chunk
    }
    r.sink_seconds += since(t0);
  }
  if (slab_cache) {
    r.cpu.slab_built += slab_cache->slabs_built();
    r.cpu.slab_build_seconds += slab_cache->build_seconds();
  }
  const auto t1 = Clock::now();
  r.out = stream->finish();
  r.sink_seconds += since(t1);
  return r;
}

std::vector<BlockRun> ChunkDriver::run_fused(const MiningUnit& unit, const TriggerSel& sel, BlockSink& sink) {
  const std::size_t nslots = unit.blocks.size();
  const std::uint64_t rows = sel.rows();
  std::vector<BlockRun> runs(nslots);
  std::vector<const BlockParams*> params(nslots);
  std::vector<std::unique_ptr<BlockStream>> streams(nslots);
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
    streams[sl] = sink.open({r.name, Cell::u32, rows, block_cols(r.params)});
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
    for (std::size_t sl = 0; sl < nslots; ++sl) outs[sl] = rows_buffer(sl, (b - a) * block_cols(runs[sl].params));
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
      const TriggerSel part = slice(sel, a, b);
      const CpuFusedTiming ftm =
          mine_cpu_fused(index_->view(), *unit.fusion, params, unit.extra, part, o_.schedule, outs,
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
      BlockRun& r = runs[sl];
      const auto t1 = Clock::now();
      streams[sl]->put(std::span<const std::uint32_t>(outs[sl], (b - a) * block_cols(r.params)), sat[sl]);
      r.sink_seconds += since(t1);
    }
  }
  for (std::size_t sl = 0; sl < nslots; ++sl) {
    const auto t1 = Clock::now();
    runs[sl].out = streams[sl]->finish();
    runs[sl].sink_seconds += since(t1);
  }
  return runs;
}

BlockRun ChunkDriver::run_vstats(const TriggerSel& sel, BlockSink& sink) {
  BlockRun r;
  r.name = "vstats";
  const std::uint64_t rows = sel.rows();
  std::unique_ptr<BlockStream> stream = sink.open({r.name, Cell::f64, rows, std::uint32_t(kVstatsCols)});
  const std::int32_t window = prof_.vstats->window;
  auto t0 = Clock::now();
  std::optional<CleanVstats> vs;  // the CPU's or (cuda) the GPU's; the oracle has its own
  if (!oracle_) vs.emplace(index_->view(), amount_, window, gpu_ ? &*dev_ : nullptr);
  r.mine_seconds += since(t0);
  for (std::uint64_t a = 0; a < rows; a += o_.chunk_rows) {
    const std::uint64_t b = a + std::min(o_.chunk_rows, rows - a);
    const TriggerSel part = slice(sel, a, b);
    vstats_.resize((b - a) * kVstatsCols);
    t0 = Clock::now();
    if (vs) vs->rows(part, vstats_.data());
    else if (part.sampled) oracle_->vstats(window, part.eids, vstats_.data());
    else oracle_->vstats(window, part.first, part.last, vstats_.data());
    r.mine_seconds += since(t0);
    t0 = Clock::now();
    stream->put(std::span<const double>(vstats_));
    r.sink_seconds += since(t0);
  }
  t0 = Clock::now();
  r.out = stream->finish();
  r.sink_seconds += since(t0);
  if (vs) r.vstats_sides = vs->sides();
  return r;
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
  std::vector<BlockRun> out;
  const auto done = [&](BlockRun r) {
    if (on_block) on_block(r);
    out.push_back(std::move(r));
  };
  for (const MiningUnit& unit : units) {
    if (unit.fusion) {
      for (BlockRun& r : run_fused(unit, sel, sink)) done(std::move(r));
    } else {
      done(run_block(*unit.blocks.front(), sel, sink));
    }
  }
  if (vstats) done(run_vstats(sel, sink));
  return out;
}

}  // namespace blz
