#pragma once
// Mining in trigger-range chunks (SPEC v3 H7, §5.1): a profile's blocks on one backend, each block's
// rows delivered to its own stream of a BlockSink, a chunk of at most chunk_rows triggers at a time,
// in eid order. A row depends only on its trigger and the whole graph, so the chunks' rows are the
// whole selection's rows. `blz mine` (NpySink) and `blz measure` (HashSink) run through it.
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "graph/index.hpp"
#include "oracle/clean_oracle.hpp"
#include "runtime/cpu_backend.hpp"
#include "runtime/cuda_backend.hpp"
#include "runtime/fusion.hpp"
#include "runtime/profile.hpp"
#include "runtime/block_sink.hpp"
#include "runtime/triggers.hpp"

namespace blz {

// The chunk of the harness (SPEC v3 §5.1), frozen at P15 (D-81).
inline constexpr std::uint64_t kDefaultChunkRows = std::uint64_t(1) << 20;
// A selection of at least this many rows is put on its streams by a sink worker thread while the
// driver mines the next chunk (SPEC v3 H15); a smaller one inline, by the driver.
inline constexpr std::uint64_t kSinkWorkerRows = std::uint64_t(1) << 16;

// A run's backend and its options (blz mine's flags).
struct MineOptions {
  Backend backend = Backend::cpu;
  Schedule schedule = Schedule::dynamic;                   // cpu
  std::uint32_t heavy_threshold = kDefaultHeavyThreshold;  // cuda: the light/heavy split
  bool fuse = false, pack = false;                         // cuda (SPEC v2 §8 S7)
  bool cpu_fuse = true;                                    // cpu: SG+sg_ord one-pass fusion (SPEC v3 §5.3 H10)
  bool sg_marks = true;                                    // cpu: SG trigger marks (SPEC v3 §5.3 H11)
  bool sg_bits = true;                                     // cpu: SG binding bits (SPEC v3 §5.3 H13)
  std::uint64_t sweep_batch_rows = kSweepBatchRows;        // cpu: batched sweep rows from this many (H12)
  std::uint64_t work_limit = kDefaultWorkLimit;            // every block's (R11)
  Quirks quirks;                                           // oracle (E16)
  std::uint64_t chunk_rows = kDefaultChunkRows;            // triggers per chunk, > 0
  std::uint64_t sink_worker_rows = kSinkWorkerRows;        // a sink worker from this many rows (H15)
};

// One block of a run, or R8's vstats.
struct BlockRun {
  std::string name;                     // the block's name, or "vstats"
  const ProfileBlock* block = nullptr;  // null for vstats
  BlockParams params;                   // as mined: the profile's, with the run's work limit
  StreamTally out;
  // The backend's calls, summed over the chunks: a fused unit's time, shared by its blocks; vstats'
  // includes its amount order. sink_seconds: the stream's puts and finish (hash, tally, the sink's
  // bytes) and its row buffers' re-zero, on the thread that ran them; sink_wait_seconds: the part of
  // them the driver waited for, all of them inline.
  double mine_seconds = 0, sink_seconds = 0, sink_wait_seconds = 0;
  std::uint64_t worker_puts = 0;  // the puts a sink worker ran (path hit, H15)
  // A block with a CPU sweep plan, on cpu, is mined once over the selection (a sweep walks
  // every list entry whatever the range, D-79) and delivered in chunks.
  bool whole = false;
  const FusionInfo* fusion = nullptr;  // cuda --fuse: the unit it ran in
  // Summed over the chunks, for the backend that ran: cpu; cuda (a fused unit: the group's kernels and
  // trigger counts with this block's D2H and saturation; d2h_width the widest of its chunks, from 0).
  CpuBlockTiming cpu;
  CudaBlockTiming cuda{.d2h_width = 0};
  std::uint64_t vstats_sides = 0;  // the distinct sides CleanVstats computed (path hit)
};

class SinkPipe;  // chunk_driver.cpp: one run's stream jobs (H15)
struct Delivery;

class ChunkDriver {
 public:
  // Builds what o.backend mines from: the clean oracle, or the loop-free index (SPEC v3 R1), and
  // for cuda the index's device mirror and a miner. `s`, `amount` (Amount Received by
  // eid, read by vstats only) and `prof` must outlive the driver. Throws when an option does not
  // apply to the backend, or the profile cannot run on it (E404).
  ChunkDriver(const EdgeStream& s, std::span<const double> amount, const Profile& prof, const MineOptions& o);
  ~ChunkDriver();
  ChunkDriver(const ChunkDriver&) = delete;
  ChunkDriver& operator=(const ChunkDriver&) = delete;

  // Mines `blocks` (blocks of the profile; cuda --fuse joins a compiled fusion's blocks into one
  // unit), then R8's vstats if `vstats`, for `sel`, each into its own stream of `sink`. lcyc runs
  // first, so a work-limit abort (R11) comes before any other stream opens; the
  // exception leaves the open streams unfinished, which discards their rows. on_block runs on this
  // thread, in block order, after each block's stream finished. A selection of
  // o.sink_worker_rows rows or more is put on the streams by a worker thread (puts, finish and the
  // sink's bytes) while this thread mines the next chunk; the run returns when every stream finished,
  // and rethrows the worker's exception. cuda takes an eid range, not a sample.
  std::vector<BlockRun> run(std::span<const ProfileBlock* const> blocks, bool vstats, const TriggerSel& sel,
                            BlockSink& sink, const std::function<void(const BlockRun&)>& on_block = {});

  const MineOptions& options() const { return o_; }
  double build_seconds() const { return build_s_; }  // the index, or the oracle's lists
  const GraphIndex* index() const { return index_ ? &*index_ : nullptr; }
  const DeviceGraph* device() const { return dev_ ? &*dev_ : nullptr; }  // cuda
  // The host row buffers held for chunks, vstats' included (pinned for cuda), in bytes.
  std::uint64_t row_buffer_bytes() const;

 private:
  // A chunk's row buffers, one per slot of its unit: pinned for cuda, host memory otherwise, which is
  // all zero while the driver holds it (the cpu backend and the oracle add into their rows; each
  // put re-zeroes the cells it read). A sink worker holds a set from its first put to its last,
  // job number `release`, while the driver mines into the other. Kept for later chunks and runs.
  struct RowSet {
    std::vector<std::vector<std::uint32_t>> host;
    std::vector<std::unique_ptr<PinnedBuffer>> pinned;
    std::vector<double> vstats;
    std::uint64_t release = 0;
    std::vector<Delivery*> holders;  // the streams of its puts: a wait for the set is theirs
  };
  // A block's run whose stream finish is queued, and its stream.
  using Queued = std::pair<BlockRun, Delivery*>;
  Queued run_block(const ProfileBlock& pb, const TriggerSel& sel, BlockSink& sink, SinkPipe& pipe);
  std::vector<Queued> run_fused(const MiningUnit& unit, const TriggerSel& sel, BlockSink& sink, SinkPipe& pipe);
  Queued run_vstats(const TriggerSel& sel, BlockSink& sink, SinkPipe& pipe);
  // Block pb's rows of `part` into out (part.rows() rows); returns the lost emits.
  std::uint64_t mine_part(const ProfileBlock& pb, BlockRun& r, const TriggerSel& part, std::uint32_t* out,
                          SlabSccCache* slab_cache = nullptr, SgMarkCache* sg_marks = nullptr);
  // The set for the next chunk, once the worker has released it.
  RowSet& next_set(SinkPipe& pipe);
  // Buffer `slot` of `set`, at least `cells` cells.
  std::uint32_t* rows_buffer(RowSet& set, std::size_t slot, std::uint64_t cells);

  const Profile& prof_;
  MineOptions o_;
  std::span<const double> amount_;
  bool gpu_ = false;  // cuda
  double build_s_ = 0;
  std::optional<CleanOracle> oracle_;
  std::optional<GraphIndex> index_;
  std::optional<DeviceGraph> dev_;
  std::optional<CudaMiner> miner_;
  std::array<RowSet, 2> sets_;  // inline, the first only
  std::size_t next_ = 0;
};

}  // namespace blz
