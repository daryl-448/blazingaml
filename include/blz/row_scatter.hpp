#pragma once
// The batched row scatter of the CPU sweep (SPEC v3 §5.3 H12), host only. A sweep
// (include/blz/sweep.hpp) writes one count row per list entry, and a node's list holds triggers
// from the whole eid range, so its stores land all over the block's rows. Once the rows outgrow
// the cache, each 4-byte store moves a whole cache line in and out: on HI-Medium (31.9M rows) the
// stores alone take 0.135 s of a degree block's 0.168 s. RowScatter instead appends each (row,
// value) to the calling thread's buffer for the row's partition (at most 2^kPartBits partitions of
// 2^shift rows), moves a full buffer to its partition's region of a shared store, and then writes
// one partition at a time, while that partition's rows stay in cache.
//
// The caller puts each row at most once (a list holds each trigger once), so the order of the
// writes does not matter: the rows put get their values, and the others keep theirs. A partition
// that takes more entries than it has rows makes ok() false, and then apply() writes nothing; a
// row put twice is caught only when it overflows its partition. The class holds no
// OpenMP construct: the caller runs the writers and the apply() calls on its own team.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace blz {

class RowScatter {
 public:
  static constexpr std::uint32_t kPartBits = 8;    // at most 256 partitions
  static constexpr std::uint32_t kMaxBuffer = 32;  // entries per thread and partition: 4 cache lines

  // Rows [0, rows) of `data`, rows < 2^32.
  RowScatter(std::uint32_t* data, std::uint64_t rows)
      : data_(data),
        rows_(rows),
        shift_(part_shift(rows)),
        parts_(rows == 0 ? 0 : std::uint32_t(((rows - 1) >> shift_) + 1)),
        buffer_(std::uint32_t(std::min<std::uint64_t>(kMaxBuffer, std::uint64_t(1) << shift_))),
        store_(new std::uint64_t[rows]),
        cursor_(parts_, 0) {}

  // Partitions of 2^shift rows: the least shift that needs at most 2^kPartBits of them.
  static std::uint32_t part_shift(std::uint64_t rows) {
    std::uint32_t bits = 0;  // ceil(log2(rows))
    while (bits < 63 && (std::uint64_t(1) << bits) < rows) ++bits;
    return bits > kPartBits ? bits - kPartBits : 0;
  }

  // One thread's buffers: construct one per thread inside the parallel region, put() its rows,
  // and flush() before the barrier that precedes the apply() calls.
  class Writer {
   public:
    explicit Writer(RowScatter& s) : s_(s), buf_(std::size_t(s.parts_) * s.buffer_), fill_(s.parts_, 0) {}
    void put(std::uint32_t row, std::uint32_t value) {
      const std::uint32_t p = row >> s_.shift_;
      std::uint64_t* b = buf_.data() + std::size_t(p) * s_.buffer_;
      std::uint32_t& f = fill_[p];
      b[f] = (std::uint64_t(value) << 32) | row;
      if (++f == s_.buffer_) {
        s_.take(p, b, f);
        f = 0;
      }
    }
    void flush() {
      for (std::uint32_t p = 0; p < s_.parts_; ++p)
        if (fill_[p] != 0) {
          s_.take(p, buf_.data() + std::size_t(p) * s_.buffer_, fill_[p]);
          fill_[p] = 0;
        }
    }

   private:
    RowScatter& s_;
    std::vector<std::uint64_t> buf_;
    std::vector<std::uint32_t> fill_;
  };

  // The partitions, for the apply() calls.
  std::uint32_t parts() const { return parts_; }

  // After every Writer's flush() (and a barrier when they ran in parallel): writes partition p's
  // entries into the rows, nothing if ok() is false. Each partition once, in any order or thread.
  void apply(std::uint32_t p) {
    if (!ok()) return;
    const std::uint64_t* e = store_.get() + (std::uint64_t(p) << shift_);
    const std::uint32_t k = cursor_[p];
    for (std::uint32_t i = 0; i < k; ++i) data_[std::uint32_t(e[i])] = std::uint32_t(e[i] >> 32);
  }

  // False when some partition took more entries than it has rows (some row was put twice).
  bool ok() const { return !overflow_.load(std::memory_order_relaxed); }

 private:
  // Moves k entries of partition p into its region of the store.
  void take(std::uint32_t p, const std::uint64_t* src, std::uint32_t k) {
    const std::uint64_t base = std::uint64_t(p) << shift_;
    const std::uint64_t cap = std::min<std::uint64_t>(rows_ - base, std::uint64_t(1) << shift_);
    const std::uint64_t at = std::atomic_ref<std::uint32_t>(cursor_[p]).fetch_add(k, std::memory_order_relaxed);
    if (at + k > cap) {
      overflow_.store(true, std::memory_order_relaxed);
      return;
    }
    std::memcpy(store_.get() + base + at, src, std::size_t(k) * sizeof(std::uint64_t));
  }

  std::uint32_t* data_;
  std::uint64_t rows_;
  std::uint32_t shift_, parts_, buffer_;
  std::unique_ptr<std::uint64_t[]> store_;  // partition p's entries from p << shift_, uninitialized
  std::vector<std::uint32_t> cursor_;       // partition p's entries taken so far
  std::atomic<bool> overflow_{false};
};

}  // namespace blz
