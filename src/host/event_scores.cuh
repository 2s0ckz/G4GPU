// What each open event left in each row: a row is a scorer, or its non-ionizing part. One class for the two places the sums can be in, an array
// of rows by events or, in the hybrid's tree build, a table by event and row (hybrid/scoring/event_table.cuh) for the voxels of a phantom.
// The seats read, clear and add through it alone (agreed with P49, 2026-12-24); kernels add through EmitterBooks::add_to_score.
//
// All calls come from the thread that launches. add, read, clear, after_launches and make_room need every launch that can add to be FINISHED:
// launches on other streams do not block stream 0, and a table read while it is written is wrong without a sign of it.
//
// There is no call for `voxel_score`, on purpose: it misses the steps whose reaction a host thread made.
#pragma once
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/track_buffer.cuh"
#ifdef G4GPU_TREE_GEOMETRY
#include "hybrid/scoring/event_table_card.cuh"
#endif

namespace g4gpu {
namespace host {

/// A deposit made on the host's side: the loss of a step whose reaction a thread makes, and what that thread deposits.
struct RowDeposit {
  int row;
  int event;
  double mev;
};
struct RowSum {
  std::uint64_t row;
  double mev;
};

template <typename Deposit>  // so that a header may hold it
__global__ void add_row_deposits(const Deposit* d, int n, int stride, double* score) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { atomicAdd(&score[static_cast<std::size_t>(d[i].row) * stride + d[i].event], d[i].mev); }
}

class EventScores {
 public:
  void use_array(double* score, int rows, int stride) {
    score_ = score;
    rows_ = rows;
    stride_ = stride;
  }
#ifdef G4GPU_TREE_GEOMETRY
  /// @p spill: at least the adds of two steps of a track, 2 each, else no launch fits; more is better, see room(). Before the seats take their share
  /// of the card. On the host the sums of events still open take 16 bytes a part, and an event keeps at most 4096 parts or twice its rows.
  /// @p memory: table_bytes(entries, spill) of the caller's, for one who has shared out the card already; null: of its own.
  cudaError_t use_table(std::uint64_t entries, int spill, void* memory = nullptr) {
    if (spill < 4) { return cudaErrorInvalidValue; }
    cudaError_t e = table_.create(entries, spill, memory);
    if (e == cudaSuccess) { e = cudaMalloc(&on_card_, sizeof(scoring::EventTable)); }
    if (e == cudaSuccess) { e = cudaMemcpy(on_card_, &table_.view(), sizeof(scoring::EventTable), cudaMemcpyHostToDevice); }
    return e;
  }
  static std::size_t table_bytes(std::uint64_t entries, int spill) { return scoring::CardTable::bytes(entries, spill); }
  void free() {
    if (on_card_ == nullptr) { return; }
    cudaFree(on_card_);
    table_.destroy();
    on_card_ = nullptr;
  }
#endif

  // What the kernels take.
  double* array() const { return score_; }
  int stride() const { return stride_; }
  void wire(EmitterBooks* books) const {
#ifdef G4GPU_TREE_GEOMETRY
    books->by_event = on_card_;
#else
    (void)books;
#endif
  }

  /// Adds that may still be made before make_room. All launches of a beat are in flight together: the caller takes off what it plans, launch by
  /// launch. A step is 1 add, 2 with a non-ionizing row, times the steps a launch makes.
  long long room() const {
#ifdef G4GPU_TREE_GEOMETRY
    if (on_card_ != nullptr) { return table_.view().spill_capacity - spilled_; }
#endif
    return LLONG_MAX;
  }
  /// Takes the parts off the card. After it room() is the whole spill list.
  cudaError_t make_room() {
#ifdef G4GPU_TREE_GEOMETRY
    if (on_card_ != nullptr) { return take_out(nullptr, 0); }
#endif
    return cudaSuccess;
  }
  /// After every launch that can add, or once after several: what read and clear find is what this has seen. @p lost over 0 ends the run: a
  /// launch made more adds than room() gave it.
  cudaError_t after_launches(int* lost) {
    *lost = 0;
#ifdef G4GPU_TREE_GEOMETRY
    if (on_card_ != nullptr) {
      ++launches_;
      return table_.read_counts(&spilled_, lost);
    }
#endif
    return cudaSuccess;
  }

  /// @p on_card: room there for the @p n deposits, which the array's kernel needs.
  cudaError_t add(const RowDeposit* d, int n, void* on_card) {
    if (n <= 0) { return cudaSuccess; }
#ifdef G4GPU_TREE_GEOMETRY
    if (on_card_ != nullptr) {
      for (int i = 0; i < n; ++i) { of(d[i].event).add(static_cast<std::uint64_t>(d[i].row), d[i].mev); }
      return cudaSuccess;
    }
#endif
    const cudaError_t e = cudaMemcpy(on_card, d, sizeof(RowDeposit) * static_cast<std::size_t>(n), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { return e; }
    add_row_deposits<RowDeposit><<<(n + 255) / 256, 256>>>(static_cast<const RowDeposit*>(on_card), n, stride_, score_);
    return cudaStreamSynchronize(0);
  }

  /// Memory of the host that the sums of the open events hold.
  std::size_t host_bytes() const {
    std::size_t n = 0;
#ifdef G4GPU_TREE_GEOMETRY
    n = parts_.capacity() * sizeof(Parts);
    for (const Parts& p : parts_) { n += p.parts.capacity() * sizeof(RowSum); }
#endif
    return n;
  }

  /// These events are complete and will be read or cleared next: with a table their parts come off the card in one pass. Not needed for the result,
  /// but a read without it makes a pass over the table for its one event.
  cudaError_t ended(const int* events, int n) {
#ifdef G4GPU_TREE_GEOMETRY
    if (on_card_ != nullptr && n > 0) { return take_out(events, n); }
#endif
    return cudaSuccess;
  }

  /// The rows of a complete event that are not 0, in the order of their numbers. A sum that is not a number comes as it is.
  cudaError_t read(int event, std::vector<RowSum>* out) {
    out->clear();
#ifdef G4GPU_TREE_GEOMETRY
    if (on_card_ != nullptr) {
      const cudaError_t e = bring(event);
      if (e != cudaSuccess) { return e; }
      Parts& p = of(event);
      p.merge();
      for (const RowSum& x : p.parts) {
        if (x.mev != 0) { out->push_back(x); }
      }
      return cudaSuccess;
    }
#endif
    column_.resize(static_cast<std::size_t>(rows_));
    const cudaError_t e = read(event, column_.data(), rows_);
    if (e != cudaSuccess) { return e; }
    for (int i = 0; i < rows_; ++i) {
      if (column_[static_cast<std::size_t>(i)] != 0) { out->push_back({static_cast<std::uint64_t>(i), column_[static_cast<std::size_t>(i)]}); }
    }
    return cudaSuccess;
  }
  /// The first @p n rows, 0 where nothing was left. A deposit in a row beyond them is an error, never left out in silence.
  cudaError_t read(int event, double* out, int n) {
#ifdef G4GPU_TREE_GEOMETRY
    if (on_card_ != nullptr) {
      std::vector<RowSum> all;
      const cudaError_t e = read(event, &all);
      if (e != cudaSuccess) { return e; }
      for (int i = 0; i < n; ++i) { out[i] = 0; }
      for (const RowSum& x : all) {
        if (x.row >= static_cast<std::uint64_t>(n)) { return cudaErrorInvalidValue; }
        out[x.row] = x.mev;
      }
      return cudaSuccess;
    }
#endif
    if (n < rows_) { return cudaErrorInvalidValue; }
    for (int i = rows_; i < n; ++i) { out[i] = 0; }
    return cudaMemcpy2D(out, sizeof(double), score_ + event, sizeof(double) * stride_, sizeof(double), static_cast<std::size_t>(rows_), cudaMemcpyDeviceToHost);
  }

  /// The slot goes to another event, whose sums begin at 0.
  cudaError_t clear(int event) {
#ifdef G4GPU_TREE_GEOMETRY
    if (on_card_ != nullptr) {
      // The key on the card is the slot, not the event: parts left there would be the next event's.
      const cudaError_t e = bring(event);
      if (e == cudaSuccess) { of(event).empty(); }
      return e;
    }
#endif
    return cudaMemset2D(score_ + event, sizeof(double) * stride_, 0, sizeof(double), static_cast<std::size_t>(rows_));
  }

 private:
  double* score_ = nullptr;
  int rows_ = 0, stride_ = 0;
  std::vector<double> column_;
#ifdef G4GPU_TREE_GEOMETRY
  /// What has come of an event so far, a row more than once until merge. A list and not a map: most rows come once, and a map cost 0.2 us each.
  struct Parts {
    std::vector<RowSum> parts;
    std::size_t merge_at = 4096;
    long long seen = -1;  ///< the launch after which nothing of it was on the card
    void add(std::uint64_t row, double mev) {
      parts.push_back({row, mev});
      if (parts.size() >= merge_at) {  // an event of 10 million deposits in 30,000 rows must not keep 10 million parts
        merge();
        merge_at = std::max<std::size_t>(4096, 2 * parts.size());
      }
    }
    void empty() {  // seen stays: nothing of the slot is on the card
      std::vector<RowSum>().swap(parts);  // "parts = {}" keeps the memory: 1 MB and more a slot that once held a large event
      merge_at = 4096;
    }
    void merge() {
      std::sort(parts.begin(), parts.end(), [](const RowSum& a, const RowSum& b) { return a.row < b.row; });
      std::size_t n = 0;
      for (std::size_t i = 0; i < parts.size(); ++i) {
        if (n > 0 && parts[n - 1].row == parts[i].row) {
          parts[n - 1].mev += parts[i].mev;
        } else {
          parts[n++] = parts[i];
        }
      }
      parts.resize(n);
    }
  };
  Parts& of(int event) {
    if (parts_.size() <= static_cast<std::size_t>(event)) { parts_.resize(static_cast<std::size_t>(event) + 1); }
    return parts_[static_cast<std::size_t>(event)];
  }
  /// Of these events, or of all, nothing is on the card after it.
  cudaError_t take_out(const int* events, int n) {
    long long parts = 0;
    const cudaError_t e = table_.hand_out([this](int event, std::uint64_t row, double mev) { of(event).add(row, mev); }, &parts, events, n);
    if (e != cudaSuccess) { return e; }
    spilled_ = 0;  // the list goes whole every time
    if (events == nullptr) { all_seen_ = launches_; }
    for (int i = 0; i < n; ++i) { of(events[i]).seen = launches_; }
    return cudaSuccess;
  }
  cudaError_t bring(int event) { return all_seen_ == launches_ || of(event).seen == launches_ ? cudaSuccess : take_out(&event, 1); }

  scoring::CardTable table_;
  scoring::EventTable* on_card_ = nullptr;  ///< the view, in the card's memory: the books carry one pointer
  std::vector<Parts> parts_;
  int spilled_ = 0;
  long long launches_ = 0, all_seen_ = 0;
#endif
};

}  // namespace host
}  // namespace g4gpu
