// The sums of events that have ended, taken from the card and set back to 0 there: ALL OF A BEAT AT ONCE. Each call to a driver costs the
// same whatever it carries, and four of them for every event were what limited a run of small events (docs/RISK.md V1009). Here it is
// three calls for as many events as `kWords` numbers hold.
#pragma once
#include <algorithm>
#include <cstddef>

#include "core/track_buffer.cuh"
#include "host/transport_run.cuh"

namespace g4gpu::host {

/// `rows` scorers and what the neutrinos carried away of each of `n` events, packed; and their places back to 0, which nothing adds to any
/// more. `carried` may be null.
template <typename Row = double>
__global__ void seat_end_events(const int* slot, int n, Row* score, int rows, int stride, Row* carried, Row* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * (rows + 1)) { return; }
  const int e = slot[i / (rows + 1)], r = i % (rows + 1);
  Row* const at = (r < rows) ? score + static_cast<std::size_t>(r) * stride + e : (carried != nullptr) ? carried + e : nullptr;
  out[i] = (at != nullptr) ? *at : 0;
  if (at != nullptr) { *at = 0; }
}

class EventClosing {
 public:
  static constexpr int kWords = 131072;  ///< numbers one copy brings, 1 MB
  EventClosing() = default;
  EventClosing(const EventClosing&) = delete;
  EventClosing& operator=(const EventClosing&) = delete;
  ~EventClosing() {
    if (h_out_ != nullptr) { cudaFreeHost(h_out_); }
  }
  /// The card's part comes out of the caller's arena; the host's is page-locked, or the driver copies it through memory of its own.
  void carve(TrackSlab* slab, int rows) {
    rows_ = rows;
    const std::size_t words = static_cast<std::size_t>(std::max(kWords, rows + 1));
    d_out_ = static_cast<double*>(slab->take(sizeof(double) * words));
    d_slot_ = static_cast<int*>(slab->take(sizeof(int) * kWords));
    if (!slab->overflowed) {
      G4GPU_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_out_), sizeof(double) * words, cudaHostAllocDefault));
    }
  }
  /// `rows + 1` numbers for each of the `n` events into `out`.
  void take(const int* event, int n, double* score, int stride, double* carried, double* out) {
    const int w = rows_ + 1, most = std::max(1, kWords / w);
    for (int at = 0; at < n; at += most) {
      const int m = std::min(most, n - at), words = m * w;
      G4GPU_CUDA_CHECK(cudaMemcpy(d_slot_, event + at, sizeof(int) * static_cast<std::size_t>(m), cudaMemcpyHostToDevice));
      seat_end_events<double><<<(words + 255) / 256, 256>>>(d_slot_, m, score, rows_, stride, carried, d_out_);
      G4GPU_CUDA_CHECK(cudaGetLastError());
      G4GPU_CUDA_CHECK(cudaMemcpy(h_out_, d_out_, sizeof(double) * static_cast<std::size_t>(words), cudaMemcpyDeviceToHost));
      std::copy_n(h_out_, words, out + static_cast<std::size_t>(at) * static_cast<std::size_t>(w));
      calls += 3;
    }
    events += n;
    ++beats;
  }
  long long events = 0, beats = 0, calls = 0;

 private:
  int rows_ = 0;
  int* d_slot_ = nullptr;
  double* d_out_ = nullptr;
  double* h_out_ = nullptr;
};

}  // namespace g4gpu::host
