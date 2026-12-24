// EventClosing on the card (host/seat_closing.cuh): the sums of many ended events at once against each event's own, bit for bit, every
// other event untouched, in batches larger than its memory too. With `time` as argument: what an event costs both ways.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "host/seat_closing.cuh"

using g4gpu::TrackSlab;
using g4gpu::host::EventClosing;

namespace {
int g_fails = 0;
void Check(bool ok, const std::string& what) {
  std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
  g_fails += ok ? 0 : 1;
}

struct Card {
  int rows, stride;
  double* score = nullptr;
  double* carried = nullptr;
  char* arena = nullptr;
  TrackSlab slab;
  std::vector<double> had, had_carried;
  Card(int r, int s) : rows(r), stride(s), had(static_cast<std::size_t>(r) * s), had_carried(static_cast<std::size_t>(s)) {
    std::mt19937_64 g(static_cast<unsigned>(r));
    for (double& x : had) { x = static_cast<double>(g()) * 1e-19; }
    for (double& x : had_carried) { x = static_cast<double>(g()) * 1e-19; }
    slab.capacity = 8 * (sizeof(double) + sizeof(int)) * (EventClosing::kWords + r + 1);
    G4GPU_CUDA_CHECK(cudaMalloc(&score, sizeof(double) * had.size()));
    G4GPU_CUDA_CHECK(cudaMalloc(&carried, sizeof(double) * had_carried.size()));
    G4GPU_CUDA_CHECK(cudaMalloc(&arena, slab.capacity));
    slab.base = arena;
    fill();
  }
  void fill() {
    G4GPU_CUDA_CHECK(cudaMemcpy(score, had.data(), sizeof(double) * had.size(), cudaMemcpyHostToDevice));
    G4GPU_CUDA_CHECK(cudaMemcpy(carried, had_carried.data(), sizeof(double) * had_carried.size(), cudaMemcpyHostToDevice));
  }
  ~Card() {
    cudaFree(score);
    cudaFree(carried);
    cudaFree(arena);
  }
};

void Digits(int rows, int stride, int n, bool neutrinos) {
  Card c(rows, stride);
  EventClosing closing;
  closing.carve(&c.slab, rows);
  std::vector<int> slot(static_cast<std::size_t>(stride));
  for (int i = 0; i < stride; ++i) { slot[static_cast<std::size_t>(i)] = i; }
  std::shuffle(slot.begin(), slot.end(), std::mt19937(5));
  const std::size_t w = static_cast<std::size_t>(rows) + 1;
  std::vector<double> out(w * static_cast<std::size_t>(n), -1.0);
  closing.take(slot.data(), n, c.score, stride, neutrinos ? c.carried : nullptr, out.data());
  std::vector<double> now(c.had.size()), now_carried(c.had_carried.size());
  G4GPU_CUDA_CHECK(cudaMemcpy(now.data(), c.score, sizeof(double) * now.size(), cudaMemcpyDeviceToHost));
  G4GPU_CUDA_CHECK(cudaMemcpy(now_carried.data(), c.carried, sizeof(double) * now_carried.size(), cudaMemcpyDeviceToHost));
  long long wrong = 0, left = 0;
  for (int i = 0; i < stride; ++i) {
    const std::size_t e = static_cast<std::size_t>(slot[static_cast<std::size_t>(i)]);
    for (std::size_t r = 0; r < w; ++r) {
      const bool last = r + 1 == w;
      const double had = last ? c.had_carried[e] : c.had[r * static_cast<std::size_t>(stride) + e];
      const double is = last ? now_carried[e] : now[r * static_cast<std::size_t>(stride) + e];
      const bool taken = i < n && !(last && !neutrinos);
      if (i < n) { wrong += out[static_cast<std::size_t>(i) * w + r] == (last && !neutrinos ? 0.0 : had) ? 0 : 1; }
      left += is == (taken ? 0.0 : had) ? 0 : 1;
    }
  }
  const long long per = std::max<long long>(1, EventClosing::kWords / static_cast<long long>(w)), batches = (n + per - 1) / per;
  Check(wrong == 0 && left == 0, std::to_string(rows) + " rows, " + std::to_string(n) + " of " + std::to_string(stride) + " events"
        + (neutrinos ? "" : ", no neutrinos") + ": " + std::to_string(wrong) + " wrong, " + std::to_string(left) + " not as they should be left");
  Check(closing.calls == 3 * batches, "  " + std::to_string(closing.calls) + " calls to the driver");
}

/// Both ways, microseconds an event. One at a time is what SeatTable did until V1009.
void Time(int rows, int n) {
  Card c(rows, n);
  EventClosing closing;
  closing.carve(&c.slab, rows);
  std::vector<int> slot(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) { slot[static_cast<std::size_t>(i)] = i; }
  std::vector<double> out((static_cast<std::size_t>(rows) + 1) * static_cast<std::size_t>(n));
  const auto now = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  double at_once = 1e300, one_by_one = 1e300;
  for (int turn = 0; turn < 5; ++turn) {
    c.fill();
    G4GPU_CUDA_CHECK(cudaDeviceSynchronize());
    double t = now();
    closing.take(slot.data(), n, c.score, n, c.carried, out.data());
    G4GPU_CUDA_CHECK(cudaDeviceSynchronize());
    at_once = std::min(at_once, now() - t);
    const int some = std::min(n, 500);
    t = now();
    for (int e = 0; e < some; ++e) {
      double x = 0;
      G4GPU_CUDA_CHECK(cudaMemcpy2D(out.data(), sizeof(double), c.score + e, sizeof(double) * n, sizeof(double), static_cast<std::size_t>(rows),
                                    cudaMemcpyDeviceToHost));
      G4GPU_CUDA_CHECK(cudaMemcpy(&x, c.carried + e, sizeof(double), cudaMemcpyDeviceToHost));
      G4GPU_CUDA_CHECK(cudaMemset2D(c.score + e, sizeof(double) * n, 0, sizeof(double), static_cast<std::size_t>(rows)));
      G4GPU_CUDA_CHECK(cudaMemset(c.carried + e, 0, sizeof(double)));
    }
    G4GPU_CUDA_CHECK(cudaDeviceSynchronize());
    one_by_one = std::min(one_by_one, (now() - t) / some);
  }
  std::printf("%5d rows, %6d events: at once %9.1f us, %8.3f an event; one by one %8.2f an event\n", rows, n, at_once, at_once / n, one_by_one);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "time") {
    for (int rows : {1, 40, 1000}) {
      for (int n : {1, 10, 100, 1000, 10000}) { Time(rows, n); }
    }
    return 0;
  }
  Digits(1, 5000, 1, true);
  Digits(1, 5000, 5000, true);
  Digits(1, 200000, 150000, true);  // three batches
  Digits(40, 7001, 6000, true);
  Digits(40, 300, 77, false);
  Digits(1000, 400, 390, true);
  Digits(200000, 3, 2, true);       // an event wider than the memory's usual size
  std::printf("test_seat_closing: %s\n", g_fails == 0 ? "OK" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
