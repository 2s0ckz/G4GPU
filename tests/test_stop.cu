// A kernel that must not go on ends the run by name (core/stop.cuh, docs/RISK.md V1123).
//
// Each case is this program again, as a child, because a trap ends all use of the card in its process. The
// word is written by one thread of 100,000 and by all of them at once: written in several steps instead of
// one store it came back torn from the second.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "core/rng.cuh"
#include "host/transport_run.cuh"
#include "physics/em/em_element_selector.cuh"
#include "physics/em/wentzel_msc.cuh"
using namespace g4gpu;

namespace {
constexpr uint32_t kEvent = 4000000123u, kKey = 0x12abcdefu;

__global__ void draw(int n, bool all, double* out) {
  const int me = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  auto r = Philox<double>::of(RunKey{}, kEvent, kKey, 3u, RngPurpose::kNeutral);
  r.set_block(Philox<double>::kLastBlock - 1u);  // one block of four draws is left
  double s = 0;
  for (int i = 0; i < (all || me == 77 ? n : 4); ++i) { s += r.uniform(); }
  if (me == 0) { *out = s; }
}
__global__ void ask(int what, double* out) {
  if (what == 1) { em::element_selector_missing(); }
  if (what == 2) { em::wentzel_table_missing(); }
  if (what == 3) { __trap(); }
  if (threadIdx.x == 0 && blockIdx.x == 0) { *out = 1; }
}

int run_child(const char* which) {
  double* d = nullptr;
  G4GPU_CUDA_CHECK(arm_stop_word());
  G4GPU_CUDA_CHECK(cudaMalloc(&d, sizeof *d));
  if (std::strcmp(which, "last") == 0) { draw<<<782, 128>>>(4, true, d); }
  if (std::strcmp(which, "one") == 0) { draw<<<782, 128>>>(5, false, d); }
  if (std::strcmp(which, "all") == 0) { draw<<<782, 128>>>(5, true, d); }
  if (std::strcmp(which, "selector") == 0) { ask<<<782, 128>>>(1, d); }
  if (std::strcmp(which, "table") == 0) { ask<<<782, 128>>>(2, d); }
  if (std::strcmp(which, "nameless") == 0) { ask<<<782, 128>>>(3, d); }
  G4GPU_CUDA_CHECK(cudaDeviceSynchronize());
  std::printf("WENT ON\n");
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2) { return run_child(argv[1]); }
  const struct { const char* name; int code; const char* text; } cases[] = {
      {"last", 0, "WENT ON"},
      {"one", 5, "Event 4000000123 of the run's stream, purpose 3, track key ending in 0xabcdef"},
      {"all", 5, "Event 4000000123 of the run's stream, purpose 3, track key ending in 0xabcdef"},
      {"selector", 3, "no element selector"},
      {"table", 3, "no mean free path table"},
      {"nameless", 1, "the card stopped without a reason (719)"}};
  int bad = 0;
  for (const auto& c : cases) {
    std::string text;
    std::FILE* p = _popen((std::string("\"") + argv[0] + "\" " + c.name + " 2>&1").c_str(), "r");
    if (p == nullptr) { std::printf("cannot start %s\n", argv[0]); return 1; }
    char line[512];
    while (std::fgets(line, sizeof line, p) != nullptr) { text += line; }
    const int rc = _pclose(p);
    const bool went = text.find("WENT ON") != std::string::npos;
    const bool ok = rc == c.code && text.find(c.text) != std::string::npos && went == (c.code == 0);
    std::printf("  %s  %-9s exit %d%s\n", ok ? "ok  " : "FAIL", c.name, rc, went ? ", went on" : "");
    if (!ok) { std::printf("%s\n", text.c_str()); ++bad; }
  }
  std::printf("test_stop: %s\n", bad == 0 ? "OK" : "FAILED");
  return bad == 0 ? 0 : 1;
}
