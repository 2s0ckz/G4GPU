// A kernel that must not go on ends the run by name (core/stop.cuh, docs/RISK.md V1123).
//
// Each case is this program again, as a child, because a trap ends all use of the card in its process. The
// word is written by one thread of 100,000 and by all of them at once: written in several steps instead of
// one store it came back torn from the second.
//
// After a fault the program ends without the runtime's clean-up, in which the driver was seen to spin (V943): the
// child's own static object says whether a clean-up ran. After an error the card survives there is one.
//
// With a handler, as a host program sets one (core/fatal.hh), nothing ends the program from inside: the handler gets the reason and
// `Fatal` arrives here, with the word whether the card is dead. The child then does what such a program must: `_Exit` if so.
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
bool g_child = false;
struct CleanUp { ~CleanUp() { if (g_child) { std::printf("CLEANED UP\n"); } } } g_clean_up;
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
  if (what == 4) { *reinterpret_cast<double*>(0x1000) = 1; }
  if (threadIdx.x == 0 && blockIdx.x == 0) { *out = 1; }
}

int run_child(const char* which);
int run_hosted(const char* which) {
  seats::fatal_handler() = [](const char* why) { std::printf("HANDLER: %s\n", why); };
  try {
    return run_child(which);
  } catch (const seats::Fatal& f) {
    std::printf("CAUGHT, card %s: %s\n", f.card_dead ? "dead" : "alive", f.what());
    std::fflush(stdout);
    if (f.card_dead) { std::_Exit(7); }
    return 7;
  }
}

int run_child(const char* which) {
  g_child = true;
  if (std::strncmp(which, "host-", 5) == 0) { return run_hosted(which + 5); }
  double* d = nullptr;
  if (std::strcmp(which, "memory") == 0) { G4GPU_CUDA_CHECK(cudaMalloc(&d, size_t(1) << 46)); }
  G4GPU_CUDA_CHECK(arm_stop_word());
  G4GPU_CUDA_CHECK(cudaMalloc(&d, sizeof *d));
  if (std::strcmp(which, "last") == 0) { draw<<<782, 128>>>(4, true, d); }
  if (std::strcmp(which, "one") == 0) { draw<<<782, 128>>>(5, false, d); }
  if (std::strcmp(which, "all") == 0) { draw<<<782, 128>>>(5, true, d); }
  if (std::strcmp(which, "selector") == 0) { ask<<<782, 128>>>(1, d); }
  if (std::strcmp(which, "table") == 0) { ask<<<782, 128>>>(2, d); }
  if (std::strcmp(which, "nameless") == 0) { ask<<<782, 128>>>(3, d); }
  if (std::strcmp(which, "address") == 0) { ask<<<782, 128>>>(4, d); }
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
      {"nameless", 1, "the card stopped without a reason (719)"},
      {"address", 1, "CUDA error an illegal memory access"},
      {"memory", 1, "CUDA error out of memory"},
      {"host-last", 0, "WENT ON"},
      {"host-one", 7, "CAUGHT, card dead: a random stream was drawn past its last block"},
      {"host-address", 7, "CAUGHT, card dead: CUDA error an illegal memory access"},
      {"host-memory", 7, "CAUGHT, card alive: CUDA error out of memory"}};
  int bad = 0;
  for (const auto& c : cases) {
    std::string text;
    std::FILE* p = _popen((std::string("\"") + argv[0] + "\" " + c.name + " 2>&1").c_str(), "r");
    if (p == nullptr) { std::printf("cannot start %s\n", argv[0]); return 1; }
    char line[512];
    while (std::fgets(line, sizeof line, p) != nullptr) { text += line; }
    const int rc = _pclose(p);
    const bool went = text.find("WENT ON") != std::string::npos;
    const bool cleaned = text.find("CLEANED UP") != std::string::npos;
    const bool alive = c.code == 0 || std::strstr(c.name, "memory") != nullptr;
    const bool ok = rc == c.code && text.find(c.text) != std::string::npos && went == (c.code == 0) && cleaned == alive;
    std::printf("  %s  %-12s exit %d%s%s\n", ok ? "ok  " : "FAIL", c.name, rc, went ? ", went on" : "", cleaned ? ", cleaned up" : "");
    if (!ok) { std::printf("%s\n", text.c_str()); ++bad; }
  }
  std::printf("test_stop: %s\n", bad == 0 ? "OK" : "FAILED");
  return bad == 0 ? 0 : 1;
}
