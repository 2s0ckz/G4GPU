// P64: is every draw's place in Philox's counter its own? (src/core/rng.cuh, docs/RISK.md V1123)
//
// Philox is one to one from counter to output under one key, so two draws are the same draw exactly
// when their counters are. The counter is built from five fields - event, track key, step, purpose and
// block, and for a nucleus of the factory the tag and the lane besides - and this file holds that
// building it loses none of them.
//
//   1. EVERY FIELD COMES BACK out of the counter, on the edges of each and on a million random sets.
//      A map with an inverse cannot give one counter twice.
//   2. EACH FIELD IS NEEDED: over the grid of the edges no two sets share a counter, and with any one
//      field left out some do. Without this part 1 could be true of a grid that tests nothing.
//   3. THE WINDOW'S BASE: a track's event word is the base plus its own index, up to 2^32 - 1.
//   4. THE BLOCK'S END, in child processes: the last block draws, one draw more stops the program by name
//      with exit code 5 - a track's stream, the factory's, one that returns early, and one with its limit
//      lowered to 2^8 blocks and drawn from the first block on.
//   5. THE FACTORY'S 19 BITS hold its own trial budget, by arithmetic, and the draws a nucleus really
//      takes, counted: the whole of `nucleus_init`, which is more than any one lane.
//   6. HOW OFTEN A KEY REPEATS among 2e7 tracks: never within an event here, and across events it no
//      longer matters. The control is the key alone, which V1122 counted: 14,935 pairs.
//
// Host only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/rng.cuh"
#include "physics/hadronic/npool/nucleus_factory.cuh"

using namespace g4gpu;

namespace {

int fails = 0;
void check(bool ok, const char* what) {
  if (!ok) { ++fails; }
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
}

using Factory = npool::FactoryRng;

struct Fields {
  uint32_t event, key, step, purpose, block;
};
using Words = std::pair<std::pair<uint32_t, uint32_t>, std::pair<uint32_t, uint32_t>>;

template <typename Rng>
Words words(const Rng& r) {
  return {{r.counter_word(0), r.counter_word(1)}, {r.counter_word(2), r.counter_word(3)}};
}

/// The counter of the draw those fields name, through the engine's own `track_rng`.
struct FakeScene {
  RunKey run_key{};
  uint32_t event_base = 0;
  const uint32_t* event_number = nullptr;
};
struct FakeTrack {
  int event = 0;
  unsigned rng_key = 0, step = 0;
};
Philox<double> stream(const Fields& f) {
  // Half of the events come from the base and half from the index, as in a window.
  FakeScene s;
  FakeTrack t;
  t.event = static_cast<int>(f.event & 0xffffu);
  s.event_base = f.event - (f.event & 0xffffu);
  t.rng_key = f.key;
  t.step = f.step;
  Philox<double> r = track_rng<double>(s, t, static_cast<RngPurpose>(f.purpose));
  r.set_block(f.block);
  return r;
}

const std::vector<uint32_t> kEvents = {0u, 1u, 255u, 256u, 0xffffu, 0x10000u, 0x7fffffffu,
                                       0x80000000u, 0xfffffffeu, 0xffffffffu};
const std::vector<uint32_t> kKeys = {0u, 1u, 0xF00Du, 0x80000000u, 0xffffffffu};
const std::vector<uint32_t> kSteps = {0u, 1u, 255u, 256u, 0xffffffu, 0x1000000u, 0xffffffffu};
const std::vector<uint32_t> kPurposes = {0u, 1u, 2u, 3u, 4u, 8u, 9u, 10u, 11u};
const std::vector<uint32_t> kBlocks = {0u, 1u, 65534u, 65535u, 65536u, 0x7ffffu, 0x80000u, 0xffffffeu};

/// Counters met twice over the grid, with field @p drop (0 .. 4) left out, or none (-1).
long long twice(int drop) {
  std::vector<Words> all;
  for (uint32_t e : kEvents) for (uint32_t k : kKeys) for (uint32_t s : kSteps)
    for (uint32_t p : kPurposes) for (uint32_t b : kBlocks) {
      Fields f{e, k, s, p, b};
      if (drop == 0) { f.event = 0; }
      if (drop == 1) { f.key = 0; }
      if (drop == 2) { f.step = 0; }
      if (drop == 3) { f.purpose = 0; }
      if (drop == 4) { f.block = 0; }
      all.push_back(words(stream(f)));
    }
  std::sort(all.begin(), all.end());
  long long n = 0;
  for (std::size_t i = 1; i < all.size(); ++i) { n += all[i] == all[i - 1]; }
  return n;
}

/// The same for the factory: cascade key, step, lane, phase, tag, block, event.
long long factory_twice(int drop) {
  const uint32_t step[] = {0u, 1u, 0xffu, 0x100u, npool::kFactoryMaxStep};
  const int lane[] = {0, 1, 63, 64, 255};
  const RngPurpose phase[] = {npool::kFactoryTypes, npool::kFactoryPositions,
                              npool::kFactoryMomenta, npool::kFactoryRotation};
  const unsigned tag[] = {0u, 1u, 2u, 255u, 256u, npool::kFactoryMaxTag};
  const uint32_t block[] = {0u, 1u, 65535u, 65536u, Factory::kLastBlock - 1u};
  std::vector<Words> all;
  for (uint32_t e : {0u, 1u, 0xffffffffu}) for (uint32_t k : kKeys) for (uint32_t s : step)
    for (int l : lane) for (RngPurpose p : phase) for (unsigned t : tag) for (uint32_t b : block) {
      Factory r = npool::factory_stream(drop == 1 ? 0u : k, drop == 2 ? 0u : s, drop == 3 ? 0 : l,
                                        drop == 4 ? phase[0] : p, drop == 5 ? 0u : t, RunKey{},
                                        drop == 0 ? 0u : e);
      r.set_block(drop == 6 ? 0u : b);
      all.push_back(words(r));
    }
  std::sort(all.begin(), all.end());
  long long n = 0;
  for (std::size_t i = 1; i < all.size(); ++i) { n += all[i] == all[i - 1]; }
  return n;
}

/// A kernel in small, with a way out before its end. Only what it prints was kept.
int leave_early(int n) {
  Philox<double> r = Philox<double>::of(RunKey{}, 1u, 2u, 3u, RngPurpose::kHadron);
  r.set_block(Philox<double>::kLastBlock - 1u);
  double sum = 0;
  for (int i = 0; i < n; ++i) { sum += r.uniform(); }
  if (n > 0) {
    std::printf("DREW %d %.3f\n", n, sum);
    return 0;
  }
  return 1;
}

template <typename Rng>
int draw_at(Rng r, uint32_t block, int n) {
  r.set_block(block);
  double sum = 0;
  for (int i = 0; i < n; ++i) { sum += r.uniform(); }
  std::printf("DREW %d %.3f\n", n, sum);
  return 0;
}

/// Runs this program as `-draw <which> <blocks before the end> <n>`; its exit code and its words.
std::pair<int, std::string> child(const char* self, const char* which, int before, int n) {
  char cmd[1024];
  std::snprintf(cmd, sizeof cmd, "\"\"%s\" -draw %s %d %d 2>&1\"", self, which, before, n);
  FILE* p = _popen(cmd, "r");
  if (p == nullptr) { return {-1, ""}; }
  std::string out;
  char line[512];
  while (std::fgets(line, sizeof line, p) != nullptr) { out += line; }
  return {_pclose(p), out};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 5 && std::strcmp(argv[1], "-draw") == 0) {
    const uint32_t before = static_cast<uint32_t>(std::atoi(argv[3]));
    const int n = std::atoi(argv[4]);
    if (std::strcmp(argv[2], "early") == 0) { return leave_early(n); }
    using Low = Philox<double, 8>;
    if (std::strcmp(argv[2], "low") == 0) {
      return draw_at(Low::of(RunKey{}, 1u, 2u, 3u, RngPurpose::kHadron), 0u, n);
    }
    if (std::strcmp(argv[2], "track") == 0) {
      return draw_at(Philox<double>::of(RunKey{}, 1u, 2u, 3u, RngPurpose::kHadron),
                     Philox<double>::kLastBlock - before, n);
    }
    return draw_at(npool::factory_stream(1u, 2u, 3, npool::kFactoryPositions, 4u, RunKey{}, 5u),
                   Factory::kLastBlock - before, n);
  }
  char msg[220];
  std::setvbuf(stdout, nullptr, _IONBF, 0);

  std::printf("1. the fields come back\n");
  {
    long long bad = 0, n = 0;
    auto one = [&](const Fields& f) {
      const Philox<double> r = stream(f);
      const uint32_t c0 = r.counter_word(0);
      ++n;
      bad += !(r.counter_word(3) == f.event && r.counter_word(1) == f.key
               && r.counter_word(2) == f.step && (c0 >> 28) == f.purpose
               && (c0 & 0xfffffffu) == f.block && r.event_word() == f.event && r.blocks() == f.block);
    };
    for (uint32_t e : kEvents) for (uint32_t k : kKeys) for (uint32_t s : kSteps)
      for (uint32_t p : kPurposes) for (uint32_t b : kBlocks) { one(Fields{e, k, s, p, b}); }
    std::mt19937 g(64);
    for (int i = 0; i < 1000000; ++i) {
      one(Fields{g(), g(), g(), kPurposes[g() % kPurposes.size()], g() & 0xfffffffu});
    }
    std::snprintf(msg, sizeof msg, "a track's stream: %lld sets, %lld that do not", n, bad);
    check(bad == 0, msg);
    bad = 0;
    for (int i = 0; i < 1000000; ++i) {
      const uint32_t e = g(), k = g(), s = g() & npool::kFactoryMaxStep, b = g() & 0x7ffffu;
      const int l = static_cast<int>(g() & 0xffu);
      const unsigned t = g() & npool::kFactoryMaxTag, p = 8u + (g() & 3u);
      Factory r = npool::factory_stream(k, s, l, static_cast<RngPurpose>(p), t, RunKey{}, e);
      r.set_block(b);
      const uint32_t c0 = r.counter_word(0), c2 = r.counter_word(2);
      bad += !(r.counter_word(3) == e && r.counter_word(1) == k && (c2 >> 8) == s
               && (c2 & 0xffu) == static_cast<uint32_t>(l) && (c0 >> 28) == p
               && ((c0 >> 19) & 0x1ffu) == t && (c0 & 0x7ffffu) == b);
    }
    std::snprintf(msg, sizeof msg, "a factory lane's: 1000000 sets, %lld that do not", bad);
    check(bad == 0, msg);
  }

  std::printf("2. each field is needed\n");
  {
    const char* name[] = {"event", "track key", "step", "purpose", "block"};
    long long n = twice(-1);
    std::snprintf(msg, sizeof msg, "all five: %lld counters met twice", n);
    check(n == 0, msg);
    for (int d = 0; d < 5; ++d) {
      n = twice(d);
      std::snprintf(msg, sizeof msg, "without the %s: %lld met twice", name[d], n);
      check(n > 0, msg);
    }
    const char* fname[] = {"event", "track key", "step", "lane", "phase", "tag", "block"};
    n = factory_twice(-1);
    std::snprintf(msg, sizeof msg, "the factory, all seven: %lld met twice", n);
    check(n == 0, msg);
    for (int d = 0; d < 7; ++d) {
      n = factory_twice(d);
      std::snprintf(msg, sizeof msg, "the factory without the %s: %lld met twice", fname[d], n);
      check(n > 0, msg);
    }
  }

  std::printf("3. the window's base\n");
  {
    FakeScene s;
    FakeTrack t;
    bool ok = true;
    for (uint32_t base : {0u, 1u, 999999u, 0x7fffffffu, 0xffffff00u}) {
      for (int i : {0, 1, 254, 255}) {
        s.event_base = base;
        t.event = i;
        ok = ok && track_rng<double>(s, t, RngPurpose::kGamma).event_word()
                       == base + static_cast<uint32_t>(i);
      }
    }
    check(ok, "base + index, up to 2^32 - 1");
    s.event_base = 1000u;
    t.event = 5;
    Philox<double> a = track_rng<double>(s, t, RngPurpose::kGamma);
    s.event_base = 1001u;
    t.event = 4;
    Philox<double> b = track_rng<double>(s, t, RngPurpose::kGamma);
    check(a.uniform() == b.uniform(), "one event has one stream wherever its window starts");
    // The seats of another program: event 77 in place 3, then in place 0, where event 5 was.
    const uint32_t first[4] = {5u, 6u, 9u, 77u}, then[4] = {77u, 6u, 9u, 10u};
    const auto at = [&](const uint32_t* number, int place) {
      s.event_number = number;
      t.event = place;
      return track_rng<double>(s, t, RngPurpose::kGamma);
    };
    check(at(first, 3).event_word() == 77u && at(first, 3).uniform() == at(then, 0).uniform(),
          "and whichever place it has in the seats");
    check(at(first, 0).uniform() != at(then, 0).uniform(), "two events in one place have two");
  }

  std::printf("4. the block's end\n");
  for (const char* which : {"track", "early", "low", "factory"}) {
    const int last = std::strcmp(which, "low") == 0 ? 255 * 4 : 4;
    const auto in = child(argv[0], which, 1, last), past = child(argv[0], which, 1, last + 1);
    std::snprintf(msg, sizeof msg, "%s: %d draws up to the last block, exit %d; one more, exit %d", which,
                  last, in.first, past.first);
    check(in.first == 0 && in.second.find("DREW ") != std::string::npos
              && past.first == stop_exit_code(StopReason::kRngStream) && past.second.find("DREW") == std::string::npos
              && past.second.find("FATAL: a random stream was drawn past") != std::string::npos, msg);
  }

  std::printf("5. what a nucleus draws\n");
  {
    const double room = 4.0 * Factory::kLastBlock, p = 3.14159265358979323846 / 6.0;
    const double trials = 1000.0 * npool::kFactoryMaxA;
    const double mean = trials * (3.0 / p + 1.0), sd = std::sqrt(trials * 9.0 * (1.0 - p)) / p;
    std::snprintf(msg, sizeof msg, "the trial budget at A = %d takes %.0f +- %.0f draws of %.0f",
                  npool::kFactoryMaxA, mean, sd, room);
    check(mean + 20.0 * sd < room, msg);
    std::vector<bic::Nucleon> nucleons(256);
    std::vector<deex::Vec3d> mom(256);
    std::vector<double> fp(256);
    std::vector<bic::NucleusSortEntry> ts(256);
    std::vector<double> flat(bic::kFlatBlock);
    const struct { const char* name; int a, z; } kinds[] = {
        {"C12", 12, 6}, {"Fe56", 56, 26}, {"Xe132", 132, 54}, {"W184", 184, 74},
        {"Au197", 197, 79}, {"Pb208", 208, 82}, {"U238", 238, 92}};
    uint32_t most = 0;
    for (const auto& k : kinds) {
      uint32_t big = 0;
      double sum = 0;
      const int n = 1000;
      int refused = 0;
      for (int i = 0; i < n; ++i) {
        bic::Nucleus3D nuc;
        nuc.nucleons = nucleons.data();
        nuc.capacity = 256;
        bic::Nucleus3DScratch sc;
        sc.momentum = mom.data();
        sc.fermi_p = fp.data();
        sc.test_sums = ts.data();
        sc.flat_block = flat.data();
        sc.capacity = 256;
        Philox<double> r(static_cast<uint32_t>(k.a), static_cast<uint32_t>(i), 0x19u);
        const bic::NucleusReport rep = bic::nucleus_init(nuc, sc, k.a, k.z, r);
        refused += rep.placement_failed || rep.cluster_placement_failed;
        big = std::max(big, r.blocks());
        sum += r.blocks();
      }
      most = std::max(most, big);
      std::printf("       %-6s %d nuclei: %.0f draws on average, at most %u, %d refused\n", k.name, n,
                  4.0 * sum / n, 4u * big, refused);
    }
    std::snprintf(msg, sizeof msg, "the most a whole nucleus drew is %.2f%% of one lane's room",
                  100.0 * most / Factory::kLastBlock);
    check(most > 100u && most < Factory::kLastBlock / 4u, msg);
  }

  std::printf("6. tracks that share a stream\n");
  {
    std::vector<uint64_t> id;
    std::vector<uint32_t> key;
    const uint32_t np = 4000000u;
    id.reserve(np * 5u);
    key.reserve(np * 5u);
    for (uint32_t i = 0; i < np; ++i) {
      const uint32_t p = primary_rng_key(i);
      for (int c = -1; c < 4; ++c) {
        const uint32_t k = c < 0 ? p : child_rng_key(p, 1u + static_cast<uint32_t>(c),
                                                     static_cast<uint32_t>(c));
        id.push_back((static_cast<uint64_t>(i) << 32) | k);
        key.push_back(k);
      }
    }
    std::sort(id.begin(), id.end());
    std::sort(key.begin(), key.end());
    long long same = 0, old = 0;
    for (std::size_t i = 1; i < id.size(); ++i) {
      same += id[i] == id[i - 1];
      old += key[i] == key[i - 1];
    }
    std::snprintf(msg, sizeof msg, "%zu tracks: %lld share one; by the key alone %lld", id.size(),
                  same, old);
    check(same == 0 && old > 10000, msg);
  }

  std::printf("%s\n", fails == 0 ? "test_rng_layout: OK" : "test_rng_layout: FAILED");
  return fails == 0 ? 0 : 1;
}
