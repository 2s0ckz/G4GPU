// P64: do two seeds give two independent runs?
//
// They did not (docs/RISK.md V363): the seed was XORed into the primary's track key, so two seeds
// that differed only in low bits ran the same set of showers in another order - 1 and 2 share every
// one of a million. The seed is Philox's own key now (src/core/rng.cuh, V1122).
//
//   1. THE RECORDED STREAMS - the host tests' and tapes', the raw constructor's at the default seed -
//      are what they were, word for word. The engine's own moved with V1123.
//   2. NO SHARED EVENT. For 100 pairs of seeds - small, consecutive, differing in one high bit,
//      random, and in the second number of /random/setSeeds only - the first 128 bits every one of a
//      million events draws, compared as sets. The same count is made with the old key as a
//      control: it must find what V363 found, or this test could not see the fault.
//   3. ONE PROCESS PAST 2^32 PRIMARIES does not start over.
//   4. A STREAM MADE FROM A STREAM - a cascade's nuclei from the factory - inherits the run key and
//      the event.
//   5. EVERY GENERATOR made from a track in src/ takes the run key and the event: read from the sources, because a
//      site without it draws the default seed's numbers under every seed and no dose shows it.
//   6. HOW MANY TRACKS OF ONE RUN SHARE A TRACK KEY, counted on `child_rng_key` against N^2 / 2^33:
//      what V1123's event word is for (tests/test_rng_layout.cu counts with it).
//
// Host only. That the engine itself is given the key is tests/test_seed_spread's to show, on the
// card.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/rng.cuh"

using namespace g4gpu;

namespace {

int fails = 0;
void check(bool ok, const char* what) {
  if (!ok) { ++fails; }
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
}

struct Id {
  uint64_t a, b;
  bool operator<(const Id& o) const { return a < o.a || (a == o.a && b < o.b); }
  bool operator==(const Id& o) const { return a == o.a && b == o.b; }
};

/// The first block of a primary's first step: what tells one event's stream from another's.
Id stream_id(uint32_t track_key, RunKey run, uint32_t event = 0u) {
  Philox<double> r = Philox<double>::of(run, event, track_key, 0u, RngPurpose::kGamma);
  uint64_t w[4];
  for (auto& x : w) { x = static_cast<uint64_t>(r.uniform() * 4294967296.0); }
  return Id{(w[0] << 32) | w[1], (w[2] << 32) | w[3]};
}

std::vector<Id> events(uint64_t seed, int n, bool old_scheme) {
  std::vector<Id> v(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const uint32_t e = static_cast<uint32_t>(i);
    v[static_cast<std::size_t>(i)] =
        old_scheme ? stream_id(static_cast<uint32_t>(seed) ^ e, RunKey{})
                   : stream_id(primary_rng_key(e), run_key_of(seed), e);
  }
  std::sort(v.begin(), v.end());
  return v;
}

long long shared(const std::vector<Id>& a, const std::vector<Id>& b) {
  long long n = 0;
  std::size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i] == b[j]) { ++n; ++i; ++j; }
    else if (a[i] < b[j]) { ++i; }
    else { ++j; }
  }
  return n;
}

std::string slurp(const std::string& p) {
  std::ifstream in(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argc, char** argv) {
  const int n = 1000000;

  std::printf("1. the default seed\n");
  {
    const RunKey k = run_key_of(kDefaultRunSeed);
    check(k.k0 == 0xA341316Cu && k.k1 == 0xC8013EA4u, "its run key is the recorded one");
    check(primary_rng_key(0u) == 0xF00Du && primary_rng_key(12345u) == (0xF00Du ^ 12345u),
          "its primaries' keys are the recorded ones");
    // Event 7, step 3, the interaction purpose, as main 3d85f1b draws them.
    Philox<double> a(primary_rng_key(7u), 3u, 0x1E7Au, k);
    Philox<double> b(0xF00Du ^ 7u, 3u, 0x1E7Au);
    bool same = true;
    for (int i = 0; i < 1000; ++i) { same = same && a.uniform() == b.uniform(); }
    check(same, "a thousand draws of one of its interactions");
    // Random123's own answer for philox4x32-10 on a zero counter and zero key.
    RunKey zero;
    zero.k0 = 0u;
    zero.k1 = 0u;
    Philox<double> r(0u, 0u, 0u, zero);
    const uint32_t kat[4] = {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u};
    bool ok = true;
    for (uint32_t w : kat) { ok = ok && static_cast<uint32_t>(r.uniform() * 4294967296.0) == w; }
    check(ok, "the generator is Philox4x32-10 (Random123's known answer)");
  }

  std::printf("2. events shared by two seeds, %d events each\n", n);
  {
    std::vector<std::pair<uint64_t, uint64_t>> pairs;
    for (uint64_t s = 1; s <= 5; ++s) { pairs.push_back({kDefaultRunSeed, s}); }
    for (uint64_t s = 1; s <= 25; ++s) { pairs.push_back({s, s + 1}); }
    for (int b = 0; b < 32; b += 2) { pairs.push_back({12345u, 12345u ^ (1ull << b)}); }
    for (uint64_t s = 1; s <= 14; ++s) { pairs.push_back({1u | (s << 32), 1u | ((s + 1) << 32)}); }
    std::mt19937_64 g(64);
    while (pairs.size() < 100) {
      const uint64_t a = static_cast<uint32_t>(g()), b = static_cast<uint32_t>(g());
      pairs.push_back({a, b});
    }
    long long total = 0;
    for (const auto& p : pairs) {
      total += shared(events(p.first, n, false), events(p.second, n, false));
    }
    char msg[160];
    std::snprintf(msg, sizeof msg, "%zu pairs: %lld shared events (chance: 0)", pairs.size(), total);
    check(total == 0, msg);
    const long long c12 = shared(events(1, n, true), events(2, n, true));
    const long long cdef = shared(events(kDefaultRunSeed, n, true), events(12345u, n, true));
    std::snprintf(msg, sizeof msg,
                  "control, the old key: 1 and 2 share %.1f%%, 61453 and 12345 %.1f%%",
                  100.0 * c12 / n, 100.0 * cdef / n);
    check(c12 == n && cdef > n * 9 / 10, msg);
  }

  std::printf("3. one process past 2^32 primaries\n");
  {
    const uint64_t wrap = 0x100000000ull;
    bool differ = true;
    for (uint64_t i = 0; i < 1000; ++i) {
      const Id a = stream_id(primary_rng_key(static_cast<uint32_t>(i)), run_key_of(1, i),
                             static_cast<uint32_t>(i));
      const uint64_t late = wrap + i;
      const Id b = stream_id(primary_rng_key(static_cast<uint32_t>(late)), run_key_of(1, late),
                             static_cast<uint32_t>(late));
      differ = differ && !(a == b);
    }
    check(differ, "position 2^32 + i is not position i again");
  }

  std::printf("4. a stream made from a stream\n");
  {
    Philox<double> r = Philox<double>::of(run_key_of(77, 0), 9u, 1u, 2u, RngPurpose::kInteraction);
    r.uniform();
    const RunKey k = r.run_key(), w = run_key_of(77, 0);
    check(k.k0 == w.k0 && k.k1 == w.k1 && r.event_word() == 9u,
          "a cascade's generator hands its run key and its event on");
  }

  std::printf("5. every generator made from a track\n");
  {
    const std::string root = (argc > 1) ? argv[1] : "src";
    const char* files[] = {"/host/transport_run_impl.cuh", "/host/transport_run_int_impl.cuh",
                           "/host/flat_drain_kernels.cuh", "/host/transport_run_engine.cuh",
                           "/host/flat_drain.cuh"};
    // A generator made from a track is `track_rng(scene, p, purpose)`, which takes the run key and
    // the event itself (V1123); one built by hand from a track's key is what this looks for.
    int sites = 0, without = 0, ends = 0, kept = 0;
    for (const char* f : files) {
      const std::string t = slurp(root + f);
      if (t.empty()) { check(false, f); continue; }
      for (std::size_t line = 0, e; line < t.size(); line = e + 1) {
        e = t.find('\n', line);
        if (e == std::string::npos) { e = t.size(); }
        std::string s = t.substr(line, e - line);
        s = s.substr(0, s.find("//"));
        sites += s.find("track_rng<") != std::string::npos;
        ends += s.find("RngEnd<Philox<") != std::string::npos;
        kept += s.find("c.rng.ran_past(RngPurpose::kInteraction)) { rng_stream_ended(); }") != std::string::npos;
        const std::size_t ph = s.find("Philox<");
        if (ph != std::string::npos && s.find("rng_key", ph) != std::string::npos) {
          ++without;
          std::printf("       %s: %s\n", f, s.c_str());
        }
      }
    }
    // The factory's own four, and the three requests that give it the cascade's generator.
    auto count = [&](const char* f, const char* what) {
      const std::string t = slurp(root + f);
      int c = 0;
      for (std::size_t i = t.find(what); i != std::string::npos; i = t.find(what, i + 1)) { ++c; }
      return c;
    };
    const char* nf = "/physics/hadronic/npool/nucleus_factory.cuh";
    const int streams = count(nf, " factory_stream(key_lo,"),
              keyed = count(nf, ", tag, job.run, job.event);");
    const int asked = count("/physics/hadronic/bic/flat/cascade_flat.cuh", "tag, c.rng)")
                      + count("/physics/hadronic/bic/flat/ion_flat.cuh", "2 * t, c.rng)")
                      + count("/physics/hadronic/bic/flat/ion_flat.cuh", "2 * t + 1, c.rng)");
    const int passed_on = count("/physics/hadronic/bic/flat/cascade_flat.cuh", "r.run = rng.run_key();")
                          * count("/physics/hadronic/bic/flat/cascade_flat.cuh",
                                  "r.event = rng.event_word();");
    char msg[160];
    std::snprintf(msg, sizeof msg, "%d generators from a track, %d built by hand", sites, without);
    check(sites == 8 && without == 0, msg);
    // Seven end in their kernel and have the guard; the flat claim's lives on in its record, which leaves
    // with a result through two places.
    std::snprintf(msg, sizeof msg, "their ends: %d guards, %d checks where a flat record leaves", ends, kept);
    check(ends == 7 && kept == 2, msg);
    std::snprintf(msg, sizeof msg, "the nucleus factory: %d streams, %d keyed, %d requests keyed",
                  streams, keyed, asked);
    check(streams == 4 && keyed == 4 && asked == 3 && passed_on == 1, msg);
  }

  std::printf("6. tracks of one run that share a key\n");
  {
    // 4 million primaries and their first four children: 2e7 keys, sorted.
    std::vector<uint32_t> k;
    const uint32_t np = 4000000u;
    k.reserve(np * 5u);
    for (uint32_t i = 0; i < np; ++i) {
      const uint32_t p = primary_rng_key(i);
      k.push_back(p);
      for (uint32_t c = 0; c < 4; ++c) { k.push_back(child_rng_key(p, 1u + c, c)); }
    }
    std::sort(k.begin(), k.end());
    long long pairs = 0;
    for (std::size_t i = 0, j; i < k.size(); i = j) {
      for (j = i; j < k.size() && k[j] == k[i]; ++j) {}
      const long long m = static_cast<long long>(j - i);
      pairs += m * (m - 1) / 2;
    }
    const double N = static_cast<double>(k.size());
    const double want = N * N / 2.0 / 4294967296.0;
    char msg[200];
    std::snprintf(msg, sizeof msg,
                  "%.0f keys: %lld pairs share one, %.0f if the keys were random", N, pairs, want);
    // Fewer than chance by construction: primaries' keys are distinct, and so are those of all
    // children made at one (step, index), mix32 being one to one. More would be a fault.
    check(pairs < want + 4.0 * std::sqrt(want), msg);
  }

  std::printf("%s\n", fails == 0 ? "test_seeds: OK" : "test_seeds: FAILED");
  return fails == 0 ? 0 : 1;
}
