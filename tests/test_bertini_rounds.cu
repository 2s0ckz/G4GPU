// Bertini's rounds (docs/RISK.md V1182, V1183). Host only.
//
//  1. `kaon_cannot_react`: below its limit no cascade of a K+ or K0 succeeds. Played in spite of the shortcut, 2,000 cascades a call, at 0.9 and
//     0.999 of the limit; the call must end as Geant4's does, the kaon alive with its energy and nothing else. By name on the nuclei of
//     common materials, with `-all` on every natural isotope (some minutes). 100 keV above the limit they react, so the limit is no idle one.
//  2. Every round with a stream of its own: one thread after another round, and the search by 1, 7 and 640 threads with 1, 8 and 100
//     first rounds, give the same final state to the last bit.
//  3. That the streams change nothing else: calls that end in round 0 are those of the serial generator, digit for digit, and the
//     distributions of the others agree with those of a generator that runs on, as Geant4's does.
//  4. The same against 20,000 calls of each of Geant4 itself.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "data/isotope_abundance.hh"
#include "data/level_data.cuh"
#include "host/g4data.cuh"
#include "physics/hadronic/bertini/cascade_interface.cuh"

using namespace g4gpu;
namespace bert = g4gpu::physics::hadronic::bert;
namespace hadr = g4gpu::physics::hadronic;

namespace {

int fails = 0;
void check(bool ok, const char* what, double v) {
  if (!ok) { ++fails; }
  std::printf("  %-6s %s: %.6g\n", ok ? "ok" : "FAIL", what, v);
}

struct Work {
  bert::NucleiModel model;
  bert::BertiniWorkspace ws;
  bert::CollisionOutput global, out, dex, tmp;
  bert::ColliderOutput epo;
  deex::Fragment evap[4096], results[1024], step[512];
  deex::DeexProduct deex_out[1024], preco_out[1024];
  hadr::HadFinalState<double, 856> fs;
  preco::PrecoWorkspace preco() {
    preco::PrecoWorkspace w;
    w.deex = deex::DeexWorkspace{evap, 4096, results, 1024, step, 512, deex_out, 1024};
    w.products = preco_out;
    w.products_capacity = 1024;
    return w;
  }
};

/// A Philox that is not one to `round_stream`: it runs on from round to round, as Geant4's generator does.
struct RunningOn {
  Philox<double> r;
  double uniform() { return r.uniform(); }
};

data::LevelTable lt;
deex::FermiPool pool;

hadr::HadProjectile<double> beam(int pdg, double ekin) {
  const int type = pdg == 130 || pdg == 310 ? int(bert::kKaonZero) : bert::inucl_type_from_pdg(pdg);
  hadr::HadProjectile<double> p;
  p.pdg = pdg;
  p.baryon_number = bert::inucl_names_baryon(type);
  p.charge = static_cast<int>(bert::inucl_type_row(type).charge);
  p.mass = bert::inucl_particle_mass(type) * 1000.0;
  p.kin_energy = ekin;
  return p;
}

template <typename Rng>
bert::ApplyResult play(Work& w, int pdg, double ekin, int z, int a, Rng& rng, bert::RoundWindow* win, bool skip) {
  hadr::HadNucleus t;
  t.z = z;
  t.a = a;
  t.l = 0;
  bert::InterfaceLimits lim = bert::default_interface_limits();
  lim.skip_closed_kaons = skip;
  return bert::apply_yourself(beam(pdg, ekin), t, w.fs, bert::DeexciteChoice::kCascade, bert::default_cascade_params(), lim, w.model, w.global, w.out, w.dex,
                              w.tmp, w.epo, w.ws, lt, pool, w.preco(), 0, rng, win);
}

bool closed(int pdg, double ekin, int z, int a) {
  const auto p = beam(pdg, ekin);
  bert::CascadeSetup lab;
  lab.bullet_type = bert::inucl_type_from_pdg(pdg);
  lab.bullet = bert::inucl_store_momentum(deex::LorentzVector(deex::Vec3d{0, 0, p.momentum() * 0.001}, p.total_energy() * 0.001), lab.bullet_type);
  lab.bullet_a = lab.bullet_z = 0;
  lab.target_a = a;
  lab.target_z = z;
  lab.target = deex::LorentzVector(deex::Vec3d{0, 0, 0}, a > 1 ? bert::inucl_nuclei_mass(a, z) : bert::inucl_particle_mass(z == 1 ? bert::kProton : bert::kNeutron));
  return bert::kaon_cannot_react(lab);
}

/// The final state's bits: energies, directions, codes, and whether the projectile lives.
std::uint64_t digest(const Work& w) {
  std::uint64_t h = 0xcbf29ce484222325ull;
  const auto mix = [&](double v) {
    std::uint64_t b;
    std::memcpy(&b, &v, 8);
    h = (h ^ b) * 0x100000001b3ull;
  };
  mix(static_cast<double>(w.fs.status));
  mix(w.fs.n_secondaries);
  for (int i = 0; i < w.fs.n_secondaries; ++i) {
    const auto& s = w.fs.secondaries[i];
    for (const double v : {double(s.pdg), double(s.z), double(s.a), s.kin_energy, s.direction.x, s.direction.y, s.direction.z}) { mix(v); }
  }
  return h;
}

}  // namespace

int main(int argc, char** argv) {
  const bool all = argc > 1 && std::strcmp(argv[1], "-all") == 0;
  data::LevelTableStorage levels;
  data::read_all_level_data(
      levels, host::g4photon_evaporation_dir(), data::kLevelZMax, [](int Z, int A) { return deex::shell_correction(A, Z); },
      [](int Z, int A) { return deex::level_manager_level_density(Z, A); });
  lt = levels.view();
#if G4GPU_G4_PHYSICS >= 1150
  deex::FermiAnPoolStorage st;
  deex::build_fermi_an_pool(st);
  pool.an = st.view();
#else
  deex::FermiPoolStorage st;
  deex::build_fermi_pool(st, lt);
  pool = st.view();
#endif
  auto w = std::make_unique<Work>();
  using Rng = Philox<double>;
  RunKey run = run_key_of(4711);

  std::printf("1. below the limit no cascade succeeds\n");
  {
    struct Nuclide { int z, a; };
    std::vector<Nuclide> list = {{1, 1}, {1, 2}, {2, 4}, {3, 7}, {4, 9}, {5, 11}, {6, 12}, {7, 14}, {8, 16}, {13, 27}, {15, 31}, {20, 40}, {26, 56}, {53, 127}, {74, 184}, {82, 208}};
    if (all) {
      list.clear();
      for (int z = 1; z <= 98; ++z) {
        for (int a = z; a <= 260; ++a) {
          if (data::nist_isotope_abundance(z, a) > 0.0) { list.push_back({z, a}); }
        }
      }
    }
    long calls = 0, reacted = 0, other = 0, above = 0, above_calls = 0;
    int proven = 0, open = 0;
    double least = 1e9, most = 0;
    for (const Nuclide& n : list) {
      for (const int pdg : {321, 311}) {
        if (!closed(pdg, 1e-4, n.z, n.a)) { ++open; continue; }
        double lo = 1e-4, hi = 5.0;
        for (int i = 0; i < 50; ++i) { const double m = 0.5 * (lo + hi); (closed(pdg, m, n.z, n.a) ? lo : hi) = m; }
        ++proven;
        least = std::fmin(least, lo);
        most = std::fmax(most, lo);
        for (const double f : {0.9, 0.999}) {
          Rng rng = Rng::of(run, 1u, static_cast<uint32_t>(1000 * n.z + n.a), static_cast<uint32_t>(pdg + 1000 * f), RngPurpose::kInteraction);
          bert::RoundWindow win;
          const auto r = play(*w, pdg, f * lo, n.z, n.a, rng, &win, false);
          ++calls;
          if (!r.no_interaction) { ++reacted; }
          const bool as_geant4 = w->fs.status == hadr::HadFinalStateStatus::kIsAlive && w->fs.n_secondaries == 0 && w->fs.energy_change == f * lo && r.n_tries == 20;
          const std::uint64_t full = digest(*w);
          const double e_full = w->fs.energy_change;
          const auto s = play(*w, pdg, f * lo, n.z, n.a, rng, &win, true);
          if (!as_geant4 || digest(*w) != full || w->fs.energy_change != e_full || s.no_interaction != r.no_interaction || s.n_tries != r.n_tries) { ++other; }
        }
        for (int k = 0; k < 3; ++k) {
          Rng rng = Rng::of(run, 2u, static_cast<uint32_t>(1000 * n.z + n.a), static_cast<uint32_t>(k), RngPurpose::kInteraction);
          bert::RoundWindow win;
          play(*w, pdg, lo + 0.1, n.z, n.a, rng, &win, true);
          ++above_calls;
          if (w->fs.status != hadr::HadFinalStateStatus::kIsAlive) { ++above; }
        }
      }
    }
    std::printf("     %zu nuclei: proven for %d pairs of kaon and nucleus, limits %.3f to %.3f MeV; not proven for %d\n", list.size(), proven, least, most, open);
    check(calls > 0 && reacted == 0, "reactions in calls of 2,000 cascades below the limit", double(reacted));
    check(other == 0, "calls whose end is not the shortcut's: kaon alive, its energy, nothing else", double(other));
    check(above > above_calls / 2, "of the calls 100 keV above the limit react", double(above) / double(above_calls));
    check(!closed(321, 1e-4, 1, 1) && !closed(321, 1e-4, 1, 2) && !closed(321, 1e-4, 2, 4) && !closed(321, 1e-4, 82, 208), "hydrogen, deuterium, helium and lead are not proven", 0);
    check(!closed(-321, 0.01, 8, 16) && !closed(-311, 0.01, 8, 16) && !closed(3122, 0.01, 8, 16) && !closed(211, 0.01, 8, 16), "nor any particle that can be absorbed", 0);
  }

  struct Beam { int pdg; double e; int z, a; };
  const std::vector<Beam> beams = {{321, 1.2, 8, 16}, {321, 2.0, 20, 40}, {310, 1.5, 8, 16}, {130, 3.0, 6, 12}, {321, 1.2, 82, 208}, {-321, 5.0, 8, 16}, {3112, 3.0, 26, 56}, {3334, 30.0, 82, 208}, {321, 300.0, 8, 16}};
  std::printf("2. the search finds the round that one thread would have come to\n");
  long differ = 0, calls = 0, searched = 0;
  int latest = 0;
  for (const Beam& b : beams) {
    for (int k = 0; k < 12; ++k) {
      const Rng key = Rng::of(run, 3u, static_cast<uint32_t>(k), static_cast<uint32_t>(b.pdg), RngPurpose::kInteraction);
      Rng rng = key;
      bert::RoundWindow win;
      play(*w, b.pdg, b.e, b.z, b.a, rng, &win, true);
      const std::uint64_t serial = digest(*w);
      const double next_draw = rng.uniform();
      latest = std::max(latest, win.at);
      for (const int first : {1, 8, 100}) {
        for (const int width : {1, 7, 640}) {
          ++calls;
          rng = key;
          bert::RoundWindow r;
          r.to = first;
          auto res = play(*w, b.pdg, b.e, b.z, b.a, rng, &r, true);
          if (r.pending) {
            ++searched;
            int from = res.next_round;
            for (bool done = false; !done;) {
              const int strides = 2;
              int found = bert::kNothingFound;
              // Two orders of the threads: from the back, each stopping at a find below its next round; and all at once, so that nobody
              // sees another's find in time and the last to report is one of the latest rounds.
              const bool blind = k % 2 == 1;
              for (int t = 0; t < width; ++t) {
                const int j = blind ? t : width - 1 - t;
                for (int s = 0; s < strides; ++s) {
                  bert::RoundWindow one;
                  one.from = from + j + s * width;
                  one.to = one.from + 1;
                  if (one.from >= bert::kRounds || (!blind && found < 2 * one.from)) { break; }
                  rng = key;
                  play(*w, b.pdg, b.e, b.z, b.a, rng, &one, true);
                  found = std::min(found, bert::round_found(one));
                }
              }
              from = bert::round_next(from + width * strides, found, done);
            }
            rng = key;
            r = {};
            r.from = from;
            play(*w, b.pdg, b.e, b.z, b.a, rng, &r, true);
          }
          if (digest(*w) != serial || rng.uniform() != next_draw) { ++differ; }
        }
      }
    }
  }
  std::printf("     %ld calls, %ld of them searched, the last round %d\n", calls, searched, latest);
  check(searched > calls / 4 && latest > 100, "searches, and one beyond a hundred rounds", double(searched));
  check(differ == 0, "final states or next random numbers that differ", double(differ));

  std::printf("3. the law\n");
  const int n = all ? 20000 : 1500;
  long moved = 0, round0 = 0;
  double worst = 0;
  for (const Beam& b : beams) {
    if (b.e < 1.4 || b.a > 100) { continue; }
    // Secondaries, neutrons, protons, photons, kinetic energy out, energy of the hardest, round of the end.
    double s1[2][7] = {}, s2[2][7] = {};
    int ends[4] = {};
    for (int k = 0; k < n; ++k) {
      for (int kind = 0; kind < 2; ++kind) {
        const Rng key = Rng::of(run, 4u, static_cast<uint32_t>(k), static_cast<uint32_t>(b.pdg), RngPurpose::kInteraction);
        const Rng other = Rng::of(run, 5u, static_cast<uint32_t>(k), static_cast<uint32_t>(b.pdg), RngPurpose::kInteraction);
        bert::RoundWindow win;
        if (kind == 0) {
          Rng rng = key;
          play(*w, b.pdg, b.e, b.z, b.a, rng, &win, true);
          ++ends[win.at == 0 ? 0 : win.at < 8 ? 1 : win.at < 100 ? 2 : 3];
          if (win.at == 0) {
            const std::uint64_t own = digest(*w);
            RunningOn on{key};
            play(*w, b.pdg, b.e, b.z, b.a, on, nullptr, true);
            ++round0;
            if (digest(*w) != own) { ++moved; }
            rng = key;
            play(*w, b.pdg, b.e, b.z, b.a, rng, &win, true);
          }
        } else {
          RunningOn on{other};
          play(*w, b.pdg, b.e, b.z, b.a, on, &win, true);
        }
        double q[7] = {double(w->fs.n_secondaries), 0, 0, 0, 0, 0, std::log(1.0 + std::max(win.at, 0))};
        for (int i = 0; i < w->fs.n_secondaries; ++i) {
          const auto& s = w->fs.secondaries[i];
          q[1] += s.pdg == 2112;
          q[2] += s.pdg == 2212;
          q[3] += s.pdg == 22;
          q[4] += s.kin_energy;
          q[5] = std::fmax(q[5], s.kin_energy);
        }
        for (int i = 0; i < 7; ++i) { s1[kind][i] += q[i]; s2[kind][i] += q[i] * q[i]; }
      }
    }
    std::printf("     %5d %5g MeV on (%d,%d): ends in round 0 %.1f%%, 1-7 %.1f%%, 8-99 %.1f%%, later %.1f%%; differences in sigma", b.pdg, b.e, b.z, b.a, 100.0 * ends[0] / n,
                100.0 * ends[1] / n, 100.0 * ends[2] / n, 100.0 * ends[3] / n);
    for (int i = 0; i < 7; ++i) {
      const double ma = s1[0][i] / n, mb = s1[1][i] / n, v = (s2[0][i] / n - ma * ma + s2[1][i] / n - mb * mb) / n;
      const double sigma = v > 0 ? (ma - mb) / std::sqrt(v) : ma == mb ? 0.0 : 99.0;
      worst = std::fmax(worst, std::fabs(sigma));
      std::printf(" %+.1f", sigma);
    }
    std::printf("\n");
  }
  check(round0 > 100 && moved == 0, "calls that end in round 0 and are not the running generator's", double(moved));
  check(worst < 4.0, "the largest difference of a mean, in sigma, of 42", worst);
  std::printf("4. against Geant4, K+ and K0S of 1 to 5 MeV on O16 (ref/settings/slow_kaons.cc)\n");
  {
    std::FILE* f = std::fopen("ref/oracle/slow_kaons.csv", "rb");
    char line[256];
    double g1[2][4][9] = {}, g2[2][4][9] = {};
    int g_calls[2][4] = {}, rows = 0;
    if (f != nullptr && std::fgets(line, sizeof line, f) != nullptr) {
      int pdg, b, c, i;
      double s, s2;
      while (std::fscanf(f, "%d,%d,%d,%d,%lf,%lf", &pdg, &b, &c, &i, &s, &s2) == 6) {
        const int k = pdg == 321 ? 0 : 1;
        if (b < 0 || b > 3 || i < 0 || i > 8) { continue; }
        g_calls[k][b] = c;
        g1[k][b][i] = s;
        g2[k][b][i] = s2;
        ++rows;
      }
    }
    if (f != nullptr) { std::fclose(f); }
    check(rows == 72, "rows of the oracle", rows);
    const double edge[5] = {1.0, 1.3, 2.0, 3.0, 5.0};
    double sum2 = 0, worst_g = 0;
    int cells = 0;
    for (int kind = 0; kind < 2 && rows == 72; ++kind) {
      double s1[4][9] = {}, s2[4][9] = {};
      int calls_here[4] = {};
      const int pdg = kind == 0 ? 321 : 310, total = all ? 20000 : 4000;
      for (int k = 0; k < total; ++k) {
        Rng rng = Rng::of(run, 6u, static_cast<uint32_t>(k), static_cast<uint32_t>(pdg), RngPurpose::kInteraction);
        const double e = 1.0 + 4.0 * (k + 0.5) / total;
        const int b = int(std::upper_bound(edge + 1, edge + 4, e) - (edge + 1));
        bert::RoundWindow win;
        play(*w, pdg, e, 8, 16, rng, &win, true);
        double q[9] = {w->fs.status == hadr::HadFinalStateStatus::kIsAlive ? 1.0 : 0.0, double(w->fs.n_secondaries)};
        for (int i = 0; i < w->fs.n_secondaries; ++i) {
          const auto& s = w->fs.secondaries[i];
          q[2] += s.pdg == 2112;
          q[3] += s.pdg == 2212;
          q[4] += s.pdg == 22;
          q[5] += s.pdg == 321;
          if (s.pdg == 321 || s.pdg == 310 || s.pdg == 130) { q[6] += s.kin_energy; q[7] += s.direction.z; }
          else if (s.pdg == 22) { q[8] += s.kin_energy; }
        }
        ++calls_here[b];
        for (int i = 0; i < 9; ++i) { s1[b][i] += q[i]; s2[b][i] += q[i] * q[i]; }
      }
      for (int b = 0; b < 4; ++b) {
        std::printf("     %d, %g to %g MeV, sigma of: unchanged, products, n, p, photons, K+, kaon energy, its direction, photon energy:", pdg, edge[b], edge[b + 1]);
        for (int i = 0; i < 9; ++i) {
          const double na = calls_here[b], nb = g_calls[kind][b], ma = s1[b][i] / na, mb = g1[kind][b][i] / nb;
          const double v = (s2[b][i] / na - ma * ma) / na + (g2[kind][b][i] / nb - mb * mb) / nb;
          const double sigma = v > 0 ? (ma - mb) / std::sqrt(v) : ma == mb ? 0.0 : 99.0;
          if (v > 0) { sum2 += sigma * sigma; ++cells; }
          worst_g = std::fmax(worst_g, std::fabs(sigma));
          std::printf(" %+.1f", sigma);
        }
        std::printf("\n");
      }
    }
    // The columns of a row are not independent, so the sum of the squares is no chi-square to the letter; it says that nothing is shifted.
    check(cells > 50 && worst_g < 4.5, "the largest difference of a mean from Geant4's, in sigma", worst_g);
    check(sum2 < 2.0 * cells, "the squares of all of them, each", sum2 / std::max(cells, 1));
  }
  std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
  return fails == 0 ? 0 : 1;
}
