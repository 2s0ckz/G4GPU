// One collision of two hadrons in the Binary cascade, replayed against a running Geant4 (docs/RISK.md V960).
//
// The oracle is ref/settings/nn_collisions.cc: 20,000 calls (times its second argument) of G4Scatterer::Scatter on given random numbers,
// nucleons and pions of 0.02 to 12 GeV on nucleons, and 5,000 of the other mesons. Built for 1150 this test wants 11.5.0's file, built for 1110 11.1.1's:
//   test_nn_collisions.exe [directory of nn_collisions.csv]
//
// Each must have Geant4's cross section, take as many random numbers and make the same particles, energies to 1e-9. Up to
// 1.5 GeV the whole cascades of test_bic_calls say the same; the heaviest resonances open above it, for light ions only.
#include "core/g4_physics.hh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "core/units.cuh"
#include "physics/hadronic/bic/im_r/channels.cuh"
#include "physics/hadronic/bic/im_r/collision_final_state.cuh"
#include "physics/hadronic/bic/im_r/collision_meson.cuh"
#include "physics/hadronic/bic/im_r/collision_nn.cuh"
#include "physics/hadronic/bic/im_r/decay.cuh"
#include "physics/hadronic/bic/im_r/resonance_fs.cuh"
#include "physics/hadronic/bic/im_r/scatterer.cuh"
#include "physics/hadronic/bic/kinetic_decay.cuh"

using namespace g4gpu;
namespace imr = g4gpu::bic::imr;

namespace {

struct SplitMixRng {
  std::uint64_t state = 0;
  long count = 0;
  __host__ __device__ double uniform() {
    ++count;
    std::uint64_t x = (state += 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
    return u > 0.0 ? u : 1.0 / 18014398509481984.0;
  }
};

int fails = 0;
void check(bool ok, const char* what, const std::string& detail) {
  std::printf("  %s: %s%s\n", ok ? "ok" : "FAIL", what, detail.c_str());
  if (!ok) { ++fails; }
}

double mass_of(int pdg) {
  switch (pdg) {
    case 2212: return units::proton_mass_c2<double>();
    case 2112: return units::neutron_mass_c2<double>();
    case 111: return 134.9766;
    default: return 139.5701;
  }
}
int iso3_of(int pdg) {
  return pdg == 2212 ? 1 : pdg == 2112 ? -1 : pdg == 211 ? 2 : pdg == -211 ? -2 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : G4GPU_G4_PHYSICS >= 1150 ? "ref/oracle/bic_11.5.0" : "ref/oracle";
  std::FILE* f = std::fopen((dir + "/nn_collisions.csv").c_str(), "r");
  if (!f) {
    std::printf("FAIL: no %s/nn_collisions.csv\n", dir.c_str());
    return 1;
  }
  static imr::ConcreteChannel chans[imr::kConcreteChannelCount];
  const int n_chan = imr::build_concrete_channels(chans, imr::kConcreteChannelCount);
  const double mp = mass_of(2212), mn = mass_of(2112), mpi = mass_of(211);

  // The selection's arrays hold kMaxInCharge channels of one parent.
  int most = 0;
  for (int first : {2212, 2112}) {
    for (int second : {2212, 2112}) {
      std::map<std::pair<int, int>, int> in_charge;
      for (int c = 0; c < n_chan; ++c) {
        if (!imr::concrete_is_in_charge(chans[c], first, second)) { continue; }
        most = std::max(most, ++in_charge[{chans[c].group, chans[c].child}]);
      }
    }
  }
  check(most == imr::kMaxInCharge, "the channels of one component in charge of one pair, at most ", std::to_string(most));

  std::map<std::pair<int, int>, imr::NNChannelBuffers> nucleons;
  std::map<std::pair<int, int>, imr::MesonBaryonBuffers> mesons;
  static char line[4096];
  int n_other = 0, n_other_met = 0, n_cases = 0, n_differ = 0, n_high = 0;
  double worst = 0.0, worst_sigma = 0.0;
  std::set<int> reached;
  if (!std::fgets(line, sizeof line, f)) { line[0] = 0; }
  while (std::fgets(line, sizeof line, f)) {
    int id = 0, a = 0, b = 0, n = 0, at = 0;
    double ekin = 0.0, sigma = 0.0, ma = 0.0;
    unsigned long long seed = 0;
    long draws = 0;
    if (std::sscanf(line, "%d,%d,%d,%lf,%lf,%llu,%lf,%ld,%d%n", &id, &a, &b, &ma, &ekin, &seed, &sigma, &draws, &n, &at) != 9) { continue; }
    std::vector<double> made;
    for (const char* p = line + at; *p == ',';) {
      char* end = nullptr;
      made.push_back(std::strtod(p + 1, &end));
      p = end;
    }
    ++n_cases;
    const double mb = mass_of(b), e = ekin + ma;
    const deex::Vec3d pb{37.0, -29.0, 19.0};
    const imr::LorentzVector qa(deex::Vec3d{0.0, 0.0, std::sqrt(e * e - ma * ma)}, e);
    const imr::LorentzVector qb(pb, std::sqrt(mag2(pb) + mb * mb));
    SplitMixRng rng;
    rng.state = seed;
    imr::ScatterRefusal ref;
    imr::ScatterFinalState fs;
    double mine = 0.0;
    if (a == 2212 || a == 2112) {
      imr::NNChannelBuffers& buf = nucleons[{a, b}];
      imr::ResonanceTableRefusal bad;
      if (!buf.built) { imr::build_nn_channel_buffers(chans, n_chan, a, b, ma, mb, buf, bad); }
      mine = imr::scatterer_cross_section(a, b, qa, qb, ma, mb, ma, mb, ref);
      fs = imr::nn_scatter_final_state(chans, n_chan, a, b, qa, qb, ma, mb, ma, mb, mp, mn, mpi, buf, rng, ref);
      if (fs.concrete >= 0) { reached.insert(fs.concrete); }
      if ((qa + qb).mag() > 3500.0) { ++n_high; }
    } else if (imr::is_other_meson(a)) {
      const double pole = imr::decay_species_mass()[imr::decay_species_index(a)];
      mine = imr::scatterer_cross_section(a, b, qa, qb, ma, mb, pole, mb, ref);
      if (mine > 0.0) { fs = imr::other_meson_final_state(a, b, qa, qb, ma, mb, pole, mb, rng, ref); }
      ++n_other;
      if (fs.n == 2) { ++n_other_met; }
    } else {
      imr::MesonBaryonBuffers& buf = mesons[{a, b}];
      imr::AnnihRefusal bad;
      if (!buf.built) { imr::build_meson_baryon_buffers(a, b, ma, mb, iso3_of(a), iso3_of(b), mpi, mp, buf, bad); }
      mine = imr::scatterer_cross_section(a, b, qa, qb, ma, mb, ma, mb, ref, &buf);
      fs = imr::meson_scatter_final_state(a, b, qa, qb, ma, mb, ma, mb, ma, mb, mpi, mp, iso3_of(a), iso3_of(b), buf, rng, ref);
    }
    worst_sigma = std::max(worst_sigma, sigma > 0.0 ? std::fabs(mine - sigma) / sigma : mine);
    bool same = !ref.any() && fs.n == n && rng.count == draws && static_cast<int>(made.size()) == 2 * n;
    for (int j = 0; same && j < n; ++j) { same = fs.pdg[j] == static_cast<int>(made[2 * j]); }
    if (same) {
      for (int j = 0; j < n; ++j) { worst = std::max(worst, std::fabs(fs.p[j].e - made[2 * j + 1]) / made[2 * j + 1]); }
      continue;
    }
    if (++n_differ <= 5) {
      std::printf("  case %d: %d on %d at %.6g MeV, %ld random numbers for %ld, made", id, a, b, ekin, rng.count, draws);
      for (int j = 0; j < fs.n; ++j) { std::printf(" %d", fs.pdg[j]); }
      std::printf(" for");
      for (std::size_t j = 0; j < made.size(); j += 2) { std::printf(" %d", static_cast<int>(made[j])); }
      std::printf("\n");
    }
  }
  std::fclose(f);
  char text[240];
  std::snprintf(text, sizeof text, "%d, %d of nucleons above sqrt(s) 3.5 GeV; %d of the %d channels were chosen; %d of %d other mesons scattered", n_cases, n_high,
                static_cast<int>(reached.size()), n_chan, n_other_met, n_other);
  check(n_cases >= 20000 && n_high >= 3000 && reached.size() >= 280 && n_other_met >= 2000, "collisions: ", text);
  std::snprintf(text, sizeof text, "%d, energies within %.1e", n_differ, worst);
  check(n_differ == 0 && worst < 1e-9, "other than Geant4's: ", text);
  std::snprintf(text, sizeof text, "%.1e", worst_sigma);
  check(worst_sigma < 1e-11, "cross sections within ", text);

  // One resonance, decayed to the end
  f = std::fopen((dir + "/resonance_decays.csv").c_str(), "r");
  if (!f) {
    std::printf("FAIL: no %s/resonance_decays.csv\n", dir.c_str());
    return 1;
  }
  int n_decays = 0, n_unknown = 0, n_bad = 0;
  double worst_decay = 0.0;
  std::map<int, int> bad;
  std::set<int> species;
  if (!std::fgets(line, sizeof line, f)) { line[0] = 0; }
  while (std::fgets(line, sizeof line, f)) {
    int id = 0, pdg = 0, n = 0, at = 0;
    double mass = 0.0, pz = 0.0;
    unsigned long long seed = 0;
    long draws = 0;
    if (std::sscanf(line, "%d,%d,%lf,%lf,%llu,%ld,%d%n", &id, &pdg, &mass, &pz, &seed, &draws, &n, &at) != 7) { continue; }
    if (!bic::kinetic_decay_knows(pdg)) { ++n_unknown; continue; }
    std::vector<double> made;
    for (const char* p = line + at; *p == ',';) {
      char* end = nullptr;
      made.push_back(std::strtod(p + 1, &end));
      p = end;
    }
    ++n_decays;
    species.insert(pdg);
    bic::DecayTrack tracks[64];
    tracks[0].pdg = pdg;
    tracks[0].momentum = imr::LorentzVector(deex::Vec3d{0.0, 0.0, pz}, std::sqrt(pz * pz + mass * mass));
    SplitMixRng rng;
    rng.state = seed;
    bic::KineticDecayRefusal ref;
    int m = 1;
    bic::decay_kinetic_tracks(tracks, m, 64, rng, ref);
    bool same = !ref.any() && m == n && rng.count == draws;
    for (int j = 0; same && j < n; ++j) { same = tracks[j].pdg == static_cast<int>(made[2 * j]); }
    if (same) {
      double off = 0.0;
      for (int j = 0; j < n; ++j) { off = std::max(off, std::fabs(tracks[j].momentum.e - made[2 * j + 1]) / made[2 * j + 1]); }
      worst_decay = std::max(worst_decay, off);
      if (off < 1e-9) { continue; }
    }
    ++bad[pdg];
    if (++n_bad <= 12) {
      std::printf("  decay %d: %d of %.6g MeV, %ld random numbers for %ld, refused %d, made", id, pdg, mass, rng.count, draws, ref.any());
      for (int j = 0; j < m; ++j) { std::printf(" %d", tracks[j].pdg); }
      std::printf(" for");
      for (std::size_t j = 0; j < made.size(); j += 2) { std::printf(" %d", static_cast<int>(made[j])); }
      std::printf("\n");
    }
  }
  std::fclose(f);
  for (const auto& b : bad) { std::printf("  %d: %d differ\n", b.first, b.second); }
  std::snprintf(text, sizeof text, "%d of %d species (%d of species the cascade cannot make are left out)", n_decays,
                static_cast<int>(species.size()), n_unknown);
  check(n_decays >= 5000 && species.size() >= 60, "decays: ", text);
  std::snprintf(text, sizeof text, "%d, energies within %.1e", n_bad, worst_decay);
  check(n_bad == 0, "other than Geant4's: ", text);
  std::printf("%s test_nn_collisions, physics %d\n", fails ? "FAIL" : "PASS", G4GPU_G4_PHYSICS);
  return fails ? 1 : 0;
}
