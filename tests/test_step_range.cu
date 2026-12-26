// The depth at which a particle stops must not depend on the length of its steps (P52, docs/RISK.md V1245, docs/G4_FINDINGS.md no. 27).
//
//   1. One particle in water, bone and lead, without straggling, scattering or interactions: `HadronRangeTable::mean_loss`, which is what `step_hadron` calls, with the step function's own steps and with
//      none longer than 5, 2, 1, 0.2, 0.05 and 0.005 mm. By default all of them end within 0.04 mm of the integral of dE/dx (measured 0.031, K- of 200 MeV in steps of 0.2 mm).
//   1b. One step through one thin layer of air or water: the loss is the integral's to 0.05% in the mean of the energies and to 0.3% at each, and never below zero.
//   2. The same with Geant4's 7 points per decade: the paths of ONE PROTON THAT GEANT4 11.1.1 TRACKED (ref/findings/proton_range.cc, "track"), to 0.0015 mm. They are up to 1.1 mm too long, so 1 can fail.
//   3. G4GPU_STEP_RANGE: repaired without it, 11.1.1 with it, anything else ends the program and is named.
// Host only.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#endif

#include "core/rng.cuh"
#include "data/materials.cuh"
#include "g4/G4Box.hh"
#include "g4/G4Flatten.hh"
#include "g4/G4LogicalVolume.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4SystemOfUnits.hh"
#include "physics/em/hadron_range.cuh"

using namespace g4gpu;
namespace {
int g_fails = 0;
void check(bool ok, const std::string& what) {
  if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++g_fails; }
}
const double kLongest[] = {1e9, 5, 2, 1, 0.2, 0.05, 0.005};
constexpr int kSteps = 5;  // of these, what Geant4's own tracks were recorded with

struct Tables {
  data::HostTable<em::HadronRangeTable<double>> t;
  Tables(const data::MaterialTable<double>& mats, em::StepRange which, double cut = 0) : t(mats.count) {
    std::vector<double> cuts;
    for (int i = 0; i < mats.count; ++i) { cuts.push_back(cut > 0 ? cut : mats.m[i].cut_electron); }
    auto shell = std::make_unique<em::ShellTables<double>>();
    em::build_shell_tables(*shell);
    em::step_range_choice() = which;
    em::build_hadron_range_table<double>(mats.m, cuts.data(), *t, shell.get(), mats.count);
  }
};

/// The path from @p energy down to where 0.3 mm and more are left, plus the range there,.
double path(const em::HadronRangeTable<double>& t, const data::Material<double>& m, int k, ParticleType p, double energy, double low, double longest) {
  const auto h = em::stepped_hadron<double>(p);
  const double f = em::kHadronFinalRange<double>(), d = em::kHadronDRoverRange<double>();
  double e = energy, z = 0;
  for (long n = 0; e > low && n < 100000000; ++n) {
    const double r = t.range_for(m, h, k, e), step = std::min(longest, r > f ? r * d + f * (1 - d) * (2 - f / r) : r);
    e -= t.mean_loss(m, h, k, e, step, r);
    z += step;
  }
  return z + t.range_for(m, h, k, e);
}
/// The integral of 1 / (dE/dx) between the same two energies, Simpson in the logarithm of the energy.
double integral(const em::HadronRangeTable<double>& t, const data::Material<double>& m, int k, ParticleType p, double energy, double low) {
  const auto h = em::stepped_hadron<double>(p);
  constexpr int n = 40000;
  const double w = std::log(energy / low) / n;
  double sum = 0;
  for (int i = 0; i <= n; ++i) {
    const double e = low * std::exp(i * w);
    sum += (i == 0 || i == n ? 1 : i % 2 ? 4 : 2) * e / t.dedx_for(m, h, k, e);
  }
  return sum * w / 3 + t.range_for(m, h, k, low);
}
/// The loss of one step of @p step mm by the same integral, with the charge of a nucleus that it has where the step begins (G4VEnergyLossProcess holds it over the step).
double true_loss(const em::HadronRangeTable<double>& t, const data::Material<double>& m, int k, const em::SteppedHadron<double>& h, double energy, double step) {
  const auto charge = [&](double e) { return h.is_real_ion() ? em::hadron_charge_sq_ratio<double>(m, h, e) : 1.0; };
  const double q2 = charge(energy);
  const auto dedx = [&](double e) { return t.dedx_for(m, h, k, e) * q2 / charge(e); };
  const int n = 4 + int(2000 * step * dedx(energy) / energy);
  double lost = 0;
  for (int i = 0; i < n; ++i) {
    const double e = energy - lost, half = e - 0.5 * step / n * dedx(e);
    lost += step / n * dedx(half);
  }
  return lost;
}
}  // namespace

int main
(int argc, char** argv) {
  if (argc > 1) {  // the child of 3
    std::printf("%s\n", em::step_range_choice() == em::StepRange::kRepaired ? "repaired" : "11.1.1");
    return 0;
  }
  auto* nist = G4NistManager::Instance();
  auto* w = new G4LogicalVolume(new G4Box("w", 1000, 1000, 1000), nist->FindOrBuildMaterial("G4_WATER"), "w");
  auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
  const char* const others[] = {"G4_BONE_COMPACT_ICRU", "G4_Pb"};
  for (int i = 0; i < 2; ++i) {
    auto* l = new G4LogicalVolume(new G4Box("b", 10, 10, 10), nist->FindOrBuildMaterial(others[i]), "b");
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 50.0 * (i + 1)), l, "b", w, false, i);
  }
  auto* air = new G4LogicalVolume(new G4Box("a", 10, 10, 10), nist->FindOrBuildMaterial("G4_AIR"), "a");
  new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 150), air, "a", w, false, 2);
  const auto flat = g4::flatten(0.7 * mm);
  check(top != nullptr && flat.materials.count == 4, "four materials");

  const Tables fine(flat.materials, em::StepRange::kRepaired), old(flat.materials, em::StepRange::k11_1_1);
  check(fine.t->n_bins == 601 && old.t->n_bins == 85, "points of the tables");
  check(old.t->loss_limit == 0.01 && old.t->loss_limit_ion == 0.02 && fine.t->loss_limit == 5e-4 && fine.t->loss_limit_ion == 5e-4, "the limits");

  // 1
  const struct { ParticleType p; double e, low; } beams[] = {
      {ParticleType::kProton, 70, 2}, {ParticleType::kProton, 100, 2}, {ParticleType::kProton, 150, 2}, {ParticleType::kProton, 200, 2}, {ParticleType::kProton, 230, 2},
      {ParticleType::kAlpha, 600, 8}, {ParticleType::kHe3, 450, 6}, {ParticleType::kDeuteron, 200, 4}, {ParticleType::kTriton, 300, 6},
      {ParticleType::kMuonMinus, 100, 0.5}, {ParticleType::kMuonPlus, 100, 0.5}, {ParticleType::kPionMinus, 100, 0.5}, {ParticleType::kPionPlus, 100, 0.5},
      {ParticleType::kKaonMinus, 200, 1}, {ParticleType::kKaonPlus, 200, 1}, {ParticleType::kAntiProton, 150, 2}};
  double worst = 0, worst_old = 0;
  for (const auto& b : beams) {
    for (int k = 0; k < 3; ++k) {
      const auto& m = flat.materials.m[k];
      const double range = integral(*fine.t, m, k, b.p, b.e, b.low), range_old = integral(*old.t, m, k, b.p, b.e, b.low);
      std::string line;
      double off = 0, off_old = 0;
      for (const double s : kLongest) {
        const double d = path(*fine.t, m, k, b.p, b.e, b.low, s) - range;
        off = std::max(off, std::fabs(d));
        off_old = std::max(off_old, std::fabs(path(*old.t, m, k, b.p, b.e, b.low, s) - range_old));
        char one[32];
        std::snprintf(one, sizeof one, " %+.4f", d);
        line += one;
      }
      const std::string name = std::string(particle_name(b.p)) + " " + std::to_string(int(b.e)) + " MeV, material " + std::to_string(k);
      std::printf("%-34s %8.3f mm |%s | 7 points: %.3f\n", name.c_str(), range, line.c_str(), off_old);
      check(off <= 0.04, name + ": the depth depends on the steps");
      check(off_old > 2 * off, name + ": 7 points per decade are no worse");
      worst = std::max(worst, off);
      worst_old = std::max(worst_old, off_old);
    }
  }
  std::printf("largest difference from the integral: %.4f mm, with 7 points per decade %.3f mm\n", worst, worst_old);

  // 1b: ONE THIN LAYER, WHAT AN IONISATION CHAMBER OR A SILICON STRIP MEASURES. The first number of the repair, a limit of 1e-6, took losses from the difference of two splines that
  // miss each other by up to 2e-6 of the energy: 3.2% too little for 150 MeV in 0.5 mm of air, and antiprotons of 2.1 MeV came out faster. The tracks above did not show it: their steps are long.
  const struct { int k; double mm; } layers[] = {{3, 0.5}, {3, 1}, {3, 2}, {3, 5}, {3, 20}, {0, 0.0005}, {0, 0.001}, {0, 0.002}, {0, 0.005}, {0, 0.01}, {0, 0.1}, {0, 0.3}};
  const struct { const char* name; em::SteppedHadron<double> h; double mass; } thin[] = {
      {"proton", em::stepped_hadron<double>(ParticleType::kProton), 1}, {"antiproton", em::stepped_hadron<double>(ParticleType::kAntiProton), 1}, {"pi-", em::stepped_hadron<double>(ParticleType::kPionMinus), 0.15},
      {"mu-", em::stepped_hadron<double>(ParticleType::kMuonMinus), 0.11}, {"K-", em::stepped_hadron<double>(ParticleType::kKaonMinus), 0.53}, {"alpha", em::stepped_hadron<double>(ParticleType::kAlpha), 4},
      {"C12", em::stepped_ion<double>(6, 12), 12}, {"Fe56", em::stepped_ion<double>(26, 56), 56}};
  for (const auto& p : thin) {
    double mean_most = 0, one_most = 0, one_most_old = 0, at = 0, in = 0;
    int backwards = 0;
    for (const auto& l : layers) {
      const auto& m = flat.materials.m[l.k];
      double sum = 0;
      int n = 0;
      for (double e = 2.0 * p.mass; e < 1000 * p.mass; e *= 1.003) {
        const double range = fine.t->range_for(m, p.h, l.k, e), d = fine.t->dedx_for(m, p.h, l.k, e);
        if (l.mm * d > 0.05 * e || l.mm >= range) { continue; }
        const double want = true_loss(*fine.t, m, l.k, p.h, e, l.mm), got = fine.t->mean_loss(m, p.h, l.k, e, l.mm, range), off = got / want - 1;
        one_most_old = std::max(one_most_old, std::fabs(old.t->mean_loss(m, p.h, l.k, e, l.mm, old.t->range_for(m, p.h, l.k, e)) / want - 1));
        backwards += got <= 0;
        sum += off;
        ++n;
        if (std::fabs(off) > one_most) { one_most = std::fabs(off); at = e; in = l.mm; }
      }
      check(n > 200, std::string(p.name) + ": too few energies in a layer");
      mean_most = std::max(mean_most, std::fabs(sum / n));
    }
    std::printf("one thin layer, %-10s mean of the energies %.4f%% at most, one of them %.3f%% (%.4g MeV, %g mm); 7 points %.2f%%\n", p.name, 100 * mean_most, 100 * one_most, at, in, 100 * one_most_old);
    check(mean_most <= 5e-4, std::string(p.name) + ": the mean loss in one thin layer");
    check(one_most <= 3e-3, std::string(p.name) + ": the loss of one energy in one thin layer");
    check(backwards == 0, std::string(p.name) + ": a step that loses nothing");
  }

  // Where the two splines are farthest apart, 1.7e-6 of the energy: antiprotons of 2.1 MeV in air, above the join of their two models. A step just long enough for the ranges is the worst one;
  // it is off by 0.34%, and with a limit of 1e-6 it gave the antiproton energy.
  {
    const auto h = em::stepped_hadron<double>(ParticleType::kAntiProton);
    const auto& m = flat.materials.m[3];
    double most = 0;
    int backwards = 0;
    for (const double share : {1.001e-6, 1.001e-5, 1.001e-4, 5.005e-4, 1.001e-3}) {
      for (double e = 1.9; e < 2.4; e *= 1.0002) {
        const double step = share * e / fine.t->dedx_for(m, h, 3, e), got = fine.t->mean_loss(m, h, 3, e, step, fine.t->range_for(m, h, 3, e));
        backwards += got <= 0;
        most = std::max(most, std::fabs(got / true_loss(*fine.t, m, 3, h, e, step) - 1));
      }
    }
    std::printf("antiprotons of 1.9 to 2.4 MeV in air, steps of any length: %.3f%% at most, %d gain energy\n", 100 * most, backwards);
    check(most <= 4e-3 && backwards == 0, "antiprotons of 2.1 MeV in air");
  }

  // 2: mm more than the integral, a proton tracked by Geant4 11.1.1 as released in water
  const struct { double e, more[kSteps]; } tracked[] = {
      {70, {0.040, 0.052, 0.115, 0.230, 0.143}},
      {100, {0.078, 0.151, 0.360, 0.392, 0.173}},
      {120, {0.085, 0.245, 0.630, 0.454, 0.186}},
      {150, {0.141, 0.447, 0.888, 0.539, 0.202}},
      {180, {0.178, 1.063, 0.996, 0.603, 0.211}},
      {200, {0.231, 1.209, 1.089, 0.626, 0.219}},
      {230, {0.229, 1.426, 1.182, 0.673, 0.228}},
  };
  // That run has a cut of 10 m: all electrons a proton knocks out are its mean loss.
  const Tables whole(flat.materials, em::StepRange::k11_1_1, 1e4);
  double apart = 0;
  for (const auto& r : tracked) {
    const auto& m = flat.materials.m[0];
    const double range = integral(*whole.t, m, 0, ParticleType::kProton, r.e, 2);
    for (int i = 0; i < kSteps; ++i) { apart = std::max(apart, std::fabs(path(*whole.t, m, 0, ParticleType::kProton, r.e, 2, kLongest[i]) - range - r.more[i])); }
  }
  std::printf("7 points per decade against the tracked protons of 11.1.1: %.4f mm\n", apart);
  check(apart <= 0.0015, "7 points per decade are not Geant4 11.1.1");

  // 3: a process of its own each time, because the choice is read once
  const struct { const char* value; int code; const char* says; } asked[] = {
      {"", 0, "repaired"}, {"repaired", 0, "repaired"}, {"11.1.1", 0, "11.1.1"}, {"11.5.0", 2, "FATAL: G4GPU_STEP_RANGE=11.5.0:"}};
  for (const auto& a : asked) {
#ifdef _WIN32
    _putenv_s("G4GPU_STEP_RANGE", a.value);
    std::FILE* p = _popen(("\"\"" + std::string(argv[0]) + "\" choice\"").c_str(), "r");
#else
    setenv("G4GPU_STEP_RANGE", a.value, 1);
    std::FILE* p = popen(("\"" + std::string(argv[0]) + "\" choice").c_str(), "r");
#endif
    char s[256] = {};
    if (p == nullptr || std::fgets(s, sizeof s, p) == nullptr) { s[0] = 0; }
#ifdef _WIN32
    const int code = p != nullptr ? _pclose(p) : -1;
#else
    const int code = p != nullptr ? WEXITSTATUS(pclose(p)) : -1;
#endif
    check(code == a.code && std::strncmp(s, a.says, std::strlen(a.says)) == 0, std::string("G4GPU_STEP_RANGE=\"") + a.value + "\" gives " + s);
  }
  std::printf("%s\n", g_fails == 0 ? "PASS" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
