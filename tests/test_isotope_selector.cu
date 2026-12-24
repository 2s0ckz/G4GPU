// P52 (docs/RISK.md V1052): the isotope a hadronic interaction happens on, against Geant4's choice.
//
// ref/dump/dump_isotope_selector.cc gives, for the G4PARTICLEXS data sets of the running QBBC and every
// natural element with more than one isotope (and two enriched ones), the uniform at which SelectIsotope passes from one isotope to
// the next, and how many uniforms it draws. The port's target draw - the functions the interaction kernels
// call, on a material of that one element - is asked the same question by the same bisection.
//
// test_isotopes checks the draw with weights given to it; here the weights are the port's own, and so is the
// decision whether there are any.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>

#include "data/materials.cuh"
#include "host/pe_upload.cuh"
#include "physics/hadronic/emextra_wiring.cuh"
#include "physics/hadronic/inelastic_wiring.cuh"
#include "physics/hadronic/xs/particlexs.cuh"
#include "physics/hadronic/xs/sample_za.cuh"

using namespace g4gpu;
namespace hxs = g4gpu::hadronic::xs;
using real_t = double;

struct Fixed {  // the uniform it is told to give, counted
  real_t x = 0;
  int n = 0;
  __host__ __device__ real_t uniform() { ++n; return x; }
};

struct Set {
  const char* name;
  const char* particle;
  hxs::PxsKind kind;
  ParticleType type;
  hxs::Projectile<real_t> proj;
};

int main(int argc, char** argv) {
  const std::string dir = (argc > 1) ? argv[1] : "ref/oracle";
  const Set sets[] = {
      {"G4ParticleInelasticXS", "proton", hxs::PxsKind::kParticleInelastic, ParticleType::kProton, hxs::proton<real_t>()},
      {"G4ParticleInelasticXS", "deuteron", hxs::PxsKind::kParticleInelastic, ParticleType::kDeuteron, hxs::deuteron<real_t>()},
      {"G4ParticleInelasticXS", "triton", hxs::PxsKind::kParticleInelastic, ParticleType::kTriton, hxs::triton<real_t>()},
      {"G4ParticleInelasticXS", "He3", hxs::PxsKind::kParticleInelastic, ParticleType::kHe3, hxs::he3<real_t>()},
      {"G4ParticleInelasticXS", "alpha", hxs::PxsKind::kParticleInelastic, ParticleType::kAlpha, hxs::alpha<real_t>()},
      {"G4NeutronInelasticXS", "neutron", hxs::PxsKind::kNeutronInelastic, ParticleType::kNeutron, hxs::neutron<real_t>()},
      {"G4NeutronElasticXS", "neutron", hxs::PxsKind::kNeutronElastic, ParticleType::kNeutron, hxs::neutron<real_t>()},
      {"G4NeutronCaptureXS", "neutron", hxs::PxsKind::kNeutronCapture, ParticleType::kNeutron, hxs::neutron<real_t>()},
      {"GammaNuclearXS", "gamma", hxs::PxsKind::kGammaNuclear, ParticleType::kGamma, hxs::gamma<real_t>()}};
  constexpr int kSets = 9;
  auto table = std::make_unique<data::ParticleXsTable<real_t>[]>(kSets);
  auto ds = std::make_unique<hxs::PxsDataSet<real_t>[]>(kSets);
  had::InelasticTables<real_t> inel{};
  had::EmExtraTables<real_t> extra{};
  for (int k = 0; k < kSets; ++k) {
    if (!hxs::pxs_load<real_t>(sets[k].kind, sets[k].proj, host::g4particlexs_subdir(sets[k].particle), table[k], ds[k])) {
      std::printf("FAIL: cannot load the data of %s %s\n", sets[k].name, sets[k].particle);
      return 1;
    }
    if (k < 5) { inel.particle[had::particle_inelastic_slot(sets[k].type)] = &ds[k]; }
  }
  inel.neutron = &ds[5];
  extra.gamma = &ds[8];

  FILE* f = std::fopen((dir + "/isotope_selector.csv").c_str(), "r");
  if (f == nullptr) {
    std::printf("FAIL: no %s/isotope_selector.csv\n", dir.c_str());
    return 1;
  }
  struct Group { int n = 0, off = 0; double worst = 0; int z = 0; double e = 0; };
  std::map<std::string, Group> groups;
  std::map<int, int> seen;  // k -> rows
  int draws_off = 0, weighed_above = 0, by_abundance_above = 0, a_off = 0;
  char line[256];
  if (std::fgets(line, sizeof line, f) == nullptr) { return 1; }
  while (std::fgets(line, sizeof line, f) != nullptr) {
    char name[40], particle[16];
    int z = 0, i = 0, a = 0, draws = 0;
    double e = 0, want = 0;
    if (std::sscanf(line, "%39[^,],%15[^,],%d,%lf,%d,%d,%lf,%d", name, particle, &z, &e, &i, &a, &want, &draws) != 8) {
      std::printf("FAIL: cannot read %s", line);
      return 1;
    }
    int k = 0;
    while (k < kSets && (std::strcmp(name, sets[k].name) != 0 || std::strcmp(particle, sets[k].particle) != 0)) { ++k; }
    if (k == kSets) { std::printf("FAIL: an unknown data set %s %s\n", name, particle); return 1; }
    ++seen[k];
    // The dumper's two enriched elements, for which the classes have no range of isotopes.
    static const int kAl[] = {26, 27}, kNp[] = {236, 237};
    static const real_t kShare[] = {0.3, 0.7};
    hxs::ElementIsotopes<real_t> iso = hxs::nist_element_isotopes<real_t>(z);
    if (z == 13 || z == 93) { iso.n = 2; iso.a = (z == 13) ? kAl : kNp; iso.abundance = kShare; }
    if (iso.a[i] != a) { ++a_off; continue; }
    data::Material<real_t> mat{};
    mat.n_elements = 1;
    mat.z[0] = z;
    mat.n_atoms[0] = 1;
    const hxs::MaterialXs<real_t> mxs{};
    Fixed rng;
    const hxs::ElementIsotopes<real_t>* isos = &iso;
    const auto index = [&](double x) {
      rng.x = x;
      rng.n = 0;
      hxs::TargetZA t;
      if (k < 6 && z != 13 && z != 93) {
        t = had::inelastic_sample_target<real_t>(inel, mat, sets[k].type, e, 0, 0, mxs, rng);
      } else if (k < 6) {  // what inelastic_sample_target does, with the enriched element's isotopes
        t = hxs::store_sample_za_rng<real_t>(had::inelastic_xs_fn<real_t>(inel, sets[k].type, e, 0, 0), mat, isos, mxs, rng);
      } else if (k == 8) {
        had::EmExtraXsFn<real_t> fn;
        fn.tables = &extra;
        fn.process = had::EmExtraProcess::kPhotonNuclear;
        fn.ekin = e;
        fn.loge = std::log(e);
        t = hxs::store_sample_za_rng<real_t>(fn, mat, isos, mxs, rng);
      } else {
        t = hxs::store_sample_za_rng<real_t>(hxs::pxs_xs_functions<real_t>(ds[k], e, std::log(e)), mat, isos, mxs, rng);
      }
      int j = 0;
      while (j < iso.n - 1 && iso.a[j] != t.a) { ++j; }
      return j;
    };
    double lo = 0, hi = 1;
    for (int s = 0; s < 60; ++s) {
      const double c = 0.5 * (lo + hi);
      (index(c) <= i ? lo : hi) = c;
    }
    if (rng.n != draws) { ++draws_off; }
    if (k < 6 && e > 20) {
      (z == 13 || z == 93 ? by_abundance_above : weighed_above) += 1;
    }
    Group& g = groups[std::string(name) + " " + particle + (e <= 20 ? ", to 20 MeV" : ", above")];
    ++g.n;
    const double d = std::fabs(lo - want);
    if (d > 1e-9) { ++g.off; }
    if (d > g.worst) { g.worst = d; g.z = z; g.e = e; }
  }
  std::fclose(f);
  int off = 0;
  for (const auto& [name, g] : groups) {
    off += g.off;
    std::printf("  %-42s %5d thresholds, %4d off, worst difference %.1e (Z %d, %g MeV)\n", name.c_str(), g.n, g.off,
                g.worst, g.z, g.e);
  }
  std::printf("  above 20 MeV, inelastic: %d thresholds weighed by cross section, %d by abundance alone\n",
              weighed_above, by_abundance_above);
  const bool vacuous = static_cast<int>(seen.size()) != kSets || weighed_above == 0 || by_abundance_above == 0;
  const bool ok = off == 0 && draws_off == 0 && a_off == 0 && !vacuous;
  std::printf("%s: %d thresholds off, %d draws with another number of uniforms, %d isotopes not the same%s\n",
              ok ? "PASS" : "FAIL", off, draws_off, a_off, vacuous ? ", a kind of case is missing" : "");
  return ok ? 0 : 1;
}
