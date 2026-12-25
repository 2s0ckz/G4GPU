// A used slot of the interaction pool against a fresh one, for every model (docs/RISK.md V969).
//
// The pool constructs its slots once and a slot then serves one reaction after another: FTFP, Bertini, Binary, the light-ion reaction,
// a capture at rest, a photon on a nucleus, in any order. What one leaves behind must not reach the next. FTFP's workspace did
// (V968: the flag of an antinucleus stayed for the ions that came later), and no comparison of averages would have shown it.
//
// Here one slot takes a random series of reactions of every kind and a second slot is constructed anew for each of them. Both get the
// same random numbers, so every digit of the two final states must be the same. Host only, and it needs no file of Geant4's.
//
//   test_used_slot.exe [number of reactions]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "core/rng.cuh"
#include "host/g4data.cuh"
#include "physics/hadronic/interaction_apply.cuh"

using namespace g4gpu;
namespace hp = g4gpu::physics::hadronic;
namespace stop = g4gpu::physics::hadronic::stopping;
namespace ftfe = g4gpu::hadronic::ftf::entry;

namespace {

/// Counts the draws, so that two calls which end alike after different numbers of them are told apart.
struct Counted {
  Philox<double> rng;
  long n = 0;
  Counted(unsigned key, unsigned event) : rng(key, event, 0x5107u) {}
  __host__ __device__ double uniform() {
    ++n;
    return rng.uniform();
  }
};

struct HostPool {
  std::unique_ptr<had::InteractionSlot<double>> slot{new had::InteractionSlot<double>()};
  std::unique_ptr<ftfe::Workspace> ftf{new ftfe::Workspace()};
  g4gpu::hadronic::ftf::LundTables<double> lund{};
  had::InteractionPool<double> view{};
  void renew() {
    new (slot.get()) had::InteractionSlot<double>();
    new (ftf.get()) ftfe::Workspace();
  }
};

enum Kind { kFtfp, kBertini, kBinary, kLightIon, kAtRest, kPhoton, kKinds };
const char* const kKindName[] = {"FTFP", "Bertini", "Binary", "light ion", "at rest", "photonuclear"};

struct Beam {
  Kind kind;
  int pdg, b, q;
  double mass, low, high;  ///< the kinetic energy is drawn evenly in its logarithm
};
const double kD = 1875.613, kHe = 3727.379, kC = 11174.8638, kFe = 52089.7734;
const Beam kBeams[] = {
    {kFtfp, 2212, 1, 1, 938.272013, 3e3, 1e5},        {kFtfp, -211, 0, -1, 139.5701, 3e3, 1e5},
    {kFtfp, -2212, -1, -1, 938.272013, 1, 1e4},       {kFtfp, -1000010020, -2, -1, kD, 2, 1e4},
    {kFtfp, -1000020040, -4, -2, kHe, 4, 4e4},        {kFtfp, 1000020040, 4, 2, kHe, 12e3, 1.2e5},
    {kFtfp, 1000060120, 12, 6, kC, 36e3, 3.6e5},      {kFtfp, 1000260560, 56, 26, kFe, 168e3, 6e5},
    {kFtfp, 3122, 1, 0, 1115.683, 3e3, 1e5},          {kBertini, 2212, 1, 1, 938.272013, 10, 6e3},
    {kBertini, 2112, 1, 0, 939.565346, 1, 6e3},       {kBertini, 211, 0, 1, 139.5701, 10, 1e4},
    {kBertini, -211, 0, -1, 139.5701, 1, 1e4},        {kBertini, 321, 0, 1, 493.677, 10, 6e3},
    {kBertini, -321, 0, -1, 493.677, 1, 6e3},         {kBertini, 3122, 1, 0, 1115.683, 1, 6e3},
    {kBertini, 3112, 1, -1, 1197.449, 1, 6e3},        {kBinary, 2212, 1, 1, 938.272013, 1, 1.5e3},
    {kBinary, 2112, 1, 0, 939.565346, 0.1, 1.5e3},    {kBinary, 211, 0, 1, 139.5701, 1, 1.5e3},
    {kBinary, -211, 0, -1, 139.5701, 1, 1.5e3},       {kLightIon, 1000010020, 2, 1, kD, 1, 1.2e4},
    {kLightIon, 1000020040, 4, 2, kHe, 4, 2.4e4},     {kLightIon, 1000060120, 12, 6, kC, 60, 3.6e4},
    {kLightIon, 1000260560, 56, 26, kFe, 600, 5.6e4}, {kAtRest, 13, 0, -1, 105.6583715, 0, 0},
    {kAtRest, -211, 0, -1, 139.5701, 0, 0},           {kAtRest, -321, 0, -1, 493.677, 0, 0},
    {kAtRest, 3112, 1, -1, 1197.449, 0, 0},           {kAtRest, 3334, 1, -1, 1672.45, 0, 0},
    {kAtRest, -2212, -1, -1, 938.272013, 0, 0},       {kAtRest, -2112, -1, 0, 939.565346, 0, 0},
    {kPhoton, 22, 0, 0, 0.0, 8, 3e3}};
constexpr int kNumBeams = sizeof(kBeams) / sizeof(kBeams[0]);

struct Said {
  int code = 0, a = 0, b = 0;
};

Said run(HostPool& p, const Beam& w, double e, int z, int a, const data::LevelTable& lt, const deex::FermiPool& fermi, Counted& rng) {
  hp::HadProjectile<double> proj;
  proj.pdg = w.pdg;
  proj.baryon_number = w.b;
  proj.charge = w.q;
  proj.mass = w.mass;
  proj.kin_energy = e;
  const hp::HadNucleus t{z, a, 0};
  had::InteractionSlot<double>& s = *p.slot;
  // A model that refuses leaves the final state alone: what was there is not its answer.
  s.fs.clear();
  s.nuclear_fs.clear();
  had::InteractionOutcome o;
  Said said;
  switch (w.kind) {
    case kFtfp: said.code = had::run_one_model<double, had::InelasticModel::kFtfp>(proj, t, s, p.view, 0, lt, fermi, rng, o, nullptr); break;
    case kBertini: said.code = had::run_one_model<double, had::InelasticModel::kBertini>(proj, t, s, p.view, 0, lt, fermi, rng, o, nullptr); break;
    case kBinary: said.code = had::run_one_model<double, had::InelasticModel::kBinary>(proj, t, s, p.view, 0, lt, fermi, rng, o, nullptr); break;
    case kLightIon: said.code = had::run_one_model<double, had::InelasticModel::kLightIon>(proj, t, s, p.view, 0, lt, fermi, rng, o, nullptr); break;
    case kPhoton: {
      const preco::PrecoWorkspace pws = had::preco_workspace_of<double>(s);
      const auto ws = had::gamma_workspace_of<double>(s, pws);
      const auto r = physics::hadronic::emextra::photon_nuclear(proj, t, s.fs, ws, lt, fermi, rng);
      said.code = static_cast<int>(r.refusal);
      said.a = static_cast<int>(r.model);
      break;
    }
    default: {
      const int element_z[1] = {z}, n_isotopes[1] = {1}, offset[1] = {0}, isotope_a[1] = {a};
      const double atoms[1] = {1e20}, share[1] = {1.0};
      const bool natural[1] = {false};
      hp::MaterialComposition<double> m;
      m.n_elements = 1;
      m.element_z = element_z;
      m.n_atoms_per_volume = atoms;
      m.n_isotopes = n_isotopes;
      m.isotope_offset = offset;
      m.natural_abundance = natural;
      m.isotope_a = isotope_a;
      m.isotope_abundance = share;
      stop::AtRestResult r;
      o = had::run_at_rest<double>(proj, m, s, p.view, 0, lt, fermi, had::NuclearMassMeV(), rng, r);
      said.code = static_cast<int>(r.refusal) * 2 + (o.ran ? 1 : 0);
      said.a = r.z * 1000 + r.a;
      break;
    }
  }
  if (w.kind != kPhoton && w.kind != kAtRest) { said.b = static_cast<int>(o.refusal); }
  return said;
}

}  // namespace

int main(int argc, char** argv) {
  const int wanted = argc > 1 ? std::atoi(argv[1]) : 4000;
  data::LevelTableStorage levels;
  data::read_all_level_data(
      levels, host::g4photon_evaporation_dir(), data::kLevelZMax, [](int Z, int A) { return deex::shell_correction(A, Z); },
      [](int Z, int A) { return deex::level_manager_level_density(Z, A); });
  const data::LevelTable lt = levels.view();
#if defined(G4GPU_G4_PHYSICS) && G4GPU_G4_PHYSICS >= 1150
  deex::FermiAnPoolStorage st;
  deex::build_fermi_an_pool(st);
  deex::FermiPool fermi;
  fermi.an = st.view();
#else
  deex::FermiPoolStorage st;
  deex::build_fermi_pool(st, lt);
  const deex::FermiPool fermi = st.view();
#endif
  std::vector<bic::imr::ConcreteChannel> channels(bic::imr::kConcreteChannelCount);
  const int n_channels = bic::imr::build_concrete_channels(channels.data(), bic::imr::kConcreteChannelCount);
  static HostPool used, fresh;
  for (HostPool* p : {&used, &fresh}) {
    p->view.slots = p->slot.get();
    p->view.n_slots = 1;
    p->view.bic_channels = channels.data();
    p->view.n_bic_channels = n_channels;
    p->view.ftf = ftfe::host_handle(p->ftf.get(), 1, &p->lund);
    p->view.fermi = fermi;
  }

  const hp::HadNucleus targets[] = {{1, 1, 0}, {2, 4, 0}, {6, 12, 0}, {8, 16, 0}, {20, 40, 0}, {26, 56, 0}, {74, 184, 0}, {82, 208, 0}};
  long calls[kKinds] = {}, refused[kKinds] = {}, products[kKinds] = {}, differ[kKinds] = {};
  int before = -1, shown = 0;
  Philox<double> pick(20261224u, 1u, 0x9999u);
  for (int i = 0; i < wanted; ++i) {
    const int k = static_cast<int>(pick.uniform() * kNumBeams);
    const Beam& w = kBeams[k];
    const hp::HadNucleus& t = targets[static_cast<int>(pick.uniform() * 8)];
    const double e = w.high > 0 ? w.low * std::pow(w.high / w.low, pick.uniform()) : 0.0;
    // A nucleon on hydrogen and a photon on it are other classes' business.
    const int z = t.a == 1 && (w.kind == kPhoton || w.kind == kLightIon) ? 6 : t.z, a = z == 6 ? 12 : t.a;
    fresh.renew();
    fresh.view.slots = fresh.slot.get();
    Counted r1(17u + i, 3u), r2(17u + i, 3u);
    const Said s1 = run(used, w, e, z, a, lt, fermi, r1), s2 = run(fresh, w, e, z, a, lt, fermi, r2);
    const auto &x = used.slot->fs, &y = fresh.slot->fs;
    bool same = s1.code == s2.code && s1.a == s2.a && s1.b == s2.b && r1.n == r2.n && x.n_secondaries == y.n_secondaries && x.status == y.status
                && x.energy_change == y.energy_change && x.local_energy_deposit == y.local_energy_deposit;
    for (int j = 0; same && j < x.n_secondaries; ++j) {
      const auto &p = x.secondaries[j], &q = y.secondaries[j];
      same = p.pdg == q.pdg && p.z == q.z && p.a == q.a && p.mass == q.mass && p.kin_energy == q.kin_energy && p.direction.x == q.direction.x
             && p.direction.y == q.direction.y && p.direction.z == q.direction.z && p.time == q.time && p.weight == q.weight
             && p.definition_mass == q.definition_mass && p.creator_model_id == q.creator_model_id;
    }
    ++calls[w.kind];
    products[w.kind] += y.n_secondaries;
    if (y.n_secondaries == 0) { ++refused[w.kind]; }
    if (!same) {
      ++differ[w.kind];
      if (shown++ < 12) {
        std::printf("  reaction %d: %s of %d, %.4g MeV on (%d,%d), after %s of %d: %ld random numbers and %d secondaries, fresh %ld and %d\n", i,
                    kKindName[w.kind], w.pdg, e, z, a, before < 0 ? "nothing" : kKindName[kBeams[before].kind],
                    before < 0 ? 0 : kBeams[before].pdg, r1.n, x.n_secondaries, r2.n, y.n_secondaries);
      }
    }
    before = k;
  }
  int fails = 0;
  for (int k = 0; k < kKinds; ++k) {
    std::printf("  %-13s %5ld reactions, %7ld secondaries, %4ld without any; %ld differ\n", kKindName[k], calls[k], products[k], refused[k], differ[k]);
    if (differ[k] != 0 || (wanted >= 4000 && products[k] < 500)) { ++fails; }
  }
  std::printf("%s test_used_slot\n", fails == 0 ? "PASS" : "FAIL");
  return fails == 0 ? 0 : 1;
}
