// P64: FTFP's 0/0, which one event of a B1 run met and which printed a NaN dose.
//
// G4FTFAnnihilation's string-building loops leave through `continue` when a light-cone fraction
// rounds to zero - a do-while's `continue` goes to its CONDITION, and on the first pass that
// condition is `0 + 0 > sqrt(s)` - so the partons get a momentum of 0/0 (annihilation.cuh, both
// `product == 0.0` lines; Geant4's G4FTFAnnihilation.cc:331 and :718 are the same). Geant4 does
// not see a NaN afterwards because `G4DynamicParticle(def, E, p)` asks `pModule2 > 0.0`, which is
// false for one, and makes the hadron at rest along +x. `ftf_emit_tracks` did not ask.
//
//   1. THE EMITTER, on tracks made by hand: NaN, zero and ordinary momenta against the
//      constructor's rules (G4DynamicParticle.cc:132-175).
//   2. GEANT4'S OWN EVENTS. ref/ftfnan runs Geant4 11.1.1's FTFP on the very stream the bad
//      interaction drew, from five offsets; three reach the 0/0. Same draw count, same secondaries,
//      same ten digits.
//   3. THE LOOPS, FORCED. The one uniform that does it (1 - 5.9e-9) is put at each draw in turn
//      of ordinary events on O16 and on H1; every secondary must be finite,
//      and some events must hold hadrons at rest, or the 0/0 was never reached.
//   4. THE PROCESS. `run_inelastic` applies G4HadronicProcess::CheckResult, whose 1 GeV / 2%
//      energy check throws the event with four hadrons at rest away and samples again, as Geant4's
//      process does. The final state it hands on must balance.
//
// Nothing here goes through a run's seed or a primary's key, so it survives a change of either.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "core/rng.cuh"
#include "data/materials.cuh"
#include "host/hadronic_upload.cuh"
#include "physics/hadronic/interaction_apply.cuh"

using namespace g4gpu;
namespace hp = g4gpu::physics::hadronic;
namespace ftf = g4gpu::hadronic::ftf;
namespace entry = g4gpu::hadronic::ftf::entry;

namespace {

int fails = 0;
void check(bool ok, const char* what) {
  if (!ok) { ++fails; }
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
}

/// The stream of the bad interaction, or an ordinary one with one uniform replaced.
struct Rng {
  Philox<double> r;
  long n = 0, at = -1;
  Rng(unsigned key, unsigned step, unsigned purpose) : r(key, step, purpose) {}
  double uniform() {
    const double u = r.uniform();
    return (n++ == at) ? 0.99999999406281859 : u;
  }
};

struct Ref {
  int pdg, z, a;
  double ekin;
};

bool finite(const hp::HadSecondary<double>& s) {
  return std::isfinite(s.kin_energy) && std::isfinite(s.mass) && std::isfinite(s.direction.x)
         && std::isfinite(s.direction.y) && std::isfinite(s.direction.z);
}

}  // namespace

int main() {
  // ------------------------------------------------------------------ 1. the emitter
  std::printf("1. ftf_emit_tracks against G4DynamicParticle(def, E, p)\n");
  {
    auto* ws = new entry::Workspace;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    preco::CascadeTrack t[4];
    t[0].pdg = 211;
    t[0].momentum = deex::LorentzVector(deex::Vec3d{nan, nan, nan}, nan);
    t[1].pdg = 2212;
    t[1].momentum = deex::LorentzVector(deex::Vec3d{0.0, 0.0, 0.0}, 938.272013);
    t[2].pdg = 2212;  // on its mass shell
    t[2].momentum = deex::LorentzVector(deex::Vec3d{300.0, 0.0, 400.0},
                                        std::sqrt(938.272013 * 938.272013 + 250000.0));
    t[3].pdg = 1000010020;  // MakeCoalescence's deuteron, off it by its binding energy
    t[3].momentum = deex::LorentzVector(deex::Vec3d{0.0, 600.0, 0.0},
                                        std::sqrt(1877.8 * 1877.8 + 360000.0));
    auto* fs = new hp::HadFinalState<double, 8>;
    fs->clear();
    ftf::ftf_emit_tracks(t, 4, ws, *fs);
    const auto* s = fs->secondaries;
    check(fs->n_secondaries == 4, "four secondaries");
    check(s[0].kin_energy == 0.0 && s[0].direction.x == 1.0 && s[0].direction.y == 0.0
              && s[0].direction.z == 0.0 && s[0].mass == data::ftf_find_hadron(211)->mass,
          "a NaN momentum is a pi+ at rest along +x with its PDG mass");
    check(s[1].kin_energy == 0.0 && s[1].direction.x == 1.0,
          "a zero momentum is a proton at rest along +x");
    const double e2 = t[2].momentum.e;
    check(std::fabs(s[2].kin_energy - (e2 - 938.272013)) < 1e-9
              && std::fabs(s[2].direction.x - 0.6) < 1e-15
              && std::fabs(s[2].direction.z - 0.8) < 1e-15,
          "an ordinary proton keeps E - m and p/|p|");
    check(std::fabs(s[3].mass - 1877.8) < 1e-9 && s[3].z == 1 && s[3].a == 2
              && std::fabs(s[3].kin_energy - (t[3].momentum.e - 1877.8)) < 1e-9,
          "an off-shell deuteron carries its dynamical mass");
    delete fs;
    delete ws;
  }

  // ------------------------------------------------------------------ the models
  const std::string pe = host::g4photon_evaporation_dir();
  static data::LevelTableStorage lts;
  if (pe.empty()) {
    std::printf("FAIL: no PhotonEvaporation data\n");
    return 1;
  }
  data::read_all_level_data(
      lts, pe, data::kLevelZMax, [](int Z, int A) { return deex::shell_correction(A, Z); },
      [](int Z, int A) { return deex::level_manager_level_density(Z, A); });
  const data::LevelTable lt = lts.view();
  static deex::FermiPoolStorage fps;
  deex::build_fermi_pool(fps, lt);
  auto* slot = new had::InteractionSlot<double>();
  auto* ws = new entry::Workspace[1];
  static ftf::LundTables<double> lund;
  had::InteractionPool<double> pool;
  pool.slots = slot;
  pool.n_slots = 1;
  pool.fermi = fps.view();
  pool.ftf = entry::host_handle(ws, 1, &lund);

  hp::HadProjectile<double> nbar;
  nbar.pdg = -2112;
  nbar.charge = 0;
  nbar.mass = particle_def<double>(ParticleType::kAntiNeutron).mass;
  nbar.kin_energy = 578.43915147538257;
  nbar.baryon_number = -1;

  // ------------------------------------------------------------------ 2. Geant4's events
  std::printf("2. anti_neutron 578.4 MeV on O16, Geant4 11.1.1 on the same stream (ref/ftfnan)\n");
  {
    const std::vector<std::vector<Ref>> g4 = {
        {{-2112, 0, 0, 534.214145}, {2112, 0, 0, 17.03661336}, {2212, 1, 1, 4.041935132},
         {0, 7, 14, 0.1844382568}},
        {{-2112, 0, 0, 537.7439292}, {2212, 0, 0, 17.05347569}, {2112, 0, 1, 0.6536638048},
         {0, 7, 14, 0.02606307193}},
        {{211, 0, 0, 0}, {2212, 0, 0, 0}, {-211, 0, 0, 0}, {111, 0, 0, 0},
         {1000020030, 2, 3, 7.521691747}, {1000010020, 1, 2, 15.20770797},
         {1000010030, 1, 3, 44.54351264}, {1000010020, 1, 2, 14.44960053},
         {2212, 1, 1, 3.475232833}, {2112, 0, 1, 18.64630932}, {1000010020, 1, 2, 39.26032416}},
        {{211, 0, 0, 0}, {2212, 0, 0, 0}, {-211, 0, 0, 0}, {111, 0, 0, 0},
         {1000020030, 2, 3, 7.521691747}, {1000010020, 1, 2, 15.20770797},
         {1000010030, 1, 3, 44.54351264}, {1000010020, 1, 2, 14.44960053},
         {2212, 1, 1, 3.475232833}, {2112, 0, 1, 18.64630932}, {1000010020, 1, 2, 39.26032416}},
        {{211, 0, 0, 0}, {2112, 0, 0, 0}, {-211, 0, 0, 0}, {111, 0, 0, 0},
         {1000020030, 2, 3, 15.15604533}, {1000010020, 1, 2, 11.09329325},
         {1000010020, 1, 2, 29.49562557}, {1000020030, 2, 3, 1.417099496},
         {1000010030, 1, 3, 83.39007773}, {2212, 1, 1, 14.64745495}}};
    const long draws[5] = {2008, 2007, 2145, 2144, 2113};
    for (int skip = 0; skip < 5; ++skip) {
      Rng r(0x0423f71du, 0u, had::kInteractionRngPurpose);
      for (int i = 0; i < skip; ++i) { r.uniform(); }
      r.n = 0;
      hp::HadNucleus nuc{8, 16, 0};
      had::InteractionOutcome oo;
      const bool ran = had::run_one_model<double, had::InelasticModel::kFtfp>(
          nbar, nuc, *slot, pool, 0, lt, pool.fermi, r, oo, nullptr);
      const std::vector<Ref>& want = g4[static_cast<std::size_t>(skip)];
      bool same = ran && r.n == draws[skip]
                  && slot->fs.n_secondaries == static_cast<int>(want.size());
      double worst = 0.0;
      for (int i = 0; same && i < slot->fs.n_secondaries; ++i) {
        const auto& s = slot->fs.secondaries[i];
        const Ref& w = want[static_cast<std::size_t>(i)];
        same = same && s.pdg == w.pdg && s.z == w.z && s.a == w.a && finite(s);
        const double d = std::fabs(s.kin_energy - w.ekin) / (w.ekin > 0.0 ? w.ekin : 1.0);
        if (!(d <= worst)) { worst = d; }
        if (w.ekin == 0.0) { same = same && s.kin_energy == 0.0 && s.direction.x == 1.0; }
      }
      char msg[160];
      std::snprintf(msg, sizeof msg, "offset %d: %ld draws, %d secondaries, worst %.1e", skip, r.n,
                    slot->fs.n_secondaries, worst);
      check(same && worst < 1e-9, msg);
    }
  }

  // ------------------------------------------------------------------ 3. the loops, forced
  std::printf("3. the uniform that does it, at every draw of an ordinary event\n");
  {
    hp::HadProjectile<double> pbar;
    pbar.pdg = -2212;
    pbar.charge = -1;
    pbar.mass = particle_def<double>(ParticleType::kAntiProton).mass;
    pbar.kin_energy = 1000.0;
    pbar.baryon_number = -1;
    const struct { const char* name; hp::HadProjectile<double> p; int z, a; long draws; } rows[2] = {
        {"anti_neutron 578 MeV on O16", nbar, 8, 16, 1700}, {"anti_proton 1 GeV on H1", pbar, 1, 1, 400}};
    for (const auto& w : rows) {
      long events = 0, bad = 0, at_rest = 0;
      for (unsigned ev = 0; ev < 12; ++ev) {
        for (long k = 0; k < w.draws; ++k) {
          Rng r(1000u + ev, 0u, 77u);
          r.at = k;
          hp::HadNucleus nuc{w.z, w.a, 0};
          had::InteractionOutcome oo;
          if (!had::run_one_model<double, had::InelasticModel::kFtfp>(w.p, nuc, *slot, pool, 0, lt,
                                                                      pool.fermi, r, oo, nullptr)) {
            continue;
          }
          ++events;
          int rest = 0;
          bool ok = true;
          for (int i = 0; i < slot->fs.n_secondaries; ++i) {
            ok = ok && finite(slot->fs.secondaries[i]);
            rest += (slot->fs.secondaries[i].kin_energy == 0.0) ? 1 : 0;
          }
          bad += ok ? 0 : 1;
          at_rest += (rest >= 2) ? 1 : 0;
        }
      }
      char msg[200];
      std::snprintf(msg, sizeof msg, "%s: %ld events, %ld with hadrons at rest, %ld non-finite",
                    w.name, events, at_rest, bad);
      check(bad == 0 && at_rest > 0, msg);
    }
  }

  // ------------------------------------------------------------------ 4. the process
  std::printf("4. run_inelastic on the bad interaction's stream\n");
  {
    static data::Material<double> mats[data::kNumMaterials];
    data::build_b1_materials<double>(mats);
    had::InelasticTables<double> xs{};
    Rng r(0x0423f71du, 0u, had::kInteractionRngPurpose);
    const had::InteractionOutcome o = had::run_inelastic<double, had::InelasticModel::kFtfp>(
        nbar, ParticleType::kAntiNeutron, mats[data::kWater], xs, 0.0, *slot, pool, 0, lt,
        pool.fermi, 0, 0, r);
    double e = 0.0;
    bool ok = o.ran;
    for (int i = 0; i < slot->fs.n_secondaries; ++i) {
      ok = ok && finite(slot->fs.secondaries[i]);
      e += slot->fs.secondaries[i].kin_energy + slot->fs.secondaries[i].mass;
    }
    const double e_in = nbar.kin_energy + nbar.mass + deex::nuclear_mass(o.target_a, o.target_z);
    char msg[200];
    std::snprintf(msg, sizeof msg,
                  "sampled again: %ld draws (one try is 2,147), E_in - E_out = %.1f MeV of %.0f",
                  r.n, e_in - e, e_in);
    check(ok && r.n > 2500 && std::fabs(e_in - e) < 1000.0, msg);
  }

  std::printf("%s\n", fails == 0 ? "test_ftf_zero_product: OK" : "test_ftf_zero_product: FAILED");
  return fails == 0 ? 0 : 1;
}
