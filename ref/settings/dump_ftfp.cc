// Whole calls of FTFP, G4TheoFSGenerator::ApplyYourself as QBBC has it, on given random numbers. tests/test_ftfp_calls.cu replays each one in the engine.
//
//   dump_ftfp.exe <directory> [scale] [one case only, 0 for all] [verbose]
//   ftfp_calls_cases.csv      the beam (its PDG code, MeV; bz, ba: charge and mass number of an ion), the target, the seed, how many random numbers were
//                             drawn, whether the beam lives on, how many secondaries
//   ftfp_calls_products.csv   every secondary, in its order
//   ftfp_calls_moved.csv      the same calls with the beam's energy moved by 1 to 89 of its last digits: only those that make another event, that is
//                             another number of random numbers or other particles
//
// Why the third: FTFP turns the last two hadrons of each string by the azimuth of a momentum whose transverse part is rounding alone
// (G4LundStringFragmentation::SplitLast), and decides afterwards which nucleon captures what. So Geant4 itself makes another event of one call in 25
// when a last digit changes, and a replay can only ask that the engine does it no more often (docs/RISK.md V970).
//
// Nucleons, pions, kaons and hyperons of 3 to 150 GeV, ions of 3 to 30 GeV per nucleon, and antinucleons, antihyperons, antideuterons and antialphas from
// 1 MeV per nucleon to 30 GeV, which FTFP has at every energy, on H to Pb; the last 2,000 of 12,000 are antibaryons and antinuclei at rest.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "CLHEP/Random/RandomEngine.h"
#include "G4HadronicInteraction.hh"
#include "G4HadronicProcess.hh"
#include "G4HadronicProcessType.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4Box.hh"
#include "G4DynamicParticle.hh"
#include "G4HadFinalState.hh"
#include "G4HadProjectile.hh"
#include "G4IonTable.hh"
#include "G4ParticleTable.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4Nucleus.hh"
#include "G4PVPlacement.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"

namespace {

struct Box : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* m = G4NistManager::Instance()->FindOrBuildMaterial("G4_AIR");
    auto* l = new G4LogicalVolume(new G4Box("w", 1 * m_, 1 * m_, 1 * m_), m, "w");
    return new G4PVPlacement(nullptr, {}, l, "w", nullptr, false, 0);
  }
  static constexpr double m_ = 1000.0;
};
struct Gun : G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event*) override {}
};
struct Actions : G4VUserActionInitialization {
  void Build() const override { SetUserAction(new Gun); }
};

class Tape : public CLHEP::HepRandomEngine {
 public:
  /// The first `high` numbers are the largest double below 1, the rest are the generator's.
  void Start(std::uint64_t s, int high = 0) { fState = s; fCount = 0; fHigh = high; }
  long Count() const { return fCount; }
  double flat() override {
    if (++fCount <= fHigh) { return 1.0 - 1.0 / 9007199254740992.0; }
    std::uint64_t x = (fState += 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    const double u = double(x >> 11) * (1.0 / 9007199254740992.0);
    return u > 0.0 ? u : 1.0 / 18014398509481984.0;
  }
  void flatArray(const int n, double* v) override { for (int i = 0; i < n; ++i) { v[i] = flat(); } }
  void setSeed(long, int) override {}
  void setSeeds(const long*, int) override {}
  void saveStatus(const char*) const override {}
  void restoreStatus(const char*) override {}
  void showStatus() const override {}
  std::string name() const override { return "Tape"; }

 private:
  std::uint64_t fState = 0;
  long fCount = 0;
  long fHigh = 0;
};

std::FILE* Open(const std::string& dir, const char* name) {
  std::FILE* f = std::fopen((dir + "/" + name).c_str(), "wb");
  if (!f) { std::printf("cannot write %s/%s\n", dir.c_str(), name); std::exit(1); }
  return f;
}

struct Nuclide { int z, a; };

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : ".";
  const int scale = argc > 2 ? std::atoi(argv[2]) : 1;
  const int only = argc > 3 ? std::atoi(argv[3]) : 0;  // this case alone, to see whether Geant4 remembers the ones before
  // Ions are made only inside an initialised run, so there is one, with no event.
  CLHEP::HepRandom::setTheEngine(new CLHEP::MixMaxRng);
  auto* run = new G4RunManager;
  run->SetUserInitialization(new Box);
  run->SetUserInitialization(new QBBC(0));
  run->SetUserInitialization(new Actions);
  run->Initialize();
  run->BeamOn(0);

  // QBBC's own instances, found by name in the particle's inelastic process.
  // The neutron of 11.1.1 has its models inside G4NeutronGeneralProcess: the proton's FTFP is the same object there.
  const auto model_of = [](const G4ParticleDefinition* p) -> G4HadronicInteraction* {
    const auto* list = p->GetProcessManager()->GetProcessList();
    for (G4int i = 0; i < G4int(list->size()); ++i) {
      auto* h = dynamic_cast<G4HadronicProcess*>((*list)[i]);
      if (h == nullptr || h->GetProcessSubType() != fHadronInelastic) { continue; }
      for (auto* m : h->GetHadronicInteractionList()) {
        if (m->GetModelName() == "FTFP") { return m; }
      }
    }
    std::fprintf(stderr, "no FTFP for %s\n", p->GetParticleName().c_str());
    std::exit(1);
  };
  const char* const beams[] = {"proton", "neutron", "pi+", "pi-", "kaon+", "kaon-", "kaon0L", "lambda", "sigma+", "sigma-", "xi0", "xi-", "omega-",
                               "anti_proton", "anti_neutron", "anti_lambda", "anti_sigma+", "anti_sigma-", "anti_xi0", "anti_deuteron", "anti_alpha"};
  const Nuclide ion[] = {{1, 2}, {1, 3}, {2, 3}, {2, 4}, {6, 12}, {8, 16}, {26, 56}};
  const Nuclide target[] = {{1, 1},   {1, 2},   {2, 4},   {4, 9},   {6, 12},   {7, 14},  {8, 16},
                            {13, 27}, {20, 40}, {26, 56}, {29, 63}, {53, 127}, {74, 184}, {82, 208}};

  std::FILE* c = Open(dir, "ftfp_calls_cases.csv");
  std::FILE* p = Open(dir, "ftfp_calls_products.csv");
  std::fprintf(c, "case,projectile,ekin,tz,ta,seed,n_uniforms,alive,n_products,bz,ba\n");
  std::fprintf(p, "case,Z,A,pdg,px,py,pz,e,time_ns\n");
  std::FILE* m = Open(dir, "ftfp_calls_moved.csv");
  std::fprintf(m, "case,digits,n_uniforms,alive,n_products,products\n");
  Tape in;
  auto pick = [&](int n) { return int(in.flat() * n); };
  auto* tape = new Tape;
  auto* own = G4Random::getTheEngine();
  long products = 0, most = 0, most_draws = 0, alive = 0, moved = 0;
  const int n_cases = 12000 * scale;
  std::vector<std::string> event(n_cases);
  const int moves[] = {0, 1, -1, 2, -2, 3, -3, 5, -5, 8, -8, 13, -13, 21, -21, 34, -34, 55, -55, 89, -89};
  for (const int digits : moves) {
  in.Start(11500079);
  for (int i = 0; i < n_cases; ++i) {
    // Three in ten nucleons and pions, two in ten antinucleons, one in ten ions; the antibaryons from 1 MeV, all others where QBBC asks FTFP.
    const bool at_rest = i % 12000 >= 10000;
    const double kind = at_rest ? 0.35 + 0.55 * in.flat() : in.flat();
    const bool is_ion = kind > 0.9;
    const int b = kind < 0.3 ? pick(4) : kind < 0.5 ? 13 + pick(2) : kind < 0.7 && !at_rest ? 4 + pick(9) : 15 + pick(6);
    const Nuclide q = is_ion ? ion[pick(7)] : Nuclide{0, 0};
    const G4ParticleDefinition* beam_particle = is_ion ? G4IonTable::GetIonTable()->GetIon(q.z, q.a, 0.0) : G4ParticleTable::GetParticleTable()->FindParticle(beams[b]);
    const Nuclide t = in.flat() < 0.5 ? target[pick(8)] : target[pick(14)];
    double e = is_ion ? 3000.0 * std::pow(10.0, in.flat()) * q.a : b < 13 ? 3000.0 * std::pow(50.0, in.flat()) : std::pow(30000.0, in.flat());
    if (b >= 19 && !is_ion) { e *= b == 19 ? 2.0 : 4.0; }
    e = at_rest ? 0.0 : e * (1.0 + digits * 2.3e-16);
    auto* model = model_of(!is_ion && b == 1 ? G4ParticleTable::GetParticleTable()->FindParticle("proton") : beam_particle);
    const std::uint64_t seed = 1000003ull * std::uint64_t(i + 1) + 5;
    if ((only != 0 && i + 1 != only) || (digits != 0 && at_rest)) { continue; }
    if (only != 0 && argc > 4) { G4cout.precision(17); model->SetVerboseLevel(std::atoi(argv[4])); }
    G4Random::setTheEngine(own);
    G4DynamicParticle beam(beam_particle, G4ThreeVector(0, 0, 1), e * MeV);
    G4HadProjectile h(beam);
    G4Nucleus nucleus(t.a, t.z);
    G4Random::setTheEngine(tape);
    tape->Start(seed);
    G4HadFinalState* r = model->ApplyYourself(h, nucleus);
    const long draws = tape->Count();
    const int n = int(r->GetNumberOfSecondaries());
    const int on = r->GetStatusChange() == isAlive ? 1 : 0;
    std::string made = std::to_string(draws) + "," + std::to_string(on) + "," + std::to_string(n);
    if (digits == 0) std::fprintf(c, "%d,%d,%.17g,%d,%d,%llu,%ld,%d,%d,%d,%d\n", i + 1, beam_particle->GetPDGEncoding(), e, t.z, t.a,
                 (unsigned long long)seed, draws, on, n, q.z, q.a);
    for (int k = 0; k < n; ++k) {
      const auto* s = r->GetSecondary(k)->GetParticle();
      const auto* d = s->GetDefinition();
      const int a = d->GetBaryonNumber();
      const bool nucleus_or_nucleon = a > 0 && (d->GetParticleType() == "nucleus" || d->GetPDGEncoding() == 2212
                                                || d->GetPDGEncoding() == 2112);
      const auto v = s->Get4Momentum();
      const int z = nucleus_or_nucleon ? int(std::lrint(d->GetPDGCharge())) : 0, code = nucleus_or_nucleon ? 0 : d->GetPDGEncoding();
      made += "," + std::to_string(z) + "/" + std::to_string(nucleus_or_nucleon ? a : 0) + "/" + std::to_string(code);
      if (digits == 0) {
        std::fprintf(p, "%d,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.9g\n", i + 1, z, nucleus_or_nucleon ? a : 0, code, v.px(), v.py(), v.pz(), v.e(),
                     r->GetSecondary(k)->GetTime() / ns);
      }
      delete s;
    }
    r->Clear();
    if (digits == 0) { event[i] = made; } else if (made != event[i]) { ++moved; std::fprintf(m, "%d,%d,%s\n", i + 1, digits, made.c_str()); }
    if (digits != 0) { continue; }
    alive += on;
    products += n;
    most = std::max(most, long(n));
    most_draws = std::max(most_draws, draws);
  }
  }
  std::fclose(m);
  std::fclose(c);
  std::fclose(p);
  G4Random::setTheEngine(own);
  std::printf("DUMP cases %d, unchanged %ld, products %ld, most in one %ld, most random numbers %ld; other events of moved beams %ld\n", n_cases,
              alive, products, most, most_draws, moved);
  return 0;
}
