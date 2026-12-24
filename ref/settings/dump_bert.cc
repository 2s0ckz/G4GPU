// Whole calls of the Bertini cascade, G4CascadeInterface::ApplyYourself, of the Geant4 this is built with, on given random numbers.
// tests/test_bert_calls.cu replays each one in the engine.
//
//   dump_bert.exe <directory> [scale] [one case only]
//   bert_calls_cases.csv      as bert_calls_cases.csv (dump_bic_calls.cc)
//   bert_calls_products.csv   every secondary, in its order
//
// Nucleons of 1 to 6 GeV and pions of 1 to 12, kaons and hyperons to 6, photons of 10 MeV to 6 GeV, on H to Pb: where QBBC and
// G4EmExtraPhysics give them to this model. Then slow ones of each, which come out of captures and of FTFP's strings, and pi-, K- and
// Sigma- at rest, as G4HadronicAbsorptionBertini sends them.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "CLHEP/Random/RandomEngine.h"
#include "G4CascadeInterface.hh"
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

  auto* own_deexcitation = new G4CascadeInterface;
  auto* precompound = new G4CascadeInterface;
  precompound->usePreCompoundDeexcitation();
  const char* const beams[] = {"proton", "neutron", "pi+", "pi-", "kaon+", "kaon-", "kaon0L", "kaon0S", "lambda", "sigma+", "sigma-", "xi0", "xi-", "omega-", "gamma"};
  const Nuclide target[] = {{1, 1},   {1, 2},   {2, 4},   {4, 9},   {6, 12},   {7, 14},  {8, 16},
                            {13, 27}, {20, 40}, {26, 56}, {29, 63}, {53, 127}, {74, 184}, {82, 208}};

  std::FILE* c = Open(dir, "bert_calls_cases.csv");
  std::FILE* p = Open(dir, "bert_calls_products.csv");
  std::fprintf(c, "case,projectile,ekin,tz,ta,seed,n_uniforms,alive,n_products,precompound\n");
  std::fprintf(p, "case,Z,A,pdg,px,py,pz,e\n");
  Tape in;
  in.Start(11500078);
  auto pick = [&](int n) { return int(in.flat() * n); };
  auto* tape = new Tape;
  auto* own = G4Random::getTheEngine();
  long products = 0, most = 0, most_draws = 0, alive = 0;
  const int n_cases = 10000 * scale;
  for (int i = 0; i < n_cases; ++i) {
    // Half of them nucleons and pions; one in eight slow or at rest.
    const int b = in.flat() < 0.5 ? pick(4) : 4 + pick(11);
    const bool slow = in.flat() < 0.125, gamma = b == 14;
    auto* beam_particle = G4ParticleTable::GetParticleTable()->FindParticle(beams[b]);
    Nuclide t = in.flat() < 0.5 ? target[pick(8)] : target[pick(14)];
    // A photon on hydrogen and deuterium goes to another class.
    if (gamma && t.a < 3) { t = target[4]; }
    const double top = b == 2 || b == 3 ? 12.0 : 6.0;
    double e = gamma ? 10.0 * std::pow(600.0, in.flat()) : slow ? 1.0 * std::pow(1000.0, in.flat()) : 1000.0 * std::pow(top, in.flat());
    if (slow && (b == 3 || b == 5 || b == 10) && in.flat() < 0.5) { e = 0.0; }
    // G4HadronInelasticQBBC gives the nucleons' and the pions' instance the precompound model, the others keep Bertini's own evaporators.
    const bool pre = b < 4 && in.flat() < 0.75;
    auto* model = pre ? precompound : own_deexcitation;
    const std::uint64_t seed = 1000003ull * std::uint64_t(i + 1) + 5;
    if (only != 0 && i + 1 != only) { continue; }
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
    std::fprintf(c, "%d,%d,%.17g,%d,%d,%llu,%ld,%d,%d,%d\n", i + 1, beam_particle->GetPDGEncoding(), e, t.z, t.a,
                 (unsigned long long)seed, draws, on, n, pre ? 1 : 0);
    for (int k = 0; k < n; ++k) {
      const auto* s = r->GetSecondary(k)->GetParticle();
      const auto* d = s->GetDefinition();
      const int a = d->GetBaryonNumber();
      const bool nucleus_or_nucleon = a > 0 && (d->GetParticleType() == "nucleus" || d->GetPDGEncoding() == 2212
                                                || d->GetPDGEncoding() == 2112);
      const auto v = s->Get4Momentum();
      std::fprintf(p, "%d,%d,%d,%d,%.17g,%.17g,%.17g,%.17g\n", i + 1,
                   nucleus_or_nucleon ? int(std::lrint(d->GetPDGCharge())) : 0, nucleus_or_nucleon ? a : 0,
                   nucleus_or_nucleon ? 0 : d->GetPDGEncoding(), v.px(), v.py(), v.pz(), v.e());
      delete s;
    }
    r->Clear();
    alive += on;
    products += n;
    most = std::max(most, long(n));
    most_draws = std::max(most_draws, draws);
  }
  std::fclose(c);
  std::fclose(p);
  G4Random::setTheEngine(own);
  std::printf("DUMP cases %d, unchanged %ld, products %ld, most in one %ld, most random numbers %ld\n", n_cases,
              alive, products, most, most_draws);
  return 0;
}
