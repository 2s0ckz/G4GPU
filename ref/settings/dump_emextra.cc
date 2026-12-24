// The oracle of the photon's and the leptons' reactions: whole calls of their models of a running Geant4 on a prescribed random sequence,
// as dump_bert.cc does it for the cascade.
//
//   dump_emextra.exe <directory> [scale]
//
//   emextra_calls_cases.csv      model, projectile (PDG code), target, energy, the seed, how many random numbers the call took, whether the
//                                primary goes on, its energy and direction, and how many secondaries
//   emextra_calls_products.csv   every secondary, in its order
//
// Models: 0 G4LowEGammaNuclearModel, photons of 2 to 200 MeV; 1 G4CascadeInterface with a photon on hydrogen and deuterium, which it gives to
// G4LightTargetCollider; 2 G4ElectroVDNuclearModel; 3 G4MuonVDNuclearModel. The leptons stay below 9.9 GeV: from a virtual photon of 10 GeV
// on both make a pi0 for FTFP, and the engine refuses that by name.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "CLHEP/Random/RandomEngine.h"
#include "G4CascadeInterface.hh"
#include "G4ElectroVDNuclearModel.hh"
#include "G4LowEGammaNuclearModel.hh"
#include "G4MuonVDNuclearModel.hh"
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
  // Ions are made only inside an initialised run, so there is one, with no event.
  CLHEP::HepRandom::setTheEngine(new CLHEP::MixMaxRng);
  auto* run = new G4RunManager;
  run->SetUserInitialization(new Box);
  run->SetUserInitialization(new QBBC(0));
  run->SetUserInitialization(new Actions);
  run->Initialize();
  run->BeamOn(0);

  G4HadronicInteraction* const models[] = {new G4LowEGammaNuclearModel, new G4CascadeInterface, new G4ElectroVDNuclearModel,
                                           new G4MuonVDNuclearModel};
  const Nuclide target[] = {{1, 1},   {1, 2},   {2, 4},   {4, 9},   {6, 12},   {7, 14},  {8, 16},
                            {13, 27}, {20, 40}, {26, 56}, {29, 63}, {53, 127}, {74, 184}, {82, 208}};

  std::FILE* c = Open(dir, "emextra_calls_cases.csv");
  std::FILE* p = Open(dir, "emextra_calls_products.csv");
  std::fprintf(c, "case,model,projectile,ekin,tz,ta,seed,n_uniforms,alive,on_ekin,on_x,on_y,on_z,n_products\n");
  std::fprintf(p, "case,Z,A,pdg,px,py,pz,e\n");
  Tape in;
  in.Start(11500079);
  auto pick = [&](int n) { return int(in.flat() * n); };
  auto* tape = new Tape;
  auto* own = G4Random::getTheEngine();
  long products = 0, most = 0, most_draws = 0, alive = 0;
  const int n_cases = 10000 * scale;
  for (int i = 0; i < n_cases; ++i) {
    const double kind = in.flat();
    const int m = kind < 0.3 ? 0 : kind < 0.4 ? 1 : kind < 0.7 ? 2 : 3;
    const char* const name = m < 2 ? "gamma" : in.flat() < 0.5 ? (m == 2 ? "e-" : "mu-") : (m == 2 ? "e+" : "mu+");
    auto* beam_particle = G4ParticleTable::GetParticleTable()->FindParticle(name);
    Nuclide t = in.flat() < 0.5 ? target[pick(8)] : target[pick(14)];
    if (m == 1) { t = target[pick(2)]; }
    // G4GammaNuclearXS and G4PhotoNuclearCrossSection have nothing for a photon below 2 MeV.
    const double low[] = {2., 200., 100., 500.}, top[] = {200., 6000., 9900., 9790.};
    const double e = low[m] * std::pow(top[m] / low[m], in.flat());
    auto* model = models[m];
    const std::uint64_t seed = 1000003ull * std::uint64_t(i + 1) + 5;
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
    const auto on_dir = r->GetMomentumChange();
    std::fprintf(c, "%d,%d,%d,%.17g,%d,%d,%llu,%ld,%d,%.17g,%.17g,%.17g,%.17g,%d\n", i + 1, m, beam_particle->GetPDGEncoding(), e, t.z, t.a,
                 (unsigned long long)seed, draws, on, on ? r->GetEnergyChange() : 0., on ? on_dir.x() : 0., on ? on_dir.y() : 0.,
                 on ? on_dir.z() : 0., n);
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
