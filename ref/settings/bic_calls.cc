// The oracle of the Binary cascade of nucleons and pions: whole calls of G4BinaryCascade::ApplyYourself of a running Geant4 on a
// prescribed random sequence.
//
//   run.bat <install> <build>/Release/bic_calls.exe <directory> [times 14,000 calls]
//
//   bic_calls_cases.csv      projectile (PDG code), target, energy, the seed, how many random numbers the call took, whether
//                            the primary went on unchanged, and how many secondaries it made
//   bic_calls_products.csv   every secondary, in its order
//
// 8,000 calls of protons, neutrons and charged pions of 15 to 1,500 MeV, where QBBC gives them to this model, on H to Pb, and 6,000 below 15 MeV, neutrons from 0.025 eV. Nucleons below 45 MeV
// go to the precompound model in one step; hydrogen has a loop of its own (Propagate1H1).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "CLHEP/Random/RandomEngine.h"
#include "G4BinaryCascade.hh"
#include "G4Box.hh"
#include "G4DynamicParticle.hh"
#include "G4ExcitationHandler.hh"
#include "G4HadFinalState.hh"
#include "G4HadProjectile.hh"
#include "G4IonTable.hh"
#include "G4ParticleTable.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4Nucleus.hh"
#include "G4PVPlacement.hh"
#include "G4PreCompoundModel.hh"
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

  auto* model = new G4BinaryCascade(new G4PreCompoundModel(new G4ExcitationHandler()));
  const char* const beams[] = {"proton", "neutron", "pi+", "pi-"};
  const Nuclide target[] = {{1, 1},   {1, 2},   {2, 4},   {4, 9},   {6, 12},   {7, 14},  {8, 16},
                            {13, 27}, {20, 40}, {26, 56}, {29, 63}, {53, 127}, {74, 184}, {82, 208}};

  std::FILE* c = Open(dir, "bic_calls_cases.csv");
  std::FILE* p = Open(dir, "bic_calls_products.csv");
  std::fprintf(c, "case,projectile,ekin,tz,ta,seed,n_uniforms,alive,n_products\n");
  std::fprintf(p, "case,Z,A,pdg,px,py,pz,e,time_ns\n");
  Tape in;
  in.Start(11500077);
  auto pick = [&](int n) { return int(in.flat() * n); };
  auto* tape = new Tape;
  auto* own = G4Random::getTheEngine();
  long products = 0, most = 0, most_draws = 0, alive = 0;
  const Nuclide slow[] = {{3, 6}, {5, 10}, {5, 11}, {7, 14}, {8, 17}, {15, 31}, {17, 35}, {20, 44}};
  const int n_fast = 8000 * scale, n_cases = n_fast + 6000 * scale;
  for (int i = 0; i < n_cases; ++i) {
    // Below 15 MeV after the others: neutrons half of the time, from 0.025 eV; some on the nuclides that react with slow ones.
    const bool low = i >= n_fast;
    auto* beam_particle = G4ParticleTable::GetParticleTable()->FindParticle(beams[low && in.flat() < 0.33 ? 1 : pick(4)]);
    // Two thirds on the nuclides of tissue and shielding plastics.
    const Nuclide t = low && in.flat() < 0.2 ? slow[pick(8)] : in.flat() < 0.67 ? target[pick(8)] : target[pick(14)];
    const bool neutron = beam_particle->GetPDGEncoding() == 2112;
    double e = !low ? 15.0 * std::pow(100.0, in.flat())
                     : neutron && in.flat() < 0.25 ? 2.5e-8 * std::pow(4e7, in.flat()) : (neutron ? 1.0 : 0.1) * std::pow(neutron ? 15.0 : 150.0, in.flat());
    // G4PARTICLEXS has no reaction of a proton on He4 below 7.3 MeV. Asked for one all the same, Geant4 gives a Li5 lighter than its ground state.
    if (beam_particle->GetPDGEncoding() == 2212 && t.a == 4 && e < 7.33) { e += 7.33; }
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
    std::fprintf(c, "%d,%d,%.17g,%d,%d,%llu,%ld,%d,%d\n", i + 1, beam_particle->GetPDGEncoding(), e, t.z, t.a,
                 (unsigned long long)seed, draws, on, n);
    for (int k = 0; k < n; ++k) {
      const auto* s = r->GetSecondary(k)->GetParticle();
      const auto* d = s->GetDefinition();
      const int a = d->GetBaryonNumber();
      const bool nucleus_or_nucleon = a > 0 && (d->GetParticleType() == "nucleus" || d->GetPDGEncoding() == 2212
                                                || d->GetPDGEncoding() == 2112);
      const auto v = s->Get4Momentum();
      std::fprintf(p, "%d,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.9g\n", i + 1,
                   nucleus_or_nucleon ? int(std::lrint(d->GetPDGCharge())) : 0, nucleus_or_nucleon ? a : 0,
                   nucleus_or_nucleon ? 0 : d->GetPDGEncoding(), v.px(), v.py(), v.pz(), v.e(), r->GetSecondary(k)->GetTime() / ns);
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
