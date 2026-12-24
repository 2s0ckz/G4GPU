// The oracle of one collision of two hadrons in the Binary cascade: G4Scatterer::Scatter of a running Geant4 on a prescribed
// random sequence (docs/RISK.md V960).
//
//   run.bat <install> <build>/Release/nn_collisions.exe <directory> [times 20,000 collisions]
//
//   nn_collisions.csv   the pair (PDG codes), the first one's kinetic energy, the seed, the cross section, how many random numbers
//                       the collision took, how many particles it made, and the code and energy of each
//
// Nucleon and pion on nucleon, 0.02 to 12 GeV: the invariant mass goes to 5.1 GeV, where every one of the 306 channels
// of G4CollisionNN is open. bic_imr_scatter.csv ends at 5 GeV with 8 sequences of numbers for each pair and energy.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "CLHEP/Random/RandomEngine.h"
#include "G4Box.hh"
#include "G4KineticTrack.hh"
#include "G4KineticTrackVector.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleTable.hh"
#include "G4RunManager.hh"
#include "G4Scatterer.hh"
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
  void Start(std::uint64_t s) { fState = s; fCount = 0; }
  long Count() const { return fCount; }
  double flat() override {
    ++fCount;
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
};

std::FILE* Open(const std::string& dir, const char* name) {
  std::FILE* f = std::fopen((dir + "/" + name).c_str(), "wb");
  if (!f) { std::printf("cannot write %s/%s\n", dir.c_str(), name); std::exit(1); }
  return f;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : ".";
  const int scale = argc > 2 ? std::atoi(argv[2]) : 1;
  CLHEP::HepRandom::setTheEngine(new CLHEP::MixMaxRng);
  auto* run = new G4RunManager;
  run->SetUserInitialization(new Box);
  run->SetUserInitialization(new QBBC(0));
  run->SetUserInitialization(new Actions);
  run->Initialize();
  run->BeamOn(0);

  auto* scatterer = new G4Scatterer;  // never deleted: its destructor empties a static list (V155)
  std::FILE* f = Open(dir, "nn_collisions.csv");
  std::fprintf(f, "case,a,b,ekin,seed,sigma,n_uniforms,n,pdg...\n");
  const int pair[][2] = {{2212, 2212}, {2112, 2112}, {2112, 2212}, {2212, 2112}, {211, 2212},
                         {-211, 2212}, {111, 2212},  {211, 2112},  {-211, 2112}, {111, 2112}};
  Tape in;
  in.Start(7);
  auto* tape = new Tape;
  auto* own = G4Random::getTheEngine();
  auto* table = G4ParticleTable::GetParticleTable();
  for (int i = 0; i < 20000 * scale; ++i) {
    const int k = int(in.flat() * 14) % 10;  // the four pairs of nucleons twice as often
    const auto* a = table->FindParticle(pair[k][0]);
    const auto* b = table->FindParticle(pair[k][1]);
    const double ekin = 20.0 * std::pow(600.0, std::pow(in.flat(), 0.4));  // more of them at high energy
    const double ma = a->GetPDGMass(), mb = b->GetPDGMass(), e = ekin + ma;
    const G4ThreeVector pb(37.0, -29.0, 19.0);
    G4KineticTrack ta(a, 0.0, G4ThreeVector(), G4LorentzVector(0, 0, std::sqrt(e * e - ma * ma), e));
    G4KineticTrack tb(b, 0.0, G4ThreeVector(), G4LorentzVector(pb, std::sqrt(pb.mag2() + mb * mb)));
    const std::uint64_t seed = 1000003ull * std::uint64_t(i + 1) + 5;
    G4Random::setTheEngine(tape);
    const double sigma = scatterer->GetCrossSection(ta, tb);
    tape->Start(seed);
    G4KineticTrackVector* r = scatterer->Scatter(ta, tb);
    const long draws = tape->Count();
    G4Random::setTheEngine(own);
    const int n = r ? int(r->size()) : 0;
    std::fprintf(f, "%d,%d,%d,%.17g,%llu,%.17g,%ld,%d", i + 1, pair[k][0], pair[k][1], ekin,
                 (unsigned long long)seed, sigma, draws, n);
    for (int j = 0; j < n; ++j) {
      std::fprintf(f, ",%d,%.17g", (*r)[j]->GetDefinition()->GetPDGEncoding(), (*r)[j]->Get4Momentum().e());
      delete (*r)[j];
    }
    std::fprintf(f, "\n");
    delete r;
  }
  std::fclose(f);
  std::printf("DUMP nn_collisions\n");
  return 0;
}
