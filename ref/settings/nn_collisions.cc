// The oracle of one collision of two hadrons in the Binary cascade: G4Scatterer::Scatter of a running Geant4 on a prescribed
// random sequence (docs/RISK.md V960).
//
//   run.bat <install> <build>/Release/nn_collisions.exe <directory> [times 20,000 collisions]
//
//   nn_collisions.csv   the pair (PDG codes), the first one's mass and kinetic energy, the seed, the cross section, how many random numbers
//                       the collision took, how many particles it made, and the code and energy of each
//   resonance_decays.csv   the same of G4DecayKineticTracks on one resonance: its code, its mass, its momentum along z; the
//                       list is decayed to the end, so a daughter that is a resonance decays too
//
// Nucleon and pion on nucleon, 0.02 to 12 GeV: the invariant mass goes to 5.1 GeV, where every one of the 306 channels
// of G4CollisionNN is open. Then a fourth as many of the other mesons, rho to K, on nucleons. bic_imr_scatter.csv ends at 5 GeV with 8 sequences of numbers for each pair and energy.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "CLHEP/Random/RandomEngine.h"
#include "G4Box.hh"
#include "G4DecayKineticTracks.hh"
#include "G4DecayTable.hh"
#include "G4HadronicException.hh"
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
  std::fprintf(f, "case,a,b,mass,ekin,seed,sigma,n_uniforms,n,pdg...\n");
  const int pair[][2] = {{2212, 2212}, {2112, 2112}, {2112, 2212}, {2212, 2112}, {211, 2212},
                         {-211, 2212}, {111, 2212},  {211, 2112},  {-211, 2112}, {111, 2112}};
  // What the resonances of the cascade decay to, besides pions (V961); a K0 is a K0S or a K0L in a G4KineticTrack.
  const int meson[] = {113, 213, -213, 223, 221, 331, 333, 225, 115, 130, 310, 321, -321, 313, -313, 323, -323};
  Tape in;
  in.Start(7);
  auto* tape = new Tape;
  auto* own = G4Random::getTheEngine();
  auto* table = G4ParticleTable::GetParticleTable();
  for (int i = 0; i < 25000 * scale; ++i) {
    const bool other = i >= 20000 * scale;
    const int k = int(in.flat() * 14) % 10;  // the four pairs of nucleons twice as often
    const auto* a = table->FindParticle(other ? meson[int(in.flat() * 17)] : pair[k][0]);
    const auto* b = table->FindParticle(pair[k][1]);
    const double ekin = 20.0 * std::pow(600.0, std::pow(in.flat(), 0.4));  // more of them at high energy
    const double pole = a->GetPDGMass(), mb = b->GetPDGMass();
    const double ma = other && a->IsShortLived() ? pole * (0.7 + 0.6 * in.flat()) : pole, e = ekin + ma;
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
    std::fprintf(f, "%d,%d,%d,%.17g,%.17g,%llu,%.17g,%ld,%d", i + 1, a->GetPDGEncoding(), b->GetPDGEncoding(), ma, ekin,
                 (unsigned long long)seed, sigma, draws, n);
    for (int j = 0; j < n; ++j) {
      std::fprintf(f, ",%d,%.17g", (*r)[j]->GetDefinition()->GetPDGEncoding(), (*r)[j]->Get4Momentum().e());
      delete (*r)[j];
    }
    std::fprintf(f, "\n");
    delete r;
  }
  std::fclose(f);

  // Every short-lived hadron that decays, 0.3 to 4 GeV of mass: the cascade gives a resonance what the collision leaves it.
  f = Open(dir, "resonance_decays.csv");
  std::fprintf(f, "case,pdg,mass,pz,seed,n_uniforms,n,pdg...\n");
  std::vector<const G4ParticleDefinition*> hadron;
  for (int k = 0; k < table->entries(); ++k) {
    const auto* d = table->GetParticle(k);
    if (d->IsShortLived() && d->GetDecayTable() && std::abs(d->GetPDGEncoding()) > 100) { hadron.push_back(d); }
  }
  std::sort(hadron.begin(), hadron.end(), [](auto* x, auto* y) { return x->GetPDGEncoding() < y->GetPDGEncoding(); });
  for (int i = 0; i < 40000 * scale; ++i) {
    const auto* d = hadron[std::size_t(in.flat() * double(hadron.size()))];
    // Half of them near the pole, half anywhere above.
    const double pole = d->GetPDGMass(), low = pole - 0.8 * std::min(d->GetPDGWidth(), 0.5 * pole), high = 4000.0;
    const double mass = in.flat() < 0.5 ? low + 2.0 * (pole - low) * in.flat() : low + (high - low) * in.flat();
    const double pz = 3000.0 * in.flat();
    const std::uint64_t seed = 1000033ull * std::uint64_t(i + 1) + 7;
    auto* list = new G4KineticTrackVector;
    list->push_back(new G4KineticTrack(d, 0.0, G4ThreeVector(), G4LorentzVector(0, 0, pz, std::sqrt(pz * pz + mass * mass))));
    tape->Start(seed);
    G4Random::setTheEngine(tape);
    int n = 0;
    try {
      G4DecayKineticTracks decay(list);
      n = int(list->size());
    } catch (const G4HadronicException&) { n = -1; }
    const long draws = tape->Count();
    G4Random::setTheEngine(own);
    std::fprintf(f, "%d,%d,%.17g,%.17g,%llu,%ld,%d", i + 1, d->GetPDGEncoding(), mass, pz, (unsigned long long)seed, draws, n);
    for (int j = 0; j < n; ++j) {
      std::fprintf(f, ",%d,%.17g", (*list)[j]->GetDefinition()->GetPDGEncoding(), (*list)[j]->Get4Momentum().e());
    }
    std::fprintf(f, "\n");
  }
  std::fclose(f);
  std::printf("DUMP nn_collisions\n");
  return 0;
}
