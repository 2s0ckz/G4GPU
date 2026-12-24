// The oracle of the captures and annihilations at rest: whole calls of G4HadronStoppingProcess::AtRestDoIt of a running Geant4 on a
// prescribed random sequence, as dump_bert.cc does it for the cascade.
//
//   dump_stopping.exe <directory> [scale]
//
//   stopping_calls_materials.csv   the materials as the process sees them: every element's atoms and isotopes
//   stopping_calls_cases.csv       particle (PDG code), material, the seed, how many random numbers the call took, its deposit, the number
//                                  of secondaries
//   stopping_calls_products.csv    every secondary, in its order, with its time
//
// The process is the one QBBC gave the particle: choice of atom and isotope, the atomic cascade, a muon's decay in orbit, and Bertini or FTFP
// with its de-excitation.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "CLHEP/Random/RandomEngine.h"
#include "G4Box.hh"
#include "G4DynamicParticle.hh"
#include "G4IonTable.hh"
#include "G4ParticleTable.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4VParticleChange.hh"
#include "G4PVPlacement.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"

namespace {

const char* const kMaterials[] = {"G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_AIR", "G4_POLYETHYLENE", "G4_Al", "G4_Cu", "G4_Pb", "G4_lH2", "G4_TEFLON", "G4_W"};
constexpr int kNumMaterials = 10;

struct Box : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* w = new G4LogicalVolume(new G4Box("w", 1000, 1000, 1000), nist->FindOrBuildMaterial("G4_AIR"), "w");
    auto* top = new G4PVPlacement(nullptr, {}, w, "w", nullptr, false, 0);
    for (int i = 0; i < kNumMaterials; ++i) {
      auto* l = new G4LogicalVolume(new G4Box("b", 10, 10, 10), nist->FindOrBuildMaterial(kMaterials[i]), "b");
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 50. * i), l, "b", w, false, i);
    }
    return top;
  }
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

/// The process QBBC stops this particle with; none is a mistake of this program.
G4VProcess* AtRest(const G4ParticleDefinition* d) {
  const G4ProcessVector* v = d->GetProcessManager()->GetAtRestProcessVector(typeDoIt);
  for (std::size_t k = 0; k < v->size(); ++k) {
    G4VProcess* p = (*v)[int(k)];
    if (p->GetProcessType() == fHadronic) { return p; }
  }
  std::printf("%s has no hadronic process at rest\n", d->GetParticleName().c_str());
  std::exit(1);
}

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

  auto* table = G4ParticleTable::GetParticleTable();
  // Half of them muons, pions and antiprotons.
  const struct { const char* name; double share; } beams[] = {{"mu-", 0.25}, {"pi-", 0.2}, {"kaon-", 0.12}, {"sigma-", 0.07}, {"xi-", 0.05}, {"omega-", 0.04},
                                                              {"anti_proton", 0.12}, {"anti_neutron", 0.04}, {"anti_lambda", 0.03}, {"anti_sigma+", 0.03},
                                                              {"anti_deuteron", 0.03}, {"anti_alpha", 0.02}};
  std::FILE* m = Open(dir, "stopping_calls_materials.csv");
  std::fprintf(m, "material,Z,atoms_per_mm3,natural,A,abundance\n");
  for (int i = 0; i < kNumMaterials; ++i) {
    const auto* mat = G4Material::GetMaterial(kMaterials[i]);
    for (std::size_t k = 0; k < mat->GetNumberOfElements(); ++k) {
      const auto* el = mat->GetElement(int(k));
      for (std::size_t q = 0; q < el->GetNumberOfIsotopes(); ++q) {
        std::fprintf(m, "%d,%d,%.17g,%d,%d,%.17g\n", i, el->GetZasInt(), mat->GetVecNbOfAtomsPerVolume()[k] * mm3, el->GetNaturalAbundanceFlag() ? 1 : 0,
                     el->GetIsotope(int(q))->GetN(), el->GetRelativeAbundanceVector()[q]);
      }
    }
  }
  std::fclose(m);

  std::FILE* c = Open(dir, "stopping_calls_cases.csv");
  std::FILE* p = Open(dir, "stopping_calls_products.csv");
  std::fprintf(c, "case,projectile,material,seed,n_uniforms,deposit,n_products\n");
  std::fprintf(p, "case,Z,A,pdg,px,py,pz,e,time_ns\n");
  Tape in;
  in.Start(11500080);
  auto* tape = new Tape;
  auto* own = G4Random::getTheEngine();
  long products = 0, most = 0, most_draws = 0;
  const int n_cases = 10000 * scale;
  for (int i = 0; i < n_cases; ++i) {
    double u = in.flat();
    int b = 0;
    while (b < 11 && u >= beams[b].share) { u -= beams[b].share; ++b; }
    auto* d = table->FindParticle(beams[b].name);
    const int im = int(in.flat() * kNumMaterials);
    G4VProcess* process = AtRest(d);
    G4Random::setTheEngine(own);
    auto* track = new G4Track(new G4DynamicParticle(d, G4ThreeVector(0, 0, 1), 0.), 0., G4ThreeVector(0, 0, 50. * im));
    G4Step step;
    step.SetTrack(track);
    step.GetPreStepPoint()->SetMaterial(G4Material::GetMaterial(kMaterials[im]));
    step.GetPostStepPoint()->SetMaterial(G4Material::GetMaterial(kMaterials[im]));
    track->SetStep(&step);
    track->SetTrackStatus(fStopButAlive);
    const std::uint64_t seed = 1000003ull * std::uint64_t(i + 1) + 5;
    G4Random::setTheEngine(tape);
    tape->Start(seed);
    G4VParticleChange* r = process->AtRestDoIt(*track, step);
    const long draws = tape->Count();
    const int n = r->GetNumberOfSecondaries();
    std::fprintf(c, "%d,%d,%d,%llu,%ld,%.17g,%d\n", i + 1, d->GetPDGEncoding(), im, (unsigned long long)seed, draws, r->GetLocalEnergyDeposit(), n);
    for (int k = 0; k < n; ++k) {
      G4Track* t = r->GetSecondary(k);
      const auto* s = t->GetDynamicParticle();
      const auto* sd = s->GetDefinition();
      const int a = sd->GetBaryonNumber();
      const bool nucleus_or_nucleon = a > 0 && (sd->GetParticleType() == "nucleus" || sd->GetPDGEncoding() == 2212 || sd->GetPDGEncoding() == 2112);
      const auto v = s->Get4Momentum();
      std::fprintf(p, "%d,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n", i + 1, nucleus_or_nucleon ? int(std::lrint(sd->GetPDGCharge())) : 0,
                   nucleus_or_nucleon ? a : 0, nucleus_or_nucleon ? 0 : sd->GetPDGEncoding(), v.px(), v.py(), v.pz(), v.e(), t->GetGlobalTime() / ns);
      delete t;
    }
    r->Clear();
    delete track;
    products += n;
    most = std::max(most, long(n));
    most_draws = std::max(most_draws, draws);
  }
  std::fclose(c);
  std::fclose(p);
  G4Random::setTheEngine(own);
  std::printf("DUMP cases %d, products %ld, most in one %ld, most random numbers %ld\n", n_cases,
              products, most, most_draws);
  return 0;
}
