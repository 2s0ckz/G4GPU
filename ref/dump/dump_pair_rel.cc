// P52: G4PairProductionRelModel::SampleSecondaries, event for event.
//
//   pair_rel_tape.csv   material,radlen_mm,energy_MeV,event,Z,draws,e_kin_MeV,p_kin_MeV,
//                       eux,euy,euz,pux,puy,puz
//       the pair the model makes from a photon along (0.6, 0, 0.8) when its engine is `Tape(event)`
//       below: the first uniform chooses the element (written as Z), the rest is the energy split,
//       which of the two gets it, and G4ModifiedTsai's directions. The port's sampler is given the
//       same uniforms. Above 100 GeV the split is LPM-suppressed, and that branch had no comparison
//       with Geant4 before (docs/RISK.md V1048).
#include "dump_registry.hh"

#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "CLHEP/Random/RandomEngine.h"
#include "G4DataVector.hh"
#include "G4DynamicParticle.hh"
#include "G4Element.hh"
#include "G4Gamma.hh"
#include "G4Material.hh"
#include "G4MaterialCutsCouple.hh"
#include "G4PairProductionRelModel.hh"
#include "G4ProductionCutsTable.hh"
#include "G4SystemOfUnits.hh"
#include "Randomize.hh"

namespace {

// splitmix64; tests/test_pair_tape.cu holds the same lines.
class Tape : public CLHEP::HepRandomEngine {
 public:
  void start(std::uint64_t event) { x_ = event * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull; n = 0; }
  double flat() override {
    ++n;
    x_ += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = x_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) / 9007199254740992.0;
  }
  void flatArray(const int size, double* vect) override {
    for (int i = 0; i < size; ++i) { vect[i] = flat(); }
  }
  void setSeed(long, int) override {}
  void setSeeds(const long*, int) override {}
  void saveStatus(const char[]) const override {}
  void restoreStatus(const char[]) override {}
  void showStatus() const override {}
  std::string name() const override { return "Tape"; }
  int n = 0;

 private:
  std::uint64_t x_ = 0;
};

void dump_pair_rel(const DumpContext& ctx) {
  const G4ProductionCutsTable* t = G4ProductionCutsTable::GetProductionCutsTable();
  // The model G4GammaConversion makes for itself, with its own element selectors.
  auto* model = new G4PairProductionRelModel();
  model->SetLowEnergyLimit(1.1 * MeV);
  model->SetHighEnergyLimit(100. * TeV);
  G4DataVector cuts;
  for (double c : *t->GetEnergyCutsVector(idxG4ElectronCut)) { cuts.push_back(c); }
  model->Initialise(G4Gamma::Gamma(), cuts);

  FILE* f = std::fopen("pair_rel_tape.csv", "w");
  if (f == nullptr) { return; }
  std::fprintf(f, "material,radlen_mm,energy_MeV,event,Z,draws,e_kin_MeV,p_kin_MeV,"
                  "eux,euy,euz,pux,puy,puz\n");
  // 100 TeV is the model's limit in Geant4, and at 90 TeV the suppression changes 1 pair in 100 in these
  // materials; the two energies above it are there to work the suppression functions at every s.
  const double energies[] = {1.5, 5., 60., 1e4, 9.9e4, 1.01e5, 3e5, 1e6, 1e7, 9e7, 1e9, 1e11};
  Tape tape;
  CLHEP::HepRandomEngine* saved = CLHEP::HepRandom::getTheEngine();
  CLHEP::HepRandom::setTheEngine(&tape);
  std::uint64_t event = 0;
  for (G4Material* m : ctx.materials) {
    const G4MaterialCutsCouple* couple = nullptr;
    for (std::size_t i = 0; i < t->GetTableSize(); ++i) {
      const G4MaterialCutsCouple* c = t->GetMaterialCutsCouple(static_cast<G4int>(i));
      if (c->GetMaterial() == m) { couple = c; break; }
    }
    if (couple == nullptr) { continue; }
    for (double e : energies) {
      for (int k = 0; k < 400; ++k) {
        ++event;
        tape.start(event);
        std::vector<G4DynamicParticle*> out;
        G4DynamicParticle dp(G4Gamma::Gamma(), G4ThreeVector(0.6, 0., 0.8), e * MeV);
        model->SampleSecondaries(&out, couple, &dp, 0., DBL_MAX);
        if (out.size() != 2) { continue; }
        const G4ThreeVector a = out[0]->GetMomentumDirection(), b = out[1]->GetMomentumDirection();
        std::fprintf(f, "%s,%.17g,%.17g,%llu,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                     m->GetName().c_str(), m->GetRadlen() / mm, e, (unsigned long long)event,
                     model->GetCurrentElement()->GetZasInt(), tape.n,
                     out[0]->GetKineticEnergy() / MeV, out[1]->GetKineticEnergy() / MeV, a.x(), a.y(),
                     a.z(), b.x(), b.y(), b.z());
        for (auto* d : out) { delete d; }
      }
    }
  }
  CLHEP::HepRandom::setTheEngine(saved);
  std::fclose(f);
}

}  // namespace

G4GPU_REGISTER_DUMP("pair_rel", "pair_rel_tape.csv", dump_pair_rel);
