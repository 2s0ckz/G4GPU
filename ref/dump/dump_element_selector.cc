// P52: which element of a compound each electromagnetic model of QBBC takes, and where on [0, 1] the choice
// changes hands.
//
//   element_selector.csv   particle,process,model,material,cut_MeV,energy_MeV,i,Z,threshold
//       `threshold` is the largest uniform for which G4VEmModel::SelectTargetAtom returns element i or an
//       earlier one, found by bisection on the uniform: G4EmElementSelector's own interpolated value, to a
//       rounding, for all elements but the last. The models are the ones QBBC's processes hold, with the
//       selectors they were initialised with. `cut` is the gamma cut. tests/test_element_selector.cu gives the
//       port the same energies. G4LivermorePhotoElectricModel is not here: it asks the material and not the
//       couple, so its shares are the cross sections at the energy.
#include "dump_registry.hh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "CLHEP/Random/RandomEngine.h"
#include "G4Element.hh"
#include "G4GammaGeneralProcess.hh"
#include "G4Material.hh"
#include "G4MaterialCutsCouple.hh"
#include "G4ParticleTable.hh"
#include "G4ProcessManager.hh"
#include "G4ProductionCutsTable.hh"
#include "G4SystemOfUnits.hh"
#include "G4VEmModel.hh"
#include "G4VEmProcess.hh"
#include "G4VEnergyLossProcess.hh"
#include "Randomize.hh"

namespace {

class Fixed : public CLHEP::HepRandomEngine {
 public:
  double flat() override { return x; }
  void flatArray(const int size, double* vect) override {
    for (int i = 0; i < size; ++i) { vect[i] = x; }
  }
  void setSeed(long, int) override {}
  void setSeeds(const long*, int) override {}
  void saveStatus(const char[]) const override {}
  void restoreStatus(const char[]) override {}
  void showStatus() const override {}
  std::string name() const override { return "Fixed"; }
  double x = 0;
};

G4VEmModel* model_of(const G4ParticleDefinition* part, const char* process, int im) {
  G4VProcess* p = part->GetProcessManager()->GetProcess(process);
  if (p == nullptr) {  // the photon's processes are inside the general one
    auto* general = dynamic_cast<G4VEmProcess*>(part->GetProcessManager()->GetProcess("GammaGeneralProc"));
    if (general != nullptr) { p = general->GetEmProcess(process); }
  }
  if (auto* e = dynamic_cast<G4VEmProcess*>(p)) { return e->EmModel(im); }
  if (auto* e = dynamic_cast<G4VEnergyLossProcess*>(p)) { return e->EmModel(im); }
  return nullptr;
}

void dump_element_selector(const DumpContext& ctx) {
  const G4ProductionCutsTable* t = G4ProductionCutsTable::GetProductionCutsTable();
  const std::vector<G4double>* cuts = t->GetEnergyCutsVector(idxG4GammaCut);
  FILE* f = std::fopen("element_selector.csv", "w");
  if (f == nullptr) { return; }
  std::fprintf(f, "particle,process,model,material,cut_MeV,energy_MeV,i,Z,threshold\n");
  Fixed fixed;
  CLHEP::HepRandomEngine* saved = CLHEP::HepRandom::getTheEngine();
  CLHEP::HepRandom::setTheEngine(&fixed);
  const struct { const char* particle; const char* process; } ask[] = {
      {"e-", "eBrem"}, {"e+", "eBrem"}, {"gamma", "conv"}, {"gamma", "Rayl"}, {"e-", "CoulombScat"},
      {"mu-", "CoulombScat"}, {"pi+", "CoulombScat"}, {"kaon+", "CoulombScat"}, {"proton", "CoulombScat"},
      {"mu-", "muBrems"}, {"mu-", "muPairProd"}, {"pi+", "hBrems"}, {"pi+", "hPairProd"},
      {"kaon+", "hBrems"}, {"kaon+", "hPairProd"}, {"proton", "hBrems"}, {"proton", "hPairProd"}};
  for (const auto& q : ask) {
    const G4ParticleDefinition* part = G4ParticleTable::GetParticleTable()->FindParticle(q.particle);
    for (int im = 0; im < 2; ++im) {
      G4VEmModel* model = model_of(part, q.process, im);
      if (model == nullptr) {
        if (im == 0) { std::printf("no %s of %s\n", q.process, q.particle); }
        continue;
      }
      for (G4Material* m : ctx.materials) {
        const G4MaterialCutsCouple* couple = nullptr;
        double cut = 0;
        for (std::size_t i = 0; i < t->GetTableSize(); ++i) {
          const G4MaterialCutsCouple* c = t->GetMaterialCutsCouple(static_cast<G4int>(i));
          if (c->GetMaterial() == m) { couple = c; cut = (*cuts)[i]; break; }
        }
        if (couple == nullptr || m->GetNumberOfElements() < 2) { continue; }
        const G4ElementVector* els = m->GetElementVector();
        const int n = static_cast<int>(els->size());
        const auto index = [&](double e, double x) {
          fixed.x = x;
          const G4Element* el = model->SelectTargetAtom(couple, part, e, std::log(e), cut, e);
          int i = 0;
          while (i < n - 1 && (*els)[i] != el) { ++i; }
          return i;
        };
        const bool ebrem = std::string(q.process) == "eBrem";
        const double lo = std::max(ebrem ? cut * 1.0001 : 1 * keV, model->LowEnergyLimit());
        const double hi = model->HighEnergyLimit();
        for (int k = 0; k <= 40; ++k) {
          const double e = (k == 40) ? hi : lo * std::exp(std::log(hi / lo) * k / 40);
          for (int i = 0; i < n - 1; ++i) {
            double a = 0, b = 1;  // index(a) <= i < index(b)
            for (int s = 0; s < 60; ++s) {
              const double c = 0.5 * (a + b);
              (index(e, c) <= i ? a : b) = c;
            }
            std::fprintf(f, "%s,%s,%d,%s,%.17g,%.17g,%d,%d,%.17g\n", q.particle, q.process, im,
                         m->GetName().c_str(), cut / MeV, e / MeV, i, (*els)[i]->GetZasInt(), a);
          }
        }
      }
    }
  }
  CLHEP::HepRandom::setTheEngine(saved);
  std::fclose(f);
}

}  // namespace

G4GPU_REGISTER_DUMP("element_selector", "element_selector.csv", dump_element_selector);
