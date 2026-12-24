// The energy-loss fluctuation of eIoni, muIoni and hIoni, asked from the process's own model.
//
// Which class that is, is Geant4's to say and is written into every row: the port had
// G4UniversalFluctuation for all of them until V929, because that is G4EmParameters' default, while
// G4EmStandardPhysics sets another. So the model comes from SelectModelForMaterial at the row's energy, as
// G4VEnergyLossProcess::AlongStepDoIt has it, and never from a `new`.
//
// Each sample's uniforms are a formula of (row, sample, count) - tests/test_loss_fluct.cu has the same one -
// so the port is compared draw by draw and not by distribution.
#include "dump_registry.hh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "CLHEP/Random/RandomEngine.h"
#include "G4DynamicParticle.hh"
#include "G4Material.hh"
#include "G4MaterialCutsCouple.hh"
#include "G4NistManager.hh"
#include "G4ParticleTable.hh"
#include "G4ProcessManager.hh"
#include "G4ProductionCuts.hh"
#include "G4ProductionCutsTable.hh"
#include "G4VEmFluctuationModel.hh"
#include "G4VEmModel.hh"
#include "G4VEnergyLossProcess.hh"
#include "Randomize.hh"

namespace {

class FormulaEngine : public CLHEP::HepRandomEngine {
 public:
  std::uint64_t key = 0;
  int drawn = 0;
  double flat() override {  // splitmix64
    std::uint64_t z = key + 0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(++drawn);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) / 9007199254740992.0;
  }
  void flatArray(const int n, double* v) override {
    for (int i = 0; i < n; ++i) { v[i] = flat(); }
  }
  void setSeed(long, int) override {}
  void setSeeds(const long*, int) override {}
  void saveStatus(const char[]) const override {}
  void restoreStatus(const char[]) override {}
  void showStatus() const override {}
  std::string name() const override { return "FormulaEngine"; }
};

void dump_loss_fluct(const DumpContext&) {
  constexpr int kSamples = 8;
  FILE* f = std::fopen("loss_fluct.csv", "w");
  std::fprintf(f, "material,particle,model,energy,tcut,tmax,length,mean");
  for (int i = 0; i < kSamples; ++i) { std::fprintf(f, ",loss%d,draws%d", i, i); }
  std::fprintf(f, "\n");

  CLHEP::HepRandomEngine* before = G4Random::getTheEngine();
  FormulaEngine engine;
  G4Random::setTheEngine(&engine);
  const auto* couples = G4ProductionCutsTable::GetProductionCutsTable();
  std::uint64_t row = 0;
  G4ProductionCuts lead_cuts;
  const G4MaterialCutsCouple lead(G4NistManager::Instance()->FindOrBuildMaterial("G4_Pb"), &lead_cuts);
  for (const char* name : {"e-", "e+", "mu-", "mu+", "pi-", "pi+", "kaon-", "kaon+", "proton", "anti_proton"}) {
    const G4ParticleDefinition* p = G4ParticleTable::GetParticleTable()->FindParticle(name);
    G4VEnergyLossProcess* ioni = nullptr;
    const G4ProcessVector& list = *p->GetProcessManager()->GetProcessList();
    for (std::size_t i = 0; i < list.size(); ++i) {
      auto* q = dynamic_cast<G4VEnergyLossProcess*>(list[static_cast<G4int>(i)]);
      if (q != nullptr && q->IsIonisationProcess()) { ioni = q; }
    }
    if (ioni == nullptr) { std::printf("loss_fluct: %s has no ionisation\n", name); continue; }
    std::size_t water = 0;
    for (std::size_t c = 0; c < couples->GetTableSize(); ++c) {
      if (couples->GetMaterialCutsCouple(static_cast<G4int>(c))->GetMaterial()->GetName() == "G4_WATER") { water = c; }
    }
    for (std::size_t k = 0; k <= couples->GetTableSize(); ++k) {
      // The last one is lead, which the detector does not have: the model asks a couple for its material only, so lead
      // needs no tables. It gets seven times the loss of water, about right, and a cut of 1 MeV.
      const bool is_lead = k == couples->GetTableSize();
      const std::size_t c = is_lead ? water : k;
      const G4MaterialCutsCouple* tabled = couples->GetMaterialCutsCouple(static_cast<G4int>(c));
      const G4MaterialCutsCouple* couple = is_lead ? &lead : tabled;
      const std::string mat = couple->GetMaterial()->GetName();
      if (mat != "G4_AIR" && mat != "G4_WATER" && mat != "G4_BONE_COMPACT_ICRU" && !is_lead) { continue; }
      const double cut = is_lead ? 1.0 : (*couples->GetEnergyCutsVector(1))[c];
      for (const double e : {0.1, 0.2, 1.0, 20.0, 1000.0}) {
        std::size_t index = c;
        G4VEmModel* model = ioni->SelectModelForMaterial(e, index);
        G4VEmFluctuationModel* fluct = model->GetModelOfFluctuations();
        const G4DynamicParticle dp(p, G4ThreeVector(0, 0, 1), e);
        const double tmax = model->MaxSecondaryKinEnergy(&dp);
        const double dedx = (is_lead ? 7 : 1) * ioni->GetDEDX(e, tabled);
        for (const double length : {1e-4, 1e-2, 0.1, 1.0, 10.0}) {
          const double mean = dedx * length;
          if (!(mean > 0) || mean > 0.9 * e) { continue; }
          for (const double given : {9e-6, 5e-5, cut, 5.0}) {
            const double tcut = std::min(given, tmax);
            std::fprintf(f, "%s,%s,%s,%.17g,%.17g,%.17g,%.17g,%.17g", mat.c_str(), name, fluct->GetName().c_str(), e,
                         tcut, tmax, length, mean);
            for (int i = 0; i < kSamples; ++i) {
              engine.key = (row * 64 + i) << 20;
              engine.drawn = 0;
              const double loss = fluct->SampleFluctuations(couple, &dp, tcut, tmax, length, mean);
              std::fprintf(f, ",%.17g,%d", loss, engine.drawn);
            }
            std::fprintf(f, "\n");
            ++row;
          }
        }
      }
    }
  }
  std::fclose(f);

  // The distribution where the two models differ most plainly: 1 MeV electrons, 0.1 mm of water.
  f = std::fopen("loss_fluct_hist.csv", "w");
  std::fprintf(f, "tcut,tmax,length,mean,samples,bin_kev,count\n");
  const G4ParticleDefinition* e = G4ParticleTable::GetParticleTable()->FindParticle("e-");
  for (std::size_t c = 0; c < couples->GetTableSize(); ++c) {
    const G4MaterialCutsCouple* couple = couples->GetMaterialCutsCouple(static_cast<G4int>(c));
    if (couple->GetMaterial()->GetName() != "G4_WATER") { continue; }
    auto* q = dynamic_cast<G4VEnergyLossProcess*>(e->GetProcessManager()->GetProcess("eIoni"));
    std::size_t index = c;
    G4VEmModel* model = q->SelectModelForMaterial(1.0, index);
    const G4DynamicParticle dp(e, G4ThreeVector(0, 0, 1), 1.0);
    const double tmax = model->MaxSecondaryKinEnergy(&dp), tcut = std::min((*couples->GetEnergyCutsVector(1))[c], tmax);
    const double mean = 0.1 * q->GetDEDX(1.0, couple);
    constexpr int kN = 1000000;
    std::vector<int> bins(60, 0);
    engine.key = 1ull << 60;
    engine.drawn = 0;
    for (int i = 0; i < kN; ++i) {
      const double loss = model->GetModelOfFluctuations()->SampleFluctuations(couple, &dp, tcut, tmax, 0.1, mean);
      ++bins[std::min(59, static_cast<int>(1000 * loss))];
    }
    for (int b = 0; b < 60; ++b) { std::fprintf(f, "%.17g,%.17g,0.1,%.17g,%d,%d,%d\n", tcut, tmax, mean, kN, b, bins[b]); }
    break;
  }
  std::fclose(f);
  G4Random::setTheEngine(before);
}

}  // namespace

G4GPU_REGISTER_DUMP("loss_fluct", "loss_fluct.csv loss_fluct_hist.csv", dump_loss_fluct);
