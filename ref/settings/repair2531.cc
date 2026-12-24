// What Geant4 11.1.2 did about problem 2531, done to a running 11.1.1 (P52, docs/RISK.md V1057).
//
// The repair took "SetSpline(false)" out of the constructors of G4MuBremsstrahlung (.cc:82) and G4MuPairProduction
// (.cc:88), from which the hadrons' two processes derive. Undoing the call after the processes were made and before a
// table is built gives the same tables. The same as RangeReading::Repair of ref/version_diff (package P62).
#include <cstdio>
#include <cstdlib>

#include "G4ParticleTable.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4VEnergyLossProcess.hh"
#include "QBBC.hh"

#include "repair2531.hh"

namespace {
class RepairedQBBC : public QBBC {
 public:
  explicit RepairedQBBC(bool repair) : QBBC(0), repair_(repair) {}
  void ConstructProcess() override {
    QBBC::ConstructProcess();
    if (!repair_) { return; }
    int changed = 0;
    auto* it = G4ParticleTable::GetParticleTable()->GetIterator();
    it->reset();
    while ((*it)()) {
      auto* manager = it->value()->GetProcessManager();
      if (manager == nullptr) { continue; }
      for (int k = 0; k < static_cast<int>(manager->GetProcessList()->size()); ++k) {
        auto* loss = dynamic_cast<G4VEnergyLossProcess*>((*manager->GetProcessList())[k]);
        const G4String name = loss != nullptr ? loss->GetProcessName() : G4String();
        if (name == "muBrems" || name == "muPairProd" || name == "hBrems" || name == "hPairProd") {
          loss->SetSpline(true);
          ++changed;
        }
      }
    }
    if (changed == 0) {
      std::printf("no radiative process to repair\n");
      std::exit(1);
    }
  }

 private:
  bool repair_;
};
}  // namespace

G4VUserPhysicsList* make_qbbc(bool repair) { return new RepairedQBBC(repair); }
