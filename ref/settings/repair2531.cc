// What Geant4 11.1.2 did about problem 2531, done to a running 11.1.1 (P52, docs/RISK.md V1057).
//
// The repair took "SetSpline(false)" out of the constructors of G4MuBremsstrahlung (.cc:82) and G4MuPairProduction
// (.cc:88), from which the hadrons' two processes derive. Undoing the call after the processes were made and before a
// table is built gives the same tables. The same as RangeReading::Repair of ref/version_diff (package P62).
#include <cstdio>
#include <cstdlib>

#include "G4EmParameters.hh"
#include "G4LossTableManager.hh"
#include "G4ParticleTable.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4VEnergyLossProcess.hh"
#include "QBBC.hh"

#include "repair2531.hh"

namespace {
class RepairedQBBC : public QBBC {
 public:
  RepairedQBBC(bool repair, bool step_range) : QBBC(0), repair_(repair), step_range_(step_range) {}
  void ConstructProcess() override {
    QBBC::ConstructProcess();
    if (!repair_ && !step_range_) { return; }
    int changed = 0, refined = 0;
    auto* it = G4ParticleTable::GetParticleTable()->GetIterator();
    it->reset();
    while ((*it)()) {
      auto* manager = it->value()->GetProcessManager();
      if (manager == nullptr) { continue; }
      for (int k = 0; k < static_cast<int>(manager->GetProcessList()->size()); ++k) {
        auto* loss = dynamic_cast<G4VEnergyLossProcess*>((*manager->GetProcessList())[k]);
        const G4String name = loss != nullptr ? loss->GetProcessName() : G4String();
        // The process's own setters, not /process/em/binsPerDecade: that one refines the cross sections and multiple scattering as well, and
        // /process/eLoss/linLossLimit does not reach G4ionIonisation. The two of e- and e+ stay as they are.
        if (step_range_ && loss != nullptr && name[0] != 'e') {
          loss->SetDEDXBinning(600);
          loss->SetLinearLossLimit(1e-6);
          ++refined;
        }
        if (repair_ && (name == "muBrems" || name == "muPairProd" || name == "hBrems" || name == "hPairProd")) {
          loss->SetSpline(true);
          ++changed;
        }
      }
    }
    if ((repair_ && changed == 0) || (step_range_ && refined == 0)) {
      std::printf("no process to repair\n");
      std::exit(1);
    }
  }

 private:
  bool repair_, step_range_;
};
}  // namespace

G4VUserPhysicsList* make_qbbc(bool repair, bool step_range) { return new RepairedQBBC(repair, step_range); }

void refine_delta_rates() {
  auto* const parameters = G4EmParameters::Instance();
  const int before = parameters->NumberOfBinsPerDecade();
  parameters->SetNumberOfBinsPerDecade(50);
  if (parameters->NumberOfBinsPerDecade() != 50) { std::printf("the parameters are locked\n"); std::exit(1); }
  int made = 0;
  for (const bool base : {true, false}) {  // a species with a base particle reads the base's table, but keeps the energies of its peaks itself
    for (G4VEnergyLossProcess* p : G4LossTableManager::Instance()->GetEnergyLossProcessVector()) {
      if (p == nullptr || p->LambdaTable() == nullptr || !p->IsIonisationProcess() || p->GetProcessName()[0] == 'e' || (p->BaseParticle() == nullptr) != base) { continue; }
      const std::size_t points = (*p->LambdaTable())[0]->GetVectorLength();
      p->SetCrossSectionType(fEmOnePeak);  // the type it had before its first table
      p->SetLambdaTable(base ? p->BuildLambdaTable(fRestricted) : p->LambdaTable());
      if (base && (*p->LambdaTable())[0]->GetVectorLength() <= points) { std::printf("%s: the table is not finer\n", p->GetProcessName().c_str()); std::exit(1); }
      ++made;
    }
  }
  parameters->SetNumberOfBinsPerDecade(before);
  std::printf("%d rates of delta rays with 50 points per decade\n", made);
}
