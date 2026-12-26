// For a program that uses Geant4: the depth at which protons, muons, other charged hadrons and ions stop does not depend on the length of their steps any more (no. 27 of docs/G4_FINDINGS.md).
//
//   physicsList->RegisterPhysics(new StepRangePhysics);   // last, before runManager->SetUserInitialization(physicsList)
//
// It has to be a physics constructor. With several threads each thread has processes of its own, and the same loop in main() changes nothing: tried in 11.1.1 and 11.5.0 (step_range_threads.cc).
//
// WHAT IT DOES NOT CURE: the table for the rate of delta rays keeps 7 points per decade, too few of them come off just above their threshold (no. 29), and what they would have taken is not lost. With cuts of 0.7 mm
// in water protons of 150, 200 and 230 MeV stop 0.08, 0.14 and 0.17 mm too deep for it, whatever their steps. No process has a setter for that table. The command
//
//   /process/em/binsPerDecade 50        (before /run/initialize)
//
// beside this cures it too. It also refines the other tables of cross sections, of multiple scattering and of electrons. e- and e+ are left alone here, they do not have the fault.
#pragma once
#include "G4LossTableManager.hh"
#include "G4VEnergyLossProcess.hh"
#include "G4VPhysicsConstructor.hh"

class StepRangePhysics : public G4VPhysicsConstructor {
 public:
  StepRangePhysics() : G4VPhysicsConstructor("StepRange") {}
  void ConstructParticle() override {}
  void ConstructProcess() override {
    for (G4VEnergyLossProcess* p : G4LossTableManager::Instance()->GetEnergyLossProcessVector()) {
      if (p == nullptr || p->GetProcessName()[0] == 'e') { continue; }  // eIoni, eBrem, ePairProd
      p->SetDEDXBinning(600);       // 50 points per decade from 100 eV to 100 TeV; Geant4 has 84
      p->SetLinearLossLimit(1e-6);  // never without the line above; Geant4 has 0.01, for alphas and ions 0.02
      p->SetSpline(true);           // problem 2531 of 11.0 to 11.1.1, the ranges of mu-, pi-, K- and antiprotons. From 11.1.2 on it is so already
    }
  }
};
