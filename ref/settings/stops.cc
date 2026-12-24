// How a track ends that runs out of energy, step by step, as a stepping action of the running QBBC sees it (P52, docs/RISK.md V1075): the
// step that stops it and, for a species with a process at rest, the step after it. Species at 0.2 MeV in water, 400 tracks each.
//
//   stops <output>
//
// One row for every different end: the last step in which the track moved, then the step at rest ("none" if there is none), and how
// often it came. `wait` says whether the clock moved during the step at rest, `born` whether its secondaries carry the clock of its
// end. With `kill` 1 the action ends every track that it finds fStopButAlive; `made` counts what was made after that.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4DynamicParticle.hh"
#include "G4Event.hh"
#include "G4IonTable.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4UserSteppingAction.hh"
#include "G4VProcess.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "globals.hh"

namespace {
std::string g_name, g_moved, g_rest;
bool g_kill = false;
std::map<std::string, int> g_ends;
int g_made = 0;

class Block : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* l = new G4LogicalVolume(new G4Box("w", 5000, 5000, 5000), G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER"), "w");
    return new G4PVPlacement(nullptr, G4ThreeVector(), l, "w", nullptr, false, 0);
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    auto* def = g_name == "C12" ? G4IonTable::GetIonTable()->GetIon(6, 12, 0.0) : G4ParticleTable::GetParticleTable()->FindParticle(g_name);
    G4ParticleGun g(def, 1);
    g.SetParticleEnergy(0.2);
    g.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    g.GeneratePrimaryVertex(e);
  }
};

class Stepping : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* s) override {
    G4Track* t = s->GetTrack();
    if (t->GetParentID() != 0) { t->SetTrackStatus(fStopAndKill); return; }
    const auto &a = *s->GetPreStepPoint(), &b = *s->GetPostStepPoint();
    const G4VProcess* by = b.GetProcessDefinedStep();
    const auto* made = s->GetSecondaryInCurrentStep();
    char row[400];
    if (b.GetStepStatus() != fAtRestDoItProc) {
      std::snprintf(row, sizeof(row), "%d,%s,%d,%d,%d", static_cast<int>(b.GetStepStatus()), by != nullptr ? by->GetProcessName().c_str() : "null",
                    static_cast<int>(t->GetTrackStatus()), b.GetKineticEnergy() == 0 ? 1 : 0, t->GetCurrentStepNumber() == 1 ? 1 : 0);
      g_moved = row;
      if (t->GetTrackStatus() == fStopButAlive && g_kill) { t->SetTrackStatus(fStopAndKill); }
      if (t->GetTrackStatus() == fStopAndKill) { ++g_ends[g_moved + ",none,,,,,,,,,,"]; }
      return;
    }
    bool born = true;
    for (const G4Track* x : *made) { born = born && x->GetGlobalTime() >= b.GetGlobalTime() - 1e-9; }
    if (g_kill) { g_made += static_cast<int>(made->size()); }
    std::snprintf(row, sizeof(row), ",%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d", by != nullptr ? by->GetProcessName().c_str() : "null",
                  static_cast<int>(b.GetStepStatus()), static_cast<int>(t->GetTrackStatus()), s->GetStepLength() == 0 ? 1 : 0,
                  a.GetKineticEnergy() == 0 && b.GetKineticEnergy() == 0 ? 1 : 0, made->empty() ? 0 : 1, s->GetTotalEnergyDeposit() > 0 ? 1 : 0,
                  b.GetGlobalTime() > a.GetGlobalTime() ? 1 : 0, born ? 1 : 0, s->IsFirstStepInVolume() ? 1 : 0, s->IsLastStepInVolume() ? 1 : 0);
    ++g_ends[g_moved + row];
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { return 1; }
  std::FILE* out = std::fopen(argv[1], "wb");
  if (out == nullptr) { return 1; }
  G4Random::setTheSeed(52001075);
  G4RunManager run;
  run.SetUserInitialization(new Block);
  run.SetUserInitialization(new QBBC(0));
  run.SetUserAction(new Gun);
  run.SetUserAction(new Stepping);
  run.Initialize();
  std::fprintf(out, "kill,particle,status,process,track_status,energy_zero,first_step,rest_process,rest_status,rest_track_status,length_zero,"
                    "rest_energy_zero,made,deposit,wait,born,first_in_volume,last_in_volume,tracks\n");
  for (const bool kill : {false, true}) {
    g_kill = kill;
    for (const char* n : {"e-", "e+", "mu-", "mu+", "pi-", "pi+", "kaon-", "kaon+", "proton", "deuteron", "triton", "He3", "alpha", "C12",
                          "anti_proton", "sigma-", "sigma+", "xi-", "omega-", "anti_sigma-", "anti_sigma+", "anti_xi-", "anti_omega-",
                          "anti_deuteron", "anti_triton", "anti_He3", "anti_alpha"}) {
      g_name = n;
      g_ends.clear();
      run.BeamOn(400);
      for (const auto& e : g_ends) { std::fprintf(out, "%d,%s,%s,%d\n", kill ? 1 : 0, n, e.first.c_str(), e.second); }
    }
  }
  std::fclose(out);
  std::printf("made after the action ended a track that had stopped: %d\n", g_made);
  return 0;
}
