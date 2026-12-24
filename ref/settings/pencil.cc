// The sideways spread of a pencil beam of one charged particle in a block of water, by the running QBBC with its nuclear
// processes and Decay off (P52, docs/RISK.md V1066): how far from the axis half of the tracks
// pass given depths, and the rms of x and y there; a track is straight between the ends of a step.
//
//   pencil <particle> <MeV> <events> <seed> <depth mm>...
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "globals.hh"
#include "G4Box.hh"
#include "G4DynamicParticle.hh"
#include "G4Event.hh"
#include "G4IonTable.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PVPlacement.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4UserSteppingAction.hh"
#include "G4UserTrackingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "repair2531.hh"

namespace {
std::vector<double> g_depth, g_s2, g_s4;
std::vector<long> g_n;
std::vector<std::vector<float>> g_r;
double g_z = 0, g_z2 = 0;
long g_steps = 0;
std::string g_name;
double g_energy = 0;

class Block : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* w = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto* l = new G4LogicalVolume(new G4Box("w", 5000, 5000, 5000), w, "w");
    return new G4PVPlacement(nullptr, G4ThreeVector(), l, "w", nullptr, false, 0);
  }
};
class Gun : public G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    G4ParticleGun g(G4ParticleTable::GetParticleTable()->FindParticle(g_name), 1);
    g.SetParticleEnergy(g_energy);
    g.SetParticlePosition(G4ThreeVector(0, 0, -5000 + 1e-7));
    g.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    g.GeneratePrimaryVertex(e);
  }
};
class Stepping : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* s) override {
    G4Track* t = s->GetTrack();
    if (t->GetParentID() != 0) { t->SetTrackStatus(fStopAndKill); return; }
    ++g_steps;
    const G4ThreeVector a = s->GetPreStepPoint()->GetPosition() + G4ThreeVector(0, 0, 5000);
    const G4ThreeVector b = s->GetPostStepPoint()->GetPosition() + G4ThreeVector(0, 0, 5000);
    for (std::size_t k = 0; k < g_depth.size(); ++k) {
      if (a.z() < g_depth[k] && b.z() >= g_depth[k]) {
        const G4ThreeVector p = a + (g_depth[k] - a.z()) / (b.z() - a.z()) * (b - a);
        const double r2 = p.x() * p.x() + p.y() * p.y();
        if (r2 < 1e4) { g_r[k].push_back(static_cast<float>(std::sqrt(r2))); ++g_n[k]; g_s2[k] += r2 / 2; g_s4[k] += r2 * r2 / 4; }
      }
    }
    if (t->GetTrackStatus() != fAlive) { g_z += b.z(); g_z2 += b.z() * b.z(); t->SetTrackStatus(fStopAndKill); }
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) { return 1; }
  g_name = argv[1];
  g_energy = std::atof(argv[2]);
  const int n = std::atoi(argv[3]);
  G4Random::setTheSeed(std::atol(argv[4]));
  for (int i = 5; i < argc; ++i) { g_depth.push_back(std::atof(argv[i])); }
  g_s2.resize(g_depth.size());
  g_s4.resize(g_depth.size());
  g_n.resize(g_depth.size());
  g_r.resize(g_depth.size());
  G4RunManager run;
  run.SetUserInitialization(new Block);
  run.SetUserInitialization(new QBBC(0));
  run.SetUserAction(new Gun);
  run.SetUserAction(new Stepping);
  run.Initialize();
  auto* pm = G4ParticleTable::GetParticleTable()->FindParticle(g_name)->GetProcessManager();
  for (std::size_t k = 0; k < pm->GetProcessList()->size(); ++k) {
    const auto type = (*pm->GetProcessList())[static_cast<G4int>(k)]->GetProcessType();
    if (type == fHadronic || type == fDecay) { pm->SetProcessActivation(static_cast<G4int>(k), false); }
  }
  run.BeamOn(n);
  std::printf("%s %g MeV n %d steps/track %.2f\n", g_name.c_str(), g_energy, n, static_cast<double>(g_steps) / n);
  for (std::size_t k = 0; k < g_depth.size(); ++k) {
    const double m = g_s2[k] / g_n[k];
    auto mid = g_r[k].begin() + static_cast<std::ptrdiff_t>(g_r[k].size() / 2);
    std::nth_element(g_r[k].begin(), mid, g_r[k].end());
    std::printf(" depth %.4f mm: half within %.5f mm (+- %.2f%%), rms %.5f mm +- %.2f%%\n", g_depth[k], *mid, 72. / std::sqrt(g_n[k]), std::sqrt(m), 50 * std::sqrt((g_s4[k] / g_n[k] - m * m) / g_n[k]) / m);
  }
  std::printf(" stops at %.5f +- %.5f, width %.4f\n", g_z / n, std::sqrt((g_z2 / n - g_z * g_z / n / n) / n), std::sqrt(g_z2 / n - g_z * g_z / n / n));
  return 0;
}
