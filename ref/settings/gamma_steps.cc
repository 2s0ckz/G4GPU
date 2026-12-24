// Whole steps of photons in the running QBBC (P52, docs/RISK.md V1064): one line per step G4SteppingManager took, as
// lepton_steps.cc writes them for e- and e+. test_gamma_steps puts step_gamma in the same state with the same random numbers.
//
// The number of interaction lengths left is written as it is at the step: the general process keeps it from step to step.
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
#include "Randomize.hh"
#include "repair2531.hh"
#define private public
#define protected public
#include "G4GammaGeneralProcess.hh"
#undef private
#undef protected

namespace {

/// splitmix64 from the number of the step.
class Tape : public CLHEP::HepRandomEngine {
 public:
  void start() { x_ = (step * 8 + 4) * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull; n = 0; }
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
  std::uint64_t step = 1;
  int n = 0;

 private:
  std::uint64_t x_ = 0;
};
Tape g_tape;
std::FILE* g_out = nullptr;
G4GammaGeneralProcess* g_general = nullptr;
double g_left = -1, g_mfp = 0;

/// Along the step, after the lengths are drawn and before anything happens: the interaction's own random numbers begin.
class Marker : public G4VProcess {
 public:
  Marker() : G4VProcess("before_interaction", fUserDefined) {}
  G4double AlongStepGetPhysicalInteractionLength(const G4Track&, G4double, G4double, G4double&, G4GPILSelection* s) override {
    *s = NotCandidateForSelection;
    g_left = g_general->GetNumberOfInteractionLengthLeft();
    g_mfp = std::min(1e30, g_general->GetCurrentInteractionLength());
    return DBL_MAX;
  }
  G4VParticleChange* AlongStepDoIt(const G4Track& t, const G4Step&) override {
    pParticleChange->Initialize(t);
    g_tape.start();
    return pParticleChange;
  }
  G4double PostStepGetPhysicalInteractionLength(const G4Track&, G4double, G4ForceCondition* c) override {
    *c = NotForced;
    return DBL_MAX;
  }
  G4VParticleChange* PostStepDoIt(const G4Track&, const G4Step&) override { return nullptr; }
  G4double AtRestGetPhysicalInteractionLength(const G4Track&, G4ForceCondition* c) override {
    *c = NotForced;
    return DBL_MAX;
  }
  G4VParticleChange* AtRestDoIt(const G4Track&, const G4Step&) override { return nullptr; }
};

/// The materials of the blocks a, b and c; with "metals" those of the second file (lepton_steps.cc).
const char* const kNames[] = {"G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_WATER"};
const char* const kMetals[] = {"G4_Pb", "G4_Al", "G4_POLYETHYLENE"};
const char* const* g_names = kNames;

/// Air, with 100 mm of water from z = 0 and 30 mm of bone behind it, and a tank an electron of 100 MeV stops in.
class Block : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* w = new G4LogicalVolume(new G4Box("w", 3000, 1000, 1000), nist->FindOrBuildMaterial("G4_AIR"), "w");
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
    auto* a = new G4LogicalVolume(new G4Box("a", 100, 100, 50), nist->FindOrBuildMaterial(g_names[0]), "a");
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 50), a, "a", w, false, 0);
    auto* b = new G4LogicalVolume(new G4Box("b", 100, 100, 15), nist->FindOrBuildMaterial(g_names[1]), "b");
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 115), b, "b", w, false, 0);
    auto* c = new G4LogicalVolume(new G4Box("c", 700, 700, 700), nist->FindOrBuildMaterial(g_names[2]), "c");
    new G4PVPlacement(nullptr, G4ThreeVector(2000, 0, 0), c, "c", w, false, 0);
    return top;
  }
};

struct Beam { double energy; int events; double z; double cosine; double x = 0.3; };
const Beam kBeams[] = {{6, 6000, -5, 1}, {1, 4000, -5, 1}, {0.1, 3000, 1, 0.3}, {0.03, 3000, 1, -0.3}, {20, 1500, -5, 1},
                       {100, 200, -5, 1}, {1000, 30, -5, 1}};
/// In lead to z = 100, aluminium to 130 and polyethylene.
const Beam kMetalBeams[] = {{6, 3000, -5, 1}, {1, 3000, -5, 1}, {0.2, 3000, 1, 0.3}, {0.1, 3000, 1, 0.3}, {0.06, 2000, 1, -0.3}, {20, 600, -5, 1},
                            {6, 2000, 101, 0.7}, {1, 2000, 101, 0.7}, {0.05, 2000, 101, 0.3}, {30, 1000, 101, 1},
                            {6, 2000, -699, 1, 2000}, {1, 1500, -699, 1, 2000}, {0.03, 2000, -699, 1, 2000}, {30, 800, -699, 1, 2000},
                            {100, 60, -5, 1}, {1000, 10, -5, 1}};
const Beam* g_beam = &kBeams[1];

class Gun : public G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    G4ParticleGun g(G4ParticleTable::GetParticleTable()->FindParticle("gamma"), 1);
    g.SetParticleEnergy(g_beam->energy);
    g.SetParticlePosition(G4ThreeVector(g_beam->x, -0.2, g_beam->z));
    g.SetParticleMomentumDirection(G4ThreeVector(std::sqrt(1 - g_beam->cosine * g_beam->cosine), 0, g_beam->cosine));
    g.GeneratePrimaryVertex(e);
  }
};
class Stepping : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* s) override {
    const G4Track& t = *s->GetTrack();
    if (g_general == nullptr || t.GetDefinition()->GetPDGEncoding() != 22) { return; }
    const G4StepPoint &a = *s->GetPreStepPoint(), &b = *s->GetPostStepPoint();
    const G4ThreeVector p = a.GetPosition(), u = a.GetMomentumDirection(), q = b.GetPosition(), v = b.GetMomentumDirection();
    const auto* by = b.GetProcessDefinedStep();
    const auto* sec = s->GetSecondaryInCurrentStep();
    std::fprintf(g_out, "%llu,%s,%.17g,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%s,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,"
                        "%.17g,%.17g,%.17g,%d,%d",
                 static_cast<unsigned long long>(g_tape.step), a.GetMaterial()->GetName().c_str(), a.GetKineticEnergy(),
                 a.GetStepStatus() == fGeomBoundary ? 1 : 0, p.x(), p.y(), p.z(), u.x(), u.y(), u.z(), g_left, g_mfp,
                 by->GetProcessName().c_str(), s->GetStepLength(), s->GetTotalEnergyDeposit(),
                 t.GetTrackStatus() == fAlive ? b.GetKineticEnergy() : 0., q.x(), q.y(), q.z(), v.x(), v.y(), v.z(), g_tape.n,
                 static_cast<int>(sec->size()));
    for (std::size_t k = 0; k < 2; ++k) {
      const bool have = k < sec->size();
      const G4ThreeVector w = have ? (*sec)[k]->GetMomentumDirection() : G4ThreeVector();
      std::fprintf(g_out, ",%.17g,%.17g,%.17g,%.17g", have ? (*sec)[k]->GetKineticEnergy() : 0., w.x(), w.y(), w.z());
    }
    std::fprintf(g_out, ",%d\n", static_cast<int>(b.GetStepStatus()));
    ++g_tape.step;
  }
};
}  // namespace

int main(int argc, char** argv) {
  G4Random::setTheEngine(&g_tape);
  G4RunManager run;
  const bool metals = argc > 2 && std::string(argv[2]) == "metals";
  if (metals) { g_names = kMetals; }
  run.SetUserInitialization(new Block);
  run.SetUserInitialization(make_qbbc(false));
  run.SetUserAction(new Gun);
  run.SetUserAction(new Stepping);
  run.Initialize();
  run.BeamOn(1);
  g_out = argc > 1 ? std::fopen(argv[1], "w") : nullptr;
  if (g_out == nullptr) { return 1; }
  std::fprintf(g_out, "step,material,energy,on_face,x,y,z,ux,uy,uz,left,mfp,process,length,deposit,energy_post,qx,qy,qz,vx,vy,vz,"
                      "n_post,secondaries,e1,x1,y1,z1,e2,x2,y2,z2,status\n");
  auto* pm = G4ParticleTable::GetParticleTable()->FindParticle("gamma")->GetProcessManager();
  const G4ProcessVector* pv = pm->GetProcessList();
  for (std::size_t k = 0; k < pv->size(); ++k) {
    if (auto* g = dynamic_cast<G4GammaGeneralProcess*>((*pv)[static_cast<G4int>(k)])) { g_general = g; }
  }
  if (g_general == nullptr) { return 1; }
  pm->AddProcess(new Marker, -1, 9000, -1);
  std::vector<Beam> beams(std::begin(kBeams), std::end(kBeams));
  if (metals) { beams.assign(std::begin(kMetalBeams), std::end(kMetalBeams)); }
  for (const Beam& b : beams) {
    g_beam = &b;
    run.BeamOn(b.events);
  }
  std::fclose(g_out);
  return 0;
}
