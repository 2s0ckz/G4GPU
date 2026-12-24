// Tissue behind a slab of something else: where the two faults of 11.1.1's general neutron process show, and whether their repair is right
// (docs/RISK.md V977). One source for both sides: with Geant4 (CMakeLists.txt) and, as CUDA with -DG4GPU_PORT, with this port (port.bat).
//
//   neutron_slab <front material> <particle> <MeV> <events> <seed> [separate | general] [steps]
//
// The beam starts 0.1 mm before the slab, in air, and meets 10 cm of the front material, 1 cm of air, then 6 layers of A-150 tissue of 1 cm; all 40 cm wide.
// In Geant4 the neutron has three separate processes with "separate" and the class of 11.1.1 as released with "general"; the port asks
// G4GPU_NEUTRONS. Output:
//   dose <volume> <MeV per primary> <one sigma>                       front and the six layers
//   sum  back <MeV per primary> <one sigma>                           the six together
//   xs   <volume> <decade of energy> <path mm> <elastic> <inelastic> <capture>   with "steps": what every neutron did, primary or not: counts over
//                                                                     path are the cross sections the transport really has
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#ifdef G4GPU_PORT
#include <cuda_runtime.h>

#include "G4MultiFunctionalDetector.hh"
#include "G4PSEnergyDeposit.hh"
#include "G4SDManager.hh"
#include "host/device_select.cuh"
#else
#include "G4HadronicParameters.hh"
#include "G4Neutron.hh"
#include "G4Step.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VProcess.hh"
#include "Randomize.hh"
#endif

namespace {
constexpr int kVolumes = 7;  // front, then the layers
struct Tally {               // [front, air, back][decade above 1e-12 MeV]
  double path[3][20] = {};
  long long n[3][20][3] = {};
  void step(int where, double e, double length, int process) {
    const int d = std::min(19, std::max(0, static_cast<int>(std::floor(std::log10(std::max(e, 1e-12)) + 12))));
    path[where][d] += length;
    if (process >= 0) { ++n[where][d][process]; }
  }
};

class Slab : public G4VUserDetectorConstruction {
 public:
  explicit Slab(std::string front) : fFront(std::move(front)) {}
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* world = new G4LogicalVolume(new G4Box("world", 25 * cm, 25 * cm, 20 * cm), nist->FindOrBuildMaterial("G4_AIR"), "world");
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), world, "world", nullptr, false, 0);
    auto* front = new G4LogicalVolume(new G4Box("front", 20 * cm, 20 * cm, 5 * cm), nist->FindOrBuildMaterial(fFront), "front");
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -5 * cm), front, "front", world, false, 0);
    volumes.push_back(front);
    for (int i = 0; i < 6; ++i) {
      const std::string name = "layer" + std::to_string(i);
      auto* l = new G4LogicalVolume(new G4Box(name, 20 * cm, 20 * cm, 0.5 * cm), nist->FindOrBuildMaterial("G4_A-150_TISSUE"), name);
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, (1.5 + i) * cm), l, name, world, false, 0);
      volumes.push_back(l);
    }
    return top;
  }
#ifdef G4GPU_PORT
  void ConstructSDandField() override {
    for (G4LogicalVolume* v : volumes) {
      auto* det = new G4MultiFunctionalDetector(v->GetName() + "SD");
      det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
      SetSensitiveDetector(v, det);
    }
  }
#endif
  std::vector<G4LogicalVolume*> volumes;

 private:
  std::string fFront;
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun(const std::string& particle, double mev) : fGun(new G4ParticleGun(1)) {
    fGun->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(particle));
    fGun->SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    fGun->SetParticleEnergy(mev * MeV);
    fGun->SetParticlePosition(G4ThreeVector(0, 0, -10.01 * cm));  // a thermal neutron makes 2.2 cm in the 10 us it is given
#ifdef G4GPU_PORT
    G4RunManager::Instance()->SetGun(fGun);
#endif
  }
  void GeneratePrimaries(G4Event* e) override { fGun->GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun* fGun;
};

void report(const std::vector<double>& sum, const std::vector<double>& sum2, long long n, double back2) {
  double back = 0;
  for (int i = 0; i < kVolumes; ++i) {
    const double m = sum[i] / n;
    std::printf("dose %s %.6g %.2g\n", i == 0 ? "front" : ("layer" + std::to_string(i - 1)).c_str(), m, std::sqrt(std::max(0.0, sum2[i] / n - m * m) / n));
    if (i > 0) { back += m; }
  }
  if (back2 > 0) { std::printf("sum back %.6g %.2g\n", back, std::sqrt(std::max(0.0, back2 / n - back * back) / n)); }
}
void report(const Tally& t) {
  const char* const names[3] = {"front", "air", "back"};
  for (int w = 0; w < 3; ++w) {
    for (int d = 0; d < 20; ++d) {
      if (t.path[w][d] > 0) { std::printf("xs %s 1e%d %.6g %lld %lld %lld\n", names[w], d - 12, t.path[w][d], t.n[w][d][0], t.n[w][d][1], t.n[w][d][2]); }
    }
  }
}

#ifndef G4GPU_PORT
struct Scores {
  std::vector<double> event = std::vector<double>(kVolumes), sum = event, sum2 = event;
  double back2 = 0;
  bool steps = false;
  Tally tally;
} gScores;
class Stepping : public G4UserSteppingAction {
 public:
  explicit Stepping(const Slab* s) : fSlab(s) {}
  void UserSteppingAction(const G4Step* s) override {
    const G4LogicalVolume* v = s->GetPreStepPoint()->GetPhysicalVolume()->GetLogicalVolume();
    int where = 1;
    for (int i = 0; i < kVolumes; ++i) {
      if (v == fSlab->volumes[i]) {
        gScores.event[i] += s->GetTotalEnergyDeposit() / MeV;
        where = i == 0 ? 0 : 2;
      }
    }
    if (!gScores.steps || s->GetTrack()->GetDefinition() != G4Neutron::Neutron()) { return; }
    // The general process says which of its three it was by the process that defined the step, once the step is done.
    const G4VProcess* p = s->GetPostStepPoint()->GetProcessDefinedStep();
    const int sub = p != nullptr ? p->GetProcessSubType() : 0;
    gScores.tally.step(where, s->GetPreStepPoint()->GetKineticEnergy() / MeV, s->GetStepLength() / mm, sub == 111 ? 0 : sub == 121 ? 1 : sub == 131 ? 2 : -1);
  }

 private:
  const Slab* fSlab;
};
class Event : public G4UserEventAction {
  void BeginOfEventAction(const G4Event*) override { gScores.event.assign(kVolumes, 0); }
  void EndOfEventAction(const G4Event*) override {
    double back = 0;
    for (int i = 0; i < kVolumes; ++i) {
      gScores.sum[i] += gScores.event[i];
      gScores.sum2[i] += gScores.event[i] * gScores.event[i];
      if (i > 0) { back += gScores.event[i]; }
    }
    gScores.back2 += back * back;
  }
};
#endif
}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::printf("neutron_slab <front material> <particle> <MeV> <events> <seed> [separate|general] [steps]\n");
    return 2;
  }
  const std::string front = argv[1], particle = argv[2];
  const double mev = std::atof(argv[3]);
  const int events = std::atoi(argv[4]);
  const long seed = std::atol(argv[5]);
  bool separate = false, general = false, steps = false;
  for (int i = 6; i < argc; ++i) {
    separate = separate || std::string(argv[i]) == "separate";
    general = general || std::string(argv[i]) == "general";
    steps = steps || std::string(argv[i]) == "steps";
  }
  std::printf("%s %s %g MeV %d events seed %ld%s\n", front.c_str(), particle.c_str(), mev, events, seed, separate ? " separate" : general ? " general" : "");
#ifdef G4GPU_PORT
  auto* run = new G4RunManager;
  auto* slab = new Slab(front);
  run->SetUserInitialization(slab);
  run->SetUserInitialization(new QBBC);
  run->SetUserAction(new Gun(particle, mev));
  run->SetCutValue(0.7 * mm);
  run->SetRandomSeed(static_cast<unsigned int>(seed));
  if (!steps) {
    run->Initialize();
    run->BeamOn(events);
    if (run->GetLastRunStats().overflow > 0) { std::printf("FATAL: tracks were dropped\n"); return 1; }
    const auto& r = *run->GetCurrentRun();
    report(r.score_sum, r.score_sum_sq, events, 0);
    return 0;
  }
  // The steps come back in rounds, each small enough for the records.
  using Rec = g4gpu::StepRecord<G4double>;
  constexpr int kRoom = 20000000;
  Rec* d_rec = nullptr;
  int* d_ctl = nullptr;
  if (cudaMalloc(&d_rec, sizeof(Rec) * std::size_t(kRoom)) != cudaSuccess || cudaMalloc(&d_ctl, 2 * sizeof(int)) != cudaSuccess) { std::printf("FATAL: no room for the steps\n"); return 1; }
  run->Initialize();
  Tally t;
  std::vector<Rec> rec;
  long long lost = 0, unnamed = 0;
  const int round = std::min(events, 2000);
  int done = 0;
  for (; done < events; done += round) {
    cudaMemset(d_ctl, 0, 2 * sizeof(int));
    g4gpu::StepTap<G4double> tap;
    tap.records = d_rec;
    tap.count = d_ctl;
    tap.overflow = d_ctl + 1;
    tap.capacity = kRoom;
    run->SetStepHook(tap);
    run->BeamOn(round);
    int ctl[2] = {};
    cudaMemcpy(ctl, d_ctl, sizeof ctl, cudaMemcpyDeviceToHost);
    lost += ctl[1];
    rec.resize(std::min(ctl[0], kRoom));
    cudaMemcpy(rec.data(), d_rec, sizeof(Rec) * rec.size(), cudaMemcpyDeviceToHost);
    for (const Rec& s : rec) {
      if (s.species != static_cast<int>(g4gpu::ParticleType::kNeutron)) { continue; }
      const int p = s.process - static_cast<int>(g4gpu::ProcessId::fHadronElastic);
      unnamed += s.process == 0;
      t.step(s.score_slot < 0 ? 1 : s.score_slot == 0 ? 0 : 2, s.ekin_pre, s.length, p >= 0 && p <= 2 ? p : -1);
    }
  }
  std::printf("%d events, steps lost %lld, without a process %lld\n", done, lost, unnamed);
  report(t);
  return lost == 0 && unnamed == 0 ? 0 : 1;
#else
  CLHEP::HepRandom::setTheSeed(seed);
  G4RunManager run;
  auto* slab = new Slab(front);
  run.SetUserInitialization(slab);
  auto* list = new QBBC(0);
  // The constructor of 11.1.1's QBBC switches the general process on, that of 11.4 and later does not.
  if (separate) { G4HadronicParameters::Instance()->SetEnableNeutronGeneralProcess(false); }
  if (general) { G4HadronicParameters::Instance()->SetEnableNeutronGeneralProcess(true); }
  run.SetUserInitialization(list);
  run.SetUserAction(new Gun(particle, mev));
  gScores.steps = steps;
  run.SetUserAction(new Stepping(slab));
  run.SetUserAction(new Event);
  run.Initialize();
  std::printf("general neutron process: %d\n", G4HadronicParameters::Instance()->EnableNeutronGeneralProcess() ? 1 : 0);
  run.BeamOn(events);
  report(gScores.sum, gScores.sum2, events, gScores.back2);
  if (steps) { report(gScores.tally); }
  return 0;
#endif
}
