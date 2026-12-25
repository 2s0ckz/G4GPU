// The maps of the scorers, event by event and by copy number, with the engine (docs/RISK.md V1216). test_hits compares the maps with Geant4's own, on the host, where a stub that walks
// straight lines stands for the engine. Here the kernels fill the slots.
//
// The same detector twice: slices of one volume, told apart by their copy numbers, and slices that are volumes of their own, each with its scorer. The showers are the same, so for every slice the
// map's numbers must add up to the other scorer's total. That total and its sum of squares are made without any map; the squares are of the events, so energy that is given to the wrong event shows.
//
//   test_hits_card               the checks
//   test_hits_card -time n e     the rate with n slices (1 to 100000) and e events, for a person to read
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "g4/G4Element.hh"
#include "g4/G4Event.hh"
#include "g4/G4HCofThisEvent.hh"
#include "g4/G4MultiFunctionalDetector.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PSDoseDeposit.hh"
#include "g4/G4PSEnergyDeposit.hh"
#include "g4/G4PVParameterised.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4PVReplica.hh"
#include "g4/G4ParticleGun.hh"
#include "g4/G4ParticleTable.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4THitsMap.hh"
#include "g4/G4UserActions.hh"
#include "g4/G4VPVParameterisation.hh"
#include "g4/QBBC.hh"

namespace {

int g_fails = 0;
void Check(bool ok, const std::string& what) {
  std::printf("  %-5s %s\n", ok ? "ok:" : "FAIL:", what.c_str());
  if (!ok) { ++g_fails; }
}

enum class How { kReplica, kParameterised, kPlaced, kOwnVolumes };
const char* const kNames[] = {"replicas", "a parameterised volume", "placements with numbers 0, 3, 6, ...", "volumes of their own"};

class Rows : public G4VPVParameterisation {
 public:
  Rows(int n, double half) : n_(n), half_(half) {}
  void ComputeTransformation(const G4int i, G4VPhysicalVolume* pv) const override { pv->SetTranslation(G4ThreeVector(0, 0, (2 * i + 1 - n_) * half_)); }

 private:
  int n_;
  double half_;
};

/// A block of water of 20 cm in n slices across the beam.
class Slices : public G4VUserDetectorConstruction {
 public:
  Slices(How how, int n) : how_(how), n_(n) {}
  G4VPhysicalVolume* Construct() override {
    auto* water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto* world_l = new G4LogicalVolume(new G4Box("World", 200, 200, 200), G4NistManager::Instance()->FindOrBuildMaterial("G4_AIR"), "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), world_l, "World", nullptr, false, 0);
    auto* block = new G4LogicalVolume(new G4Box("Block", 100, 100, 100), water, "Block");
    new G4PVPlacement(nullptr, G4ThreeVector(), block, "Block", world_l, false, 0);
    const double half = 100. / n_;
    auto* solid = new G4Box("Slice", 100, 100, half);
    slices_.assign(how_ == How::kOwnVolumes ? n_ : 1, nullptr);
    for (std::size_t i = 0; i < slices_.size(); ++i) { slices_[i] = new G4LogicalVolume(solid, water, "Slice" + std::to_string(i)); }
    if (how_ == How::kReplica) {
      new G4PVReplica("Slice", slices_[0], block, kZAxis, n_, 2 * half);
    } else if (how_ == How::kParameterised) {
      new G4PVParameterised("Slice", slices_[0], block, kZAxis, n_, new Rows(n_, half));
    } else {
      for (int i = 0; i < n_; ++i) {
        new G4PVPlacement(nullptr, G4ThreeVector(0, 0, (2 * i + 1 - n_) * half), slices_[how_ == How::kPlaced ? 0 : i], "Slice", block, false, how_ == How::kPlaced ? 3 * i : 0);
      }
    }
    return world;
  }
  void ConstructSDandField() override {
    for (std::size_t i = 0; i < slices_.size(); ++i) {
      auto* det = new G4MultiFunctionalDetector("d" + std::to_string(i));
      G4SDManager::GetSDMpointer()->AddNewDetector(det);
      energy.push_back(new G4PSEnergyDeposit("e"));
      dose.push_back(new G4PSDoseDeposit("dose"));
      det->RegisterPrimitive(energy.back());
      det->RegisterPrimitive(dose.back());
      SetSensitiveDetector(slices_[i], det);
    }
  }
  std::vector<G4PSEnergyDeposit*> energy;
  std::vector<G4PSDoseDeposit*> dose;

 private:
  How how_;
  int n_;
  std::vector<G4LogicalVolume*> slices_;
};

struct Beam { const char* particle; double mev; int per_event; };
class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  explicit Gun(const Beam& b) : gun_(b.per_event) {
    gun_.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(b.particle));
    gun_.SetParticleEnergy(b.mev * MeV);
    gun_.SetParticlePosition(G4ThreeVector(0, 0, -150));
    gun_.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
  }
  void GeneratePrimaries(G4Event* e) override { gun_.GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun gun_;
};

struct Sums {
  std::vector<double> e, e_sq, dose;  // by slice
  long long events = 0, entries = 0, strangers = 0, in_order = 0;
};
/// What B4d does at the end of its events.
class Reader : public G4UserEventAction {
 public:
  Reader(Sums* s, int step) : s_(s), step_(step) {}
  void EndOfEventAction(const G4Event* event) override {
    if (e_id_ < 0) {
      e_id_ = G4SDManager::GetSDMpointer()->GetCollectionID("d0/e");
      dose_id_ = G4SDManager::GetSDMpointer()->GetCollectionID("d0/dose");
    }
    s_->in_order += event->GetEventID() == s_->events ? 1 : 0;
    ++s_->events;
    auto* const all = event->GetHCofThisEvent();
    for (const auto& hit : *static_cast<G4THitsMap<G4double>*>(all->GetHC(e_id_))->GetMap()) {
      const int slice = hit.first / step_;
      ++s_->entries;
      if (hit.first % step_ != 0 || slice < 0 || slice >= static_cast<int>(s_->e.size())) { ++s_->strangers; continue; }
      s_->e[slice] += *hit.second;
      s_->e_sq[slice] += *hit.second * *hit.second;
    }
    for (const auto& hit : *static_cast<G4THitsMap<G4double>*>(all->GetHC(dose_id_))->GetMap()) {
      if (hit.first % step_ == 0 && hit.first / step_ < static_cast<int>(s_->dose.size())) { s_->dose[hit.first / step_] += *hit.second / gray; }  // a map has Geant4's own unit, as there; the total of the run is in Gy
    }
  }

 private:
  Sums* s_;
  int step_, e_id_ = -1, dose_id_ = -1;
};

/// One program: a new run manager on empty registries.
struct Done { Sums maps; std::vector<double> total, total_sq, dose; double seconds = 0; };
Done Run(How how, int n, const Beam& beam, int events, bool warm = false) {
  G4PVPlacement::Registry().clear();
  G4LogicalVolume::Registry().clear();
  G4Material::Registry().clear();
  G4Element::Registry().clear();
  G4SDManager::GetSDMpointer()->Reset();
  Done d;
  d.maps.e.assign(n, 0);
  d.maps.e_sq.assign(n, 0);
  d.maps.dose.assign(n, 0);
  auto* rm = new G4RunManager;
  auto* det = new Slices(how, n);
  rm->SetUserInitialization(det);
  rm->SetUserInitialization(new QBBC(0));
  rm->SetUserAction(new Gun(beam));
  if (how != How::kOwnVolumes) { rm->SetUserAction(new Reader(&d.maps, how == How::kPlaced ? 3 : 1)); }
  rm->Initialize();
  if (warm) { rm->BeamOn(events); }  // the kernels' code and the first use of every buffer
  const auto t0 = std::chrono::steady_clock::now();
  rm->BeamOn(events);
  d.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  for (std::size_t i = 0; i < det->energy.size(); ++i) {
    d.total.push_back(det->energy[i]->total);
    d.total_sq.push_back(det->energy[i]->total_sq);
    d.dose.push_back(det->dose[i]->total);
  }
  delete rm;
  return d;
}
double Apart(const std::vector<double>& a, const std::vector<double>& b) {
  double most = a.size() == b.size() ? 0 : 1;
  for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) { most = std::fmax(most, std::fabs(a[i] - b[i]) / std::fmax(std::fabs(b[i]), 1e-300)); }
  return most;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc > 3 && std::string(argv[1]) == "-time") {
    const int n = std::atoi(argv[2]), events = std::atoi(argv[3]);
    const Done d = Run(How::kReplica, n, {"e-", 50, 1}, events, true);
    std::printf("TIME %d slices, %d events: %.3f s, %.0f events/s, %.1f entries an event\n", n, events, d.seconds, events / d.seconds, double(d.maps.entries) / d.maps.events);
    return 0;
  }
  constexpr int kSlices = 10, kEvents = 20000;
  for (const Beam& beam : {Beam{"e-", 50, 1}, Beam{"proton", 150, 3}}) {
    std::printf("== %d slices of water, %d events of %d %s of %g MeV\n", kSlices, kEvents, beam.per_event, beam.particle, beam.mev);
    const Done own = Run(How::kOwnVolumes, kSlices, beam, kEvents);
    double least = 1e300, sum = 0;
    for (const double v : own.total) { least = std::fmin(least, v); sum += v; }
    Check(own.total.size() == kSlices && least > 0, "every slice of the reference has energy");
    for (const How how : {How::kReplica, How::kParameterised, How::kPlaced}) {
      const std::string name = kNames[static_cast<int>(how)];
      const Done d = Run(how, kSlices, beam, kEvents);
      const double e = Apart(d.maps.e, own.total), sq = Apart(d.maps.e_sq, own.total_sq), dose = Apart(d.maps.dose, own.dose);
      std::printf("  %s: at most %.1e, squares %.1e, doses %.1e apart; %lld entries\n", name.c_str(), e, sq, dose, d.maps.entries);
      Check(d.maps.events == kEvents && d.maps.in_order == kEvents, name + ": one call for each event, in order");
      Check(d.maps.strangers == 0, name + ": no copy number that is not there");
      Check(e < 1e-11, name + ": the maps of the events add up to the energy in each slice");
      Check(sq < 1e-11, name + ": and so do their squares, so that each event has its own");
      Check(dose < 1e-11, name + ": the doses too");
      Check(d.total.size() == 1 && std::fabs(d.total[0] / sum - 1) < 1e-11, name + ": the scorer's total is that of all slices");
    }
  }
  std::printf("test_hits_card: %s (%d failures)\n", g_fails == 0 ? "PASSED" : "FAILED", g_fails);
  return g_fails == 0 ? 0 : 1;
}
