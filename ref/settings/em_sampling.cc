// Every sampler of the electromagnetic models that a running QBBC has made for itself, event for event (P52, docs/RISK.md
// V1063): the model of the process at that energy, asked with the uniforms of `Tape(event)`.
//
//   sampling.exe em_sampling.csv
//   sampling.exe em_sampling_scaled.csv scaled     delta rays in air of particles that use another's tables, on both sides of the
//     energies where the model can change, the steps without a delta ray too (docs/RISK.md V982)
//     process,particle,material,energy_MeV,cut_MeV,event,Z,draws, then the primary after it (energy, direction), the energy left
//     on the spot, the number of secondaries and the energy and direction of the first two
//
// The gamma general process is off, so that each photon model can be asked alone; they are the same models.
#include <cmath>
#include <cstdio>
#include <cstdint>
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
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "repair2531.hh"
#include "CLHEP/Random/RandomEngine.h"
#include "G4EmParameters.hh"
#include "G4IonTable.hh"
#include "G4Material.hh"
#include "G4PhysicsTable.hh"
#include "Randomize.hh"
#define private public
#define protected public
#include "G4ParticleChangeForGamma.hh"
#include "G4ParticleChangeForLoss.hh"
#include "G4VEmModel.hh"
#include "G4VEmProcess.hh"
#include "G4VEnergyLossProcess.hh"
#undef private
#undef protected

namespace {
const char* const kNames[] = {"G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_Pb"};

// splitmix64; tests/test_em_sampling.cu holds the same lines.
class Tape : public CLHEP::HepRandomEngine {
 public:
  void start(std::uint64_t event) { x_ = event * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull; n = 0; }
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
  int n = 0;

 private:
  std::uint64_t x_ = 0;
};

class Block : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* w = new G4LogicalVolume(new G4Box("w", 1000, 1000, 1000), nist->FindOrBuildMaterial("G4_AIR"), "w");
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
    for (int i = 0; i < 3; ++i) {
      auto* l = new G4LogicalVolume(new G4Box(kNames[i], 50, 50, 50), nist->FindOrBuildMaterial(kNames[i]), kNames[i]);
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -300 + 150 * i), l, kNames[i], w, false, i);
    }
    return top;
  }
};
class Gun : public G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    G4ParticleGun g(G4ParticleTable::GetParticleTable()->FindParticle("e-"), 1);
    g.SetParticleEnergy(1);
    g.SetParticlePosition(G4ThreeVector(0, 0, -900));
    g.GeneratePrimaryVertex(e);
  }
};
}  // namespace

int main(int argc, char** argv) {
  G4RunManager run;
  run.SetUserInitialization(new Block);
  run.SetUserInitialization(make_qbbc(false));
  G4EmParameters::Instance()->SetGeneralProcessActive(false);
  run.SetUserAction(new Gun);
  run.Initialize();
  run.BeamOn(1);
  std::FILE* f = argc > 1 ? std::fopen(argv[1], "w") : nullptr;
  if (f == nullptr) { return 1; }
  std::fprintf(f, "process,particle,material,energy,cut,event,Z,draws,primary,px,py,pz,deposit,secondaries,e1,x1,y1,z1,e2,x2,y2,z2\n");
  const std::vector<double> low = {1.01e-3, 3e-3, 1e-2, 1.9e-2, 0.05, 0.3, 0.7, 1.2, 3, 10, 30, 100, 290, 310, 600, 990};
  const std::vector<double> high = {1010, 5e3, 1e5, 1e6, 3e7};
  std::vector<double> all = low;
  all.insert(all.end(), high.begin(), high.end());
  std::vector<double> heavy = {0.1, 1.9, 2.1, 10, 50, 150, 400, 1e3, 5e3, 1e5, 1e7};
  struct Case { const char* particle; std::vector<double> energies; };
  std::vector<double> rest = all;
  rest.insert(rest.begin(), 0.0);
  std::vector<Case> cases = {{"gamma", all}, {"e-", all}, {"e+", rest}, {"mu-", heavy}, {"mu+", heavy}, {"pi+", heavy},
                                   {"pi-", heavy}, {"kaon-", heavy}, {"proton", heavy}, {"anti_proton", heavy},
                                   {"alpha", heavy}, {"C12", {12, 120, 600, 3600, 1.2e5}}};
  const bool scaled = argc > 2 && std::string(argv[2]) == "scaled";
  if (scaled) {
    cases.clear();
    for (const char* name : {"sigma-", "sigma+", "xi-", "omega-", "deuteron", "anti_deuteron", "anti_triton", "anti_He3"}) {
      const double r = G4ParticleTable::GetParticleTable()->FindParticle(name)->GetPDGMass() / 938.272013;
      cases.push_back({name, {r, 1.94 * r, 2.2 * r, 1.9 * r * r, 2.06 * r * r, 6 * r * r, 40 * r * r}});
    }
  }
  const std::vector<const char*> materials = scaled ? std::vector<const char*>{"G4_AIR"} : std::vector<const char*>(kNames, kNames + 3);
  const auto* pct = G4ProductionCutsTable::GetProductionCutsTable();
  Tape tape;
  CLHEP::HepRandomEngine* saved = CLHEP::HepRandom::getTheEngine();
  std::uint64_t event = 0;
  for (const Case& cs : cases) {
    const bool c12 = std::string(cs.particle) == "C12";
    auto* p = c12 ? G4IonTable::GetIonTable()->GetIon(6, 12, 0.) : G4ParticleTable::GetParticleTable()->FindParticle(cs.particle);
    auto* owner = c12 ? G4ParticleTable::GetParticleTable()->FindParticle("GenericIon") : p;
    const G4ProcessVector* pv = owner->GetProcessManager()->GetProcessList();
    for (std::size_t ip = 0; ip < pv->size(); ++ip) {
      auto* em = dynamic_cast<G4VEmProcess*>((*pv)[static_cast<G4int>(ip)]);
      auto* loss = dynamic_cast<G4VEnergyLossProcess*>((*pv)[static_cast<G4int>(ip)]);
      const std::string name = (*pv)[static_cast<G4int>(ip)]->GetProcessName();
      if ((em == nullptr && loss == nullptr) || name == "CoulombScat" || name == "nuclearStopping" || name == "hBrems"
          || name == "hPairProd") {
        continue;
      }
      for (const char* mn : materials) {
        const G4MaterialCutsCouple* c = nullptr;
        for (std::size_t k = 0; k < pct->GetTableSize(); ++k) {
          const auto* q = pct->GetMaterialCutsCouple(static_cast<G4int>(k));
          if (q->GetMaterial()->GetName() == mn) { c = q; }
        }
        for (double e : cs.energies) {
          if (e == 0 && name != "annihil") { continue; }
          std::size_t idx = c->GetIndex();
          G4VEmModel* model = nullptr;
          double cut = 0;
          if (em != nullptr) {
            em->DefineMaterial(c);
            model = em->SelectModelForMaterial(e, idx);
            cut = (*em->theCuts)[idx];
          } else {
            loss->DefineMaterial(c);
            model = loss->SelectModelForMaterial(e * (c12 ? owner->GetPDGMass() / p->GetPDGMass() : loss->massRatio), idx);
            cut = (*loss->theCuts)[idx];
          }
          if (model == nullptr || (e > 0 && e < model->LowEnergyLimit() * (c12 ? 0 : 1))) { continue; }
          model->SetCurrentCouple(c);
          G4VParticleChange* change = em != nullptr ? static_cast<G4VParticleChange*>(&em->fParticleChange) : &loss->fParticleChange;
          // The second hundred of a loss process: from 0.3 of the largest transfer up, where the form factors, the spin terms and
          // the LPM effect are. A spectrum of 1/T^2 from the cut never gets there.
          const G4DynamicParticle sample(p, G4ThreeVector(0.6, 0., 0.8), e);
          const double hard = loss == nullptr ? 0 : 0.3 * std::min(e, model->MaxSecondaryKinEnergy(&sample));
          for (int k = 0; k < 200; ++k) {
            if (k == 100 && hard > cut) { cut = hard; }
            ++event;
            G4Track track(new G4DynamicParticle(p, G4ThreeVector(0.6, 0., 0.8), e), 0, G4ThreeVector());
            if (auto* l = dynamic_cast<G4ParticleChangeForLoss*>(change)) { l->InitializeForPostStep(track); }
            if (auto* g = dynamic_cast<G4ParticleChangeForGamma*>(change)) { g->InitializeForPostStep(track); }
            if (c12) { model->GetChargeSquareRatio(p, c->GetMaterial(), e); }
            model->fCurrentElement = nullptr;
            std::vector<G4DynamicParticle*> out;
            CLHEP::HepRandom::setTheEngine(&tape);
            tape.start(event);
            model->SampleSecondaries(&out, c, track.GetDynamicParticle(), cut, DBL_MAX);
            CLHEP::HepRandom::setTheEngine(saved);
            if (out.empty() && tape.n == 0 && !scaled) { continue; }  // below the threshold
            double ef = 0;
            G4ThreeVector d;
            if (auto* l = dynamic_cast<G4ParticleChangeForLoss*>(change)) {
              ef = l->GetProposedKineticEnergy();
              d = l->GetProposedMomentumDirection();
            }
            if (auto* g = dynamic_cast<G4ParticleChangeForGamma*>(change)) {
              ef = g->GetProposedKineticEnergy();
              d = g->GetProposedMomentumDirection();
            }
            std::fprintf(f, "%s,%s,%s,%.17g,%.17g,%llu,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%d", name.c_str(), cs.particle, mn, e, cut,
                         (unsigned long long)event, model->fCurrentElement ? model->fCurrentElement->GetZasInt() : 0, tape.n, ef,
                         d.x(), d.y(), d.z(), change->GetLocalEnergyDeposit(), (int)out.size());
            for (std::size_t s = 0; s < 2; ++s) {
              const G4ThreeVector u = s < out.size() ? out[s]->GetMomentumDirection() : G4ThreeVector();
              std::fprintf(f, ",%.17g,%.17g,%.17g,%.17g", s < out.size() ? out[s]->GetKineticEnergy() : 0., u.x(), u.y(), u.z());
            }
            std::fprintf(f, "\n");
            for (auto* o : out) { delete o; }
          }
        }
      }
    }
  }
  std::fclose(f);
  return 0;
}
