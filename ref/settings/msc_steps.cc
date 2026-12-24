// The steps of the running QBBC's G4WentzelVIModel for hadrons and muons (P52, docs/RISK.md V1056).
//
// One line per call of ComputeTruePathLengthLimit (with the ComputeGeomPathLength inside it) and
// ComputeTrueStepLength, on the model object the physics list made and with its own tables: energies from 1 keV to
// 100 TeV, three lengths the other processes allow and three places of the next face. test_wentzel_steps repeats them.
#include <algorithm>
#include <cfloat>
#include <cmath>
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
#define private public
#define protected public
#include "G4VMscModel.hh"
#include "G4WentzelVIModel.hh"
#include "G4VMultipleScattering.hh"
#include "G4EmModelManager.hh"
#undef private
#undef protected

namespace {
const char* const kNames[] = {"G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_Pb"};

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
  run.SetUserInitialization(make_qbbc(argc > 2 && std::string(argv[2]) == "repair"));
  run.SetUserAction(new Gun);
  run.Initialize();
  run.BeamOn(1);
  std::FILE* f = argc > 1 ? std::fopen(argv[1], "w") : nullptr;
  if (f == nullptr) { return 1; }
  std::fprintf(f, "particle,material,energy,range,lambda,allowed,limit,z,geom,true_path,lambda_eff,one_minus_cos_min,"
                  "one_minus_cos_nuc,xtsec,single,eff_energy\n");
  const auto* pct = G4ProductionCutsTable::GetProductionCutsTable();
  for (const char* pn : {"mu-", "mu+", "pi-", "pi+", "kaon-", "kaon+", "anti_proton", "proton"}) {
    auto* p = G4ParticleTable::GetParticleTable()->FindParticle(pn);
    G4VMultipleScattering* msc = nullptr;
    const G4ProcessVector* pv = p->GetProcessManager()->GetProcessList();
    for (std::size_t i = 0; i < pv->size(); ++i) {
      if (auto* m = dynamic_cast<G4VMultipleScattering*>((*pv)[static_cast<G4int>(i)])) { msc = m; }
    }
    auto* model = dynamic_cast<G4WentzelVIModel*>(msc->modelManager->models[0]);
    if (model == nullptr) { return 1; }
    for (const char* mn : kNames) {
      const G4MaterialCutsCouple* couple = nullptr;
      for (std::size_t i = 0; i < pct->GetTableSize(); ++i) {
        const auto* c = pct->GetMaterialCutsCouple(static_cast<G4int>(i));
        if (c->GetMaterial()->GetName() == mn) { couple = c; }
      }
      std::vector<double> energies = {10, 100, 150};
      for (int k = 0; k <= 33; ++k) { energies.push_back(1e-3 * std::pow(10.0, k / 3.0)); }
      for (double e : energies) {
        for (double share : {1e30, 0.05, 1e-3}) {
          for (double cut : {1.0, 0.6, 0.02}) {
            G4Track track(new G4DynamicParticle(p, G4ThreeVector(0, 0, 1), e), 0, G4ThreeVector());
            G4Step step;
            track.SetStep(&step);
            step.SetTrack(&track);
            step.GetPreStepPoint()->SetMaterialCutsCouple(couple);
            step.GetPostStepPoint()->SetMaterialCutsCouple(couple);
            step.GetPreStepPoint()->SetStepStatus(fGeomBoundary);  // or the model asks the navigator for a safety
            step.GetPreStepPoint()->SetSafety(0);
            step.GetPreStepPoint()->SetKineticEnergy(e);
            msc->StartTracking(&track);
            model->SetCurrentCouple(couple);
            const double range = model->GetRange(p, e, couple);
            const double lambda = model->GetTransportMeanFreePath(p, e);
            double z = std::min(1e30, share * range);
            const double allowed = z;
            const double limit = model->ComputeTruePathLengthLimit(track, z);
            const double geom = cut * z;
            const double t = model->ComputeTrueStepLength(geom);
            std::fprintf(f, "%s,%s,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%.17g\n", pn, mn,
                         e, range, lambda, allowed, limit, z, geom, t, std::min(1e30, model->lambdaeff),
                         1 - model->cosThetaMin, 1 - model->cosTetMaxNuc, model->xtsec, model->singleScatteringMode ? 1 : 0,
                         model->effKinEnergy);
          }
        }
      }
    }
  }
  std::fclose(f);
  return 0;
}
