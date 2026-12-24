// The angle at which a 14 MeV e+ or e- leaves 1.1 mm of lead: Geant4 11.1.1's QBBC, the reference of
// tests/test_lepton_transport.cu's exit-angle block (docs/RISK.md V922).
//
// The primary alone: its secondaries are killed as they are made, which changes nothing it does itself. The
// direction is that of the post-step point of the step that ends on a face of the slab, so
// the scattering of that last step is in it.
//
//   exit_angle <events> <seed>       lines that start with "row," are data
#include "G4Box.hh"
#include "G4Electron.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4Positron.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"

#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kBins = 40;
struct Sums {
  long long n = 0, through = 0, back = 0, hist[kBins] = {};
  double cosine = 0, cosine2 = 0, energy = 0, energy2 = 0;
} gSums;
const G4ParticleDefinition* gParticle = nullptr;
G4VPhysicalVolume* gSlab = nullptr;

class Det : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* wl = new G4LogicalVolume(new G4Box("World", 1 * m, 1 * m, 1 * m),
                                   nist->FindOrBuildMaterial("G4_Galactic"), "World");
    auto* pb = new G4LogicalVolume(new G4Box("Slab", 50 * cm, 50 * cm, 0.55 * mm),
                                   nist->FindOrBuildMaterial("G4_Pb"), "Slab");
    gSlab = new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 0.55 * mm), pb, "Slab", wl, false, 0);
    return new G4PVPlacement(nullptr, G4ThreeVector(), wl, "World", nullptr, false, 0);
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  void GeneratePrimaries(G4Event* ev) override {
    gun_.SetParticleDefinition(const_cast<G4ParticleDefinition*>(gParticle));
    gun_.SetParticleEnergy(14 * MeV);
    gun_.SetParticlePosition({0, 0, -1 * mm});
    gun_.SetParticleMomentumDirection({0, 0, 1});
    gun_.GeneratePrimaryVertex(ev);
    ++gSums.n;
  }

 private:
  G4ParticleGun gun_{1};
};

class Primaries : public G4UserStackingAction {
 public:
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    return t->GetParentID() == 0 ? fUrgent : fKill;
  }
};

class Faces : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* s) override {
    const G4StepPoint* post = s->GetPostStepPoint();
    if (s->GetPreStepPoint()->GetPhysicalVolume() != gSlab || post->GetStepStatus() != fGeomBoundary) {
      return;
    }
    const double c = post->GetMomentumDirection().z(), e = post->GetKineticEnergy();
    if (post->GetPosition().z() > 0.55 * mm) {
      ++gSums.through;
      gSums.cosine += c;
      gSums.cosine2 += c * c;
      gSums.energy += e;
      gSums.energy2 += e * e;
      const int b = static_cast<int>(c * kBins);
      ++gSums.hist[b < 0 ? 0 : b >= kBins ? kBins - 1 : b];
    } else {
      ++gSums.back;
    }
    s->GetTrack()->SetTrackStatus(fStopAndKill);
  }
};

}  // namespace

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 1000000;
  const long seed = argc > 2 ? std::atol(argv[2]) : 9220001;
  auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
  rm->SetUserInitialization(new Det());
  rm->SetUserInitialization(new QBBC(0));
  gParticle = G4Positron::Positron();
  rm->SetUserAction(new Gun());
  rm->SetUserAction(new Primaries());
  rm->SetUserAction(new Faces());
  rm->Initialize();
  G4Random::setTheSeed(seed);
  for (const G4ParticleDefinition* p :
       {static_cast<const G4ParticleDefinition*>(G4Positron::Positron()),
        static_cast<const G4ParticleDefinition*>(G4Electron::Electron())}) {
    gParticle = p;
    gSums = Sums{};
    rm->BeamOn(n);
    std::printf("row,%s,%lld,%lld,%lld,%.17g,%.17g,%.17g,%.17g", p->GetParticleName().c_str(), gSums.n,
                gSums.through, gSums.back, gSums.cosine, gSums.cosine2, gSums.energy, gSums.energy2);
    for (const long long h : gSums.hist) { std::printf(",%lld", h); }
    std::printf("\n");
  }
  delete rm;
  return 0;
}
