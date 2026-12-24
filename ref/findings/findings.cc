// Reproducers for docs/G4_FINDINGS.md. Nothing of the port is in here: Geant4's own classes, called as
// Geant4 calls them.
//
//   findings unbound          G4UnstableFragmentBreakUp::BreakUpChain on Al22 at rest but for the recoil
//                             of the photons it emitted: the four-momentum before and after.
//   findings void [events]    G4BinaryCascade::ApplyYourself, 800 MeV protons on C12: how often the
//                             products carry more than beam and target, and how much.
#include "G4BinaryCascade.hh"
#include "G4DynamicParticle.hh"
#include "G4ExcitationHandler.hh"
#include "G4Fragment.hh"
#include "G4HadFinalState.hh"
#include "G4HadProjectile.hh"
#include "G4NucleiProperties.hh"
#include "G4Nucleus.hh"
#include "G4PreCompoundModel.hh"
#include "G4Proton.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4UnstableFragmentBreakUp.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4Version.hh"
#include "QBBC.hh"
#include "Randomize.hh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

class Detector : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* l = new G4LogicalVolume(new G4Box("W", 1 * m, 1 * m, 1 * m),
                                  G4NistManager::Instance()->FindOrBuildMaterial("G4_C"), "W");
    return new G4PVPlacement(nullptr, G4ThreeVector(), l, "W", nullptr, false, 0);
  }
};

static void unbound() {
  const G4double al22 = G4NucleiProperties::GetNuclearMass(22, 13);
  const G4double p_mg21 = G4NucleiProperties::GetNuclearMass(21, 12) + G4Proton::Proton()->GetPDGMass();
  std::printf("Al22 - (Mg21 + p) = %+.6f MeV: the ground state cannot decay\n", al22 - p_mg21);
  G4UnstableFragmentBreakUp model;
  for (double p : {0.0, 2.003, 20.0, 200.0}) {
    const G4LorentzVector before(0, 0, p, std::sqrt(al22 * al22 + p * p));
    G4Fragment nucleus(22, 13, before);
    G4FragmentVector out;
    const G4bool done = model.BreakUpChain(&out, &nucleus);
    G4LorentzVector after = nucleus.GetMomentum();
    for (auto* f : out) { after += f->GetMomentum(); }
    std::printf("  recoil %8.3f MeV/c: %s; energy %+.6f MeV, momentum %+.4f MeV/c\n", p,
                done ? "decays" : "stays", after.e() - before.e(), after.z() - before.z());
  }
}

static void destroyed(long n) {
  auto* bic = new G4BinaryCascade(new G4PreCompoundModel(new G4ExcitationHandler));
  const G4DynamicParticle beam(G4Proton::Proton(), G4ThreeVector(0, 0, 1), 800 * MeV);
  long bad = 0;
  double sum = 0, worst = 0;
  for (long i = 0; i < n; ++i) {
    G4HadProjectile projectile(beam);
    G4Nucleus target(12, 6);
    G4HadFinalState* r = bic->ApplyYourself(projectile, target);
    double e = 0;
    const int ns = static_cast<int>(r->GetNumberOfSecondaries());
    for (int k = 0; k < ns; ++k) { e += r->GetSecondary(k)->GetParticle()->GetTotalEnergy(); }
    const double extra = e - projectile.GetTotalEnergy() - G4NucleiProperties::GetNuclearMass(12, 6);
    if (r->GetStatusChange() == stopAndKill && std::fabs(extra) > 1 * MeV) {
      ++bad;
      sum += extra;
      worst = std::max(worst, extra);
    }
    for (int k = 0; k < ns; ++k) { delete r->GetSecondary(k)->GetParticle(); }
    r->Clear();
  }
  std::printf("800 MeV p on C12, %ld interactions: %ld are off by more than 1 MeV, on average by %+.1f MeV,"
              " at most %+.1f\n", n, bad, bad > 0 ? sum / bad : 0.0, worst);
}

int main(int argc, char** argv) {
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Detector);
  auto* pl = new QBBC;
  pl->SetVerboseLevel(0);
  rm->SetUserInitialization(pl);
  rm->InitializeGeometry();
  rm->InitializePhysics();
  CLHEP::HepRandom::setTheSeed(20261223);
  std::printf("%s\n", G4Version.c_str());
  if (argc > 1 && std::strcmp(argv[1], "void") == 0) {
    destroyed(argc > 2 ? std::atol(argv[2]) : 100000);
  } else {
    unbound();
  }
  std::fflush(stdout);
  return 0;
}
