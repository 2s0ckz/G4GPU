// g4_weights <events> <seed>: the sums of weights.inc with Geant4 11.1.1 and its QBBC.
#include "G4Box.hh"
#include "G4Event.hh"
#include "G4GeneralParticleSource.hh"
#include "G4HCofThisEvent.hh"
#include "G4LogicalVolume.hh"
#include "G4MultiFunctionalDetector.hh"
#include "G4NistManager.hh"
#include "G4PSDoseDeposit.hh"
#include "G4PVPlacement.hh"
#include "G4RunManager.hh"
#include "G4SDManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4THitsMap.hh"
#include "G4UImanager.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"
#include "weights.inc"
class Event : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event*) override { weighted::sums().event = 0; }
  void EndOfEventAction(const G4Event* e) override {
    auto& s = weighted::sums();
    s.plain += s.event;
    s.plain_sq += s.event * s.event;
    double dose = 0;
    const auto* map = static_cast<G4THitsMap<G4double>*>(e->GetHCofThisEvent()->GetHC(0));
    for (const auto& [copy, v] : *map->GetMap()) { dose += *v / gray; }
    s.dose += dose;
    s.dose_sq += dose * dose;
  }
};
int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 1000;
  G4Random::setTheSeed(argc > 2 ? std::atol(argv[2]) : 1);
  G4RunManager rm;
  rm.SetUserInitialization(new weighted::Detector);
  rm.SetUserInitialization(new QBBC(0));
  rm.SetUserAction(new weighted::Source);
  rm.SetUserAction(new weighted::Step);
  rm.SetUserAction(new Event);
  rm.Initialize();
  for (const bool biased : {false, true}) {
    for (const char* const* c = weighted::commands(biased); *c != nullptr; ++c) {
      if (G4UImanager::GetUIpointer()->ApplyCommand(*c) != 0) { return 2; }
    }
    weighted::sums() = {};
    rm.BeamOn(n);
    std::printf("%s, %d events\n", biased ? "with weights" : "drawn from the spectrum", n);
    weighted::print("dose (Gy)", n, weighted::sums().dose, weighted::sums().dose_sq);
    weighted::print("energy without weights (MeV)", n, weighted::sums().plain, weighted::sums().plain_sq);
  }
  std::fflush(nullptr);
  std::_Exit(0);
}
