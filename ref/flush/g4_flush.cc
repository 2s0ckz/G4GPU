// g4_flush <slices|wedge> <gamma|proton> <events> <seed>: the energy an event in each volume of flush.inc, with Geant4 11.1.1 and its QBBC.
#include "G4Box.hh"
#include "G4Event.hh"
#include "G4HCofThisEvent.hh"
#include "G4LogicalVolume.hh"
#include "G4MultiFunctionalDetector.hh"
#include "G4NistManager.hh"
#include "G4PSEnergyDeposit.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysicalConstants.hh"
#include "G4RunManager.hh"
#include "G4SDManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4THitsMap.hh"
#include "G4Tubs.hh"
#include "G4UserEventAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"
#include "flush.inc"
class Event : public G4UserEventAction {
 public:
  void EndOfEventAction(const G4Event* e) override {
    const int n = e->GetHCofThisEvent()->GetNumberOfCollections();
    sum.resize(n);
    sq.resize(n);
    for (int i = 0; i < n; ++i) {
      double v = 0;
      for (const auto& [copy, x] : *static_cast<G4THitsMap<G4double>*>(e->GetHCofThisEvent()->GetHC(i))->GetMap()) { v += *x; }
      sum[i] += v;
      sq[i] += v * v;
    }
  }
  std::vector<double> sum, sq;
};
int main(int argc, char** argv) {
  if (argc < 5) { return 2; }
  flush::scene() = argv[1];
  const int n = std::atoi(argv[3]);
  G4Random::setTheSeed(std::atol(argv[4]));
  G4RunManager rm;
  auto* det = new flush::Detector;
  rm.SetUserInitialization(det);
  rm.SetUserInitialization(new QBBC(0));
  auto* sums = new Event;  // after the physics list, as Geant4 asks
  rm.SetUserAction(new flush::Source(argv[2]));
  rm.SetUserAction(sums);
  rm.Initialize();
  rm.BeamOn(n);
  std::printf("run %s %s %d events, seed %s\n", argv[1], argv[2], n, argv[4]);
  for (std::size_t i = 0; i < det->names.size(); ++i) {
    const double mean = sums->sum[i] / n;
    std::printf("%s %.10g %.4g\n", det->names[i].c_str(), mean, std::sqrt((sums->sq[i] / n - mean * mean) / (n - 1)));
  }
  std::fflush(nullptr);
  std::_Exit(0);
}
