// The energy in ten slices that fill a tube, and in a wedge of 400 mm radius and a box behind it, on the card, against a running Geant4 11.1.1 (docs/RISK.md V1207).
//
// The set-ups are ref/flush/flush.inc, which both programs compile. Until V1207 the first slice was not met, and what left the wedge through the face where phi ends stayed in its water.
//
//   test_flush_dose                                   the four cases, each in a process of its own, for a program has one geometry
//   test_flush_dose <slices|wedge> <gamma|proton> [events] [seed]
#include <cuda_runtime.h>

#include <fstream>
#include <map>
#include <sstream>

#include "g4/G4Box.hh"
#include "g4/G4Event.hh"
#include "g4/G4LogicalVolume.hh"
#include "g4/G4MultiFunctionalDetector.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PSEnergyDeposit.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4ParticleGun.hh"
#include "g4/G4ParticleTable.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Tubs.hh"
#include "g4/G4VUserDetectorConstruction.hh"
#include "g4/G4VUserPrimaryGeneratorAction.hh"
#include "g4/QBBC.hh"
#include "g4/Randomize.hh"
#include "../ref/flush/flush.inc"

namespace {
struct Value { double mean = 0, error = 0; };
/// The lines after "run <scene> <particle> ".
std::map<std::string, Value> reference(const std::string& scene, const std::string& particle) {
  std::map<std::string, Value> out;
  std::ifstream in("ref/flush/g4_flush.txt");
  std::string line;
  bool mine = false;
  while (std::getline(in, line)) {
    std::istringstream is(line);
    std::string name;
    Value v;
    is >> name;
    if (name == "run") {
      std::string s, p;
      is >> s >> p;
      mine = s == scene && p == particle;
    } else if (mine && is >> v.mean >> v.error) {
      out[name] = v;
    }
  }
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    int fails = 0;
    for (const char* c : {"slices gamma", "slices proton", "wedge gamma", "wedge proton"}) {
      std::fflush(stdout);
      fails += std::system(("\"\"" + std::string(argv[0]) + "\" " + c + "\"").c_str()) != 0;
    }
    std::printf(fails == 0 ? "test_flush_dose: OK\n" : "test_flush_dose: %d of 4 cases FAILED\n", fails);
    return fails == 0 ? 0 : 1;
  }
  const std::string particle = argv[2];
  flush::scene() = argv[1];
  const int n = argc > 3 ? std::atoi(argv[3]) : particle == "gamma" ? 1000000 : 200000;
  _putenv_s("G4GPU_LOSS_TABLES", "11.1.1");  // Geant4 as released is the other side (V1057)
  _putenv_s("G4GPU_STEP_RANGE", "11.1.1");  // and its steps (V1245)
  const auto ref = reference(argv[1], particle);
  G4Random::setTheSeed(argc > 4 ? std::atol(argv[4]) : 1);
  G4RunManager rm;
  auto* const det = new flush::Detector;
  rm.SetUserInitialization(det);
  rm.SetUserInitialization(new QBBC(0));
  rm.SetUserAction(new flush::Source(particle));
  rm.Initialize();
  rm.BeamOn(n);
  int fails = ref.size() != det->names.size();
  std::printf("%s, %s, %d events; MeV an event\n", argv[1], argv[2], n);
  for (std::size_t i = 0; i < det->names.size(); ++i) {
    const double mean = det->scorers[i]->total / n, error = std::sqrt(std::max(0., det->scorers[i]->total_sq / n - mean * mean) / (n - 1));
    const auto it = ref.find(det->names[i]);
    if (it == ref.end()) { std::printf("  %-8s %.6g +- %.2g  FAIL no reference\n", det->names[i].c_str(), mean, error); ++fails; continue; }
    const Value& g = it->second;
    const double sigma = (mean - g.mean) / std::hypot(error, g.error);
    const bool ok = std::fabs(sigma) < 4;
    std::printf("  %-8s %10.6g +- %-8.2g Geant4 %10.6g +- %-8.2g %+8.2f sigma %+9.2f %%%s\n", det->names[i].c_str(), mean, error, g.mean, g.error, sigma, 100 * (mean / g.mean - 1), ok ? "" : "  FAIL");
    fails += !ok;
  }
  return fails == 0 ? 0 : 1;
}
