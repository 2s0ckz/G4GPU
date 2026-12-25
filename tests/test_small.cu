// The small classes that programs for Geant4 use besides its large ones: units and constants of CLHEP, G4VStateDependent, G4Cache and its two relatives, threads and locks,
// G4Timer, the names of G4PhysListFactory. Host only.
//
// ref/small/small.inc is compiled here and against Geant4 11.1.1, and the lines of the two are compared, numbers to the last digit (docs/RISK.md V1203).
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "CLHEP/Units/PhysicalConstants.h"
#include "CLHEP/Units/SystemOfUnits.h"
#include "CLHEP/Vector/Rotation.h"
#include "CLHEP/Random/RandFlat.h"
#include "g4/G4AutoDelete.hh"
#include "g4/G4AutoLock.hh"
#include "g4/G4Cache.hh"
#include "g4/G4DataVector.hh"
#include "g4/G4PhysListFactory.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4StatAnalysis.hh"
#include "g4/G4StatDouble.hh"
#include "g4/G4StateManager.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Threading.hh"
#include "g4/G4Timer.hh"
#include "g4/G4TouchableHandle.hh"
#include "g4/G4VPrimitiveScorer.hh"
#include "g4/G4VSensitiveDetector.hh"
#include "g4/G4VStateDependent.hh"
#include "g4/G4VTouchable.hh"
#include "g4/Randomize.hh"
#include "../ref/small/small.inc"

int main(int argc, char**) {
  if (argc > 1) {  // a list that is not here ends the program
    G4PhysListFactory().GetReferencePhysList("FTFP_BERT");
    std::printf("not refused\n");
    return 0;
  }
  std::vector<std::string> mine, theirs;
  small_classes::all([&mine](const char* l) { mine.push_back(l); });
  std::ifstream in("ref/small/g4_small.txt");
  for (std::string l; std::getline(in, l);) {
    if (!l.empty() && l.back() == '\r') { l.pop_back(); }
    theirs.push_back(l);
  }
  int fails = mine.size() != theirs.size() || theirs.empty();
  if (fails != 0) { std::printf("  FAIL %zu lines, 11.1.1 has %zu\n", mine.size(), theirs.size()); }
  for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
    if (mine[i] == theirs[i]) { continue; }
    std::printf("  FAIL here   %s\n       11.1.1 %s\n", mine[i].c_str(), theirs[i].c_str());
    ++fails;
  }
  if (G4PhysListFactory(0).GetReferencePhysList("QBBC") == nullptr || &CLHEP::mm != &::mm) {
    std::printf("  FAIL the list QBBC, or two units of one name\n");
    ++fails;
  }
  std::printf("%zu lines compared\n", mine.size());
  std::printf(fails == 0 ? "test_small: OK\n" : "test_small: %d FAILED\n", fails);
  return fails == 0 ? 0 : 1;
}
