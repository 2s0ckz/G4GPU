#include <chrono>
#include "CLHEP/Units/PhysicalConstants.h"
#include "CLHEP/Units/SystemOfUnits.h"
#include "G4AutoLock.hh"
#include "G4Cache.hh"
#include "G4DataVector.hh"
#include "G4PhysListFactory.hh"
#include "G4PhysicalConstants.hh"
#include "G4StatAnalysis.hh"
#include "G4StatDouble.hh"
#include "G4StateManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4Threading.hh"
#include "G4Timer.hh"
#include "G4VStateDependent.hh"
#include "Randomize.hh"
#include "small.inc"
int main() {
  small_classes::all([](const char* l) { std::printf("= %s\n", l); });
  std::fflush(nullptr);
  std::_Exit(0);
}
