// The small classes that programs for Geant4 use besides its large ones: units and constants of CLHEP, G4VStateDependent, G4Cache and its two relatives, threads and locks,
// G4Timer, the names of G4PhysListFactory. Host only.
//
// ref/small/small.inc is compiled here and against Geant4 11.1.1, and the lines of the two are compared, numbers to the last digit (docs/RISK.md V1203).
#include <chrono>
#include <cstdio>
#include <cstdlib>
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
#include "g4/G4GlobalMagFieldMessenger.hh"
#include "g4/G4PhysListFactory.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4StatAnalysis.hh"
#include "g4/G4StatDouble.hh"
#include "g4/G4StateManager.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Threading.hh"
#include "g4/G4Timer.hh"
#include "g4/G4TouchableHandle.hh"
#include "g4/G4UItcsh.hh"
#include "g4/G4VPrimitiveScorer.hh"
#include "g4/G4VSensitiveDetector.hh"
#include "g4/G4VStateDependent.hh"
#include "g4/G4VTouchable.hh"
#include "g4/Randomize.hh"
#include "../ref/small/small.inc"
#include "no_engine.cuh"

namespace {
/// The program once more, with what it is to do and what it finds at its input.
int again(const char* self, const std::string& what, const std::string& input, std::string* said) {
  const std::string in = std::string(self) + ".in.txt", out = std::string(self) + ".out.txt";
  std::ofstream(in) << input;
  const int code = std::system(("\"\"" + std::string(self) + "\" " + what + " <\"" + in + "\" >\"" + out + "\" 2>&1\"").c_str());
  std::ifstream f(out);
  said->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return code;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) {
    const std::string what = argv[1];
    if (what == "list") { G4PhysListFactory().GetReferencePhysList("FTFP_BERT"); }  // a list that is not here ends the program
    if (what == "field") { G4GlobalMagFieldMessenger field(G4ThreeVector(0, 0, 1 * tesla)); }
    if (what == "command") {
      G4GlobalMagFieldMessenger field;
      G4UImanager::GetUIpointer()->ApplyCommand("/globalField/setValue 0 0 1 tesla");
    }
    if (what == "restore") { G4Random::restoreEngineStatus("beginOfRun.rndm"); }
    if (what == "terminal") {
      G4GlobalMagFieldMessenger field;
      G4UIterminal session(new G4UItcsh("%s%/> "));
      session.SessionStart();
      G4Random::saveEngineStatus("a.rndm");
      G4Random::saveEngineStatus("b.rndm");
      std::printf("level %d, code %d\n", field.GetVerboseLevel(), session.GetLastReturnCode());
    }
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
  const struct { const char *what, *input; int code; std::vector<const char*> has, has_not; } programs[] = {
      {"list", "", 2, {"FTFP_BERT"}, {"not refused"}},
      {"field", "", 2, {"a field that is not zero"}, {"not refused"}},
      {"command", "", 2, {"a field that is not zero"}, {"not refused"}},
      {"restore", "", 2, {"restoreEngineStatus(\"beginOfRun.rndm\")"}, {"not refused"}},
      // Blanks around a command, a line in two parts, a remark, one of each refusal, one that is not in this terminal, and after exit nothing more.
      {"terminal", "  /globalField/ver_\r\nbose 3 \r\n# a remark\n\n  cont \r\nls /run\n/globalField/verbose x\n/globalField/setValue 0 0 0 kmm\n/globalField/verbose -1\n/no/such 1\nexit\n/globalField/verbose 5\n", 0,
       {"PreInit/> ", "# a remark", "\"ls\" is not in this terminal", "command </no/such 1> not found", "Parameter is wrong type and/or is not omittable (index 0)", "Parameter is out of candidate list (index 3)", "saveEngineStatus(\"a.rndm\")", "level 3, code 100", "not refused"}, {"b.rndm", "<cont> not found", "command refused", "  cont"}},
      {"terminal", "/globalField/verbose 4", 0, {"level 4, code 0"}, {}},  // the input ends without an exit
  };
  for (const auto& p : programs) {
    std::string said;
    const int code = again(argv[0], p.what, p.input, &said);
    bool good = code == p.code;
    for (const char* s : p.has) { good = good && said.find(s) != std::string::npos; }
    for (const char* s : p.has_not) { good = good && said.find(s) == std::string::npos; }
    if (!good) { std::printf("  FAIL the program \"%s\" ended with %d and said:\n%s\n", p.what, code, said.c_str()); ++fails; }
  }
  std::printf("%zu lines compared\n", mine.size());
  std::printf(fails == 0 ? "test_small: OK\n" : "test_small: %d FAILED\n", fails);
  return fails == 0 ? 0 : 1;
}
