// Applies cases.inc with Geant4: the reference of tests/test_ui_commands.cu (docs/RISK.md V1137).
//   cmake -S ref/ui_commands -B <dir> -G "Visual Studio 16 2019" -A x64 -DGeant4_DIR=<install>/lib/cmake/Geant4 ; <dir>/Release/g4_commands.exe ref/ui_commands/g4_commands.txt
#include "G4GenericMessenger.hh"
#include "G4GlobalMagFieldMessenger.hh"
#include "G4StateManager.hh"
#include "G4UIcmdWith3Vector.hh"
#include "G4UIcmdWith3VectorAndUnit.hh"
#include "G4UIcmdWithABool.hh"
#include "G4UIcmdWithADouble.hh"
#include "G4UIcmdWithADoubleAndUnit.hh"
#include "G4UIcmdWithALongInt.hh"
#include "G4UIcmdWithAString.hh"
#include "G4UIcmdWithAnInteger.hh"
#include "G4UIcmdWithoutParameter.hh"
#include "G4UIdirectory.hh"
#include "G4UImanager.hh"
#include "G4UImessenger.hh"
#include "G4UIsession.hh"
#include "G4UIparameter.hh"
#include "G4UnitsTable.hh"
#include "globals.hh"
#include "cases.inc"
int main(int argc, char** argv) {
  if (argc < 2) { return 2; }
  const auto lines = ui_cases::run();
  std::FILE* f = std::fopen(argv[1], "wb");
  for (const auto& l : lines) { std::fprintf(f, "%s\n", l.c_str()); }
  std::fclose(f);
}
