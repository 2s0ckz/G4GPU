// A program's own commands (docs/RISK.md V1137): ref/ui_commands/cases.inc defines commands of every kind and applies lines to them, good and bad, and this test compares
// what comes of them - the code, the string that SetNewValue gets, the values read back - with what Geant4 11.1.1 made of the same file (g4_commands.txt).
// Then what a program's command may not do: stand before one that Geant4 has. Host only.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "g4/G4GenericMessenger.hh"
#include "g4/G4StateManager.hh"
#include "g4/G4UIcmdWithoutParameter.hh"
#include "g4/G4UImanager.hh"
#include "g4/G4UnitsTable.hh"
#include "../ref/ui_commands/cases.inc"

// G4UImanager.hh reads the run manager and with it the engine. No command here starts a run, so these three stand in for the library.
namespace g4gpu::host {
template <typename R, typename H>
void TransportEngine<R, H>::Upload(const g4::FlatScene&, int, int) { std::abort(); }
template <typename R, typename H>
RunStats TransportEngine<R, H>::BeamOn(int, const Primary<R>*, unsigned long long, std::vector<double>&, std::vector<double>&, vis::TrajectoryBuffer, EventSink*,
                                       long long) { std::abort(); }
template <typename R, typename H>
void TransportEngine<R, H>::Free() { std::abort(); }
template void TransportEngine<double, G4StepHook>::Free();
template void TransportEngine<double, G4StepHook>::Upload(const g4::FlatScene&, int, int);
template RunStats TransportEngine<double, G4StepHook>::BeamOn(int, const Primary<double>*, unsigned long long, std::vector<double>&, std::vector<double>&,
                                                              vis::TrajectoryBuffer, EventSink*, long long);
}  // namespace g4gpu::host

namespace {
int g_fails = 0;
void check(bool ok, const char* what) {
  std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
  g_fails += !ok;
}
struct Own : G4UImessenger {
  Own() : seed("/random/setSeeds", this), box("/gun/volumeBox", this) {}
  void SetNewValue(G4UIcommand* c, G4String) override { ++(c == &seed ? seeds : boxes); }
  int seeds = 0, boxes = 0;
  G4UIcmdWithoutParameter seed, box;
};
}  // namespace

int main() {
  const char* dir = std::getenv("G4GPU_ORACLE");
  const std::string path = std::string(dir != nullptr ? dir : "ref/oracle") + "/../ui_commands/g4_commands.txt";
  std::ifstream in(path);
  if (!in) { std::printf("FAIL: no %s\n", path.c_str()); return 1; }
  const ui_cases::Lines mine = ui_cases::run();
  std::string line;
  std::size_t n = 0, wrong = 0;
  for (; std::getline(in, line); ++n) {
    if (!line.empty() && line.back() == '\r') { line.pop_back(); }
    if (n < mine.size() && mine[n] == line) { continue; }
    if (++wrong <= 20) { std::printf("  line %zu\n    Geant4 %s\n    here   %s\n", n + 1, line.c_str(), n < mine.size() ? mine[n].c_str() : "-"); }
  }
  std::printf("%zu lines of Geant4 11.1.1, %zu here, %zu differ\n", n, mine.size(), wrong);
  check(n > 300 && n == mine.size() && wrong == 0, "commands, parameters, units and states as in Geant4 11.1.1");

  Own own;
  auto* ui = G4UImanager::GetUIpointer();
  check(ui->ApplyCommand("/random/setSeeds 1 2") == 0 && own.seeds == 0, "a command that Geant4 has stays Geant4's");
  check(ui->ApplyCommand("/gun/volumeBox") == 0 && own.boxes == 1, "one that only this program has gives way");
  check(ui->ApplyCommand("/no/such") == fCommandNotFound, "an unknown command is not found");
  std::printf("test_ui_commands: %s\n", g_fails == 0 ? "OK" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
