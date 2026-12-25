// A program's own G4Run against Geant4 11.1.1: who is called when, how often, and what the run and the manager know at that moment (docs/RISK.md V1205). Host only.
//
// ref/run/run.inc is compiled for both. Geant4's lines are in ref/run/g4_run.txt; in the engine's place stands a loop that gives back one event after the other.
// test_run -refuse abort | hits runs into one refusal each.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "g4/G4Event.hh"
#include "g4/G4EventManager.hh"
#include "g4/G4MultiFunctionalDetector.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PSEnergyDeposit.hh"
#include "g4/G4ParticleGun.hh"
#include "g4/G4ParticleTable.hh"
#include "g4/G4Run.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4StateManager.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4UserRunAction.hh"
#include "g4/QBBC.hh"

namespace {
int g_runs = 0;  // runs of the engine
}
namespace g4gpu::host {
template <typename R, typename H>
void TransportEngine<R, H>::Upload(const g4::FlatScene&, int batch, int) { batch_ = batch > 0 ? batch : 1000; }
template <typename R, typename H>
RunStats TransportEngine<R, H>::BeamOn(int n, PrimaryFeed<R>& feed, unsigned long long, std::vector<double>& sum, std::vector<double>& sq, vis::TrajectoryBuffer, EventSink* sink, long long) {
  const std::vector<double> e(G4SDManager::GetSDMpointer()->Scorers().size(), 0.5);
  sum.assign(e.size(), 0.5 * n);
  sq.assign(e.size(), 0.25 * n);
  ++g_runs;
  for (int first = 0, got = 0; feed.Take(first, 1000, &got), got > 0; first += got) {}  // the generator is asked for every event, and by the feed
  for (int i = 0; sink != nullptr && i < n; ++i) { sink->Event(i, e.data(), static_cast<int>(e.size())); }
  return {};
}
template <typename R, typename H>
void TransportEngine<R, H>::Free() {}
template class TransportEngine<double, G4StepHook>;
}  // namespace g4gpu::host

#include "../ref/run/run.inc"

namespace {
int g_fails = 0;

struct Box : G4VUserDetectorConstruction {
  G4LogicalVolume* w = nullptr;
  G4VPhysicalVolume* Construct() override {
    w = new G4LogicalVolume(new G4Box("W", m, m, m), G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER"), "W");
    return new G4PVPlacement(nullptr, {}, w, "W", nullptr, false, 0);
  }
  // An event action needs a scorer here (it is refused without one), and Geant4's program has none: it changes none of the lines.
  void ConstructSDandField() override {
    auto* d = new G4MultiFunctionalDetector("det");
    d->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
    SetSensitiveDetector(w, d);
  }
};

struct Asks : G4UserRunAction {
  explicit Asks(bool abort) : abort_(abort) {}
  struct R : G4Run {
    void RecordEvent(const G4Event* e) override { e->GetHCofThisEvent(); }
  };
  G4Run* GenerateRun() override { return abort_ ? nullptr : new R; }
  void BeginOfRunAction(const G4Run*) override { if (abort_) { G4RunManager::GetRunManager()->AbortRun(); } }
  bool abort_;
};

void run(int which, const G4String& refuse = "") {
  G4RunManager m;
  m.SetUserInitialization(new Box);
  m.SetUserInitialization(new QBBC(0));
  m.Initialize();
  if (!refuse.empty()) {
    m.SetUserAction(new runs::Gun);
    m.SetUserAction(new Asks(refuse == "abort"));
    m.BeamOn(1);
    return;
  }
  runs::program(m, which);
}

/// Runs this program anew, for a scene of its own.
int again(const std::string& self, const std::string& arguments, std::string* said) {
  const std::string file = self + ".again.txt";
  const int code = std::system(("\"\"" + self + "\" " + arguments + " >\"" + file + "\" 2>&1\"").c_str());
  {
    std::ifstream f(file);
    said->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  }
  std::remove(file.c_str());
  return code;
}

void refused(const std::string& self, const char* what, const char* name) {
  std::string said;
  const int code = again(self, std::string("-refuse ") + what, &said);
  if (code != 2 || said.find(name) == std::string::npos) {
    std::printf("  FAIL %s was not refused by its name: code %d, %s\n", what, code, said.c_str());
    ++g_fails;
  }
}
}  // namespace

int main(int argc, char** argv) {
  runs::out = [](const char* l) { std::printf("%% %s\n", l); std::fflush(stdout); };
  if (argc > 2 && std::strcmp(argv[1], "-refuse") == 0) { run(0, argv[2]); return 0; }
  if (argc > 2 && std::strcmp(argv[1], "-program") == 0) {
    run(std::atoi(argv[2]));
    std::printf("%% done\n& %d\n", g_runs);
    return 0;
  }
  std::vector<std::string> theirs, mine;
  {
    std::ifstream in("ref/run/g4_run.txt");
    for (std::string l; std::getline(in, l);) {
      if (!l.empty() && l.back() == '\r') { l.pop_back(); }
      theirs.push_back(l);
    }
  }
  for (int i = 0; i < 6; ++i) {
    std::string said;
    const int code = again(argv[0], "-program " + std::to_string(i), &said);
    mine.push_back("program " + std::to_string(i));
    int runs = 0, threads = 0;
    std::istringstream in(said);
    for (std::string l; std::getline(in, l);) {
      if (l.compare(0, 2, "% ") == 0) { mine.push_back(l.substr(2)); }
      threads += l.rfind("4 threads were asked for", 0) == 0;  // once a run, and not in one without events
      if (l.compare(0, 2, "& ") == 0) { std::sscanf(l.c_str(), "& %d", &runs); }
    }
    // Whether the engine gives its events one by one is no longer asked: the primaries come in windows, so nobody knows at the start whether a later event has
    // several, and the book (G4RunManager::EventBook) hears of every one. Until it has something to do that is one call an event.
    if (code != 0 || runs != 3 || threads != 3) {
      std::printf("  FAIL program %d: code %d, %d runs, should be 3; %d of them speak of the threads\n", i, code, runs, threads);
      ++g_fails;
    }
  }
  int shown = 0;
  for (std::size_t i = 0; i < (std::max)(mine.size(), theirs.size()); ++i) {
    const std::string m = i < mine.size() ? mine[i] : "(nothing)", t = i < theirs.size() ? theirs[i] : "(nothing)";
    if (m == t) { continue; }
    if (++shown <= 8) { std::printf("  FAIL line %zu\n       here   %s\n       11.1.1 %s\n", i + 1, m.c_str(), t.c_str()); }
    ++g_fails;
  }
  std::printf("6 programs, %zu lines compared with Geant4 11.1.1\n", theirs.size());
  refused(argv[0], "abort", "G4RunManager::AbortRun");
  refused(argv[0], "hits", "G4Event::GetHCofThisEvent");
  std::printf(g_fails == 0 ? "test_run: OK\n" : "test_run: %d FAILED\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
