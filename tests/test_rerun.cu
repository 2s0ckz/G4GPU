// What a program's own commands do between two runs (docs/RISK.md V1138): another geometry, another scorer and another cut are in the second run, a refused command ends
// its macro with Geant4's code, and G4Exception ends the program or does not, as in Geant4 11.1.1.
//
// Host only. The engine is a stand-in that "scores" in each volume with a scorer the mass of its solid in grams, so that a run says which scene was on the card;
// test_surface -rerun does the same with the engine itself. test_rerun -fatal ends by a FatalException.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "g4/G4GenericMessenger.hh"
#include "g4/G4GeometryManager.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PhysicalVolumeStore.hh"
#include "g4/G4SolidStore.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UImanager.hh"
#include "g4/QBBC.hh"
#include "geometry/volume_of.cuh"

namespace {
int g_fails = 0;
void check(bool ok, const char* what) {
  std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
  g_fails += !ok;
}
int g_uploads = 0, g_frees = 0, g_runs = 0, g_batch = -1;
double g_cut = 0;
std::size_t g_volumes = 0;
std::vector<double> g_scores;
}  // namespace

namespace g4gpu::host {
template <typename R, typename H>
void TransportEngine<R, H>::Upload(const g4::FlatScene& s, int batch, int) {
  ++g_uploads;
  g_batch = batch;
  batch_ = batch > 0 ? batch : 1000 + g_uploads;  // "from the free memory", another each time
  g_cut = s.range_cut_mm;
  g_volumes = s.volumes.size();
  g_scores.assign(G4SDManager::GetSDMpointer()->Scorers().size(), 0.0);
  for (const auto& v : s.volumes) {
    if (v.score_index >= 0) { g_scores.at(v.score_index) += geom::solid_volume(s.pool.store(), v.solid) * 1e-3 * s.materials.m[v.material].density; }
  }
}
template <typename R, typename H>
RunStats TransportEngine<R, H>::BeamOn(int n, const Primary<R>*, unsigned long long, std::vector<double>& sum, std::vector<double>& sq, vis::TrajectoryBuffer, EventSink* sink, long long) {
  ++g_runs;
  sum = g_scores;
  sq = g_scores;
  std::vector<double> each = g_scores;
  for (double& v : each) { v /= n; }
  for (int i = 0; sink != nullptr && i < n; ++i) { sink->Event(i, each.data(), static_cast<int>(each.size())); }
  return {};
}
template <typename R, typename H>
void TransportEngine<R, H>::Free() { ++g_frees; }
template class TransportEngine<double, G4StepHook>;
}  // namespace g4gpu::host

namespace {
enum class How { kLeavesOld, kCleansStores, kKeepsVolumes };

/// A box of water, whose size a command sets, in a world of air; as Geant4's examples write it, in three manners.
class Detector : public G4VUserDetectorConstruction {
 public:
  explicit Detector(How how) : how_(how) {
    m_ = new G4GenericMessenger(this, "/det/", "the box");
    m_->DeclareMethodWithUnit("size", "cm", &Detector::SetSize).SetParameterName("s", false).SetRange("s>0.").SetStates(G4State_PreInit, G4State_Idle);
    m_->DeclareMethod("twice", &Detector::SetSize);
    m_->DeclareMethod("second", &Detector::Second);
    m_->DeclareMethod("more", &Detector::More);
  }
  ~Detector() override { delete m_; }
  G4VPhysicalVolume* Construct() override {
    ++constructs;
    if (how_ == How::kKeepsVolumes && world_ != nullptr) { return world_; }
    if (how_ == How::kCleansStores) {
      G4GeometryManager::GetInstance()->OpenGeometry();
      G4PhysicalVolumeStore::GetInstance()->Clean();
      G4LogicalVolumeStore::GetInstance()->Clean();
      G4SolidStore::GetInstance()->Clean();
    }
    auto* nist = G4NistManager::Instance();
    auto* wl = new G4LogicalVolume(new G4Box("World", 1 * m, 1 * m, 1 * m), nist->FindOrBuildMaterial("G4_AIR"), "World");
    world_ = new G4PVPlacement(nullptr, G4ThreeVector(), wl, "World", nullptr, false, 0);
    box_ = new G4LogicalVolume(new G4Box("Box", size / 2, size / 2, size / 2), nist->FindOrBuildMaterial("G4_WATER"), "Box");
    new G4PVPlacement(nullptr, G4ThreeVector(), box_, "Box", wl, false, 0);
    return world_;
  }
  void ConstructSDandField() override {
    if (how_ == How::kKeepsVolumes && det != nullptr) { return; }
    det = new G4MultiFunctionalDetector("d");
    det->RegisterPrimitive(e = new G4PSEnergyDeposit("e"));
    SetSensitiveDetector("Box", det);
  }
  void SetSize(G4double s) {
    size = s;
    G4RunManager::GetRunManager()->ReinitializeGeometry();
  }
  /// A second scorer for the box's detector, and then a detector of its own for it.
  void Second() { det->RegisterPrimitive(second = new G4PSEnergyDeposit("second")); }
  void More() {
    auto* d = new G4MultiFunctionalDetector("more");
    d->RegisterPrimitive(more = new G4PSEnergyDeposit("more"));
    SetSensitiveDetector(box_, d);
  }
  G4double size = 10 * cm;
  int constructs = 0;
  G4MultiFunctionalDetector* det = nullptr;
  G4PSEnergyDeposit *e = nullptr, *second = nullptr, *more = nullptr;

 private:
  How how_;
  G4GenericMessenger* m_;
  G4VPhysicalVolume* world_ = nullptr;
  G4LogicalVolume* box_ = nullptr;
};
class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() { gun_.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("gamma")); }
  void GeneratePrimaries(G4Event* ev) override { gun_.GeneratePrimaryVertex(ev); }

 private:
  G4ParticleGun gun_;
};
class Steps : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* s) override { sum += s->GetTotalEnergyDeposit(); }
  double sum = 0;
};
bool grams(const G4VPrimitiveScorer* s, double cm_side) { return s != nullptr && std::fabs(s->total / (cm_side * cm_side * cm_side) - 1) < 1e-9; }
G4int ui(const std::string& c) { return G4UImanager::GetUIpointer()->ApplyCommand(c); }
void clear() {
  G4PVPlacement::Registry().clear();
  G4LogicalVolume::Registry().clear();
  G4SDManager::GetSDMpointer()->Reset();
}

void geometry(How how, const char* name) {
  std::printf("%s\n", name);
  clear();
  auto* rm = new G4RunManager;
  auto* d = new Detector(how);
  rm->SetUserInitialization(d);
  rm->SetUserInitialization(new QBBC);
  rm->SetUserAction(new Gun);
  const int up = g_uploads;
  check(ui("/run/initialize") == 0 && ui("/run/initialize") == 0 && ui("/run/beamOn 10") == 0, "a first run");
  check(g_uploads == up + 1 && d->constructs == 1, "a second /run/initialize does nothing");
  check(grams(d->e, 10), "10 cm of water in the first run");
  ui("/run/beamOn 10");
  check(g_uploads == up + 1, "a run without a change goes with the tables of before");
  const G4PSEnergyDeposit* const old = d->e;
  check(ui("/det/size 5 cm") == 0 && ui("/run/beamOn 10") == 0 && d->constructs == 2 && g_uploads == up + 2, "after ReinitializeGeometry the detector is made anew");
  if (how == How::kKeepsVolumes) {
    check(grams(d->e, 10) && g_volumes == 2, "Construct() gave back the same world, and that is the scene");
  } else {
    check(d->e != old && grams(d->e, 5) && g_volumes == 2, "5 cm in the second run, and nothing of the first detector");
    check(G4SDManager::GetSDMpointer()->Scorers().size() == 1 && G4LogicalVolume::Registry().size() == 2, "one scorer, two volumes");
  }
  check(g_batch == 0, "the batch is worked out anew");
  if (how == How::kCleansStores) {  // the other way of Geant4's programs, which leaves the detectors to the program
    d->size = 4 * cm;
    rm->DefineWorldVolume(d->Construct());
    d->ConstructSDandField();
    check(ui("/run/beamOn 10") == 0 && grams(d->e, 4) && g_volumes == 2 && g_uploads == up + 3, "4 cm after DefineWorldVolume(Construct())");
    auto* const air = G4NistManager::Instance()->FindOrBuildMaterial("G4_AIR");
    auto* const wl = new G4LogicalVolume(new G4Box("New", 1 * m, 1 * m, 1 * m), air, "New");
    rm->DefineWorldVolume(new G4PVPlacement(nullptr, G4ThreeVector(), wl, "New", nullptr, false, 0));
    check(ui("/run/beamOn 10") == 0 && g_volumes == 1 && G4LogicalVolume::Registry().size() == 1, "a world without the box, and the box is gone");
  }
  delete rm;
}

void scorers() {
  std::printf("a scorer more, and another cut\n");
  clear();
  auto* rm = new G4RunManager;
  auto* d = new Detector(How::kLeavesOld);
  auto* steps = new Steps;
  rm->SetUserInitialization(d);
  rm->SetUserInitialization(new QBBC);
  rm->SetUserAction(new Gun);
  rm->SetUserAction(steps);
  rm->SetBatchSize(77);
  rm->Initialize();
  rm->BeamOn(4);
  check(grams(d->e, 10) && std::fabs(steps->sum - 1000) < 1e-6, "one scorer");
  ui("/det/second");
  rm->BeamOn(4);
  check(grams(d->e, 10) && grams(d->second, 10), "a second one of the same detector");
  ui("/det/more");
  rm->BeamOn(4);
  check(grams(d->e, 10) && grams(d->second, 10) && grams(d->more, 10), "a second detector of the volume");
  ui("/run/setCut 0.5 mm");
  rm->BeamOn(4);
  check(grams(d->e, 10) && grams(d->second, 10) && grams(d->more, 10) && g_cut == 0.5, "the same three with another cut");
  ui("/det/size 6 cm");
  steps->sum = 0;
  rm->BeamOn(4);
  check(grams(d->e, 6) && std::fabs(steps->sum - 216) < 1e-6, "and a detector of another size, for the stepping action too");
  check(g_batch == 77, "the batch that was asked for stays");
  const int up = g_uploads;
  check(ui("/run/setCut 0.1 mm") == 0, "/run/setCut between two runs");
  rm->BeamOn(4);
  check(g_uploads == up + 1 && g_cut == 0.1, "is the cut of the next");
  check(ui("/run/geometryModified") == 0, "/run/geometryModified");
  rm->BeamOn(4);
  check(g_uploads == up + 2, "takes the geometry again");
  check(ui("/run/reinitializeGeometry true") == 0, "/run/reinitializeGeometry true");
  rm->BeamOn(4);
  check(grams(d->e, 6) && g_volumes == 2, "makes it with empty stores");
  delete rm;
}

/// Runs the lines as a macro.
G4int macro(const char* lines, const char* path = "out/test_rerun.mac") {
  std::FILE* f = std::fopen(path, "wb");
  if (f == nullptr) { std::printf("no %s\n", path); return -1; }
  std::fputs(lines, f);
  std::fclose(f);
  return ui(std::string("/control/execute ") + path);
}
void macros() {
  std::printf("a macro ends at the first command that fails\n");
  clear();
  auto* rm = new G4RunManager;
  auto* d = new Detector(How::kLeavesOld);
  rm->SetUserInitialization(d);
  rm->SetUserInitialization(new QBBC);
  rm->SetUserAction(new Gun);
  rm->Initialize();
  const auto stops = [](const std::string& line, G4int code, const char* what) {
    const int before = g_runs;
    const G4int rc = macro(("/run/beamOn 1\n" + line + "\n/run/beamOn 1\n").c_str());
    if (rc != code) { std::printf("  code %d, Geant4 has %d\n", rc, code); }
    check(rc == code && g_runs == before + 1, what);
  };
  stops("/det/size -1 cm", 399, "out of range");
  stops("/det/size x cm", 399, "no number: a G4GenericMessenger with a unit reads it as 0 in 11.1.1 too, and only the range refuses it");
  stops("/det/twice x", 400, "no number for a method without a unit");
  stops("/det/size 1 kg", 501, "a unit of something else");
  stops("/det/siz 1 cm", 100, "no such command");
  G4StateManager::GetStateManager()->SetNewState(G4State_GeomClosed);
  check(macro("/det/size 1 cm\n") == 200, "the wrong state");
  G4StateManager::GetStateManager()->SetNewState(G4State_Idle);
  macro("/det/size -1 cm\n", "out/test_rerun_inner.mac");
  stops("/control/execute out/test_rerun_inner.mac", 399, "a macro in a macro hands the code on");
  const int before = g_runs;
  check(macro("# a comment\n\t/det/size \\\n  7 _\n\tcm # and why\r\n\n/run/beamOn 1\nexit\n/det/size -1 cm\n") == 0 && g_runs == before + 1 && grams(d->e, 7), "a command over three lines, and exit");
  std::remove("out/test_rerun.mac");
  std::remove("out/test_rerun_inner.mac");
  delete rm;
}

struct Handler : G4VExceptionHandler {
  G4bool Notify(const char*, const char* code, G4ExceptionSeverity s, const char*) override { last = code; fatal = s == FatalException; return false; }
  std::string last;
  bool fatal = false;
};
void exceptions(const char* self) {
  std::printf("G4Exception\n");
  auto* states = G4StateManager::GetStateManager();
  G4ExceptionDescription text;
  text << "is " << 3;
  G4Exception("here", "Mine001", JustWarning, text);
  G4Exception("here", "Mine002", RunMustBeAborted, text);
  G4Exception("here", "Mine003", EventMustBeAborted, text);
  check(true, "a warning goes on, and so do the two for a run where there is none");
  {
    Handler h;
    G4Exception("here", "Mine004", FatalException, text);
    check(h.last == "Mine004" && h.fatal, "the program's own handler is asked");
  }
  check(states->GetExceptionHandler() == nullptr, "and gone with its object");
  ui("/control/suppressAbortion 2");
  G4Exception("here", "Mine005", FatalException, text);
  ui("/control/suppressAbortion 0");
  check(states->GetCurrentState() == G4State_Idle, "/control/suppressAbortion 2 holds the end back");
  const int rc = std::system((std::string("\"\"") + self + "\" -fatal > out/test_rerun.txt 2>&1\"").c_str());
  std::printf("  the child ended with %d\n", rc);
  check(rc == -1073740791, "a FatalException aborts, with the code that Geant4 11.1.1 gives on Windows");
  std::remove("out/test_rerun.txt");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "-fatal") == 0) {
    G4Exception("here", "Mine006", FatalException, "the end");
    return 0;
  }
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  geometry(How::kLeavesOld, "a Construct() that builds everything again");
  geometry(How::kCleansStores, "one that empties the stores first");
  geometry(How::kKeepsVolumes, "one that gives back what it has");
  scorers();
  macros();
  exceptions(argv[0]);
  std::printf("test_rerun: %s\n", g_fails == 0 ? "OK" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
