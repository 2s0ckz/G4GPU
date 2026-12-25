// The scorers of a program event by event, G4Event::GetHCofThisEvent, against Geant4 11.1.1 (docs/RISK.md V1216). Host only.
//
// ref/hits/hits.inc is compiled for both. Geant4's lines are in ref/hits/g4_hits.txt; there its own navigator and scorers take a step at each point, here a table stands in the
// engine's place: the point's volume from geom::locate, and the energy into the slot that the volume has. So the test covers everything but the kernels, whose slots
// test_voxel_scoring and B1 cover.
// test_hits -refuse <what> runs into one refusal each.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "g4/G4Event.hh"
#include "g4/G4HCofThisEvent.hh"
#include "g4/G4MultiFunctionalDetector.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PSDoseDeposit.hh"
#include "g4/G4PSEnergyDeposit.hh"
#include "g4/G4PVParameterised.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4PVReplica.hh"
#include "g4/G4ParticleGun.hh"
#include "g4/G4ParticleTable.hh"
#include "g4/G4Run.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4StatDouble.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4THitsMap.hh"
#include "g4/G4UserActions.hh"
#include "g4/G4VPVParameterisation.hh"
#include "g4/G4VoxelGrid.hh"
#include "g4/QBBC.hh"
#include "geometry/navigator.cuh"

#include "../ref/hits/hits.inc"

namespace {
int g_program = 0, g_slots = 0;
double g_energy = 0;  // all that was left in a scored volume
}  // namespace

namespace g4gpu::host {
template <typename R, typename H>
void TransportEngine<R, H>::Upload(const g4::FlatScene& s, int batch, int) {
  batch_ = batch > 0 ? batch : 1000;
  g_slots = static_cast<int>(G4SDManager::GetSDMpointer()->Scorers().size());
  for (const auto& v : s.volumes) { g_slots = (std::max)(g_slots, v.score_index + 1); }
}
template <typename R, typename H>
RunStats TransportEngine<R, H>::BeamOn(int, PrimaryFeed<R>& feed, unsigned long long, std::vector<double>& sum, std::vector<double>& sq, vis::TrajectoryBuffer, EventSink* sink, long long) {
  const g4::FlatScene& s = G4RunManager::GetRunManager()->GetScene();
  geom::Geometry<G4double> g{};
  g.volumes = s.volumes.data();
  g.n_volumes = static_cast<int>(s.volumes.size());
  g.world = s.world;
  g.store = s.pool.store();
  g.voxels = s.pool.voxel_store();
  sum.assign(static_cast<std::size_t>(g_slots), 0.);
  sq.assign(static_cast<std::size_t>(g_slots), 0.);
  std::vector<double> e(static_cast<std::size_t>(g_slots));
  int got = 0;
  for (int first = 0; feed.Take(first, 1000, &got), got > 0; first += got) {
    for (int i = first; i < first + got; ++i) {
      std::fill(e.begin(), e.end(), 0.);
      for (const hits::Left& l : hits::left(i, 100.)) {
        const int v = geom::locate(g, Vec3<G4double>{l.x, l.y, l.z});
        const int slot = v < 0 ? -1 : s.volumes[static_cast<std::size_t>(v)].score_index;
        if (slot >= 0) { e[static_cast<std::size_t>(slot)] += l.e; g_energy += l.e * hits::weight(g_program, i); }
      }
      if (sink != nullptr) { sink->Event(i, e.data(), g_slots); }
      for (std::size_t k = 0; k < e.size(); ++k) { sum[k] += e[k]; sq[k] += e[k] * e[k]; }
    }
  }
  return {};
}
template <typename R, typename H>
void TransportEngine<R, H>::Free() {}
template class TransportEngine<double, G4StepHook>;
}  // namespace g4gpu::host

namespace {
int g_fails = 0;
void fail(const std::string& what) { std::printf("  FAIL %s\n", what.c_str()); ++g_fails; }

struct Gun : G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
  int made = 0;
  Gun() { gun.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("gamma")); gun.SetParticleEnergy(1); }
  void GeneratePrimaries(G4Event* e) override {
    if (e->GetHCofThisEvent() != nullptr) { std::printf("! an event has collections before it began\n"); }
    for (int p = 0; p < hits::primaries(g_program, e->GetEventID()); ++p) {
      gun.GeneratePrimaryVertex(e);
      e->GetPrimaryVertex(p)->SetWeight(hits::weight(g_program, made++));
    }
  }
};
G4String name_of(const G4VPrimitiveScorer* s) { return s->GetMultiFunctionalDetector()->GetName() + "/" + s->GetName(); }

/// The run's total of a scorer and its square, which come another way than the maps, added up from the maps.
struct Runs : G4UserRunAction {
  struct Mine : hits::Sums {
    std::map<const G4VPrimitiveScorer*, std::pair<double, double>> all;
    void RecordEvent(const G4Event* e) override {
      hits::Sums::RecordEvent(e);
      for (const G4VPrimitiveScorer* s : G4SDManager::GetSDMpointer()->Scorers()) {
        double sum = 0;
        for (const auto& i : *static_cast<G4THitsMap<G4double>*>(e->GetHCofThisEvent()->GetHC(G4SDManager::GetSDMpointer()->GetCollectionID(name_of(s))))) { sum += *i.second; }
        all[s].first += sum;
        all[s].second += sum * sum;
      }
    }
  };
  G4Run* GenerateRun() override { return new Mine; }
  void EndOfRunAction(const G4Run* r) override {
    static_cast<const hits::Sums*>(r)->show_all();
    double energy = 0;
    for (const auto& a : static_cast<const Mine*>(r)->all) {
      if (a.first->GetQuantity() != G4ScoreQuantity::kEnergyDeposit) { continue; }
      energy = (std::max)(energy, a.first->total);
      if (a.first->total != a.second.first || a.first->total_sq != a.second.second) {
        std::printf("! the run's total of %s is %.17g with the square %.17g, and its maps add up to %.17g and %.17g\n", name_of(a.first).c_str(), a.first->total, a.first->total_sq, a.second.first,
                    a.second.second);
      }
    }
    std::printf("left %.17g, the most of a scorer %.17g, slots %d\n", g_energy, energy, g_slots);
  }
};

/// A copy has a step of its own then, and its touchable says which it is.
struct Steps : G4UserSteppingAction {
  std::map<std::pair<std::string, int>, double> sum;
  void UserSteppingAction(const G4Step* s) override {
    const auto* const t = s->GetPreStepPoint()->GetTouchable();
    sum[{t->GetVolume()->GetLogicalVolume()->GetName(), t->GetCopyNumber()}] += s->GetTotalEnergyDeposit();
  }
};

void program(int which, bool steps = false) {
  g_program = which;
  G4RunManager m;
  m.SetUserInitialization(new hits::Detector(which));
  m.SetUserInitialization(new QBBC(0));
  m.SetUserAction(new Gun);
  m.SetUserAction(new Runs);
  m.SetUserAction(new hits::Events);
  auto* const each = new Steps;
  if (steps) { m.SetUserAction(each); }
  m.Initialize();
  m.BeamOn(hits::kEvents);
  if (steps) { for (const auto& s : each->sum) { std::printf("& %s %d %.11g\n", s.first.first.c_str(), s.first.second, s.second); } }
}

// ---- the refusals
struct One : G4VUserDetectorConstruction {
  explicit One(std::string w) : what(std::move(w)) {}
  std::string what;
  G4VPhysicalVolume* Construct() override {
    auto* const w = new G4LogicalVolume(new G4Box("W", 100, 100, 100), hits::water(), "W");
    auto* const all = new G4LogicalVolume(new G4Box("All", 80, 80, 100), hits::water(), "All");
    auto* const slab = new G4LogicalVolume(new G4Box("Slab", 40, 60, 20), hits::water(), "Slab");
    auto* const world = new G4PVPlacement(nullptr, G4ThreeVector(), w, "W", nullptr, false, 0);
    new G4PVPlacement(nullptr, G4ThreeVector(), all, "all", w, false, 6);
    new G4PVParameterised("slab", slab, all, kZAxis, 4, new hits::Sizes);
    return world;
  }
  struct Half : G4PSEnergyDeposit {
    using G4PSEnergyDeposit::G4PSEnergyDeposit;
    G4bool IsFiltered() const override { return true; }
  };
  /// As examples/extended/runAndEvent/RE02 has them, but for the filter.
  struct Own : G4PSEnergyDeposit {
    using G4PSEnergyDeposit::G4PSEnergyDeposit;
    G4int GetIndex(G4Step*) override { return 1; }
  };
  struct New : G4VPrimitiveScorer {
    New(const G4String& name, G4int depth) : G4VPrimitiveScorer(name, depth) {}
    void Initialize(G4HCofThisEvent*) override {}
    G4bool ProcessHits(G4Step*, G4TouchableHistory*) override { return true; }
  };
  struct NewFiltered : New {
    using New::New;
    G4bool IsFiltered() const override { return true; }
  };
  void ConstructSDandField() override {
    auto* const d = new G4MultiFunctionalDetector("d");
    d->RegisterPrimitive(what == "filter" ? static_cast<G4VPrimitiveScorer*>(new Half("s")) : what == "own" ? new Own("s", 1) : what == "newfilter" ? new NewFiltered("s", 0) : what == "new" ? static_cast<G4VPrimitiveScorer*>(new New("s", 0)) : what == "deep" ? new G4PSEnergyDeposit("s", 3) : what == "mother" ? static_cast<G4VPrimitiveScorer*>(new G4PSDoseDeposit("s", 1))
                         : what == "cells" ? static_cast<G4VPrimitiveScorer*>(new G4PSEnergyDeposit3D("s")) : new G4PSEnergyDeposit("s"));
    d->RegisterPrimitive(new G4PSEnergyDeposit("good"));
    SetSensitiveDetector("Slab", d);
    if (what == "twice") {
      auto* const e = new G4MultiFunctionalDetector("other/d");
      e->RegisterPrimitive(new G4PSEnergyDeposit("s"));
      SetSensitiveDetector("Slab", e);
    }
  }
};
struct Reads : G4UserEventAction {
  std::string what;
  explicit Reads(std::string w) : what(std::move(w)) {}
  void EndOfEventAction(const G4Event* e) override {
    G4HCofThisEvent* const all = e->GetHCofThisEvent();
    std::printf("good is %s of %d\n", all->GetHC(G4SDManager::GetSDMpointer()->GetCollectionID("d/good")) != nullptr ? "there" : "not there", all->GetNumberOfCollections());
    std::fflush(stdout);
    all->GetHC(G4SDManager::GetSDMpointer()->GetCollectionID(what == "none" ? "d/nothing" : "d/s"));
  }
};
void refuse(const std::string& what) {
  if (what == "pointer") {
    G4THitsMap<G4double> a;
    G4double* p = new G4double(1);
    a.set(1, p);
    return;
  }
  G4RunManager m;
  m.SetUserInitialization(new One(what));
  m.SetUserInitialization(new QBBC(0));
  m.SetUserAction(new Gun);
  m.SetUserAction(new Reads(what));
  if (what == "card") { g4gpu::g4::AskMemory() = [] { return g4gpu::g4::FreeMemory{4 * 6 * 8 * 1024 - 1, 0}; }; }
  if (what == "computer") { g4gpu::g4::AskMemory() = [] { return g4gpu::g4::FreeMemory{0, 4 * 6 * 8 * 1024 - 1}; }; }
  if (what == "batch") {
    g4gpu::g4::AskMemory() = [] { return g4gpu::g4::FreeMemory{4 * 6 * 8 * 1024, 4 * 6 * 8 * 1500}; };
    m.SetBatchSize(1000000);
  }
  m.Initialize();
  std::printf("a batch of %d events, %d slots\n", m.GetBatchSize(), g_slots);
  std::fflush(stdout);
  m.BeamOn(1);
}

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
}  // namespace

int main(int argc, char** argv) {
  // No context on a card: this test belongs to the host.
  g4gpu::g4::AskMemory() = [] { return g4gpu::g4::FreeMemory{0, g4gpu::g4::FreeOfComputer()}; };
  hits::out = [](const char* l) { std::printf("%% %s\n", l); std::fflush(stdout); };
  if (argc > 2 && std::strcmp(argv[1], "-refuse") == 0) { refuse(argv[2]); return 0; }
  if (argc > 2 && std::strcmp(argv[1], "-program") == 0) {
    const int which = std::atoi(argv[2]);
    if (which == hits::kPrograms) { hits::maps(); hits::units(); } else { program(which); }
    return 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "-steps") == 0) { program(3, true); return 0; }
  std::vector<std::string> theirs, mine;
  {
    std::ifstream in("ref/hits/g4_hits.txt");
    for (std::string l; std::getline(in, l);) {
      if (!l.empty() && l.back() == '\r') { l.pop_back(); }
      theirs.push_back(l);
    }
  }
  // One slot for each copy, one for each scorer that shares its volume with others, and no more. 24 crystals; 80 cells; 4 slabs; 5 copies of three volumes; 5 sectors more than the scorer's own slot, and 5 rings.
  const int slots[] = {4 + 24, 4 + 80, 3 + 4, 4 + 5, 3 + 5 + 5, 4 + 24, 3 + 5};
  for (int i = 0; i <= hits::kPrograms; ++i) {
    std::string said;
    const int code = again(argv[0], "-program " + std::to_string(i), &said);
    mine.push_back("program " + std::to_string(i));
    std::istringstream in(said);
    double left = -1, most = -2;
    int n = 0;
    for (std::string l; std::getline(in, l);) {
      if (l.compare(0, 2, "% ") == 0) { mine.push_back(l.substr(2)); }
      if (l[0] == '<' || l.rfind("G4THitsMap ", 0) == 0) { mine.push_back(l); }
      if (l[0] == '!') { fail(l); }
      std::sscanf(l.c_str(), "left %lf, the most of a scorer %lf, slots %d", &left, &most, &n);
    }
    if (code != 0) { fail("program " + std::to_string(i) + ": code " + std::to_string(code) + "\n" + said); }
    if (i == hits::kPrograms) { continue; }
    std::printf("program %d: %d slots, %.10g MeV left, %.10g in the scorer that has most\n", i, n, left, most);
    if (n != slots[i]) { fail("program " + std::to_string(i) + " has " + std::to_string(n) + " slots, not " + std::to_string(slots[i])); }
  }
  int shown = 0;
  for (std::size_t i = 0; i < (std::max)(mine.size(), theirs.size()); ++i) {
    const std::string m = i < mine.size() ? mine[i] : "(nothing)", t = i < theirs.size() ? theirs[i] : "(nothing)";
    if (m == t) { continue; }
    if (++shown <= 8) { std::printf("  FAIL line %zu\n       here   %s\n       11.1.1 %s\n", i + 1, m.c_str(), t.c_str()); }
    ++g_fails;
  }
  std::printf("%zu lines compared with Geant4 11.1.1\n", theirs.size());

  {  // The steps of program 3 against the sums of its maps: second/edep is volume B alone, both/edep is A, B and C.
    std::string said;
    const int code = again(argv[0], "-steps", &said);
    std::map<std::string, std::map<int, double>> step, map;
    std::string now;
    std::istringstream in(said);
    for (std::string l; std::getline(in, l);) {
      char v[8];
      int n = 0;
      double x = 0;
      if (std::sscanf(l.c_str(), "& %7s %d %lf", v, &n, &x) == 3) { step[v][n] = x; }
      if (l.rfind("%   sum ", 0) == 0) { now = l.substr(8, l.find(':') - 8); }
      if (!now.empty() && std::sscanf(l.c_str(), "%%     %d %lf", &n, &x) == 2) { map[now][n] = x; }
      if (l[0] == '!') { fail(l); }
    }
    auto both = step["A"];
    for (const auto& b : step["B"]) { both[b.first] += b.second; }
    for (const auto& c : step["C"]) { both[c.first] += c.second; }
    if (code != 0 || step["A"].size() != 2 || step["B"].size() != 2 || step["C"].size() != 1 || step["B"] != map["second/edep"] || both != map["both/edep"]) { fail("the steps are not those of the copies: code " + std::to_string(code) + "\n" + said); }
  }

  const struct { const char *what, *name; bool good; } refusals[] = {
      {"filter", "its Accept is asked about whole events", true}, {"cells", "are kept for the run and not for each event", true}, {"deep", "its depth is 3, and \"slab\" has only 2 volumes above it", true},
      {"mother", "the MOTHER's number", true}, {"twice", "two scorers have this name", true}, {"none", "G4HCofThisEvent::GetHC(-1)", true}, {"pointer", "a key that is not in the map", false},
      {"own", "a scorer class of the user's own (\"s\")", false}, {"new", "a scorer class of the user's own (\"s\")", false},
      {"newfilter", "a scorer class of the user's own (\"s\")", false},
      {"card", "GB are free on the card", false}, {"computer", "GB are free in the computer", false}};
  for (const auto& r : refusals) {
    std::string said;
    const int code = again(argv[0], std::string("-refuse ") + r.what, &said);
    if (code != 2 || said.find(r.name) == std::string::npos || (r.good && said.find("good is there") == std::string::npos)) { fail(std::string(r.what) + " was not refused by its name: code " + std::to_string(code) + "\n" + said); }
  }
  {
    G4double x = 3;
    auto* const a = new G4THitsMap<G4double>("det", "a");
    a->add(4, x);
    const G4THitsMap<G4double> b(*a);
    a->add(4, x);
    delete a;
    if (b.entries() != 1 || *b[4] != 3 || b.GetName() != "a" || b.GetSDname() != "det") { fail("the copy of a map"); }
  }
  const std::size_t now = g4gpu::g4::FreeOfComputer();
  std::printf("free: %.1f GB in the computer\n", double(now) / 1073741824.);
  if (now < (std::size_t(100) << 20) || now > (std::size_t(1) << 45)) { fail("the free memory of the computer"); }
  std::string said;
  if (again(argv[0], "-refuse batch", &said) != 0 || said.find("a batch of 1500 events, 6 slots") == std::string::npos) { fail("the batch does not keep to the memory: " + said); }
  if (again(argv[0], "-refuse nothing", &said) != 0) { fail("a program that may read was refused: " + said); }
  std::printf(g_fails == 0 ? "test_hits: OK\n" : "test_hits: %d FAILED\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
