// What a program written for Geant4 can call here either works as there or refuses by its name (docs/SURFACE.md, docs/RISK.md V1132 to V1134).
//
// Every row of the first table was accepted before and changed nothing, or answered zero: a run went on and printed numbers. The scorers of the last part
// read zero where a detector had two of them, and the dose came in MeV. No test had seen any of it, because the tests use what the engine has.
//
//   test_surface            all of it; needs the card for the scorers and for what Initialize() looks at
//   test_surface -host      what needs no card; -card: Initialize(), the density effect and the scorers; -scorers: these alone; -rerun: changes between runs alone
//   test_surface -refuse k  the call number k, alone: it must end the program with code 2 and its name
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "g4/CADMesh.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UImanager.hh"
#include "g4/G4UserActions.hh"
#include "g4/QBBC.hh"

namespace {

int g_fails = 0;
void check(bool ok, const std::string& what) {
  if (!ok) { ++g_fails; std::printf("  FAIL: %s\n", what.c_str()); }
}

// ---- a scene of two boxes of water in air, whose materials, scorers and lists the cases change

struct Scene {
  std::function<G4Material*()> material = [] { return G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER"); };
  std::function<void(G4LogicalVolume* near, G4LogicalVolume* far, const std::function<void(G4LogicalVolume*, G4VSensitiveDetector*)>& attach)> scorers;
  std::function<double()> near_half = [] { return 50.; };  // mm, along the beam
  std::function<bool()> far_is_grid = [] { return false; };  // of cells with a layer of their class, and one class that is not there
};
class Boxes : public G4VUserDetectorConstruction {
 public:
  explicit Boxes(Scene s) : s_(std::move(s)) {}
  G4VPhysicalVolume* Construct() override {
    auto* world_l = new G4LogicalVolume(new G4Box("World", 300, 300, 300), G4NistManager::Instance()->FindOrBuildMaterial("G4_AIR"), "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), world_l, "World", nullptr, false, 0);
    near_ = new G4LogicalVolume(new G4Box("Near", 100, 100, s_.near_half()), s_.material(), "Near");
    G4VSolid* far_solid = new G4Box("Far", 150, 150, 50);
    if (s_.far_is_grid()) {
      auto* const grid = new G4VoxelGrid("Far", 150, 150, 50, 6, 6, 5);
      const G4Material* const of[] = {G4NistManager::Instance()->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU"), G4NistManager::Instance()->FindOrBuildMaterial("G4_LUNG_ICRP"), s_.material()};
      grid->ClassCells().resize(grid->Cells().size());
      for (std::size_t i = 0; i < grid->Cells().size(); ++i) {
        const int c = static_cast<int>(i * 7 % 3);
        grid->ClassCells()[i] = static_cast<short>(c);
        grid->Cells()[i] = static_cast<short>(of[c]->device_index);
      }
      grid->ClassColours() = {0xff000000u, 0xff808080u, 0xffffffffu};
      grid->ClassLayers() = {4, 1, g4gpu::geom::kNullLayerTag};
      far_solid = grid;
    }
    far_ = new G4LogicalVolume(far_solid, s_.material(), "Far");
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -100), near_, "Near", world_l, false, 0);
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 100), far_, "Far", world_l, false, 0);
    return world;
  }
  void ConstructSDandField() override {
    if (s_.scorers) { s_.scorers(near_, far_, [this](G4LogicalVolume* lv, G4VSensitiveDetector* sd) { SetSensitiveDetector(lv, sd); }); }
  }
  G4LogicalVolume *near_ = nullptr, *far_ = nullptr;

 private:
  Scene s_;
};
G4MultiFunctionalDetector* detector(const char* name, std::vector<G4VPrimitiveScorer*> scorers) {
  auto* d = new G4MultiFunctionalDetector(name);
  for (G4VPrimitiveScorer* s : scorers) { d->RegisterPrimitive(s); }
  return d;
}
class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() {
    gun_.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("gamma"));
    gun_.SetParticleEnergy(6 * MeV);
    gun_.SetParticlePosition(G4ThreeVector(0, 0, -250));
    gun_.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
  }
  void GeneratePrimaries(G4Event* e) override { gun_.GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun gun_;
};
void clear() {
  G4PVPlacement::Registry().clear();
  G4LogicalVolume::Registry().clear();
  G4Material::Registry().clear();
  G4Element::Registry().clear();
  G4SDManager::GetSDMpointer()->Reset();
}

// ---- 1. the calls that refuse on the spot

class NoSteps : public G4UserSteppingAction {};
class OwnConstructor : public G4VPhysicsConstructor {
 public:
  OwnConstructor() : G4VPhysicsConstructor("mine") {}
};
class ModularList : public G4VModularPhysicsList {
 public:
  ModularList() { RegisterPhysics(new G4EmStandardPhysics); }
};
class OwnDetector : public G4VSensitiveDetector {
 public:
  OwnDetector() : G4VSensitiveDetector("own") {}
};
class Attaching : public G4VUserDetectorConstruction {
 public:
  explicit Attaching(int how) : how_(how) {}
  G4VPhysicalVolume* Construct() override { return nullptr; }
  void ConstructSDandField() override {
    auto* water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto* one = new G4LogicalVolume(new G4Box("b", 1, 1, 1), water, "twin");
    new G4LogicalVolume(new G4Box("b", 1, 1, 1), water, "twin");
    if (how_ == 0) { SetSensitiveDetector(one, new OwnDetector); } else { SetSensitiveDetector("twin", detector("d", {new G4PSEnergyDeposit("e")})); }
  }

 private:
  int how_;
};
G4PVPlacement* placed() {
  return new G4PVPlacement(nullptr, G4ThreeVector(), new G4LogicalVolume(new G4Box("b", 1, 1, 1), G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER"), "b"), "b", nullptr, false, 7);
}

struct Refused { const char* says; std::function<void()> call; };
const std::vector<Refused>& refused() {
  static const std::vector<Refused> r = {
      {"a G4UserTrackingAction", [] { (new G4RunManager)->SetUserAction(new G4UserTrackingAction); }},
      {"a G4UserStackingAction", [] { (new G4RunManager)->SetUserAction(new G4UserStackingAction); }},
      {"BeamOn with a macro", [] { (new G4RunManager)->BeamOn(10, "each.mac", 1); }},
      {"G4EmStandardPhysics_option4", [] { new G4EmStandardPhysics_option4; }},
      {"a physics constructor that is not of this port", [] { (new QBBC)->RegisterPhysics(new OwnConstructor); }},
      {"a sensitive detector class of the user's own", [] { Attaching(0).ConstructSDandField(); }},
      {"2 logical volumes have the name", [] { Attaching(1).ConstructSDandField(); }},
      {"G4Step::GetStepLength", [] { G4Step().GetStepLength(); }},
      {"G4Step::GetDeltaTime", [] { G4Step().GetDeltaTime(); }},
      {"G4Step::GetTrack", [] { G4Step().GetTrack(); }},
      {"G4Step::GetPostStepPoint", [] { G4Step().GetPostStepPoint(); }},
      {"G4StepPoint::GetPosition", [] { G4StepPoint().GetPosition(); }},
      {"G4StepPoint::GetKineticEnergy", [] { G4StepPoint().GetKineticEnergy(); }},
      {"G4StepPoint::GetGlobalTime", [] { G4StepPoint().GetGlobalTime(); }},
      {"G4VTouchable::GetVolume of a mother", [] { G4VTouchable(placed()).GetVolume(1); }},
      {"G4VTouchable::GetCopyNumber", [] { G4VTouchable(placed(), true).GetCopyNumber(); }},
      {"G4VTouchable::GetTranslation", [] { G4VTouchable(placed(), true).GetTranslation(); }},
      {"G4Event::GetPrimaryVertex", [] { G4Event::IdOnly(3).GetPrimaryVertex(0); }},
      {"G4Event::GetNumberOfPrimaryVertex", [] { G4Event::IdOnly(3).GetNumberOfPrimaryVertex(); }},
      {"CADMesh::GetSolid(\"part\")", [] {
         FILE* f = std::fopen("test_surface.stl", "w");
         std::fputs("solid s\n", f);
         const char* v[4] = {"0 0 0", "9 0 0", "0 9 0", "0 0 9"};
         for (const auto& t : {std::vector<int>{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}}) {
           std::fprintf(f, "facet normal 0 0 0\nouter loop\nvertex %s\nvertex %s\nvertex %s\nendloop\nendfacet\n", v[t[0]], v[t[1]], v[t[2]]);
         }
         std::fputs("endsolid s\n", f);
         std::fclose(f);
         CADMesh::TessellatedMesh::FromSTL("test_surface.stl")->GetSolid("part"); }},
  };
  return r;
}
/// The program itself again, with one call. Its exit code, and what it printed.
int again(const std::string& self, const std::string& args, std::string& out) {
  FILE* p = _popen(("\"\"" + self + "\" " + args + " 2>&1\"").c_str(), "r");
  if (p == nullptr) { return -1; }
  char b[512];
  out.clear();
  while (std::fgets(b, sizeof b, p) != nullptr) { out += b; }
  return _pclose(p);
}

// ---- 2. macro commands

void commands() {
  G4RunManager rm;
  G4ParticleGun gun(1);
  rm.SetGun(&gun);
  auto* ui = G4UImanager::GetUIpointer();
  struct { const char* command; bool taken; } const kRows[] = {
      {"/gun/energy 6 MeV", true},       {"/gun/energy", false},           {"/gun/energy 6MeV", false},     {"/gun/energy 6 parsec", false},
      {"/gun/position 0 0", false},      {"/gun/position 0 0 1,5 mm", false}, {"/gun/position 0 0 1 mm", true}, {"/gun/direction 0 0", false},
      {"/gun/direction 0 0 1", true},    {"/gun/number 2.5", false},       {"/gun/number 2", true},         {"/gun/beamRectangular 8 cm", false},
      {"/gun/isotropicShell", false},    {"/gun/volumeBox 1 2 mm", false}, {"/gun/time 5 ns", true},
      {"/gun/time 5 cm", false},         {"/gun/energy 6 cm", false},      {"/gun/momentum 0 0 5 GeV", true}, {"/gun/momentum 0 0 0", false},
      {"/gun/polarization 1 0 0", false}, {"/run/beamOn 1e6", false},
      {"/run/beamOn ten", false},        {"/run/beamOn 3000000000", false}, {"/run/beamOn 10 each.mac", false}, {"/run/setCut thin", false},
      {"/run/setCut 0.1 mm", true},      {"/random/setSeeds 1 x", false},  {"/random/setSeeds 1 2", true},  {"/random/resetEngineFrom a.rndm", false},
      {"/random/setSavingFlag 1", true}, {"/run/verbose 1", true},         {"/process/inactivate msc", false}};
  for (const auto& r : kRows) { check((ui->ApplyCommand(r.command) == 0) == r.taken, std::string(r.command) + (r.taken ? " is refused" : " is accepted")); }
  // Without a unit: Geant4's GeV and cm.
  ui->ApplyCommand("/gun/energy 6");
  check(gun.GetParticleEnergy() == 6 * GeV, "/gun/energy 6 is not 6 GeV");
  ui->ApplyCommand("/gun/position 1 2 3");
  check(gun.GetParticlePosition().z() == 3 * cm, "/gun/position 1 2 3 is not in cm");

  // A macro stops at the command that fails, as Geant4's batch does: the events after it would be another beam's. Only drawing goes on.
  const char* path = "test_surface.mac";
  FILE* f = std::fopen(path, "w");
  std::fputs("/gun/energy 1 MeV\n/vis/no/such/thing\n/gun/energy 2 MeV\n/gun/energy much\n/gun/energy 3 MeV\n", f);
  std::fclose(f);
  ui->SetVisHandler([](const G4String&) { return false; });
  check(ui->ExecuteMacroFile(path) != 0, "a macro with a refused command reports success");
  check(gun.GetParticleEnergy() == 2 * MeV, "a macro does not stop at the refused command, and at that one only");
  std::remove(path);
}

/// A seed belongs to the engine in use. It went to the default one.
void seeds() {
  const auto draws = [](long seed) { G4Random::setTheSeed(seed); return G4UniformRand(); };
  G4Random::setTheEngine(new CLHEP::RanecuEngine);
  const double a = draws(1), b = draws(2), c = draws(1);
  check(a == c && a != b, "G4Random::setTheSeed does not seed the engine that setTheEngine set");
  G4UImanager::GetUIpointer()->ApplyCommand("/random/setSeeds 5 6");
  const double d = G4UniformRand();
  G4UImanager::GetUIpointer()->ApplyCommand("/random/setSeeds 5 6");
  check(d == G4UniformRand(), "/random/setSeeds does not seed the engine that setTheEngine set");
  G4Random::setTheEngine(nullptr);
}

// ---- 3. what Initialize() looks at

G4RunManager* program(const Scene& s, const std::function<void(G4RunManager*)>& more = {}) {
  clear();
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Boxes(s));
  rm->SetUserAction(new Gun);
  if (more) { more(rm); }
  rm->Initialize();
  return rm;
}
G4Material* mixture(const std::function<void(G4Material*, G4Element*, G4Element*)>& fill, double a_h = 1.00794) {
  auto* h = new G4Element("H", "H", 1, a_h * g / mole);
  auto* o = new G4Element("O", "O", 8, 15.9994 * g / mole);
  auto* m = new G4Material("mix", 1 * g / cm3, 2);
  fill(m, h, o);
  return m;
}
const std::function<G4Material*()> kLeadInWater = [] {
  auto* w = mixture([](G4Material* m, G4Element* h, G4Element* o) { m->AddElement(h, 2); m->AddElement(o, 1); });
  auto* m = new G4Material("loaded", 1.5 * g / cm3, 2);
  m->AddMaterial(w, 0.5);
  m->AddElement(new G4Element("Pb", "Pb", 82, 207.2 * g / mole), 0.5);
  return m;
};
void initialize() {
  const auto scored = [](G4VPrimitiveScorer* s) {
    Scene x;
    x.scorers = [s](G4LogicalVolume* near, G4LogicalVolume*, const auto& attach) { attach(near, detector("d", {s})); };
    return x;
  };
  const auto made = [](const std::function<G4Material*()>& m) { Scene x; x.material = m; return x; };
  const auto listed = [](const std::function<G4VUserPhysicsList*()>& p) { return [p](G4RunManager* rm) { rm->SetUserInitialization(p()); }; };
  struct Case { const char* name; const char* says; Scene scene; std::function<void(G4RunManager*)> more; };
  const std::vector<Case> cases = {
      {"a scene without scorers", "", Scene{}, {}},
      {"G4PSEnergyDeposit", "", scored(new G4PSEnergyDeposit("e")), {}},
      {"G4PSDoseDeposit", "", scored(new G4PSDoseDeposit("d")), {}},
      {"G4PSTrackLength", "G4PSTrackLength", scored(new G4PSTrackLength("l")), {}},
      {"G4PSCellFlux", "G4PSCellFlux", scored(new G4PSCellFlux("f")), {}},
      {"G4PSNofStep", "G4PSNofStep", scored(new G4PSNofStep("n")), {}},
      {"SetSensitive without a detector", "SetSensitive", [] {
         Scene x;
         x.scorers = [](G4LogicalVolume* near, G4LogicalVolume*, const auto&) { near->SetSensitive(true); };
         return x; }(), {}},
      {"water by atoms", "", made([] { return mixture([](G4Material* m, G4Element* h, G4Element* o) { m->AddElement(h, 2); m->AddElement(o, 1); }); }), {}},
      {"water by mass", "", made([] { return mixture([](G4Material* m, G4Element* h, G4Element* o) { m->AddElement(h, 0.112); m->AddElement(o, 0.888); }); }), {}},
      {"AddMaterial of a compound by atoms", "", made(kLeadInWater), {}},
      {"mass fractions of 0.112 and 0.8, scaled to 1 as in Geant4", "", made([] { return mixture([](G4Material* m, G4Element* h, G4Element* o) { m->AddElement(h, 0.112); m->AddElement(o, 0.8); }); }), {}},
      {"one element by atoms and one by mass", "others by mass", made([] { return mixture([](G4Material* m, G4Element* h, G4Element* o) { m->AddElement(h, 2); m->AddElement(o, 0.888); }); }), {}},
      {"a mass fraction of 11.2", "a mass fraction of 11.2", made([] { return mixture([](G4Material* m, G4Element* h, G4Element* o) { m->AddElement(h, 11.2); m->AddElement(o, 88.8); }); }), {}},
      {"hydrogen of 0.5 g/mole", "molar mass of 0.5", made([] { return mixture([](G4Material* m, G4Element* h, G4Element* o) { m->AddElement(h, 2); m->AddElement(o, 1); }, 0.5); }), {}},
      {"an own material under a NIST name", "has a NIST name", made([] { return new G4Material("G4_Pb", 82., 207.2 * g / mole, 11 * g / cm3); }), {}},
      {"heavy water", "", made([] { return mixture([](G4Material* m, G4Element* h, G4Element* o) { m->AddElement(h, 2); m->AddElement(o, 1); }, 2.014); }), {}},
      {"QBBC", "", Scene{}, listed([] { return new QBBC; })},
      {"QBBC with four cuts alike", "", Scene{}, listed([] { auto* q = new QBBC; for (const char* p : {"gamma", "e-", "e+", "proton"}) { q->SetCutValue(0.1 * mm, p); } return q; })},
      {"QBBC with a cut for gamma", "production cut of its own", Scene{}, listed([] { auto* q = new QBBC; q->SetCutValue(0.1 * mm, "gamma"); return q; })},
      {"a modular list of electromagnetic physics", "not QBBC", Scene{}, listed([] { return new ModularList; })},
  };
  for (const Case& c : cases) {
    auto* rm = program(c.scene, c.more);
    const std::string why = rm->Refusal();
    std::printf("%-46s %s\n", c.name, why.empty() ? "runs" : why.substr(0, why.find('\n')).c_str());
    check(c.says[0] == 0 ? why.empty() : why.find(c.says) != std::string::npos, std::string(c.name) + (c.says[0] == 0 ? " is refused" : " is not refused by its name"));
    if (std::string(c.name) == "QBBC with four cuts alike") { check(rm->GetScene().range_cut_mm == 0.1, "the four cuts did not reach the tables"); }
    delete rm;
  }
}
/// The density effect of materials that the program makes itself (V1134). The numbers are Geant4 11.1.1's, printed by a program with these five constructors.
void density_effect() {
  struct Row { const char* name; double z, a, density; G4State state; double want[6]; };  // C, x0, x1, a, m, delta0
  const Row rows[] = {
      {"Lead", 82., 207.19, 11.35, kStateUndefined, {6.2018, 0.3776, 3.8073, 0.09359, 3.1608, 0.14}},
      {"LooseSilicon", 14., 28.09, 1.9, kStateUndefined, {4.63911438141, 0.245701160037, 2.91580116004, 0.14921, 3.2546, 0.14}},
      {"SiliconFoam", 14., 28.09, 0.4, kStateUndefined, {6.19720778894, 0.520289739195, 3, 0.249296504336, 3, 0}},  // too far from 2.33: the general formula
      {"ArgonGas", 18., 39.95, 1.782e-3, kStateGas, {11.8782913842, 1.74836296641, 4.47036296641, 0.197143348542, 2.9618, 0}},
      {"Densimet", 0, 0, 18.0, kStateUndefined, {5.47563333801, 0.231842401952, 3.51114240195, 0.15509, 2.8447, 0.14}},
  };
  for (const Row& r : rows) {
    Scene s;
    s.material = [&r] {
      if (r.z > 0) { return new G4Material(r.name, r.z, r.a * g / mole, r.density * g / cm3, r.state); }
      auto* m = new G4Material(r.name, r.density * g / cm3, 2);
      m->AddElement(new G4Element("W", "W", 74., 183.84 * g / mole), 0.98);
      m->AddElement(new G4Element("Ni", "Ni", 28., 58.6934 * g / mole), 0.02);
      return m;
    };
    auto* rm = program(s);
    const auto& t = rm->GetScene().materials;
    const auto& x = t[G4Material::GetMaterial(r.name)->device_index];
    const double got[6] = {x.c_density, x.x0_density, x.x1_density, x.a_density, x.m_density, x.delta0_density};
    bool ok = true;
    for (int k = 0; k < 6; ++k) { ok = ok && std::fabs(got[k] - r.want[k]) <= 1e-4 * std::fabs(r.want[k]) + 1e-12; }
    std::printf("%-14s C %.4f x0 %.4f x1 %.4f a %.5f m %.4f delta0 %.2f\n", r.name, got[0], got[1], got[2], got[3], got[4], got[5]);
    check(ok, std::string("the density effect of ") + r.name + " is not Geant4's");
    delete rm;
  }
}
/// The runs that must end the program: with a refusal of Initialize(), and with what is set too late.
const std::vector<Refused>& refused_runs() {
  static const std::vector<Refused> r = {
      {"G4PSTrackLength", [] {
         Scene x;
         x.scorers = [](G4LogicalVolume* near, G4LogicalVolume*, const auto& attach) { attach(near, detector("d", {new G4PSTrackLength("l")})); };
         program(x)->BeamOn(10); }},
      {"a G4UserSteppingAction and no scored volume", [] { program({}, [](G4RunManager* rm) { rm->SetUserAction(new NoSteps); })->BeamOn(10); }},
      {"SetUseICRU90Data", [] { auto* rm = program({}); G4EmParameters::Instance()->SetUseICRU90Data(true); rm->BeamOn(10); }},
      {"SetProcesses", [] { program({})->SetProcesses({}); }},
      {"SetUserInitialization(physics list)", [] { program({})->SetUserInitialization(new QBBC); }},
  };
  return r;
}

// ---- 4. several scorers on one volume, several volumes of one scorer, and the dose

struct Told { std::vector<std::vector<double>> of = std::vector<std::vector<double>>(2); int id = -1; std::vector<int> calls; };
class ByVolume : public G4UserSteppingAction {
 public:
  explicit ByVolume(Told* t) : t_(t) {}
  void UserSteppingAction(const G4Step* s) override {
    const G4String& name = s->GetPreStepPoint()->GetTouchableHandle()->GetVolume()->GetLogicalVolume()->GetName();
    t_->of[name == "Near" ? 0 : 1].push_back(s->GetTotalEnergyDeposit());
  }

 private:
  Told* t_;
};
/// Twice each event's energy, or nothing below 1 MeV.
class Doubled : public G4PSDoseDeposit {
 public:
  explicit Doubled(const G4String& n, double floor) : G4PSDoseDeposit(n), floor_(floor) {}
  G4bool IsFiltered() const override { return true; }
  G4bool Accept(G4double& v, G4int) override { const G4bool in = v > floor_; v *= 2; return in; }

 private:
  double floor_;  // Gy
};
void scorers() {
  constexpr int kEvents = 20000;
  // One scorer a volume: what always worked, and what everything below has to agree with, event by event.
  Told apart;
  Scene x;
  G4PSEnergyDeposit *near_only = nullptr, *far_only = nullptr;
  x.scorers = [&](G4LogicalVolume* near, G4LogicalVolume* far, const auto& attach) {
    attach(near, detector("n", {near_only = new G4PSEnergyDeposit("near")}));
    attach(far, detector("f", {far_only = new G4PSEnergyDeposit("far")}));
  };
  auto* rm = program(x, [&](G4RunManager* m) { m->SetUserAction(new ByVolume(&apart)); });
  rm->BeamOn(kEvents);
  const double near = near_only->total, far = far_only->total;
  delete rm;
  const auto& a = apart.of[0];
  const auto& b = apart.of[1];
  const bool empty = a.size() != kEvents || b.size() != kEvents || !(near > 0) || !(far > 0);
  check(!empty, "the reference run is empty");
  if (empty) { return; }
  const double kGy = 1.602176634e-13, m_near = 200. * 200 * 100 * 1e-6, m_far = 300. * 300 * 100 * 1e-6;  // J/MeV; water, kg
  double both_sq = 0, near_sq = 0, kept = 0;
  const double floor_gy = 1 * kGy / m_near;  // 1 MeV in the near box
  for (int i = 0; i < kEvents; ++i) {
    both_sq += (a[i] + b[i]) * (a[i] + b[i]);
    near_sq += a[i] * a[i];
    kept += a[i] > 1 ? 2 * a[i] : 0;
  }

  const auto same = [](double got, double want, const char* what) {
    std::printf("    %-58s %.10g, expected %.10g\n", what, got, want);
    check(std::fabs(got / want - 1) < 1e-9, what);
  };
  for (const bool step : {false, true}) {
    std::printf("%s\n", step ? "with a stepping action" : "without a stepping action");
    Told told;
    Scene y;
    G4PSEnergyDeposit *first = nullptr, *over_both = nullptr;
    G4PSDoseDeposit *second = nullptr, *both_dose = nullptr;
    Doubled* filtered = nullptr;
    y.scorers = [&](G4LogicalVolume* near_lv, G4LogicalVolume* far_lv, const auto& attach) {
      attach(near_lv, detector("near", {first = new G4PSEnergyDeposit("first"), second = new G4PSDoseDeposit("second")}));
      auto* over = detector("over", {over_both = new G4PSEnergyDeposit("both"), both_dose = new G4PSDoseDeposit("both dose")});
      attach(near_lv, over);
      attach(far_lv, over);
      attach(near_lv, detector("filtered", {filtered = new Doubled("doubled", floor_gy)}));
    };
    auto* m = program(y, [&](G4RunManager* r) { if (step) { r->SetUserAction(new ByVolume(&told)); } });
    m->BeamOn(kEvents);
    check(G4SDManager::GetSDMpointer()->Scorers().size() == 5, "the list of scorers is not the user's five");
    same(first->total, near, "the first scorer of the near box, MeV");
    same(first->total_sq, near_sq, "its squares");
    same(second->total, near * kGy / m_near, "the second, a dose, Gy");
    same(second->total_sq, near_sq * kGy * kGy / m_near / m_near, "its squares");
    same(over_both->total, near + far, "a second detector, on both boxes, MeV");
    same(over_both->total_sq, both_sq, "its squares, of the events and not of the boxes");
    same(both_dose->total, (near + far) * kGy / (m_near + m_far), "the dose in both boxes, Gy");
    same(filtered->total, kept * kGy / m_near, "a filter that is asked in Gy");
    if (step) {
      bool alike = told.of[0].size() == a.size() && told.of[1].size() == b.size();
      for (std::size_t i = 0; alike && i < a.size(); ++i) { alike = std::fabs(told.of[0][i] - a[i]) < 1e-12 && std::fabs(told.of[1][i] - b[i]) < 1e-12; }
      check(alike, "the stepping action is not told once an event for each box, with that box's energy");
    }
    delete m;
  }

  // One scorer on both boxes and nothing else: one slot does for the sum, and the stepping action must still tell the boxes apart.
  Told told;
  Scene z;
  G4PSEnergyDeposit* one = nullptr;
  z.scorers = [&](G4LogicalVolume* near_lv, G4LogicalVolume* far_lv, const auto& attach) {
    auto* d = detector("d", {one = new G4PSEnergyDeposit("one")});
    attach(near_lv, d);
    attach(far_lv, d);
  };
  auto* m = program(z, [&](G4RunManager* r) { r->SetUserAction(new ByVolume(&told)); });
  m->BeamOn(kEvents);
  std::printf("one scorer on both boxes, with a stepping action\n");
  same(one->total, near + far, "its total, MeV");
  double told_near = 0, told_far = 0;
  for (const double v : told.of[0]) { told_near += v; }
  for (const double v : told.of[1]) { told_far += v; }
  same(told_near, near, "the near box by the stepping action, MeV");
  check(std::fabs(told_far / far - 1) < 1e-9, "the far box by the stepping action");
  delete m;
}

// ---- 5. a program that changes its detector, its scorers and its cut between two runs has the numbers of one that was started with them (docs/RISK.md V1138)

void rerun() {
  struct Now { double half; const char* material; int scorers; double cut; bool grid = false; };
  const Now kNow[] = {{50, "G4_WATER", 1, 0.7}, {30, "G4_Pb", 2, 0.7}, {30, "G4_Pb", 2, 0.1}, {50, "G4_WATER", 1, 0.7}, {80, "G4_WATER", 2, 0.7},
                      {50, "G4_WATER", 1, 0.7, true}, {50, "G4_WATER", 1, 0.7}, {30, "G4_WATER", 1, 0.7, true}};  // V1210: the engine freed the layers of the classes twice
  constexpr int kEvents = 20000;
  Now now{};
  std::vector<G4PSEnergyDeposit*> made;
  Scene x;
  x.near_half = [&] { return now.half; };
  x.far_is_grid = [&] { return now.grid; };
  x.material = [&] { return G4NistManager::Instance()->FindOrBuildMaterial(now.material); };
  x.scorers = [&](G4LogicalVolume* near, G4LogicalVolume* far, const auto& attach) {
    made.clear();
    for (const char* n : {"a", "b"}) { if (static_cast<int>(made.size()) < now.scorers) { made.push_back(new G4PSEnergyDeposit(n)); } }
    auto* d = detector("d", {made.begin(), made.end()});
    attach(near, d);
    attach(far, detector("far", {made.emplace_back(new G4PSEnergyDeposit("far"))}));
  };
  const auto run = [&](G4RunManager* rm) {
    rm->SetRandomSeeds(5, 6);
    rm->BeamOn(kEvents);
    std::vector<double> v;
    for (const auto* s : made) { v.push_back(s->total); v.push_back(s->total_sq); }
    return v;
  };
  // The threads of the card add the deposits of an event in the order they come, so the last bits of a sum are not the same in two runs of one program either.
  const auto apart = [](const std::vector<double>& a, const std::vector<double>& b) {
    double d = a.size() == b.size() ? 0 : 1;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) { d = std::max(d, std::fabs(a[i] / b[i] - 1)); }
    return d;
  };
  std::vector<std::vector<double>> fresh;
  for (const Now& n : kNow) {
    now = n;
    auto* rm = program(x, [&](G4RunManager* r) { r->SetCutValue(n.cut * mm); });
    fresh.push_back(run(rm));
    delete rm;
  }
  check(fresh[5][2] != fresh[0][2] && fresh[5][2] > 0, "the grid is not in the scene");
  check(apart(fresh[0], fresh[3]) < 1e-12 && fresh[0] != fresh[1] && fresh[1] != fresh[2] && fresh[0][0] > 0 && fresh[1][4] > 0, "the runs to compare with are not what they should be");
  now = kNow[2];
  auto* twice = program(x, [&](G4RunManager* r) { r->SetCutValue(now.cut * mm); });
  const std::vector<double> first = run(twice);
  std::printf("  the third set-up twice in a program that changes nothing: %.1e apart\n", apart(run(twice), first));
  delete twice;
  now = kNow[0];
  auto* rm = program(x);
  for (std::size_t i = 0; i < fresh.size(); ++i) {
    if (i > 0) {
      const bool detector_too = now.half != kNow[i].half || now.grid != kNow[i].grid;
      now = kNow[i];
      if (detector_too) { rm->ReinitializeGeometry(i == 3); }
      rm->SetCutValue(now.cut * mm);
    }
    const std::vector<double> got = run(rm);
    std::printf("  %g mm of %s, %d scorer(s), cut %g mm: %.15g MeV, fresh %.15g, at most %.1e apart\n", now.half, now.material, now.scorers, now.cut, got[0], fresh[i][0],
                apart(got, fresh[i]));
    check(apart(got, fresh[i]) < 1e-12, "a run after a change differs from the same run in a new program, or run manager");
  }
  delete rm;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // Windows has no line buffering, and a program that ends in the middle must show how far it came
  if (argc > 1 && std::string(argv[1]) == "-scorers") {
    scorers();
    std::printf("test_surface: %s (scorers only)\n", g_fails == 0 ? "OK" : "FAILED");
    return g_fails == 0 ? 0 : 1;
  }
  if (argc > 1 && std::string(argv[1]) == "-rerun") {
    rerun();
    std::printf("test_surface: %s (changes between runs only)\n", g_fails == 0 ? "OK" : "FAILED");
    return g_fails == 0 ? 0 : 1;
  }
  if (argc > 2 && std::string(argv[1]) == "-refuse") {
    const std::size_t k = static_cast<std::size_t>(std::atoi(argv[2]));
    const auto& now = refused();
    (k < now.size() ? now[k] : refused_runs().at(k - now.size())).call();
    std::printf("it came back\n");
    return 0;
  }
  const bool host_only = argc > 1 && std::string(argv[1]) == "-host", card_only = argc > 1 && std::string(argv[1]) == "-card";
  const std::size_t n_now = refused().size(), n_all = card_only ? 0 : n_now + (host_only ? 0 : refused_runs().size());
  for (std::size_t k = 0; k < n_all; ++k) {
    const char* says = k < n_now ? refused()[k].says : refused_runs()[k - n_now].says;
    std::string out;
    const int rc = again(argv[0], "-refuse " + std::to_string(k), out);
    const std::size_t at = out.rfind("FATAL");
    const bool named = at != std::string::npos && out.find(says, 0) != std::string::npos;
    std::printf("%-50s code %d\n", says, rc);
    check(rc == 2 && named, std::string(says) + " does not end the program by its name; it printed: " + out.substr(out.size() > 200 ? out.size() - 200 : 0));
  }
  std::remove("test_surface.stl");
  if (!card_only) {
    // An event that is being made answers as Geant4's does: null where there is no vertex, and the vertex it was given (V1203).
    G4Event made(3);
    check(made.GetPrimaryVertex(0) == nullptr, "G4Event::GetPrimaryVertex of an event without vertices is not null");
    auto* vertex = new G4PrimaryVertex;
    made.AddPrimaryVertex(vertex);
    check(made.GetPrimaryVertex(0) == vertex && made.GetPrimaryVertex(1) == nullptr, "G4Event::GetPrimaryVertex does not give the vertex that was added");
    commands();
    seeds();
  }
  if (!host_only) {
    initialize();
    density_effect();
    scorers();
    rerun();
  }
  std::printf("test_surface: %s%s\n", g_fails == 0 ? "OK" : "FAILED", host_only ? " (host part only)" : card_only ? " (card part only)" : "");
  return g_fails == 0 ? 0 : 1;
}
