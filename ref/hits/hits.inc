// Programs that read their scorers event by event, compiled for Geant4 11.1.1 (g4_hits.cc) and for the card's headers (tests/test_hits.cu). Both sides leave the same
// energies at the same points; what is compared is what the scorers and G4HCofThisEvent make of them: the numbers of the collections, the keys and the values.
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace hits {
inline void (*out)(const char*) = nullptr;
template <typename... A>
void say(const char* form, A... a) { char t[400]; std::snprintf(t, sizeof t, form, a...); out(t); }

constexpr int kPrograms = 7, kEvents = 40;

// ---- what the primaries leave
struct Left { double x, y, z, e; };
/// How many primaries an event has, and the weight of each. One of weight 1, but in program 5: none to three, with weights.
inline int primaries(int program, int event) { return program != 5 ? 1 : event % 4; }
inline double weight(int program, int primary) { return program != 5 ? 1. : 0.25 * (primary % 5); }
/// The energies of a primary, in 1/64 MeV, so that their sums do not hang on the order. Some points lie in no scored volume, and some energies are 0.
inline std::vector<Left> left(int primary, double half) {
  std::uint64_t s = 1 + static_cast<std::uint64_t>(primary);
  const auto u = [&s] { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<double>(s >> 33) / 2147483648.; };
  for (int i = 0; i < 8; ++i) { u(); }
  std::vector<Left> all(static_cast<std::size_t>(u() * 12));
  for (Left& l : all) {
    l.x = (2 * u() - 1) * half;
    l.y = (2 * u() - 1) * half;
    l.z = (2 * u() - 1) * half;
    l.e = static_cast<int>(u() * 100) / 64.;
  }
  return all;
}

// ---- the detectors
inline G4Material* water() { return G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER"); }
inline G4Material* lead() { return G4NistManager::Instance()->FindOrBuildMaterial("G4_Pb"); }
constexpr G4double kHalf = 100 * mm;  // of the world, and of where the energies are

struct Sizes : G4VPVParameterisation {
  void ComputeTransformation(const G4int i, G4VPhysicalVolume* pv) const override { pv->SetTranslation(G4ThreeVector(0, 0, (-75 + 50 * i) * mm)); }
  void ComputeDimensions(G4Box& b, const G4int i, const G4VPhysicalVolume*) const override { b.SetXHalfLength((40 + 10 * i) * mm); }
  using G4VPVParameterisation::ComputeDimensions;
  G4Material* ComputeMaterial(const G4int i, G4VPhysicalVolume*, const G4VTouchable*) override { return i % 2 != 0 ? lead() : water(); }
};

class Detector : public G4VUserDetectorConstruction {
 public:
  explicit Detector(int program) : program_(program) {}
  G4VPhysicalVolume* Construct() override {
    G4LogicalVolume* const w = volume(new G4Box("W", kHalf, kHalf, kHalf), water(), "W");
    G4VPhysicalVolume* const world = new G4PVPlacement(nullptr, G4ThreeVector(), w, "W", nullptr, false, 0);
    if (program_ == 0 || program_ == 5) {
      // As examples/basic/B3: rings of crystals, and a patient. The rings are three copies of one volume, so a crystal of each has the same number.
      G4LogicalVolume* const ring = volume(new G4Tubs("Ring", 50 * mm, 90 * mm, 30 * mm, 0, twopi), water(), "Ring");
      G4LogicalVolume* const crystal = volume(new G4Box("Crystal", 15 * mm, 12 * mm, 28 * mm), lead(), "CrystalLV");
      for (int i = 0; i < 8; ++i) {
        G4RotationMatrix r;
        r.rotateZ(i * twopi / 8);
        const G4ThreeVector at = r * G4ThreeVector(68 * mm, 0, 0);
        new G4PVPlacement(G4Transform3D(r, at), crystal, "crystal", ring, false, 10 + i);
      }
      for (int i = 0; i < 3; ++i) { new G4PVPlacement(nullptr, G4ThreeVector(0, 0, (i - 1) * 62 * mm), ring, "ring", w, false, i); }
      G4LogicalVolume* const patient = volume(new G4Tubs("Patient", 0, 45 * mm, 80 * mm, 0, twopi), water(), "PatientLV");
      new G4PVPlacement(nullptr, G4ThreeVector(), patient, "patient", w, false, 7);
    } else if (program_ == 1) {
      // A phantom of replicas: planes of rows of cells.
      G4LogicalVolume* const plane = volume(new G4Box("Plane", 80 * mm, 80 * mm, 20 * mm), water(), "Plane");
      G4LogicalVolume* const all = volume(new G4Box("All", 80 * mm, 80 * mm, 80 * mm), water(), "All");
      G4LogicalVolume* const row = volume(new G4Box("Row", 80 * mm, 16 * mm, 20 * mm), water(), "Row");
      G4LogicalVolume* const cell = volume(new G4Box("Cell", 20 * mm, 16 * mm, 20 * mm), water(), "Cell");
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 5 * mm), all, "all", w, false, 3);
      new G4PVReplica("plane", plane, all, kZAxis, 4, 40 * mm);
      new G4PVReplica("row", row, plane, kYAxis, 5, 32 * mm);
      new G4PVReplica("cell", cell, row, kXAxis, 4, 40 * mm);
    } else if (program_ == 2) {
      // Boxes of four sizes and of two materials.
      G4LogicalVolume* const all = volume(new G4Box("All", 80 * mm, 80 * mm, 100 * mm), water(), "All");
      new G4PVPlacement(nullptr, G4ThreeVector(), all, "all", w, false, 6);
      G4LogicalVolume* const box = volume(new G4Box("Slab", 40 * mm, 60 * mm, 20 * mm), water(), "Slab");
      new G4PVParameterised("slab", box, all, kZAxis, 4, new Sizes);
    } else if (program_ == 3) {
      // Three volumes with one detector, one of them with a second; numbers that are there twice, also where the masses are not the same, and one below 0.
      G4LogicalVolume* const a = volume(new G4Box("A", 20 * mm, 90 * mm, 90 * mm), water(), "A");
      G4LogicalVolume* const b = volume(new G4Box("B", 10 * mm, 90 * mm, 90 * mm), lead(), "B");
      new G4PVPlacement(nullptr, G4ThreeVector(-75 * mm, 0, 0), a, "a", w, false, 5);
      new G4PVPlacement(nullptr, G4ThreeVector(-25 * mm, 0, 0), a, "a", w, false, -2);
      new G4PVPlacement(nullptr, G4ThreeVector(25 * mm, 0, 0), b, "b", w, false, 5);
      new G4PVPlacement(nullptr, G4ThreeVector(60 * mm, 0, 0), b, "b", w, false, 9);
      G4LogicalVolume* const c = volume(new G4Box("C", 8 * mm, 90 * mm, 90 * mm), lead(), "C");
      new G4PVPlacement(nullptr, G4ThreeVector(85 * mm, 0, 0), c, "c", w, false, 5);
    } else {  // 4 and 6
      // Sectors, and rings in one half: a replica of either kind.
      G4LogicalVolume* const up = volume(new G4Tubs("Up", 20 * mm, 95 * mm, 40 * mm, 0, twopi), water(), "Up");
      G4LogicalVolume* const down = volume(new G4Tubs("Down", 20 * mm, 95 * mm, 40 * mm, 0, twopi), water(), "Down");
      G4LogicalVolume* const sector = volume(new G4Tubs("Sector", 20 * mm, 95 * mm, 40 * mm, -twopi / 12, twopi / 6), water(), "Sector");
      G4LogicalVolume* const shell = volume(new G4Tubs("Shell", 20 * mm, 95 * mm, 40 * mm, 0, twopi), lead(), "Shell");
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 50 * mm), up, "up", w, false, 1);
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -50 * mm), down, "down", w, false, 2);
      new G4PVReplica("sector", sector, up, kPhi, 6, twopi / 6);
      new G4PVReplica("shell", shell, down, kRho, 5, 15 * mm, 20 * mm);
    }
    return world;
  }

  void ConstructSDandField() override {
    G4SDManager* const m = G4SDManager::GetSDMpointer();
    if (program_ == 0 || program_ == 5) {
      auto* const crystal = new G4MultiFunctionalDetector("crystal");
      m->AddNewDetector(crystal);
      crystal->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
      SetSensitiveDetector("CrystalLV", crystal);
      auto* const patient = new G4MultiFunctionalDetector("patient");
      m->AddNewDetector(patient);
      patient->RegisterPrimitive(new G4PSDoseDeposit("dose"));
      SetSensitiveDetector("PatientLV", patient);
      crystal->RegisterPrimitive(new G4PSEnergyDeposit("ring", 1));  // it comes after the patient's
      crystal->RegisterPrimitive(new G4PSDoseDeposit("dose", "Gy", 2));
    } else if (program_ == 1) {
      auto* const d = new G4MultiFunctionalDetector("/phantom/cells/cell");
      d->RegisterPrimitive(new G4PSEnergyDeposit("x", 0));
      d->RegisterPrimitive(new G4PSEnergyDeposit("y", 1));
      d->RegisterPrimitive(new G4PSEnergyDeposit("z", "keV", 2));
      d->RegisterPrimitive(new G4PSDoseDeposit("all", 3));
      m->AddNewDetector(d);
      SetSensitiveDetector("Cell", d);
    } else if (program_ == 2) {
      auto* const d = new G4MultiFunctionalDetector("slabs");
      m->AddNewDetector(d);
      d->RegisterPrimitive(new G4PSDoseDeposit("dose"));
      d->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
      SetSensitiveDetector("Slab", d);
      auto* const nowhere = new G4MultiFunctionalDetector("nowhere");  // in no volume, and it has a map all the same
      m->AddNewDetector(nowhere);
      nowhere->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
    } else if (program_ == 3) {
      auto* const both = new G4MultiFunctionalDetector("both");
      auto* const second = new G4MultiFunctionalDetector("second");
      both->RegisterPrimitive(new G4PSDoseDeposit("dose"));
      both->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
      second->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
      second->RegisterPrimitive(new G4PSEnergyDeposit("world", 1));
      m->AddNewDetector(second);
      m->AddNewDetector(both);
      SetSensitiveDetector("A", both);
      SetSensitiveDetector("B", both);
      SetSensitiveDetector("C", both);
      SetSensitiveDetector("B", second);
    } else {
      auto* const s = new G4MultiFunctionalDetector("sectors");
      auto* const r = new G4MultiFunctionalDetector("rings");
      m->AddNewDetector(s);
      m->AddNewDetector(r);
      s->RegisterPrimitive(new G4PSEnergyDeposit("edep"));  // alone in its volume
      r->RegisterPrimitive(new G4PSDoseDeposit("dose"));
      r->RegisterPrimitive(new G4PSEnergyDeposit("above", 1));
      SetSensitiveDetector("Sector", s);
      if (program_ == 4) { SetSensitiveDetector("Shell", r); }  // in program 6 there is one scorer for the whole scene
    }
  }

 private:
  static G4LogicalVolume* volume(G4VSolid* s, G4Material* m, const char* name) { return new G4LogicalVolume(s, m, name); }
  int program_;
};

// ---- the readers
inline void show(const char* when, const G4THitsMap<G4double>* map) {
  say("  %s %s/%s: number %d, %d entries", when, map->GetSDname().c_str(), map->GetName().c_str(), map->GetColID(), static_cast<int>(map->entries()));
  std::map<G4int, G4double*>::iterator i;
  for (i = map->GetMap()->begin(); i != map->GetMap()->end(); i++) { say("    %d %.11g", i->first, *(i->second)); }
}

class Events : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event* e) override {
    if (e->GetEventID() % 3 != 0) { return; }
    G4HCofThisEvent* const all = e->GetHCofThisEvent();
    at_begin_ = all;
    int n = 0;
    for (std::size_t i = 0; i < all->GetCapacity(); ++i) { n += static_cast<int>(static_cast<G4THitsMap<G4double>*>(all->GetHC(static_cast<G4int>(i)))->entries()); }
    say("event %d begins: room for %d, %d there, %d entries", e->GetEventID(), static_cast<int>(all->GetCapacity()), all->GetNumberOfCollections(), n);
  }
  void EndOfEventAction(const G4Event* e) override {
    G4HCofThisEvent* const before = at_begin_;
    at_begin_ = nullptr;
    if (e->GetEventID() % 5 == 1) { return; }  // nobody asks in this one
    G4HCofThisEvent* const all = e->GetHCofThisEvent();
    say("event %d ends%s", e->GetEventID(), before == nullptr || before == all ? "" : ", with another G4HCofThisEvent than at its begin");
    for (std::size_t i = 0; i < all->GetCapacity(); ++i) { show("has", static_cast<const G4THitsMap<G4double>*>(all->GetHC(static_cast<G4int>(i)))); }
  }

 private:
  G4HCofThisEvent* at_begin_ = nullptr;
};

/// As examples/basic/B3b and extended/runAndEvent/RE02 have it: a map for the run of each map of the event.
class Sums : public G4Run {
 public:
  Sums() {
    G4SDManager* const m = G4SDManager::GetSDMpointer();
    for (const char* det : {"crystal", "patient", "/phantom/cells/cell", "slabs", "nowhere", "both", "second", "sectors", "rings"}) {
      auto* const d = dynamic_cast<G4MultiFunctionalDetector*>(m->FindSensitiveDetector(det, false));
      if (d == nullptr) { continue; }
      say("detector %s in %s, whole %s, %d scorers, %d collections", d->GetName().c_str(), d->GetPathName().c_str(), d->GetFullPathName().c_str(), d->GetNumberOfPrimitives(),
          d->GetNumberOfCollections());
      for (int i = 0; i < d->GetNumberOfPrimitives(); ++i) {
        const G4VPrimitiveScorer* const s = d->GetPrimitive(i);
        const G4String name = d->GetName() + "/" + s->GetName();
        const G4int id = m->GetCollectionID(name), alone = m->GetCollectionID(s->GetName());
        say("  %s: number %d, by its name alone %d, unit %s = %.11g", name.c_str(), id, alone, s->GetUnit().c_str(), s->GetUnitValue());
        maps_.push_back({m->GetCollectionID(name), new G4THitsMap<G4double>(d->GetName(), s->GetName())});
      }
    }
    say("nobody: %d", m->GetCollectionID("nobody"));
    say("nobody/edep: %d", m->GetCollectionID("nobody/edep"));
    say("the last sum: %d", m->GetCollectionID(maps_.back().second));
  }
  ~Sums() override { for (const auto& m : maps_) { delete m.second; } }
  void RecordEvent(const G4Event* e) override {
    G4Run::RecordEvent(e);
    G4HCofThisEvent* const all = e->GetHCofThisEvent();
    if (all == nullptr) { return; }
    for (const auto& m : maps_) {
      const auto* const one = static_cast<G4THitsMap<G4double>*>(all->GetHC(m.first));
      *m.second += *one;
      if (const G4double* const five = (*one)[5]) { fives_ += *five; }
    }
  }
  void show_all() const {
    for (const auto& m : maps_) { show("sum", m.second); }
    say("fives %.11g", fives_);
  }

 private:
  std::vector<std::pair<G4int, G4THitsMap<G4double>*>> maps_;
  G4double fives_ = 0;
};

inline void count(const char* what, std::size_t n) { say("%s: %d", what, static_cast<int>(n)); }

/// The maps by themselves.
inline void maps() {
  G4THitsMap<G4double> a("det", "a"), b;
  G4double x = 1.5, y = 2.5;
  float f = 0.25f;
  G4double* p = &x;
  count("add", a.add(3, x));
  count("add to it", a.add(3, y));
  count("add with a pointer", a.add(-1, p));
  count("set", a.set(8, y));
  count("set with another type", a.set(8, f));
  count("set another type for a new key", a.set(9, f));
  count("add another type", a.add(10, f));
  show("a", &a);
  p = new G4double(7);
  count("set with a pointer", a.set(8, p));
  count("set again", a.set(3, x));
  show("a", &a);
  say("[3] %g, [4] %s, GetObject(9) %g, GetObject(4) %s", *a[3], a[4] == nullptr ? "null" : "there", *a.GetObject(9), a.GetObject(4) == nullptr ? "null" : "there");
  say("b is %s/%s, number %d, %d entries, size %d", b.GetSDname().c_str(), b.GetName().c_str(), b.GetColID(), static_cast<int>(b.entries()), static_cast<int>(b.GetSize()));
  b += a;
  b += a;
  show("b", &b);
  int n = 0;
  for (auto i = a.begin(); i != a.end(); ++i) { n += static_cast<int>(a.GetIndex(i)) * static_cast<int>(4 * *a.GetObject(i)); }
  say("walk %d, a %s b", n, a == b ? "==" : "!=");
  a.PrintAllHits();
  a.clear();
  say("cleared %d", static_cast<int>(a.entries()));

  G4THitsMultiMap<G4double> m("det", "m");
  G4THitsUnorderedMap<G4double> u("det", "u");
  count("multi", m.add(1, x));
  count("multi", m.add(1, y));
  count("multi, another type", m.add(2, f));
  say("the last of a key %g, the first %g", *m[1], *m.GetObject(1));
  count("multi set, another type", m.set(1, f));
  count("multi set, new key", m.set(5, x));
  p = new G4double(11);
  count("multi set with a pointer", m.set(5, p));
  say("then the first %g and %g, the last %g", *m.GetObject(1), *m.GetObject(5), *m[5]);
  u += m;
  say("unordered %d: %g %g %g", static_cast<int>(u.entries()), *u[1], *u[2], *u[5]);

  G4THitsMap<G4StatDouble> stat("det", "stat");
  stat.add(4, x);
  stat.add(4, y);
  say("statistics: %d entries, mean %g, rms %.11g", stat[4]->n(), stat[4]->mean(), stat[4]->rms());

  G4HCofThisEvent c(2);
  c.AddHitsCollection(1, new G4THitsMap<G4double>("det", "one"));
  say("collections: room for %d, %d there, 0 is %s, 1 is %s with number %d", static_cast<int>(c.GetCapacity()), c.GetNumberOfCollections(), c.GetHC(0) == nullptr ? "null" : "there",
      c.GetHC(1)->GetName().c_str(), c.GetHC(1)->GetColID());
}

/// What is said of a unit that is none of the scorer's.
inline void units() {
  G4PSEnergyDeposit e("e", "Gy");
  say("unit of an energy scorer made with Gy: %s %g", e.GetUnit().c_str(), e.GetUnitValue());
  e.SetUnit("joule");
  say("and after joule: %s %.11g", e.GetUnit().c_str(), e.GetUnitValue());
  G4PSDoseDeposit d("d", "mm");
  say("unit of a dose scorer made with mm: %s %.11g, depth 0 number %d", d.GetUnit().c_str(), d.GetUnitValue(), d.GetCollectionID(0));
}
}  // namespace hits
