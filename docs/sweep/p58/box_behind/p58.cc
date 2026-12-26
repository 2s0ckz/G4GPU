// A plate of water with n square holes in a row, written twice: "chain" is G4SubtractionSolid(G4SubtractionSolid(...), hole), as a user drills them, and
// "<chain|plain|rod|block|turned|daughters>" is the same shape of 3 + n boxes side by side. One source for Geant4, for the hybrid and for the standalone engine (-DG4GPU_PORT).
//   nested <chain|plain|rod|block> <n> <particle> <MeV> <events> <seed> [particles an event]
// "rod" is n + 1 slabs joined one by one with G4UnionSolid, "block" the one box they make. The beam covers the plate and comes from outside, along z.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>
#include "G4Box.hh"
#include "G4Cons.hh"
#include "G4Ellipsoid.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4Orb.hh"
#include "G4Para.hh"
#include "G4ParticleGun.hh"
#include "G4Polycone.hh"
#include "G4Sphere.hh"
#include "G4Torus.hh"
#include "G4Trd.hh"
#ifndef G4GPU_PORT
#include "G4PVParameterised.hh"
#include "G4PhantomParameterisation.hh"
#endif
#include "G4Tubs.hh"
#include "G4PhysicalConstants.hh"
#include "G4ParticleTable.hh"
#include "G4RotationMatrix.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SubtractionSolid.hh"
#include "G4SystemOfUnits.hh"
#include "G4UImanager.hh"
#include "G4UnionSolid.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"
#ifdef G4GPU_PORT
#include "G4MultiFunctionalDetector.hh"
#include "G4PSEnergyDeposit.hh"
#include "G4SDManager.hh"
#else
#include "G4SDManager.hh"
#include "G4VSensitiveDetector.hh"
#endif
#ifdef HYBRID
#include "HybridPhysics.hh"
#endif

static std::string gForm = "chain", gParticle = "gamma";
static int gN = 4, gPer = 1;
static double gE = 6;
static std::vector<G4LogicalVolume*> gParts;
static thread_local double tEvent = 0;
static std::mutex gLock;
static double gSum = 0, gSum2 = 0;
static long gEvents = 0;
static const int kParts = 64;  // energy of each volume of water by itself
static thread_local double tPart[kParts];
static double gPart[kParts], gPart2[kParts], gBx = 100, gBy = 50, gX0 = 0;
static int gCase = 0;
static int gNxy = 1, gNz = 1;
static G4LogicalVolume* gGrid = nullptr;
static G4LogicalVolume* gGate = nullptr;  // vacuum between; every crossing is counted
static int gFront = 0, gSlices = 0;
// crossings of the gate: [way: 0 forward, 1 back, 2 side][0 gamma of the full energy, 1 other gamma, 2 e-, 3 e+, 4 rest]
static double gN5[3][5], gE5[3][5], gEE5[3][5], gH[5][60];
static void Cross(double z, const char* what, double e) {
  const int way = z > 54.999 ? 0 : z < 50.001 ? 1 : 2;
  const int k = what[0] == 'g' ? (e > gE * (1 - 1e-9) ? 0 : 1) : what[0] == '-' ? 2 : what[0] == '+' ? 3 : 4;
  gN5[way][k] += 1; gE5[way][k] += e; gEE5[way][k] += e * e;
  if (way == 0) { int b = static_cast<int>(e / 6. * 60); if (b > 59) { b = 59; } gH[k][b] += 1; }
}  // scored cell by cell
static const double kX = 100, kY = 50, kZ = 50, kHole = 5;
static double HoleX(int i) { return -88. + 16. * i; }

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    G4Material* vac = nist->FindOrBuildMaterial("G4_Galactic");
    water_ = nist->FindOrBuildMaterial("G4_WATER");
    auto* wl = new G4LogicalVolume(new G4Box("World", 300 * mm, 300 * mm, 300 * mm), vac, "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), wl, "World", nullptr, false, 0, false);
    if (gForm == "chain") {
      G4VSolid* s = new G4Box("Plate", kX * mm, kY * mm, kZ * mm);
      auto* hole = new G4Box("Hole", kHole * mm, kHole * mm, (kZ + 1) * mm);
      for (int i = 0; i < gN; ++i) { s = new G4SubtractionSolid("Drilled", s, hole, nullptr, G4ThreeVector(HoleX(i) * mm, 0, 0)); }
      Part(s, G4ThreeVector(), wl);
    } else if (gForm == "plain") {
      const double y = 0.5 * (kY - kHole);
      Box(0, kHole + y, kX, y, wl);
      Box(0, -kHole - y, kX, y, wl);
      double from = -kX;
      for (int i = 0; i <= gN; ++i) {
        const double to = i < gN ? HoleX(i) - kHole : kX;
        Box(0.5 * (from + to), 0, 0.5 * (to - from), kHole, wl);
        from = to + 2 * kHole;
      }
    } else if (gForm == "solid") {
      // One solid of water each, all about 50 mm in radius and 100 mm long.
      const G4double zp[] = {-50 * mm, 50 * mm}, r0[] = {0, 0}, r1[] = {50 * mm, 50 * mm};
      G4VSolid* s = nullptr;
      switch (gN) {
        case 0: s = new G4Tubs("S", 0, 50 * mm, 50 * mm, 0, twopi); break;
        case 1: s = new G4Tubs("S", 0, 20 * mm, 50 * mm, 0, twopi); break;
        case 2: s = new G4Tubs("S", 10 * mm, 50 * mm, 50 * mm, 0, twopi); break;
        case 3: s = new G4Orb("S", 50 * mm); break;
        case 4: s = new G4Sphere("S", 20 * mm, 50 * mm, 0, twopi, 0, pi); break;
        case 5: s = new G4Polycone("S", 0, twopi, 2, zp, r0, r1); break;
        case 6: s = new G4Torus("S", 0, 20 * mm, 30 * mm, 0, twopi); break;
        case 7: s = new G4Para("S", 50 * mm, 50 * mm, 50 * mm, 10 * deg, 10 * deg, 20 * deg); break;
        case 8: s = new G4Cons("S", 0, 50 * mm, 0, 30 * mm, 50 * mm, 0, twopi); break;
        case 9: s = new G4Ellipsoid("S", 50 * mm, 30 * mm, 50 * mm, -50 * mm, 50 * mm); break;
        case 10: s = new G4Box("S", 40 * mm, 40 * mm, 50 * mm); break;
        case 11: s = new G4Trd("S", 40 * mm, 20 * mm, 40 * mm, 20 * mm, 50 * mm); break;
        case 12: s = new G4Tubs("S", 0, 100 * mm, 10 * mm, 0, twopi); break;
        case 13: s = new G4Tubs("S", 0, 5 * mm, 50 * mm, 0, twopi); break;
        case 14: s = new G4Tubs("S", 0, 50 * mm, 50 * mm, 0, 1.5 * pi); break;
        case 15: case 17: {  // a grid of 2 mm or 5 mm cells of water, as a phantom has them, over the box of case 10
          gBx = gBy = 30;
          gParts.push_back(Grid(wl, gN == 15 ? 40 : 16, gN == 15 ? 50 : 20));
          Part(new G4Box("Back", 100 * mm, 100 * mm, 25 * mm), G4ThreeVector(0, 0, 80 * mm), wl);
          return world;
        }
        case 16: {  // the box of case 10, and a small polycone 200 mm beside it, placed after it
          gBx = gBy = 30;
          Part(new G4Box("S", 40 * mm, 40 * mm, 50 * mm), G4ThreeVector(), wl);
          Part(new G4Box("Back", 100 * mm, 100 * mm, 25 * mm), G4ThreeVector(0, 0, 80 * mm), wl);
          const G4double zf[] = {-5 * mm, 5 * mm}, r0f[] = {0, 0}, r1f[] = {5 * mm, 5 * mm};
          auto* fl = new G4LogicalVolume(new G4Polycone("Far", 0, twopi, 2, zf, r0f, r1f), water_, "Far");
          new G4PVPlacement(nullptr, G4ThreeVector(240 * mm, 0, 0), fl, "Far", wl, false, 0, false);
          return world;
        }
        default: std::exit(2);
      }
      gBx = gBy = gN == 12 ? 60 : gN == 13 ? 3 : 30;
      Part(s, G4ThreeVector(), wl);
      Part(new G4Box("Back", 100 * mm, 100 * mm, 25 * mm), G4ThreeVector(0, 0, 80 * mm), wl);
    } else if (gForm == "gate") {
      // gN: hundreds 1 = the solid in front is 200 x 200, 2 = none, 3 = the tube of case 2; tens 1 = Back in 50 slices of 1 mm; ones 1 = no gate, as P61's case 10
      gBx = gBy = 30;
      gFront = gN / 100; gSlices = gN / 10 % 10;
      const double h = gFront == 1 ? 100 : 40;
      if (gFront == 2) { Part(new G4Box("S", 1 * mm, 1 * mm, 1 * mm), G4ThreeVector(200 * mm, 0, 0), wl); }
      else if (gFront == 3) { Part(new G4Tubs("S", 10 * mm, 50 * mm, 50 * mm, 0, twopi), G4ThreeVector(), wl); }  // P61 case 2
      else { Part(new G4Box("S", h * mm, h * mm, 50 * mm), G4ThreeVector(), wl); }
      if (gSlices) { for (int i = 0; i < 50; ++i) { Part(new G4Box("Slice", 100 * mm, 100 * mm, 0.5 * mm), G4ThreeVector(0, 0, (55.5 + i) * mm), wl); } }
      else { Part(new G4Box("Back", 100 * mm, 100 * mm, 25 * mm), G4ThreeVector(0, 0, 80 * mm), wl); }
      if (gN % 10 == 0) {
        gGate = new G4LogicalVolume(new G4Box("Gate", 100 * mm, 100 * mm, 2.5 * mm), vac, "Gate");
        new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 52.5 * mm), gGate, "Gate", wl, false, 0, false);
      }
    } else if (gForm == "profile") {
      // Dose with depth in 80 x 80 x 100 mm of water, 10 slices: 0 ten boxes, 1 and 2 a grid of 2 mm and of 5 mm cells, each cell scored.
      gBx = gBy = 30;
      if (gN == 0) {
        for (int i = 0; i < 10; ++i) { Part(new G4Box("Slice", 40 * mm, 40 * mm, 5 * mm), G4ThreeVector(0, 0, (10 * i - 45) * mm), wl); }
      } else {
        gGrid = Grid(wl, gN == 1 ? 40 : 16, gN == 1 ? 50 : 20);
      }
    } else if (gForm == "spread") {
      // A pencil beam through 100 mm of water, 70 mm beside the axis, and 60 strips of 0.5 mm behind it: how wide the beam has become.
      gBx = gBy = 1e-6; gX0 = 70;
      G4VSolid* s = gN == 0 ? static_cast<G4VSolid*>(new G4Tubs("S", 0, 100 * mm, 50 * mm, 0, twopi)) : new G4Box("S", 100 * mm, 100 * mm, 50 * mm);
      Part(s, G4ThreeVector(), wl);
      for (int i = 0; i < 60; ++i) { Part(new G4Box("Strip", 0.25 * mm, 50 * mm, 0.5 * mm), G4ThreeVector((70 + 0.5 * (i - 29.5)) * mm, 0, 50.5 * mm), wl); }
    } else if (gForm == "slots") {
      // The shape of tests/test_deep_booleans.cu, n booleans deep: 0 to 4.
      auto* mr = new G4RotationMatrix; mr->rotateX(20 * deg); mr->rotateZ(15 * deg);
      auto* ml = new G4LogicalVolume(new G4Box("Mother", 130 * mm, 80 * mm, 80 * mm), vac, "Mother");
      new G4PVPlacement(mr, G4ThreeVector(10 * mm, -7 * mm, 5 * mm), ml, "Mother", wl, false, 0, false);
      const G4ThreeVector beside(0, 18 * mm, 0);
      auto* turn = new G4RotationMatrix; turn->rotateZ(30 * deg);
      auto* pt = new G4RotationMatrix; pt->rotateZ(-40 * deg);
      auto* both = new G4RotationMatrix((*turn) * (*pt));
      auto* cut = new G4Box("Cut", 15 * mm, 4 * mm, 51 * mm);
      auto* slot = new G4Box("Slot", 15 * mm, 4 * mm, 50 * mm);
      auto* cuts = new G4UnionSolid("Cuts", cut, cut, turn, beside);
      const int out = gN > 1 ? gN - 1 : 0;
      const auto at = [](int i) { return G4ThreeVector((-60 + 60 * i) * mm, -10 * mm, 0); };
      G4VSolid* s = new G4Box("Plate", 100 * mm, 50 * mm, 50 * mm);
      for (int i = 0; i < out; ++i) { s = new G4SubtractionSolid("Plate", s, cuts, pt, at(i)); }
      Part(s, G4ThreeVector(), ml);
      if (gN > 0) {
        auto* l = new G4LogicalVolume(new G4UnionSolid("Slots", slot, slot, turn, beside), vac, "Slots");
        for (int i = out; i < 3; ++i) { new G4PVPlacement(pt, at(i), l, "Slots", gParts[0], false, i, false); }
      } else {
        auto* l = new G4LogicalVolume(slot, vac, "Slot");
        const G4ThreeVector second = pt->inverse() * beside;
        for (int i = 0; i < 3; ++i) {
          new G4PVPlacement(pt, at(i), l, "Slot", gParts[0], false, 2 * i, false);
          new G4PVPlacement(both, at(i) + second, l, "Slot", gParts[0], false, 2 * i + 1, false);
        }
      }
    } else if (gForm == "turned" || gForm == "daughters") {
      // Three holes, each of two boxes of which one is turned by 30 degrees, in a mother that is turned and shifted: cut out of the plate, 4 booleans deep,
      // or placed in it as volumes of vacuum.
      auto* mr = new G4RotationMatrix; mr->rotateX(20 * deg); mr->rotateZ(15 * deg);
      auto* ml = new G4LogicalVolume(new G4Box("Mother", 130 * mm, 80 * mm, 80 * mm), vac, "Mother");
      new G4PVPlacement(mr, G4ThreeVector(10 * mm, -7 * mm, 5 * mm), ml, "Mother", wl, false, 0, false);
      auto* turn = new G4RotationMatrix; turn->rotateZ(30 * deg);
      auto* hr = new G4RotationMatrix; hr->rotateZ(-40 * deg);
      auto* leg = new G4Box("Leg", 15 * mm, 4 * mm, (kZ + 1) * mm);
      auto* hole = new G4UnionSolid("Hole", leg, leg, turn, G4ThreeVector(0, 12 * mm, 0));
      G4VSolid* s = new G4Box("Plate", kX * mm, kY * mm, kZ * mm);
      auto* inner = new G4Box("Leg", 15 * mm, 4 * mm, kZ * mm);
      auto* fill = new G4UnionSolid("Fill", inner, inner, turn, G4ThreeVector(0, 12 * mm, 0));
      if (gForm == "turned") { for (int i = 0; i < 3; ++i) { s = new G4SubtractionSolid("Drilled", s, hole, hr, G4ThreeVector((-60 + 60 * i) * mm, 5 * mm, 0)); } }
      Part(s, G4ThreeVector(), ml);
      if (gForm == "daughters") {
        auto* f = new G4LogicalVolume(fill, vac, "Fill");
        for (int i = 0; i < 3; ++i) { new G4PVPlacement(hr, G4ThreeVector((-60 + 60 * i) * mm, 5 * mm, 0), f, "Fill", gParts[0], false, i, false); }
      }
    } else {
      const double d = kZ / (gN + 1);
      G4VSolid* s = new G4Box("Slab", kX * mm, kY * mm, (gForm == "rod" ? d : kZ) * mm);
      if (gForm == "rod") {
        auto* slab = s;
        for (int i = 1; i <= gN; ++i) { s = new G4UnionSolid("Rod", s, slab, nullptr, G4ThreeVector(0, 0, 2 * d * i * mm)); }
        Part(s, G4ThreeVector(0, 0, (d - kZ) * mm), wl);
      } else {
        Part(s, G4ThreeVector(), wl);
      }
    }
    return world;
  }
  void ConstructSDandField() override;

 private:
  G4LogicalVolume* Grid(G4LogicalVolume* wl, int nx, int nz) {
    gNxy = nx * nx; gNz = nz;
#ifdef G4GPU_PORT
    auto* l = new G4LogicalVolume(new G4VoxelGrid("Grid", 40 * mm, 40 * mm, 50 * mm, nx, nx, nz), water_, "Grid");
    new G4PVPlacement(nullptr, G4ThreeVector(), l, "Grid", wl, false, 0, false);
    return l;
#else
    auto* c = new G4LogicalVolume(new G4Box("Grid", 40 * mm, 40 * mm, 50 * mm), water_, "Grid");
    auto* cp = new G4PVPlacement(nullptr, G4ThreeVector(), c, "Grid", wl, false, 0, false);
    auto* v = new G4LogicalVolume(new G4Box("Cell", 40. / nx * mm, 40. / nx * mm, 50. / nz * mm), water_, "Cell");
    auto* p = new G4PhantomParameterisation;
    p->SetVoxelDimensions(40. / nx * mm, 40. / nx * mm, 50. / nz * mm);
    p->SetNoVoxels(nx, nx, nz);
    p->SetMaterials(*new std::vector<G4Material*>{water_});
    p->SetMaterialIndices(new std::size_t[nx * nx * nz]());
    p->BuildContainerSolid(cp);
    auto* pv = new G4PVParameterised("Cell", v, c, kUndefined, nx * nx * nz, p);
    pv->SetRegularStructureId(1);
    p->SetSkipEqualMaterials(std::getenv("NESTED_SKIP") != nullptr);
    return v;
#endif
  }
 private:
  void Box(double x, double y, double hx, double hy, G4LogicalVolume* wl) {
    Part(new G4Box("Piece", hx * mm, hy * mm, kZ * mm), G4ThreeVector(x * mm, y * mm, 0), wl);
  }
  void Part(G4VSolid* s, const G4ThreeVector& at, G4LogicalVolume* wl) {
    char name[32];
    std::snprintf(name, sizeof name, "Part%02d", static_cast<int>(gParts.size()));
    auto* l = new G4LogicalVolume(s, water_, name);
    new G4PVPlacement(nullptr, at, l, name, wl, false, 0, false);
    gParts.push_back(l);
  }
  G4Material* water_ = nullptr;
};

#ifdef G4GPU_PORT
static int gGateSlot = -1;
static G4PSEnergyDeposit3D* gCells = nullptr;
void Detector::ConstructSDandField() {
  if (gGate != nullptr) {
    auto* det = new G4MultiFunctionalDetector("gate" + std::to_string(gCase));
    G4SDManager::GetSDMpointer()->AddNewDetector(det);
    det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
    SetSensitiveDetector(gGate, det);
  }
  if (gGrid != nullptr) {
    auto* det = new G4MultiFunctionalDetector("grid" + std::to_string(gCase));
    G4SDManager::GetSDMpointer()->AddNewDetector(det);
    det->RegisterPrimitive(gCells = new G4PSEnergyDeposit3D("cells"));
    SetSensitiveDetector(gGrid, det);
  }
  for (std::size_t i = 0; i < gParts.size(); ++i) {
    char name[32];
    std::snprintf(name, sizeof name, "sd%d_%02d", gCase, static_cast<int>(i));
    auto* det = new G4MultiFunctionalDetector(name);
    G4SDManager::GetSDMpointer()->AddNewDetector(det);
    det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
    SetSensitiveDetector(gParts[i], det);
  }
}
class Stepping : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* step) override {
    const auto* v = step->GetPreStepPoint()->GetTouchableHandle()->GetVolume();
    if (v == nullptr) { return; }
    for (std::size_t i = 0; i < gParts.size() && i < kParts; ++i) {
      if (v->GetLogicalVolume() == gParts[i]) { tEvent += step->GetTotalEnergyDeposit() / MeV; tPart[i] += step->GetTotalEnergyDeposit() / MeV; }
    }
  }
};
#else
class Energy : public G4VSensitiveDetector {
 public:
  Energy() : G4VSensitiveDetector("energy") {}
  G4bool ProcessHits(G4Step* step, G4TouchableHistory*) override {
    const double e = step->GetTotalEnergyDeposit() / MeV;
    if (!(e >= 0)) { static int said = 0; if (said++ < 5) { std::printf("ODD energy %g of %s, step %g mm, kinetic %g MeV\n", e, step->GetTrack()->GetDefinition()->GetParticleName().c_str(), step->GetStepLength() / mm, step->GetPreStepPoint()->GetKineticEnergy()); } }
    const auto* l = step->GetPreStepPoint()->GetTouchableHandle()->GetVolume()->GetLogicalVolume();
    if (l == gGate) {
      const auto* d = step->GetTrack()->GetDefinition();
      const std::string n = d->GetParticleName();
      std::lock_guard<std::mutex> g(gLock);
      Cross(step->GetPostStepPoint()->GetPosition().z() / mm, n == "gamma" ? "g" : n == "e-" ? "-" : n == "e+" ? "+" : "x", step->GetPreStepPoint()->GetKineticEnergy() / MeV);
      return true;
    }
    tEvent += e;
    for (std::size_t i = 0; i < gParts.size() && i < kParts; ++i) { if (gParts[i] == l) { tPart[i] += e; } }
    if (l == gGrid) { tPart[step->GetPreStepPoint()->GetTouchableHandle()->GetReplicaNumber() / gNxy * 10 / gNz] += e; }
    return true;
  }
};
void Detector::ConstructSDandField() {
  auto* s = new Energy;
  G4SDManager::GetSDMpointer()->AddNewDetector(s);
  for (G4LogicalVolume* l : gParts) { SetSensitiveDetector(l, s); }
  if (gGrid != nullptr) { SetSensitiveDetector(gGrid, s); }
  if (gGate != nullptr) { SetSensitiveDetector(gGate, s); }
}
#endif

class PerEvent : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event*) override { tEvent = 0; for (double& b : tPart) { b = 0; } }
  void EndOfEventAction(const G4Event*) override {
    std::lock_guard<std::mutex> l(gLock);
    gSum += tEvent; gSum2 += tEvent * tEvent; ++gEvents; tEvent = 0;
    for (int i = 0; i < kParts; ++i) { gPart[i] += tPart[i]; gPart2[i] += tPart[i] * tPart[i]; tPart[i] = 0; }
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() : gun_(new G4ParticleGun(1)) {
    auto* p = G4ParticleTable::GetParticleTable()->FindParticle(gParticle);
    gun_->SetParticleDefinition(p);
    gun_->SetParticleEnergy(gE * MeV);
    gun_->SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
  }
  void GeneratePrimaries(G4Event* e) override {
    if (made_ != gCase + 1) {
      auto* p = G4ParticleTable::GetParticleTable()->FindParticle(gParticle);
      if (p == nullptr) { std::printf("no particle %s\n", gParticle.c_str()); std::exit(2); }
      gun_->SetParticleDefinition(p);
      gun_->SetParticleEnergy(gE * MeV);
      made_ = gCase + 1;
    }
    for (int i = 0; i < gPer; ++i) {
      const double x = gX0 + gBx * (2 * G4UniformRand() - 1), y = gBy * (2 * G4UniformRand() - 1);
      gun_->SetParticlePosition(G4ThreeVector(x * mm, y * mm, -250 * mm));
      gun_->GeneratePrimaryVertex(e);
    }
  }
 private:
  G4ParticleGun* gun_;
  int made_ = 0;
};

class Actions : public G4VUserActionInitialization {
 public:
  void Build() const override {
    SetUserAction(new Gun);
    SetUserAction(new PerEvent);
#ifdef G4GPU_PORT
    SetUserAction(new Stepping);
#endif
  }
};

int main(int argc, char** argv) {
  if (argc < 7) { return 2; }
  gForm = argv[1]; gN = std::atoi(argv[2]); gParticle = argv[3]; gE = std::atof(argv[4]);
  const int events = std::atoi(argv[5]);
  if (argc > 7) { gPer = std::atoi(argv[7]); }
#ifdef G4GPU_PORT
  auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
#else
  auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Default);
#endif
  auto* phys = new QBBC;
#ifdef HYBRID
  phys->RegisterPhysics(new HybridPhysics);
#endif
  rm->SetUserInitialization(phys);
  rm->SetUserInitialization(new Detector);
  rm->SetUserInitialization(new Actions);
  auto* ui = G4UImanager::GetUIpointer();
#ifdef HYBRID
  ui->ApplyCommand("/hybrid/door closed");
#endif
  rm->Initialize();
  ui->ApplyCommand((std::string("/random/setSeeds ") + argv[6] + " 77").c_str());
  bool all = true;
  // NESTED_NEXT="form n particle MeV;form n particle MeV": more runs of the same program, each with a geometry of its own.
  std::vector<std::string> next;
  if (const char* e = std::getenv("NESTED_NEXT")) {
    std::string s = e;
    while (!s.empty()) { const auto k = s.find(';'); next.push_back(s.substr(0, k)); s = k == std::string::npos ? "" : s.substr(k + 1); }
  }
  for (gCase = 0;;) {
    gSum = gSum2 = 0; gEvents = 0;
    for (int i = 0; i < kParts; ++i) { gPart[i] = gPart2[i] = 0; }
#ifdef G4GPU_PORT
    g4gpu::StepTap<G4double> tap;
    if (gGate != nullptr) {
      tap.capacity = 12000000; tap.score_slot = G4SDManager::GetSDMpointer()->SlotFor(gGate);
      cudaMalloc(&tap.records, sizeof(g4gpu::StepRecord<G4double>) * tap.capacity);
      cudaMalloc(&tap.count, sizeof(int)); cudaMalloc(&tap.overflow, sizeof(int));
      cudaMemset(tap.count, 0, sizeof(int)); cudaMemset(tap.overflow, 0, sizeof(int));
      rm->SetStepHook(tap);
    }
#endif
    ui->ApplyCommand((std::string("/run/beamOn ") + argv[5]).c_str());
#ifdef G4GPU_PORT
    if (gGate != nullptr) {
      int n = 0, o = 0;
      cudaMemcpy(&n, tap.count, sizeof(int), cudaMemcpyDeviceToHost); cudaMemcpy(&o, tap.overflow, sizeof(int), cudaMemcpyDeviceToHost);
      std::printf("GATE steps %d, lost %d\n", n, o);
      if (n > tap.capacity) { n = tap.capacity; }
      std::vector<g4gpu::StepRecord<G4double>> r(n);
      cudaMemcpy(r.data(), tap.records, sizeof(r[0]) * n, cudaMemcpyDeviceToHost);
      for (const auto& s : r) {
        const auto t = static_cast<g4gpu::ParticleType>(s.species);
        Cross(s.z, t == g4gpu::ParticleType::kGamma ? "g" : t == g4gpu::ParticleType::kElectron ? "-" : t == g4gpu::ParticleType::kPositron ? "+" : "x", s.ekin_pre);
      }
      cudaFree(tap.records); cudaFree(tap.count); cudaFree(tap.overflow);
      rm->SetStepHook(g4gpu::StepTap<G4double>{});
    }
#endif
    const double n = static_cast<double>(gEvents), mean = gSum / n, err = std::sqrt((gSum2 / n - mean * mean) / n);
    std::printf("NESTED %s %d %s %g MeV: events %ld of %d, energy in the solid %.6f +- %.6f MeV a primary\n", gForm.c_str(), gN, gParticle.c_str(), gE, gEvents, events,
                mean / gPer, err / gPer);
    if (gForm == "solid") {
      for (int i = 0; i < 2; ++i) { const double m = gPart[i] / n; std::printf("%s %.6f +- %.6f%s", i ? "BEHIND" : "INSIDE", m / gPer, std::sqrt((gPart2[i] / n - m * m) / n) / gPer, i ? "\n" : ", "); }
    }
    if (gForm == "gate") {
      static const char* const way[] = {"FORWARD", "BACK", "SIDE"};
      for (int w = 0; w < 3; ++w) { std::printf("%s", way[w]); for (int k = 0; k < 5; ++k) { std::printf(" %.0f %.8g %.8g", gN5[w][k], gE5[w][k] / n, gEE5[w][k] / n); } std::printf("\n"); }
      for (int k = 1; k < 4; ++k) { std::printf("SPEC%d", k); for (int b = 0; b < 60; ++b) { std::printf(" %.0f", gH[k][b]); } std::printf("\n"); }
      std::printf("PARTS"); for (std::size_t i = 0; i < gParts.size(); ++i) { const double m = gPart[i] / n; std::printf(" %.7f:%.7f", m, std::sqrt((gPart2[i] / n - m * m) / n)); } std::printf("\n");
      double all = 0; for (std::size_t i = 1; i < gParts.size(); ++i) { all += gPart[i] / n; }
      std::printf("BEHIND %.6f\n", all);
    }
    if (gForm == "profile") {
#ifdef G4GPU_PORT
      if (gCells != nullptr && gN != 0) { for (std::size_t i = 0; i < gCells->cells.size(); ++i) { gPart[static_cast<int>(i) / gNxy * 10 / gNz] += gCells->cells[i]; } }
#endif
      double all = 0;
      std::printf("PROFILE");
      for (int i = 0; i < 10; ++i) { const double m = gPart[i] / n; all += m; std::printf(" %.5f(%.5f)", m / gPer, std::sqrt(std::max(0., gPart2[i] / n - m * m) / n) / gPer); }
      std::printf(" all %.5f\n", all / gPer);
    }
    if (gForm == "spread") {
      double s0 = 0, s1 = 0, s2 = 0;
      for (int i = 0; i < 60; ++i) { const double x = 0.5 * (i - 29.5); s0 += gPart[i + 1]; s1 += x * gPart[i + 1]; s2 += x * x * gPart[i + 1]; }
      std::printf("SPREAD rms %.5f mm, mean %.5f mm, energy in the strips %.6f MeV a primary\n", std::sqrt(s2 / s0 - s1 * s1 / s0 / s0), s1 / s0, s0 / n);
      std::printf("STRIPS"); for (int i = 0; i < 60; ++i) { std::printf(" %.6g", gPart[i + 1] / n); } std::printf("\n");
    }
    std::fflush(stdout);
    all = all && gEvents == events;
    if (gCase >= static_cast<int>(next.size())) { break; }
    char form[32], particle[32];
    if (std::sscanf(next[gCase].c_str(), "%31s %d %31s %lf", form, &gN, particle, &gE) != 4) { std::printf("NESTED_NEXT is not read\n"); return 2; }
    gForm = form; gParticle = particle; gParts.clear(); gGrid = nullptr; ++gCase;
    rm->ReinitializeGeometry(true);
  }
  delete rm;
  return all ? 0 : 1;
}
