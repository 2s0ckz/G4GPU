// The solids of lepton_steps_solids.csv and hadron_steps_solids.csv (docs/RISK.md V1263, V1243), one list for Geant4 (solid_world.hh) and for the port (tests/solid_scene.cuh): the G4
// classes are the running Geant4's in the one and src/g4's in the other. Each stands in the middle of a box of water of 240 mm, the boxes 400 mm apart in air.
//
// Whoever includes this file includes the G4 classes before it: their headers have other places here and there.
// Every other recording has boxes only. So nobody saw that a solid without a safety of its own had none, and that its electrons lost their sideways displacement.
#pragma once
#include <functional>
#include <vector>

namespace step_solids {
constexpr double kApart = 400 * mm, kHalf = 120 * mm, kWorld = 12000 * mm;

inline std::vector<G4VSolid*> make() {
  const G4double z[] = {-40 * mm, 0, 40 * mm}, r0[] = {0, 0, 0}, r1[] = {60 * mm, 40 * mm, 60 * mm};
  auto* turn = new G4RotationMatrix;
  turn->rotateZ(30 * deg);
  turn->rotateX(10 * deg);
  auto* plate = new G4Box("p", 60 * mm, 60 * mm, 30 * mm);
  auto* hole = new G4Box("h", 10 * mm, 15 * mm, 60 * mm);
  auto* rod = new G4Tubs("r", 0, 15 * mm, 60 * mm, 0, twopi);
  auto* one = new G4SubtractionSolid("s1", plate, hole, turn, G4ThreeVector(-30 * mm, 0, 0));
  // An octahedron of eight triangles.
  auto* facets = new G4TessellatedSolid("facets");
  const G4ThreeVector px(60 * mm, 0, 0), py(0, 60 * mm, 0), pz(0, 0, 60 * mm);
  for (int k = 0; k < 8; ++k) {
    const G4ThreeVector a = (k & 1) ? -px : px, b = (k & 2) ? -py : py, c = (k & 4) ? -pz : pz;
    const bool turned = ((k & 1) + ((k >> 1) & 1) + ((k >> 2) & 1)) % 2 == 1;
    facets->AddFacet(turned ? new G4TriangularFacet(a, c, b, ABSOLUTE) : new G4TriangularFacet(a, b, c, ABSOLUTE));
  }
  facets->SetSolidClosed(true);
  return {new G4Box("box", 50 * mm, 50 * mm, 40 * mm),
          new G4Tubs("full tube", 0, 60 * mm, 30 * mm, 0, twopi),
          new G4Tubs("flat tube", 0, 80 * mm, 10 * mm, 0, twopi),
          new G4Tubs("hollow tube", 20 * mm, 60 * mm, 40 * mm, 0, twopi),
          new G4Tubs("three quarters of a tube", 0, 60 * mm, 40 * mm, 0, 1.5 * pi),
          new G4Orb("orb", 55 * mm),
          new G4Sphere("shell", 20 * mm, 60 * mm, 0, twopi, 0, pi),
          new G4Cons("cone", 0, 60 * mm, 0, 40 * mm, 40 * mm, 0, twopi),
          new G4Trd("trd", 60 * mm, 40 * mm, 60 * mm, 40 * mm, 40 * mm),
          new G4Polycone("polycone", 0, twopi, 3, z, r0, r1),
          new G4Polyhedra("polyhedra", 0, twopi, 6, 3, z, r0, r1),
          new G4Torus("torus", 0, 20 * mm, 40 * mm, 0, twopi),
          new G4Para("para", 50 * mm, 50 * mm, 40 * mm, 10 * deg, 10 * deg, 20 * deg),
          new G4Ellipsoid("ellipsoid", 60 * mm, 40 * mm, 50 * mm, -50 * mm, 50 * mm),
          new G4EllipticalTube("elliptical tube", 60 * mm, 40 * mm, 40 * mm),
          new G4UnionSolid("union", plate, rod, turn, G4ThreeVector(20 * mm, 0, 10 * mm)),
          new G4SubtractionSolid("two holes", one, rod, nullptr, G4ThreeVector(20 * mm, 0, 0)),
          new G4IntersectionSolid("intersection", plate, rod, turn, G4ThreeVector(10 * mm, 0, 0)),
          new G4Cons("hollow cone", 15 * mm, 60 * mm, 5 * mm, 40 * mm, 40 * mm, 0, 1.5 * pi),
          new G4Sphere("cut sphere", 0, 60 * mm, 0, twopi, 0, 0.75 * pi),
          new G4Trap("trap", 40 * mm, 10 * deg, 20 * deg, 50 * mm, 40 * mm, 50 * mm, 5 * deg, 50 * mm, 40 * mm, 50 * mm, 5 * deg),
          new G4Tet("tet", G4ThreeVector(0, 0, 60 * mm), G4ThreeVector(80 * mm, 0, -50 * mm), G4ThreeVector(-50 * mm, 70 * mm, -50 * mm), G4ThreeVector(-50 * mm, -70 * mm, -50 * mm)),
          new G4Hype("hype", 10 * mm, 50 * mm, 5 * deg, 20 * deg, 40 * mm),
          new G4Paraboloid("paraboloid", 40 * mm, 40 * mm, 60 * mm),
          new G4EllipticalCone("elliptical cone", 0.5, 0.4, 120 * mm, 40 * mm),
          facets};
}

/// After them a pair: a ball, and close beside it a box turned by 35 degrees. In the ball Geant4 asks the ball alone. The box's DistanceToIn(p) is shorter than the
/// way to it, for points off its corner by up to a factor of 1.4, and so can be shorter than the way out of the ball.
constexpr double kBallAt = -35 * mm, kSisterAt = 33.5 * mm;
/// And a phantom of cells of 20 mm. For Geant4 every cell is a volume, and the nearest wall of a track's own cell is its safety, also where the next cell has
/// the same material.
constexpr double kPhantom = 60 * mm;
constexpr int kCells = 6;
inline bool is_bone(int i, int j, int k) { return (i / 2 + j / 2 + k) % 2 == 1; }

/// All of it, one box of water after the other in air. @p phantom puts the phantom into the box it is given.
inline G4VPhysicalVolume* world(const std::function<void(G4LogicalVolume*)>& phantom) {
  auto* nist = G4NistManager::Instance();
  auto *water = nist->FindOrBuildMaterial("G4_WATER"), *bone = nist->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU");
  auto* w = new G4LogicalVolume(new G4Box("w", kWorld, 1000 * mm, 1000 * mm), nist->FindOrBuildMaterial("G4_AIR"), "w");
  auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
  int at = 0;
  auto box = [&] {
    auto* a = new G4LogicalVolume(new G4Box("a", kHalf, kHalf, kHalf), water, "a");
    new G4PVPlacement(nullptr, G4ThreeVector(kApart * at, 0, 0), a, "a", w, false, at);
    ++at;
    return a;
  };
  auto put = [&](G4VSolid* s, G4LogicalVolume* in, G4RotationMatrix* turn, double x) {
    new G4PVPlacement(turn, G4ThreeVector(x, 0, 0), new G4LogicalVolume(s, bone, "s"), "s", in, false, 0);
  };
  for (G4VSolid* s : make()) { put(s, box(), nullptr, 0); }
  auto* turn = new G4RotationMatrix;
  turn->rotateZ(35 * deg);
  auto* pair = box();
  put(new G4Orb("ball", 40 * mm), pair, nullptr, kBallAt);
  put(new G4Box("sister", 20 * mm, 20 * mm, 30 * mm), pair, turn, kSisterAt);
  phantom(box());
  return top;
}
/// "many": two boxes of water with 32 daughters of bone each, of four kinds at uneven places and turned, and a lattice of small boxes 3 mm apart. Geant4 cuts
/// such a mother into slices and stops looking for a daughter at the length that the caller names (docs/RISK.md V1270). In world() a mother has one or two.
inline G4VPhysicalVolume* many() {
  auto* nist = G4NistManager::Instance();
  auto *water = nist->FindOrBuildMaterial("G4_WATER"), *bone = nist->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU");
  auto* w = new G4LogicalVolume(new G4Box("w", kWorld, 1000 * mm, 1000 * mm), nist->FindOrBuildMaterial("G4_AIR"), "w");
  auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
  for (int k = 0; k < 2; ++k) {
    auto* a = new G4LogicalVolume(new G4Box("a", kHalf, kHalf, kHalf), water, "a");
    new G4PVPlacement(nullptr, G4ThreeVector(kApart * k, 0, 0), a, "a", w, false, k);
    for (int i = 0; i < 32; ++i) {
      const int x = i % 4, y = i / 4 % 4, z = i / 16;
      G4VSolid* s = nullptr;
      G4RotationMatrix* turn = nullptr;
      G4ThreeVector at((x - 1.5) * 13, (y - 1.5) * 13, (z - 0.5) * 13);
      if (k == 1) {
        s = new G4Box("s", 5, 5, 5);
      } else {
        if (x == 0) { s = new G4Box("s", 8, 5, 12); }
        if (x == 1) { s = new G4Tubs("s", 0, 7, 12, 0, twopi); }
        if (x == 2) { s = new G4Orb("s", 9); }
        if (x == 3) { s = new G4SubtractionSolid("s", new G4Box("p", 9, 9, 6), new G4Tubs("h", 0, 4, 8, 0, twopi)); }
        turn = new G4RotationMatrix;
        turn->rotateX(0.7 * i);
        turn->rotateZ(1.3 * i);
        at = G4ThreeVector((x - 1.5) * 36 + 5 * ((i * 7) % 5 - 2) * 0.25, (y - 1.5) * 36 + 5 * ((i * 11) % 5 - 2) * 0.25, (z - 0.5) * 50 + 5 * ((i * 3) % 7 - 3) * 0.7);
      }
      new G4PVPlacement(turn, at, new G4LogicalVolume(s, bone, "s"), "s", a, false, i);
    }
  }
  return top;
}
}  // namespace step_solids
