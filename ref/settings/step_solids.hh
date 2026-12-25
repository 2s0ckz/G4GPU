// The solids of lepton_steps_solids.csv (P61, docs/RISK.md V1263), one list for Geant4 (lepton_steps.cc) and for the port (tests/test_lepton_steps.cu): the G4
// classes are the running Geant4's in the one and src/g4's in the other. Each stands in the middle of a box of water of 240 mm, the boxes 400 mm apart in air.
//
// Whoever includes this file includes the G4 classes before it: their headers have other places here and there.
// Every other recording has boxes only. So nobody saw that a solid without a safety of its own had none, and that its electrons lost their sideways displacement.
#pragma once
#include <vector>

namespace step_solids {
constexpr double kApart = 400 * mm, kHalf = 120 * mm;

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
}  // namespace step_solids
