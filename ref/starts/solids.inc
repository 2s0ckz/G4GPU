// The solids of g4_starts.cc and of tests/test_start_on_face.cu: one list, of Geant4's classes there and of the port's here.
inline std::vector<G4VSolid*> starts_solids() {
  const G4double z[] = {-40, 0, 40}, r0[] = {0, 0, 0}, r1[] = {60, 40, 60}, h0[] = {10, 20, 10};
  auto* turn = new G4RotationMatrix; turn->rotateZ(0.5); turn->rotateX(0.2);
  auto* plate = new G4Box("p", 60, 60, 30); auto* rod = new G4Tubs("r", 0, 15, 60, 0, twopi);
  auto* f = new G4TessellatedSolid("mesh, octahedron"); const G4ThreeVector px(60, 0, 0), py(0, 60, 0), pz(0, 0, 60);
  for (int k = 0; k < 8; ++k) { const G4ThreeVector a = (k & 1) ? -px : px, b = (k & 2) ? -py : py, c = (k & 4) ? -pz : pz; const bool t = ((k & 1) + ((k >> 1) & 1) + ((k >> 2) & 1)) % 2 == 1; f->AddFacet(t ? new G4TriangularFacet(a, c, b, ABSOLUTE) : new G4TriangularFacet(a, b, c, ABSOLUTE)); }
  f->SetSolidClosed(true);
  return {new G4Box("box", 50, 40, 30), new G4Trd("trd of B1", 60, 60, 50, 80, 30), new G4Trd("trd, flat faces", 60, 10, 60, 20, 20), new G4Cons("cone of B1", 0, 20, 0, 40, 30, 0, twopi),
          new G4Cons("cone, flat side", 0, 60, 0, 10, 20, 0, twopi), new G4Cons("hollow cone, 270 deg", 15, 60, 5, 40, 40, 0, 1.5 * pi), new G4Tubs("tube", 0, 60, 30, 0, twopi), new G4Tubs("hollow tube, 270 deg", 20, 60, 40, 0, 1.5 * pi),
          new G4Orb("orb", 55), new G4Sphere("shell", 20, 60, 0, twopi, 0, pi), new G4Sphere("cut sphere", 0, 60, 0, 1.5 * pi, 0, 0.75 * pi), new G4Torus("torus", 0, 20, 40, 0, twopi),
          new G4Polycone("polycone", 0, twopi, 3, z, r0, r1), new G4Polycone("hollow polycone", 0, twopi, 3, z, h0, r1), new G4Polyhedra("polyhedra", 0, twopi, 6, 3, z, r0, r1), new G4Para("para", 50, 50, 40, 0.17, 0.17, 0.35),
          new G4Ellipsoid("ellipsoid", 60, 40, 50, -50, 50), new G4EllipticalTube("elliptical tube", 60, 40, 40), new G4SubtractionSolid("plate with a hole", plate, rod, turn, G4ThreeVector(-10, 0, 0)), new G4UnionSolid("plate and rod", plate, rod, turn, G4ThreeVector(-10, 0, 0)), f};
}
