// What Geant4's program and the test write in the same words: the detector of the confined source, and the calls of the distributions.
namespace primaries {
inline G4VPhysicalVolume* world() {
  auto* air = new G4Material("Thin", 7., 14.01 * g / mole, 1e-3 * g / cm3);
  auto* wl = new G4LogicalVolume(new G4Box("World", 1 * m, 1 * m, 1 * m), air, "World");
  auto* wp = new G4PVPlacement(nullptr, G4ThreeVector(), wl, "World", nullptr, false, 0);
  auto* turn = new G4RotationMatrix;
  turn->rotateY(20 * deg);
  auto* box = new G4LogicalVolume(new G4Box("Box", 6 * cm, 4 * cm, 5 * cm), air, "BoxLV");
  new G4PVPlacement(turn, G4ThreeVector(1 * cm, 0, 4 * cm), box, "Box", wl, false, 0);
  auto* hole = new G4LogicalVolume(new G4Box("Hole", 2 * cm, 2 * cm, 2 * cm), air, "HoleLV");
  new G4PVPlacement(nullptr, G4ThreeVector(0, 1 * cm, 0), hole, "Hole", box, false, 0);
  return wp;
}
inline std::vector<double> draw(int kind) {
  using V = std::vector<double>;
  const auto way = [](V& v, const G4ThreeVector& d) { v.push_back(d.x()); v.push_back(d.y()); v.push_back(d.z()); };
  switch (kind) {
    case 0: return many([](V& v) { v.push_back(G4RandGauss::shoot()); });
    case 1: return many([](V& v) { v.push_back(G4RandGauss::shoot(5., 2.)); });
    case 2: return many([](V& v) { v.push_back(CLHEP::RandGauss::shoot()); });
    case 3: return many([](V& v) { v.push_back(CLHEP::RandGauss::shoot(5., 2.)); });
    case 4: return many([](V& v) { v.push_back(G4RandFlat::shoot(3.)); });
    case 5: return many([](V& v) { v.push_back(CLHEP::RandFlat::shoot(3., 7.)); });
    case 6: return many([](V& v) { v.push_back(static_cast<double>(CLHEP::RandFlat::shootInt(10L))); });
    case 7: return many([](V& v) { v.push_back(static_cast<double>(CLHEP::RandFlat::shootInt(10L, 20L))); });
    case 8: return many([](V& v) { v.push_back(G4UniformRand()); });
    case 9: return many([](V& v) { v.push_back(G4RandExponential::shoot()); });
    case 10: return many([](V& v) { v.push_back(CLHEP::RandExponential::shoot(7.)); });
    case 11: return many([way](V& v) { way(v, G4RandomDirection()); });
    default: return many([way](V& v) { way(v, G4RandomDirection(0.8)); });
  }
}
}  // namespace primaries
