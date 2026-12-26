// Tracks that start exactly on the face of a solid, in every direction, through Geant4's navigator: in which volume does it say they are, and how long is their way in the solid?
// For tests/test_start_on_face.cu (docs/RISK.md V1271), against Geant4 11.1.1:
//
//   g4_starts <points a solid> <seed> > g4_starts.txt
//
// A line: number of the solid in solids.inc, 0 or 1 (moved), the point, the direction, 1 if it starts in the solid, its whole way in the solid in mm.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "G4Box.hh"
#include "G4Cons.hh"
#include "G4Ellipsoid.hh"
#include "G4EllipticalTube.hh"
#include "G4GeometryManager.hh"
#include "G4LogicalVolume.hh"
#include "G4Navigator.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4PVPlacement.hh"
#include "G4Para.hh"
#include "G4PhysicalConstants.hh"
#include "G4Polycone.hh"
#include "G4Polyhedra.hh"
#include "G4RandomDirection.hh"
#include "G4Sphere.hh"
#include "G4SubtractionSolid.hh"
#include "G4SystemOfUnits.hh"
#include "G4TessellatedSolid.hh"
#include "G4Torus.hh"
#include "G4Trd.hh"
#include "G4TriangularFacet.hh"
#include "G4Tubs.hh"
#include "G4UnionSolid.hh"
#include "Randomize.hh"
#include "solids.inc"

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 200;
  CLHEP::HepRandom::setTheSeed(argc > 2 ? std::atol(argv[2]) : 1);
  auto* const water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
  const std::vector<G4VSolid*> all = starts_solids();
  for (std::size_t k = 0; k < all.size(); ++k) {
    for (int moved = 0; moved < 2; ++moved) {
      G4GeometryManager::GetInstance()->OpenGeometry();
      const G4ThreeVector to = moved ? G4ThreeVector(313.7, -210, 470) : G4ThreeVector();
      auto* const wl = new G4LogicalVolume(new G4Box("w", 1000, 1000, 1000), water, "w");
      auto* const w = new G4PVPlacement(nullptr, G4ThreeVector(), wl, "w", nullptr, false, 0);
      auto* const s = new G4PVPlacement(nullptr, to, new G4LogicalVolume(all[k], water, "s"), "s", wl, false, 0);
      G4GeometryManager::GetInstance()->CloseGeometry(true);
      G4Navigator nav;
      nav.SetWorldVolume(w);
      nav.SetPushVerbosity(false);
      for (int i = 0; i < n; ++i) {
        G4ThreeVector p = all[k]->GetPointOnSurface() + to;
        const G4ThreeVector from = p, v = G4RandomDirection();
        // As G4SteppingManager::SetInitialStep: not from where the navigator was, and with the direction.
        nav.ResetStackAndState();
        const G4VPhysicalVolume* at = nav.LocateGlobalPointAndSetup(p, &v, false, false);
        const int first = at == s;
        double way = 0;
        for (int j = 0; j < 1000 && at != nullptr; ++j) {
          double safety = 0;
          const double step = nav.ComputeStep(p, v, kInfinity, safety);
          if (step == kInfinity) { break; }
          if (at == s) { way += step; }
          p += step * v;
          nav.SetGeometricallyLimitedStep();
          at = nav.LocateGlobalPointAndSetup(p, &v, true, true);
        }
        std::printf("%zu %d %.17g %.17g %.17g %.17g %.17g %.17g %d %.9g\n", k, moved, from.x(), from.y(), from.z(), v.x(), v.y(), v.z(), first, way);
      }
    }
  }
}
