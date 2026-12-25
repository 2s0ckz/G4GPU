// The reference of tests/test_geometry_api.cu: Geant4 11.1.1's own answers. g4_geometry <0..5>: the vectors, then a geometry each, then trapezoids.
#include "G4Box.hh"
#include "G4GeometryManager.hh"
#include "G4LogicalVolume.hh"
#include "G4MultiFunctionalDetector.hh"
#include "G4Material.hh"
#include "G4Navigator.hh"
#include "G4Orb.hh"
#include "G4PVParameterised.hh"
#include "G4PVPlacement.hh"
#include "G4PVReplica.hh"
#include "G4PhysicalConstants.hh"
#include "G4RotationMatrix.hh"
#include "G4SystemOfUnits.hh"
#include "G4ThreeVector.hh"
#include "G4Transform3D.hh"
#include "G4Trap.hh"
#include "G4Trd.hh"
#include "G4Tubs.hh"
#include "G4VExceptionHandler.hh"
#include "G4VPVParameterisation.hh"
#include "G4VVisManager.hh"
#include "G4VisAttributes.hh"
#include "geometry.inc"

int main(int argc, char** argv) {
  const int which = argc > 1 ? std::atoi(argv[1]) : 0;
  const auto print = [](const std::string& s) { std::printf("= %s\n", s.c_str()); };
  if (which == 0) { geometry_case::vectors(print, true); return 0; }
  if (which == 6) { geometry_case::looks(print); return 0; }
  if (which == 5) { geometry_case::traps(print); return 0; }
  std::vector<G4LogicalVolume*> looked_at;
  G4VPhysicalVolume* const world = geometry_case::build(which - 1, looked_at);
  geometry_case::masses(looked_at, print);
  G4GeometryManager::GetInstance()->CloseGeometry(true);
  G4Navigator nav;
  nav.SetWorldVolume(world);
  geometry_case::rays(which - 1, [&](G4ThreeVector p, G4ThreeVector d) {
    std::string s;
    double at = 0;
    G4VPhysicalVolume* pv = nav.LocateGlobalPointAndSetup(p, &d, false, false);
    std::string last;
    while (pv != nullptr) {
      const std::string now = pv->GetName() + "#" + std::to_string(pv->GetCopyNo());
      if (now != last) { geometry_case::step(s, pv->GetName(), pv->GetCopyNo(), at); last = now; }
      double safety = 0;
      const double l = nav.ComputeStep(p, d, kInfinity, safety);
      if (l == kInfinity) { break; }
      p += l * d; at += l;
      nav.SetGeometricallyLimitedStep();
      pv = nav.LocateGlobalPointAndSetup(p, &d, true, false);
    }
    return s;
  }, print);
  return 0;
}
