// The reference of tests/test_safety.cu: DistanceToIn(p) and DistanceToOut(p) of Geant4 11.1.1's own solids, and G4Navigator::ComputeSafety.
//   g4_safety solids <solids of a kind> <points of a solid> <seed> [kind]
//   g4_safety show <kind> <number> <seed>                                     the solid's own description
//   g4_safety world <0..2> <points> <seed> [plain]     `plain`: mothers without voxels, G4NormalNavigation in place of G4VoxelSafety
// ref/safety/g4_safety.txt is `solids 6 20 1`, then `world w 250 1 plain` for the three geometries. A line of a solid: its state (0 outside, 1 surface, 2 inside), the point,
// the way in (-1 if the point is inside), the way out (-1 if it is outside).
#include "G4Box.hh"
#include "G4Cons.hh"
#include "G4Ellipsoid.hh"
#include "G4EllipticalCone.hh"
#include "G4EllipticalTube.hh"
#include "G4GeometryManager.hh"
#include "G4Hype.hh"
#include "G4IntersectionSolid.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4Navigator.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4PVParameterised.hh"
#include "G4PVPlacement.hh"
#include "G4PVReplica.hh"
#include "G4Para.hh"
#include "G4Paraboloid.hh"
#include "G4PhantomParameterisation.hh"
#include "G4Polycone.hh"
#include "G4Polyhedra.hh"
#include "G4QuadrangularFacet.hh"
#include "G4RotationMatrix.hh"
#include "G4Sphere.hh"
#include "G4SubtractionSolid.hh"
#include "G4SystemOfUnits.hh"
#include "G4TessellatedSolid.hh"
#include "G4Tet.hh"
#include "G4Torus.hh"
#include "G4Trap.hh"
#include "G4Trd.hh"
#include "G4TriangularFacet.hh"
#include "G4Tubs.hh"
#include "G4UnionSolid.hh"
#include "G4VExceptionHandler.hh"
#include "G4coutDestination.hh"
#include "G4strstreambuf.hh"
#include "Randomize.hh"
#include "safety.inc"

namespace {
using safety_case::Dice;

/// No words of Geant4's between the lines, such as those on a composed solid without any surface.
struct Nowhere : G4coutDestination { G4int ReceiveG4cout(const G4String&) override { return 0; } };
/// Nothing is left of the boolean in hand: Geant4 looks for a point on its surface in 100,000 tries, warns, and would do so again.
bool g_no_surface = false;
struct Quiet : G4VExceptionHandler {
  G4bool Notify(const char* where, const char* code, G4ExceptionSeverity how, const char* text) override {
    if (how == JustWarning) { g_no_surface = g_no_surface || std::string(where).find("GetPointOnSurface") != std::string::npos; return false; }
    std::fprintf(stderr, "%s %s: %s\n", where, code, text);
    return true;
  }
};

/// Everywhere around the solid and in it, on its faces and from 1e-12 mm to 10 mm off them, near its rims, on its axis and its middle planes.
G4ThreeVector a_point(const G4VSolid* s, const G4ThreeVector& lo, const G4ThreeVector& hi, Dice& d) {
  const G4ThreeVector mid = 0.5 * (lo + hi), half = 0.5 * (hi - lo);
  const auto box = [&](double k) { return mid + k * G4ThreeVector(half.x() * d.in(-1, 1), half.y() * d.in(-1, 1), half.z() * d.in(-1, 1)); };
  const double what = d.u();
  if (what < 0.25) { return box(1.5); }
  if (what < 0.45) { return box(1); }
  if (what < 0.5) { return box(10); }
  G4ThreeVector p = box(1);
  if (what < 0.6) {
    const int on = d.upto(5);
    if (on == 0) { p.setX(0); p.setY(0); } else if (on == 1) { p.setX(0); } else if (on == 2) { p.setY(0); } else if (on == 3) { p.setZ(0); } else { p.set(0, 0, 0); }
    return p;
  }
  if (g_no_surface) { return p; }
  p = s->GetPointOnSurface();
  if (what > 0.85) { p.setZ(d.one_in(2) ? lo.z() : hi.z()); }  // about its rims at both ends
  const double far = std::pow(10., d.in(-12, 1)), c = d.in(-1, 1), f = d.in(0, 7), r = std::sqrt(1 - c * c);
  return p + far * G4ThreeVector(r * std::cos(f), r * std::sin(f), c);
}

int solids(int many, int points, int seed, int only) {
  for (int kind = 0; kind < safety_case::kNumKinds; ++kind) {
    if (only >= 0 && kind != only) { continue; }
    for (int k = 0; k < many; ++k) {
      Dice d = safety_case::dice_of(kind, k, seed);
      const G4VSolid* const s = safety_case::solid(kind, d);
      G4ThreeVector lo, hi;
      s->BoundingLimits(lo, hi);
      std::printf("S %d %d\n", kind, k);
      G4Random::setTheSeed(1000 * kind + k + 1);
      g_no_surface = false;
      for (int i = 0; i < points; ++i) {
        const G4ThreeVector p = a_point(s, lo, hi, d);
        const EInside in = s->Inside(p);
        const double way_in = in == kInside ? -1 : s->DistanceToIn(p), way_out = in == kOutside ? -1 : s->DistanceToOut(p);
        std::printf("%d %.17g %.17g %.17g %.17g %.17g\n", in == kOutside ? 0 : in == kSurface ? 1 : 2, p.x(), p.y(), p.z(), way_in, way_out);
      }
    }
  }
  return 0;
}

int world(int which, int points, int seed, bool plain) {
  G4VPhysicalVolume* const top = safety_case::world(which, [](G4LogicalVolume* in) {
    using namespace safety_case;
    auto* const m = in->GetMaterial();
    auto* const box = log(new G4Box("phantom", kNx * kHx, kNy * kHy, kNz * kHz), "phantom", m);
    new G4PVPlacement(nullptr, G4ThreeVector(20, 0, 0), box, "phantom", in, false, 0);
    auto* const cell = log(new G4Box("cell", kHx, kHy, kHz), "cell", m);
    auto* const p = new G4PhantomParameterisation;
    p->SetVoxelDimensions(kHx, kHy, kHz);
    p->SetNoVoxels(kNx, kNy, kNz);
    static std::vector<G4Material*> materials{m};
    static std::vector<std::size_t> index(static_cast<std::size_t>(kNx) * kNy * kNz, 0);
    p->SetMaterials(materials);
    p->SetMaterialIndices(index.data());
    p->BuildContainerSolid(box->GetSolid());
    auto* const cells = new G4PVParameterised("cell", cell, box, kUndefined, kNx * kNy * kNz, p);
    cells->SetRegularStructureId(1);
  });
  G4GeometryManager::GetInstance()->CloseGeometry(!plain);
  G4Navigator nav;
  nav.SetWorldVolume(top);
  Dice d{static_cast<unsigned long long>(seed) * 77 + which};
  std::printf("W %d\n", which);
  for (int i = 0; i < points; ++i) {
    const G4ThreeVector p(d.in(-200, 200), d.in(-200, 200), d.in(-200, 200) * (which == 0 ? 1 : 0.35));
    const G4VPhysicalVolume* const pv = nav.LocateGlobalPointAndSetup(p, nullptr, false);
    const std::string name = pv->GetName() + "#" + std::to_string(pv->GetCopyNo());
    std::printf("%s %.17g %.17g %.17g %.17g\n", name.c_str(), p.x(), p.y(), p.z(), nav.ComputeSafety(p));
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  const auto number = [&](int i, int otherwise) { return argc > i ? std::atoi(argv[i]) : otherwise; };
  const std::string what = argc > 1 ? argv[1] : "";
  Quiet quiet;
  Nowhere nowhere;
  G4coutbuf.SetDestination(&nowhere);
  if (what == "solids") { return solids(number(2, 6), number(3, 20), number(4, 1), number(5, -1)); }
  if (what == "show") {
    Dice d = safety_case::dice_of(number(2, 0), number(3, 0), number(4, 1));
    std::cout << *safety_case::solid(number(2, 0), d) << std::endl;
    return 0;
  }
  if (what == "world") { return world(number(2, 0), number(3, 250), number(4, 1), argc > 5); }
  return 2;
}
