// The reference of tests/test_slices.cu: Geant4 11.1.1's smart voxels of the scenes in slices.inc, and G4Navigator::ComputeSafety in them.
//   g4_slices <scenes of a kind> <points of a scene> <seed> [<kind>]       ref/safety/g4_slices.txt is `40 12 1`
//   g4_slices show <kind> <number> <seed>                         the slices of one scene
// C kind number: a scene; its slices as one number, headers, nodes, daughters held. Then its points in the world itself: x y z, the length that the
// caller has a use for, the safety.
#include <cfloat>
#include <cstring>
#include "G4Box.hh"
#include "G4Cons.hh"
#include "G4Ellipsoid.hh"
#include "G4EllipticalCone.hh"
#include "G4EllipticalTube.hh"
#include "G4GeometryManager.hh"
#include "G4Hype.hh"
#include "G4IntersectionSolid.hh"
#include "G4LogicalVolume.hh"
#include "G4LogicalVolumeStore.hh"
#include "G4Material.hh"
#include "G4Navigator.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4PVParameterised.hh"
#include "G4PVPlacement.hh"
#include "G4PhysicalVolumeStore.hh"
#include "G4Para.hh"
#include "G4Paraboloid.hh"
#include "G4Polycone.hh"
#include "G4Polyhedra.hh"
#include "G4QuadrangularFacet.hh"
#include "G4SmartVoxelHeader.hh"
#include "G4SmartVoxelNode.hh"
#include "G4SmartVoxelProxy.hh"
#include "G4SolidStore.hh"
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
#include "slices.inc"

namespace {
struct Nowhere : G4coutDestination { G4int ReceiveG4cout(const G4String&) override { return 0; } };
struct Quiet : G4VExceptionHandler {
  G4bool Notify(const char* where, const char* code, G4ExceptionSeverity how, const char* text) override {
    // A daughter outside the mother ends a run; here the slices are cut with it all the same.
    if (how == JustWarning || std::string(where).find("BuildNodes") != std::string::npos) { return false; }
    std::fprintf(stderr, "%s %s: %s\n", where, code, text);
    return true;
  }
};

void walk(slice_case::Print& p, const G4SmartVoxelHeader& h, int depth) {
  p.header(depth, h.GetAxis(), h.GetMinExtent(), h.GetMaxExtent(), static_cast<int>(h.GetNoSlices()), h.GetMinEquivalentSliceNo(), h.GetMaxEquivalentSliceNo());
  const G4SmartVoxelProxy* last = nullptr;
  for (std::size_t k = 0; k < h.GetNoSlices(); ++k) {
    const G4SmartVoxelProxy* const s = h.GetSlice(k);
    if (s == last) { continue; }
    last = s;
    if (s->IsHeader()) { walk(p, *s->GetHeader(), depth + 1); continue; }
    std::vector<int> nos;
    for (std::size_t i = 0; i < s->GetNode()->GetNoContained(); ++i) { nos.push_back(s->GetNode()->GetVolume(static_cast<G4int>(i))); }
    p.node(depth, nos, s->GetNode()->GetMinEquivalentSliceNo(), s->GetNode()->GetMaxEquivalentSliceNo());
  }
}

void one(int kind, int number, int seed, int points, bool show) {
  const slice_case::Scene s = slice_case::scene(kind, number, seed);
  if (show) { std::cout << *s.top->GetLogicalVolume()->GetSolid() << std::endl; }
  G4GeometryManager::GetInstance()->CloseGeometry(true);
  slice_case::Print p;
  p.show = show;
  const G4SmartVoxelHeader* const h = s.top->GetLogicalVolume()->GetVoxelHeader();
  if (h != nullptr) { walk(p, *h, 0); }
  std::printf("C %d %d %016llx %d %d %d\n", kind, number, p.h, p.headers, p.nodes, p.held);
  if (!show && h != nullptr) {
    G4Navigator nav;
    nav.SetWorldVolume(s.top);
    G4ThreeVector lo, hi;
    s.top->GetLogicalVolume()->GetSolid()->BoundingLimits(lo, hi);
    slice_case::Dice d{static_cast<unsigned long long>(seed) * 77 + static_cast<unsigned long long>(1000 * kind + number)};
    for (int i = 0, k = 0; i < points && k < 40 * points; ++k) {
      const G4ThreeVector x(d.in(lo.x(), hi.x()), d.in(lo.y(), hi.y()), d.in(lo.z(), hi.z()));
      const double most = d.one_in(3) ? 1e30 : std::pow(10., d.in(-1, 2.3));
      if (nav.LocateGlobalPointAndSetup(x, nullptr, false) != s.top) { continue; }
      std::printf("%.17g %.17g %.17g %.17g %.17g\n", x.x(), x.y(), x.z(), most, nav.ComputeSafety(x, most));
      ++i;
    }
  }
  G4GeometryManager::GetInstance()->OpenGeometry();
  // CloseGeometry cuts every volume there is: without this the time goes with the square of the number of scenes.
  G4PhysicalVolumeStore::Clean();
  G4LogicalVolumeStore::Clean();
  G4SolidStore::Clean();
}
}  // namespace

int main(int argc, char** argv) {
  Quiet quiet;
  Nowhere nowhere;
  G4coutbuf.SetDestination(&nowhere);
  if (argc > 4 && std::string(argv[1]) == "show") { one(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), 0, true); return 0; }
  const int many = argc > 1 ? std::atoi(argv[1]) : 40, points = argc > 2 ? std::atoi(argv[2]) : 12, seed = argc > 3 ? std::atoi(argv[3]) : 1;
  std::printf("SEED %d\n", seed);
  for (int kind = 0; kind < slice_case::kNumKinds; ++kind) { if (argc > 4 && kind != std::atoi(argv[4])) { continue; } for (int k = 0; k < many; ++k) { one(kind, k, seed, points, false); } }
  return 0;
}
