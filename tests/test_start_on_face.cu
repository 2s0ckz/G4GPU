// A source on a wall: tracks that begin exactly on the face of a solid, in every direction, against Geant4 11.1.1's navigator. Host only.
//
// ref/starts/g4_starts.cc writes the points, the directions, the volume that Geant4 says each begins in, and its whole way in the solid. Until V1271 up to a third of such tracks began on the
// wrong side of the face: the hole of a tube was crossed as if it were its wall (docs/RISK.md).
//
//   test_start_on_face        the file
//   test_start_on_face -      the reference's lines from the standard input:  g4_starts 20000 7 | test_start_on_face -
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "g4/G4Box.hh"
#include "g4/G4Cons.hh"
#include "g4/G4Ellipsoid.hh"
#include "g4/G4EllipticalTube.hh"
#include "g4/G4Flatten.hh"
#include "g4/G4LogicalVolume.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4Orb.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4Para.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4Polycone.hh"
#include "g4/G4Polyhedra.hh"
#include "g4/G4RotationMatrix.hh"
#include "g4/G4Solids.hh"
#include "g4/G4Sphere.hh"
#include "g4/G4SubtractionSolid.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/G4Torus.hh"
#include "g4/G4Trd.hh"
#include "g4/G4Tubs.hh"
#include "g4/G4UnionSolid.hh"
#include "geometry/navigator.cuh"
#include "../ref/starts/solids.inc"

using namespace g4gpu;

int main(int argc, char** argv) {
  const bool piped = argc > 1 && std::strcmp(argv[1], "-") == 0;
  FILE* const f = piped ? stdin : std::fopen("ref/starts/g4_starts.txt", "r");
  if (f == nullptr) { std::printf("cannot read ref/starts/g4_starts.txt\ntest_start_on_face: FAILED\n"); return 1; }
  const std::vector<G4VSolid*> all = starts_solids();
  g4::FlatScene scene;
  geom::Geometry<double> g{};
  int k = -1, moved = 0, now = -1, where = 0, own = 0, failed = 0;
  long n = 0, total = 0, by_point = 0, other = 0;  // by_point: Geant4's volume is not the one of the point alone
  double mean = 0, theirs = 0, worst = 0;
  const auto end = [&] {
    if (now < 0) { return; }
    // One of 20,000 may differ: Geant4's own rounding at an edge, and a way nearly along a face, which stays in the band of the port's 1e-9 mm or of Geant4's.
    const bool ok = other <= n / 20000 && n >= 100;
    failed += ok ? 0 : 1;
    std::printf("%s %-22s%s %7ld starts, %6ld of them not where the point alone says; %ld with another way in the solid (up to %.3g mm); mean way %.4f, Geant4 %.4f mm\n",
                ok ? "ok  " : "FAIL", all[static_cast<std::size_t>(now)]->GetName().c_str(), where ? " moved" : "      ", n, by_point, other, worst, mean / n, theirs / n);
    total += n;
  };
  char line[600];
  while (std::fgets(line, sizeof line, f) != nullptr) {
    double x, y, z, u, v, w, way;
    int first;
    if (std::sscanf(line, "%d %d %lf %lf %lf %lf %lf %lf %d %lf", &k, &moved, &x, &y, &z, &u, &v, &w, &first, &way) != 10) { continue; }  // Geant4's banner
    if (k != now || moved != where) {
      end();
      now = k; where = moved; n = by_point = other = 0; mean = theirs = worst = 0;
      G4VPhysicalVolume::Registry().clear();
      G4LogicalVolume::Registry().clear();
      auto* const water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
      auto* const wl = new G4LogicalVolume(new G4Box("w", 1000, 1000, 1000), water, "w");
      new G4PVPlacement(nullptr, G4ThreeVector(), wl, "w", nullptr, false, 0);
      new G4PVPlacement(nullptr, moved ? G4ThreeVector(313.7, -210, 470) : G4ThreeVector(), new G4LogicalVolume(all[static_cast<std::size_t>(k)], water, "s"), "s", wl, false, 0);
      scene = g4::flatten();
      g.volumes = scene.volumes.data(); g.n_volumes = static_cast<int>(scene.volumes.size()); g.world = scene.world; g.store = scene.pool.store(); g.voxels = scene.pool.voxel_store();
      own = 1 - g.world;
    }
    ++n;
    Vec3<double> p{x, y, z};
    const Vec3<double> d{u, v, w};
    const int alone = geom::locate(g, p);
    int at = geom::start_volume(g, p, d);
    by_point += (alone == own) != (first == 1);
    double mine = 0;
    for (int i = 0; i < 1000 && at >= 0; ++i) {
      int next = 0;
      const double t = geom::step_to_boundary(g, at, p, d, next) + geom::kPushDistance<double>();
      if (at == own) { mine += t; }
      p = p + t * d;
      at = geom::resolve_after_step(g, next, p);
    }
    mean += std::fmin(mine, 1e4);
    theirs += way;
    if (!(std::fabs(mine - way) < 1e-3)) {
      ++other;
      worst = std::fmax(worst, std::fabs(mine - way));
      if (piped && other < 4) { std::printf("  %.17g %.17g %.17g along %.17g %.17g %.17g: %s %.6g mm, Geant4 %s %.6g mm\n", x, y, z, u, v, w, alone == own ? "on" : "off", mine, first ? "in" : "out", way); }
    }
  }
  end();
  if (total < 4000 || now + 1 != static_cast<int>(all.size())) { std::printf("FAIL: %ld starts read\n", total); ++failed; }
  std::printf("test_start_on_face: %s\n", failed == 0 ? "OK" : "FAILED");
  return failed == 0 ? 0 : 1;
}
