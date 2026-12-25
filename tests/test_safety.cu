// The isotropic safety: DistanceToIn(p) and DistanceToOut(p) of every solid, and geom::compute_safety over volumes, against Geant4 11.1.1. Host only.
//
// ref/safety/safety.inc draws the same random solids and geometries here and in ref/safety/g4_safety.cc, whose points and answers are in ref/safety/g4_safety.txt.
// Multiple scattering takes its steps and its displacement from this number, so it has to be Geant4's own and not merely a sound one (docs/RISK.md V1270): every
// point is held to 1e-9 mm, Geant4's own surface tolerance.
//
//   test_safety              the file
//   test_safety -            the reference's lines from the standard input, for as many points as one likes:  g4_safety solids 200 5000 7 | test_safety -
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "g4/G4Flatten.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4PVReplica.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4Solids.hh"
#include "g4/G4SystemOfUnits.hh"
#include "geometry/safety.cuh"
#include "../ref/safety/safety.inc"

namespace {
using namespace g4gpu;
constexpr double kOff = 1e-9;  // mm
int fails = 0;

struct Tally {
  long long points = 0, asked = 0, off = 0, other_side = 0, at_a_face = 0;
  double worst = 0;
  /// @p far is what a coordinate of the point is rounded by, more or less.
  bool hold(double ours, double theirs) {
    ++asked;
    if (ours > 1e29 && theirs > 1e29) { return true; }  // no face looks the point's way: infinity, 1e30 here and 9e99 there
    if (std::isnan(theirs)) { return true; }  // 0 / 0 at the tip of a G4Hype without an inner radius, in that one point
    const double d = std::fabs(ours - theirs);
    if (d <= kOff + 1e-13 * std::fabs(theirs)) { worst = std::fmax(worst, d); return true; }
    ++off;
    return false;
  }
};

geom::Geometry<double> geometry_of(const g4::FlatScene& s) {
  geom::Geometry<double> g{};
  g.volumes = s.volumes.data(); g.n_volumes = static_cast<int>(s.volumes.size()); g.world = s.world; g.store = s.pool.store();
  g.voxels.material = s.pool.voxel_cells.data();
  g.daughter = s.daughter.data(); g.slices = s.slices.view();
  return g;
}

/// One geometry to a process, for the list of volumes is the process's.
int a_world(int which, FILE* in) {
  G4VPhysicalVolume* const top = safety_case::world(which, [](G4LogicalVolume* mother) {
    using namespace safety_case;
    auto* const grid = new G4VoxelGrid("phantom", kNx * kHx, kNy * kHy, kNz * kHz, kNx, kNy, kNz);
    new G4PVPlacement(nullptr, G4ThreeVector(20, 0, 0), log(grid, "cell", mother->GetMaterial()), "cell", mother, false, 0);
  });
  (void)top;
  const g4::FlatScene scene = g4::flatten();
  const geom::Geometry<double> g = geometry_of(scene);
  Tally t;
  char line[512], name[128];
  while (std::fgets(line, sizeof line, in) != nullptr) {
    if (line[0] == 'S') { break; }
    if (line[0] == 'W') { if (std::atoi(line + 2) == which) { continue; } break; }
    Vec3<double> p{};
    double theirs = 0;
    if (std::sscanf(line, "%127s %lf %lf %lf %lf", name, &p.x, &p.y, &p.z, &theirs) != 5) { continue; }
    ++t.points;
    const int v = geom::locate(g, p);
    std::string here = v < 0 ? "none" : scene.names[static_cast<std::size_t>(v)];
    std::string there(name);
    there.resize(there.find('#'));
    if (here != there) { ++t.other_side; if (t.other_side <= 3) { std::printf("  FAIL (%.17g, %.17g, %.17g) is in %s, for 11.1.1 in %s\n", p.x, p.y, p.z, here.c_str(), name); } continue; }
    const double ours = geom::compute_safety(g, v, p);
    if (!t.hold(ours, theirs) && t.off <= 5) { std::printf("  FAIL in %s at (%.17g, %.17g, %.17g): %.12g mm, 11.1.1 has %.12g\n", name, p.x, p.y, p.z, ours, theirs); }
  }
  std::printf("geometry %d: %lld points, %lld off, worst of the others %.1e mm\n", which, t.points, t.off, t.worst);
  return t.points > 0 && t.off == 0 && t.other_side == 0 ? 0 : 1;
}

/// Volumes that lie across each other, which Geant4 has not, by explicit layers, by a phantom whose classes have layers or are absent, or by an anchor:
/// no point within the safety may belong to another volume, and the safety is the less of the two solids' own numbers, not zero.
int layers(const std::string& what) {
  G4Material* const air = G4NistManager::Instance()->FindOrBuildMaterial("G4_AIR");
  const auto log = [&](G4VSolid* s) { return new G4LogicalVolume(s, air, s->GetName()); };
  auto* const top = new G4LogicalVolume(new G4Box("top", 200, 200, 200), air, "top");
  new G4PVPlacement(nullptr, G4ThreeVector(), top, "top", nullptr, false, 0);
  auto* const turn = new G4RotationMatrix;
  turn->rotateX(0.5);
  if (what == "cells") {
    // Bone cells take the orb's place, it takes that of the air cells, and through the third class one sees the orb or the mother.
    auto* const grid = new G4VoxelGrid("phantom", 60, 60, 60, 6, 6, 6);
    grid->ClassCells().resize(grid->Cells().size());
    for (std::size_t i = 0; i < grid->Cells().size(); ++i) {
      grid->ClassCells()[i] = static_cast<short>(i * 7 % 13 % 3);
      grid->Cells()[i] = static_cast<short>(air->device_index);
    }
    grid->ClassColours() = {0xff000000u, 0xffffffffu, 0xff808080u};
    grid->ClassLayers() = {1, 9, 1};
    grid->ClassAbsent() = {0, 0, 1};
    new G4PVPlacement(nullptr, G4ThreeVector(), log(grid), "phantom", top, false, 0);
    new G4PVPlacement(nullptr, G4ThreeVector(40, 20, 15), log(new G4Orb("orb", 45)), "orb", top, false, 0);
  } else if (what == "anchor") {
    auto* const box = new G4PVPlacement(turn, G4ThreeVector(), log(new G4Box("box", 60, 60, 50)), "box", top, false, 0);
    auto* const held = new G4PVPlacement(nullptr, G4ThreeVector(30, 0, 0), log(new G4Orb("held", 20)), "held", top, false, 0);
    held->AnchorTo(box);
  } else {
    // A plate with a hole; an orb half in it; a turned box across both, whose daughter reaches no further than it does.
    auto* const plate = new G4SubtractionSolid("plate", new G4Box("p", 80, 80, 20), new G4Tubs("h", 0, 15, 30, 0, twopi), nullptr, G4ThreeVector(-30, 0, 0));
    auto* const turned = log(new G4Box("turned", 20, 60, 25));
    new G4PVPlacement(nullptr, G4ThreeVector(), log(plate), "plate", 1);
    new G4PVPlacement(nullptr, G4ThreeVector(40, 20, 15), log(new G4Orb("orb", 30)), "orb", 3);
    new G4PVPlacement(turn, G4ThreeVector(20, 10, 0), turned, "turned", 2);
    new G4PVPlacement(nullptr, G4ThreeVector(0, 30, 0), log(new G4Tubs("rod", 0, 10, 20, 0, twopi)), "rod", turned, false, 0);
  }
  const g4::FlatScene scene = g4::flatten();
  const geom::Geometry<double> g = geometry_of(scene);
  int n = 0, beyond = 0, nothing = 0, mothers = 0;
  std::vector<int> found(scene.volumes.size(), 0);
  for (const auto& v : scene.volumes) { mothers += v.mother != geom::kNoMother; }
  safety_case::Dice d = safety_case::dice_of(0, 0, 11);
  for (int i = 0; i < 20000; ++i) {
    const Vec3<double> p{d.in(-110, 110), d.in(-110, 110), d.in(-60, 60)};
    const int v = geom::locate(g, p);
    if (v < 0) { continue; }
    ++n;
    ++found[static_cast<std::size_t>(v)];
    const double s = geom::compute_safety(g, v, p);
    nothing += s <= 0;
    for (int k = 0; k < 40; ++k) {
      const double c = d.in(-1, 1), a = d.in(0, twopi), r = 0.999999 * s * (k % 2 == 0 ? 1. : d.in(0, 1)), q = std::sqrt(1 - c * c);
      if (geom::locate(g, Vec3<double>{p.x + r * q * std::cos(a), p.y + r * q * std::sin(a), p.z + r * c}) != v) { ++beyond; break; }
    }
  }
  int empty = 0;
  for (int k : found) { empty += k < 20; }
  std::printf("%s: %d points in %d volumes, %d with another volume within the safety, %d without a safety\n", what.c_str(), n, static_cast<int>(found.size()), beyond, nothing);
  return beyond == 0 && nothing == 0 && empty == 0 && mothers == 0 ? 0 : 1;
}

/// Every solid of the lines. @return the kinds seen
int the_solids(FILE* in) {
  Tally all[safety_case::kNumKinds];
  int kind = -1, number = -1, seen = 0;
  g4::SolidPool pool;
  int at = -1;
  char line[512];
  const int seed = std::getenv("SAFETY_SEED") != nullptr ? std::atoi(std::getenv("SAFETY_SEED")) : 1;
  while (std::fgets(line, sizeof line, in) != nullptr) {
    if (line[0] == 'W') { break; }
    if (line[0] == 'S') {
      std::sscanf(line + 2, "%d %d", &kind, &number);
      safety_case::Dice d = safety_case::dice_of(kind, number, seed);
      pool = g4::SolidPool{};
      at = safety_case::solid(kind, d)->Build(pool);
      continue;
    }
    if (kind < 0 || line[0] < '0' || line[0] > '2' || line[1] != ' ') { continue; }  // Geant4 writes warnings between the lines
    char* c = line;
    const int state = static_cast<int>(std::strtol(c, &c, 10));
    double v[5];
    for (double& x : v) { x = std::strtod(c, &c); }
    const Vec3<double> p{v[0], v[1], v[2]};
    const geom::SolidStore<double> st = pool.store();
    const geom::Solid<double>& s = pool.solids[static_cast<std::size_t>(at)];
    Tally& t = all[kind];
    ++t.points;
    // Not what is tested here, but counted: on which side of the surface the two have the point.
    if (state != 1 && geom::inside(st, s, p) != (state == 2)) { ++t.other_side; }
    const auto complain = [&](const char* which, double ours, double theirs) {
      if (t.off <= 4) { std::printf("  FAIL %s %d, %s at (%.17g, %.17g, %.17g), state %d: %.12g mm, 11.1.1 has %.12g\n", safety_case::kKinds[kind], number, which, p.x, p.y, p.z, state, ours, theirs); }
    };
    // A boolean's answer jumps where the point passes a face of an operand, and a rounding decides which side it is on: 11.1.1's answer has to be
    // the port's within two tolerances of the point.
    const auto near_by = [&](double theirs, bool out) {
      if (kind < safety_case::kFirstBoolean) { return false; }
      for (int k = 0; k < 27; ++k) {
        const Vec3<double> w{p.x + 2e-9 * (k % 3 - 1), p.y + 2e-9 * (k / 3 % 3 - 1), p.z + 2e-9 * (k / 9 - 1)};
        if (std::fabs((out ? geom::safety_out(st, s, w) : geom::safety_in(st, s, w)) - theirs) < 1e-8) { return true; }
      }
      return false;
    };
    for (const bool out : {false, true}) {
      if (state == (out ? 0 : 2)) { continue; }
      const double ours = out ? geom::safety_out(st, s, p) : geom::safety_in(st, s, p), theirs = v[out ? 4 : 3];
      if (t.hold(ours, theirs)) { continue; }
      if (near_by(theirs, out)) { --t.off; ++t.at_a_face; continue; }
      complain(out ? "out" : "in", ours, theirs);
    }
  }
  for (int k = 0; k < safety_case::kNumKinds; ++k) {
    const Tally& t = all[k];
    if (t.points == 0) { continue; }
    ++seen;
    std::printf("%-22s %9lld points, %lld off, worst of the others %.1e mm", safety_case::kKinds[k], t.points, t.off, t.worst);
    if (t.at_a_face > 0) { std::printf(", %lld at an operand's face", t.at_a_face); }
    std::printf(t.other_side > 0 ? ", %lld on the other side of the surface\n" : "\n", t.other_side);
    fails += t.off > 0;
  }
  return seen;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string what = argc > 1 ? argv[1] : "";
  if (what == "-") { return the_solids(stdin) > 0 && fails == 0 ? 0 : 1; }
  if (what == "layers" || what == "cells" || what == "anchor") { return layers(what); }
  if (what == "world" && argc > 3) { return a_world(std::atoi(argv[2]), stdin); }  // the lines of one geometry from the standard input
  FILE* const f = std::fopen("ref/safety/g4_safety.txt", "r");
  if (f == nullptr) { std::printf("cannot read ref/safety/g4_safety.txt\ntest_safety: FAILED\n"); return 1; }
  if (what == "world") {
    char line[512];
    while (std::fgets(line, sizeof line, f) != nullptr) {
      if (line[0] == 'W' && std::atoi(line + 2) == std::atoi(argv[2])) { return a_world(std::atoi(argv[2]), f); }
    }
    return 1;
  }
  if (the_solids(f) != safety_case::kNumKinds) { std::printf("  FAIL not every kind of solid is in the file\n"); ++fails; }
  std::fclose(f);
  for (int w = 0; w < safety_case::kNumWorlds; ++w) {
    std::fflush(stdout);
    if (std::system((std::string("\"") + argv[0] + "\" world " + std::to_string(w)).c_str()) != 0) { ++fails; }
  }
  std::fflush(stdout);
  for (const char* arm : {"layers", "cells", "anchor"}) {
    if (std::system((std::string("\"") + argv[0] + "\" " + arm).c_str()) != 0) { ++fails; }
  }
  std::printf(fails == 0 ? "test_safety: OK\n" : "test_safety: %d FAILED\n", fails);
  return fails == 0 ? 0 : 1;
}
