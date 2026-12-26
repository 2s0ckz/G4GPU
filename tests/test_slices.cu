// The smart voxels, and the safety taken from them, against Geant4 11.1.1. Host only.
//
// ref/safety/slices.inc draws the same scenes here and in ref/safety/g4_slices.cc, whose answers are in ref/safety/g4_slices.txt. The slices have to be
// Geant4's to the last bit: they are compared as one number over all their edges and lists. The safety is held to 1e-9 mm, as in test_safety.
//
//   test_slices              the file
//   test_slices -            the reference's lines from the standard input:  g4_slices 2000 100 7 | test_slices -
//   test_slices show <kind> <number> <seed>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "g4/G4Flatten.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PVParameterised.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4Solids.hh"
#include "g4/G4SystemOfUnits.hh"
#include "geometry/safety.cuh"
#include "../ref/safety/slices.inc"

namespace {
using namespace g4gpu;

void walk(slice_case::Print& p, const geom::Slices<double>& g, int root, int depth) {
  const auto& h = g.header[root];
  p.header(depth, h.axis, h.lo, h.hi, h.n, h.eq_lo, h.eq_hi);
  for (int k = 0; k < h.n; ++k) {
    const int s = g.slice[h.first + k];
    if (k > 0 && s == g.slice[h.first + k - 1]) { continue; }
    if (s < 0) { walk(p, g, ~s, depth + 1); continue; }
    const geom::SliceNode& nd = g.node[s];
    p.node(depth, std::vector<int>(g.content + nd.first, g.content + nd.first + nd.n), nd.eq_lo, nd.eq_hi);
  }
}

/// One scene to the list of all volumes at a time.
g4::FlatScene flat(int kind, int number, int seed) {
  G4VPhysicalVolume::Registry().clear();
  slice_case::scene(kind, number, seed);
  return g4::flatten();
}
slice_case::Print print_of(const g4::FlatScene& s, bool show) {
  slice_case::Print p;
  p.show = show;
  if (!s.slices.header.empty()) { walk(p, s.slices.view(), 0, 0); }  // the first header is that of the world, the only mother
  return p;
}

int against(FILE* in) {
  char line[256];
  int seed = 1, scenes = 0, other = 0, refined = 0, kind = 0, number = 0;
  long long points = 0, off = 0, beyond = 0, less = 0;
  double worst = 0;
  g4::FlatScene s;
  geom::Geometry<double> g{};
  while (std::fgets(line, sizeof line, in) != nullptr) {
    if (std::sscanf(line, "SEED %d", &seed) == 1) { continue; }
    unsigned long long h;
    int headers, nodes, held;
    if (std::sscanf(line, "C %d %d %llx %d %d %d", &kind, &number, &h, &headers, &nodes, &held) == 6) {
      s = flat(kind, number, seed);
      g.volumes = s.volumes.data(); g.n_volumes = static_cast<int>(s.volumes.size()); g.world = s.world; g.store = s.pool.store();
      g.daughter = s.daughter.data(); g.slices = s.slices.view();
      const slice_case::Print p = print_of(s, false);
      ++scenes;
      if (s.lost_table() != -1) { ++other; std::printf("  FAIL scene %d %d: volume %d is said to have lost its daughters or slices\n", kind, number, s.lost_table()); }
      refined += p.headers > 1;
      if (p.h != h || p.headers != headers || p.nodes != nodes || p.held != held) {
        if (++other <= 10) { std::printf("  FAIL scene %d %d of seed %d: %d headers, %d nodes, %d daughters in them; 11.1.1 has %d, %d, %d\n", kind, number, seed, p.headers, p.nodes, p.held, headers, nodes, held); }
      }
      continue;
    }
    Vec3<double> x{};
    double most, theirs;
    if (std::sscanf(line, "%lf %lf %lf %lf %lf", &x.x, &x.y, &x.z, &most, &theirs) != 5) { continue; }
    ++points;
    const double ours = geom::compute_safety(g, s.world, x, most), d = std::fabs(ours - theirs);
    // What the nearest wall alone says: the points where the slices make another number of it are what the test is for.
    double nearest = geom::compute_safety(g, s.world, x);
    if (g.volumes[s.world].copies) {
      auto v = s.volumes;
      v[static_cast<std::size_t>(s.world)].slices = -1;
      geom::Geometry<double> all = g;
      all.volumes = v.data();
      nearest = geom::compute_safety(all, s.world, x);
    }
    beyond += theirs > nearest + 1e-6;
    less += theirs < nearest - 1e-6;
    if (d <= 1e-9 + 1e-13 * std::fabs(theirs)) { worst = std::fmax(worst, d); continue; }
    if (++off <= 10) { std::printf("  FAIL scene %d %d at (%.17g, %.17g, %.17g), length %g: %.12g mm, 11.1.1 has %.12g\n", kind, number, x.x, x.y, x.z, most, ours, theirs); }
  }
  std::printf("%d scenes, %d of them cut along more than one axis, %d with other slices than 11.1.1\n", scenes, refined, other);
  std::printf("%lld points, %lld off, worst of the others %.1e mm; Geant4's number is longer than the way to the nearest wall in %lld, shorter in %lld\n", points, off, worst, beyond, less);
  return scenes > 0 && points > 0 && other == 0 && off == 0 && refined > 0 && beyond > 0 && less > 0 ? 0 : 1;
}
}  // namespace

/// A scene that lost its tables on the way: the look before the upload names the volume, and on the host the safety itself stops the program.
int forgotten(const char* self) {
  int bad = 0;
  for (int i = 0; i < 4; ++i) {
    g4::FlatScene s = flat(0, 0, 1);
    if (s.volumes[static_cast<std::size_t>(s.world)].slices < 0) { std::printf("  FAIL the scene has no slices to lose\n"); ++bad; }
    if (i == 0) { s.daughter.clear(); }
    if (i == 1) { s.slices.header.clear(); }
    if (i == 2) { s.daughter.front() = s.world; }  // no daughter of the world
    if (i == 3) { s.volumes[static_cast<std::size_t>(s.world)].n_daughters = -1; }
    if (s.lost_table() < 0) { std::printf("  FAIL way %d of losing a table is not seen\n", i); ++bad; }
  }
  for (const char* what : {"daughters", "slices"}) {
    std::fflush(stdout);
    if (std::system((std::string("\"") + self + "\" lose " + what).c_str()) != 2) { std::printf("  FAIL a Geometry without its %s gives a safety\n", what); ++bad; }
  }
  return bad;
}
int main(int argc, char** argv) {
  if (argc > 2 && std::string(argv[1]) == "lose") {
    const g4::FlatScene s = flat(0, 0, 1);
    geom::Geometry<double> g{s.volumes.data(), static_cast<int>(s.volumes.size()), s.world, s.pool.store()};
    if (std::string(argv[2]) != "daughters") { g.daughter = s.daughter.data(); }
    std::printf("%g\n", geom::compute_safety(g, s.world, Vec3<double>{1, 2, 3}));
    return 0;
  }
  if (argc > 4 && std::string(argv[1]) == "show") {
    const g4::FlatScene s = flat(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]));
    const slice_case::Print p = print_of(s, true);
    std::printf("C %s %s %016llx %d %d %d\n", argv[2], argv[3], p.h, p.headers, p.nodes, p.held);
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "-") { return against(stdin); }
  FILE* const in = std::fopen("ref/safety/g4_slices.txt", "r");
  if (in == nullptr) { std::printf("FAIL: no ref/safety/g4_slices.txt\n"); return 1; }
  const int rc = against(in) + forgotten(argv[0]);
  std::fclose(in);
  std::printf(rc == 0 ? "PASS\n" : "FAIL\n");
  return rc;
}
