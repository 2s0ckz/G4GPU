// What a detector construction uses: G4ThreeVector, G4RotationMatrix, G4Transform3D, the constructors of G4PVPlacement, G4PVReplica, G4PVParameterised. Host only.
//
// ref/geometry/geometry.inc is compiled here and against Geant4 11.1.1. The numbers of the vectors are compared to the last digit but one, the volumes along 600 rays:
// the names, the copy numbers and the distances to 0.01 um (docs/RISK.md V1206). `test_geometry_api <n>` runs one of the programs that must end with a refusal.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "g4/G4Flatten.hh"
#include "g4/G4PVParameterised.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4PVReplica.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4Solids.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Transform3D.hh"
#include "g4/G4VVisManager.hh"
#include "../ref/geometry/geometry.inc"

namespace {
using namespace g4gpu;
int fails = 0;

/// Text to text, number to number: the last digit of a sine may be another library's.
bool same(const std::string& a, const std::string& b, double off) {
  const char *p = a.c_str(), *q = b.c_str();
  while (*p != 0 && *q != 0) {
    char *pe, *qe;
    const double x = std::strtod(p, &pe), y = std::strtod(q, &qe);
    if (pe != p && qe != q) {
      if (!(std::fabs(x - y) <= off * std::fmax(1., std::fabs(y)))) { return false; }
      p = pe; q = qe;
    } else if (*p++ != *q++) {
      return false;
    }
  }
  return *p == *q;
}

std::vector<std::string> theirs(int part) {
  std::vector<std::string> v;
  std::ifstream in("ref/geometry/g4_geometry.txt");
  int now = -1;
  for (std::string l; std::getline(in, l);) {
    if (!l.empty() && l.back() == '\r') { l.pop_back(); }
    if (l.rfind("== ", 0) == 0) { now = std::atoi(l.c_str() + 3); } else if (now == part) { v.push_back(l); }
  }
  return v;
}

void compare(int part, const std::vector<std::string>& mine, double off) {
  const auto their = theirs(part);
  int bad = 0, exact = 0;
  if (mine.size() != their.size() || their.empty()) { std::printf("  FAIL part %d: %zu lines, 11.1.1 has %zu\n", part, mine.size(), their.size()); ++fails; }
  for (std::size_t i = 0; i < mine.size() && i < their.size(); ++i) {
    exact += mine[i] == their[i];
    if (same(mine[i], their[i], off)) { continue; }
    if (++bad <= 6) { std::printf("  FAIL here   %s\n       11.1.1 %s\n", mine[i].c_str(), their[i].c_str()); }
  }
  std::printf("part %d: %zu lines compared, %d in every digit, %d differ\n", part, mine.size(), exact, bad);
  fails += bad;
}

std::string follow(const g4::FlatScene& s, const G4ThreeVector& from, const G4ThreeVector& along) {
  geom::Geometry<double> g{};
  g.volumes = s.volumes.data(); g.n_volumes = static_cast<int>(s.volumes.size()); g.world = s.world; g.store = s.pool.store();
  Vec3<double> p{from.x(), from.y(), from.z()};
  const Vec3<double> d{along.x(), along.y(), along.z()};
  std::string line, last;
  double at = 0;
  for (int v = geom::locate(g, p); v != geom::kOutsideWorld;) {
    const std::string now = s.names[static_cast<std::size_t>(v)] + "#" + std::to_string(s.copies[static_cast<std::size_t>(v)]);
    if (now != last) { geometry_case::step(line, s.names[static_cast<std::size_t>(v)], s.copies[static_cast<std::size_t>(v)], at); last = now; }
    int next = 0;
    const double l = geom::step_to_boundary(g, v, p, d, next);
    p = p + (l + geom::kPushDistance<double>()) * d;
    at += l + geom::kPushDistance<double>();
    v = geom::resolve_after_step(g, next, p);
  }
  return line;
}

struct Nested : geometry_case::Boxes { G4bool IsNested() const override { return true; } };
struct Nothing : G4VPVParameterisation { void ComputeTransformation(const G4int, G4VPhysicalVolume*) const override {} };

/// Programs that must not run. Those of 11.1.1's own words end by G4Exception, the others by a refusal.
int must_end(int n) {
  std::vector<G4LogicalVolume*> none;
  auto* const world = geometry_case::build(0, none);
  auto* const w = world->GetLogicalVolume();
  auto* const mother = new G4LogicalVolume(new G4Box("m", 50, 50, 50), geometry_case::matter(0), "mother");
  auto* const cell = new G4LogicalVolume(new G4Box("c", 50, 50, n == 3 ? 4 : 5), geometry_case::matter(0), "cell");
  auto* const tube = new G4LogicalVolume(new G4Tubs("t", 0, 50, 10, 0, twopi), geometry_case::matter(0), "tube");
  auto* const ring = new G4LogicalVolume(new G4Tubs("r", 0, 10, 10, 0, twopi), geometry_case::matter(0), "ring");
  new G4PVPlacement(nullptr, {}, mother, "mother", w, false, 0);
  new G4PVPlacement(nullptr, {0, 400, 0}, tube, "tube", w, false, 0);
  if (n == 1) { new G4PVPlacement(nullptr, {}, mother, "x", mother, false, 0); }
  if (n == 2) { new G4PVPlacement(nullptr, {}, cell, "x", mother, false, 0); new G4PVReplica("cells", cell, mother, kZAxis, 10, 10); }
  if (n == 3) { new G4PVReplica("too thin", cell, mother, kZAxis, 10, 10); }
  if (n == 4) { new G4PVReplica("too few", cell, mother, kZAxis, 9, 10); }
  if (n == 5) { new G4PVReplica("rings", ring, tube, kRho, 5, 10); new G4PVPlacement(nullptr, {}, new G4LogicalVolume(new G4Orb("o", 1), geometry_case::matter(0), "o"), "o", ring, false, 0); }
  if (n == 6) { new G4PVParameterised("nested", cell, mother, kZAxis, 10, new Nested); }
  if (n == 7) { new G4PVParameterised("a phantom", cell, mother, kZAxis, 100001, new Nothing); }
  if (n == 8) { new G4PVReplica("cells", cell, mother, kZAxis, 10, 10); new G4PVPlacement(nullptr, {}, cell, "x", mother, false, 0); }
  if (n == 9) { new G4PVReplica("none", cell, static_cast<G4LogicalVolume*>(nullptr), kZAxis, 10, 10); }
  if (n == 10) { new G4PVReplica("none", cell, mother, kZAxis, 0, 10); }
  if (n == 11) { new G4PVReplica("turned", cell, mother, kPhi, 10, 10); }
  if (n == 12) { new G4Trap("bent", 35, 0, 0, 30, 20, 30, 0, 25, 15, 25, 0); }
  g4::flatten();
  std::printf("not refused\n");
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 2) {  // <the case> <the geometry>: each geometry in a process of its own, for there is one list of volumes
    const int which = std::atoi(argv[2]);
    std::vector<std::string> mine;
    const auto print = [&mine](const std::string& s) { mine.push_back(s); };
    if (which == 0) {
      geometry_case::vectors(print, true);
      std::string whole;  // the two printed objects are of several lines
      for (const std::string& l : mine) { whole += l + "\n"; }
      mine.clear();
      for (std::size_t a = 0; a < whole.size();) { const std::size_t b = whole.find('\n', a); mine.push_back(whole.substr(a, b - a)); a = b + 1; }
      compare(0, mine, 1e-13);
    } else if (which == 6) {
      geometry_case::looks(print);
      compare(6, mine, 0);
    } else if (which == 5) {
      geometry_case::traps(print);
      compare(5, mine, 1e-13);
    } else {
      std::vector<G4LogicalVolume*> looked_at;
      geometry_case::build(which - 1, looked_at);
      geometry_case::masses(looked_at, print);
      const g4::FlatScene scene = g4::flatten();
      geometry_case::rays(which - 1, [&scene](const G4ThreeVector& p, const G4ThreeVector& d) { return follow(scene, p, d); }, print);
      compare(which, mine, 1e-5);
    }
    return fails == 0 ? 0 : 1;
  }
  if (argc > 1) { return must_end(std::atoi(argv[1])); }
  const std::string me = std::string("\"") + argv[0] + "\"";
  for (int part = 0; part < 7; ++part) {
    std::fflush(stdout);
    if (std::system((me + " compare " + std::to_string(part)).c_str()) != 0) { ++fails; }
  }
  static const char* const says[12] = {"GeomVol0002", "GeomVol0002", "\"too thin\": its solid is not the cell", "\"too few\": its solid is not the cell", "\"rings\" along kRho with a volume in it",
                                       "a nested parameterisation", "\"a phantom\" with more than 100000 copies", "GeomMgt0002", "GeomVol0002", "GeomVol0002", "\"turned\": its solid is not the cell", "GeomSolids0002"};
  for (int n = 1; n <= 12; ++n) {
    std::fflush(stdout);
    std::string all;
    FILE* const out = _popen((me + " " + std::to_string(n) + " 2>&1").c_str(), "r");
    for (char line[512]; out != nullptr && std::fgets(line, sizeof(line), out) != nullptr;) { all += line; }
    if (out == nullptr || _pclose(out) == 0 || all.find(says[n - 1]) == std::string::npos) { std::printf("  FAIL program %d is not refused with <%s>\n", n, says[n - 1]); ++fails; }
  }
  std::printf(fails == 0 ? "test_geometry_api: OK\n" : "test_geometry_api: %d FAILED\n", fails);
  return fails == 0 ? 0 : 1;
}
