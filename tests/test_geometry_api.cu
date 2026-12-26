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
#include "geometry/safety.cuh"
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

/// n boxes in a row along x, 10 mm wide and 20 apart, the first at `from`, joined to `s` one after the other.
G4VSolid* chain(G4VSolid* s, int n, double from, bool hole, bool first) {
  auto* const box = new G4Box("piece", 5, 5, 60);
  for (int i = 0; i < n; ++i) {
    const G4ThreeVector at(from + 20 * i, 0, 0);
    if (hole) { s = new G4SubtractionSolid("drilled", s, box, nullptr, at); }
    else if (first) { s = new G4UnionSolid("row", s, box, nullptr, at); }
    else { s = new G4UnionSolid("row", box, s, nullptr, G4ThreeVector(20, 0, 0)); }  // the chain on the second operand
  }
  return s;
}
/// A union of 2^levels boxes, 20 mm apart along x, `levels` deep.
G4VSolid* tree(int levels) {
  if (levels == 0) { return new G4Box("piece", 5, 5, 60); }
  auto* const half = tree(levels - 1);
  return new G4UnionSolid("tree", half, half, nullptr, G4ThreeVector(20 * (1 << (levels - 1)), 0, 0));
}
/// A rod of n sections that swells and shrinks: a line along it crosses its surface up to 2 n times.
G4VSolid* bellows(int n) {
  std::vector<double> z, r0, r1;
  for (int i = 0; i <= n; ++i) { z.push_back(-n / 2. + i); r0.push_back(0); r1.push_back(i % 2 ? 8 : 6); }
  return new G4Polycone("bellows", 0, twopi, n + 1, z.data(), r0.data(), r1.data());
}
G4VSolid* polyhedra(int sides, double turn) {
  const double z[2] = {-20, 20}, r0[2] = {0, 0}, r1[2] = {40, 40};
  return new G4Polyhedra("prism", 0, turn, sides, 2, z, r0, r1);
}
/// Solids at a limit of the distance routines (docs/RISK.md V1260, V1261): 13 to 19 lie beyond one and must be refused, those of `at_the_limit` lie on it.
void limits(int n, G4LogicalVolume* w) {
  G4VSolid* s = nullptr;
  auto* const plate = new G4Box("plate", 100, 50, 50);
  if (n == 13) { s = chain(plate, 5, -80, true, true); }
  if (n == 14) { s = chain(new G4Box("piece", 5, 5, 60), 5, 20, false, true); }
  if (n == 15) { s = chain(new G4Box("piece", 5, 5, 60), 5, 20, false, false); }
  if (n == 16) { s = new G4SubtractionSolid("too wavy", plate, bellows(64), nullptr, {}); }
  if (n == 17) { s = polyhedra(13, twopi); }
  if (n == 18) { s = polyhedra(6, pi); }
  if (n == 19) { s = new G4UnionSolid("with a prism", plate, polyhedra(17, twopi), nullptr, G4ThreeVector(0, 0, 60)); }
  new G4PVPlacement(nullptr, {}, new G4LogicalVolume(s, geometry_case::matter(0), "s"), "s", w, false, 0);
}
/// What lies on a limit is placed, and a ray meets every surface of it.
int at_the_limit() {
  int bad = 0;
  const auto ray = [&bad](const char* what, G4VSolid* s, Vec3<double> p, Vec3<double> d, bool in, double truth) {
    g4gpu::g4::SolidPool pool;
    const int i = s->Build(pool);
    const double got = in ? geom::dist_out(pool.store(), pool.solids[i], p, d) : geom::dist_in(pool.store(), pool.solids[i], p, d);
    if (!(std::fabs(got - truth) < 1e-5)) { std::printf("  FAIL %s: %g mm, and it is %g\n", what, got, truth); ++bad; }
  };
  auto* const plate = new G4Box("plate", 100, 50, 50);
  auto* const four = chain(plate, 4, -80, true, true);
  ray("to the face of a plate with 4 holes", four, {-95, 30, -70}, {0, 0, 1}, false, 20);
  ray("to its first hole", four, {-95, 0, 0}, {1, 0, 0}, true, 10);
  ray("to its last hole", four, {-30, 0, 0}, {1, 0, 0}, true, 5);
  ray("to the first box of a chain of 4", chain(new G4Box("piece", 5, 5, 60), 4, 20, false, true), {-25, 0, 0}, {1, 0, 0}, false, 20);
  ray("to the deepest box of a chain on the second operand", chain(new G4Box("piece", 5, 5, 60), 4, 20, false, false), {105, 0, 0}, {-1, 0, 0}, false, 20);
  auto* const eight = new G4SubtractionSolid("eight holes", plate, tree(3), nullptr, G4ThreeVector(-70, 0, 0));  // 8 booleans, 4 deep
  ray("to the face of a plate with 8 holes in a tree", eight, {-95, 30, -70}, {0, 0, 1}, false, 20);
  ray("to its first hole", eight, {-95, 0, 0}, {1, 0, 0}, true, 20);
  ray("to its last hole", eight, {95, 0, 0}, {-1, 0, 0}, true, 20);
  auto* const five = new G4UnionSolid("five", tree(2), chain(new G4Box("piece", 5, 5, 60), 1, 20, false, true), nullptr, G4ThreeVector(80, 0, 0));  // 5 booleans, 3 deep
  ray("to the last box of a tree of 5 booleans", five, {125, 0, 0}, {-1, 0, 0}, false, 20);
  // The line along the bellows at a radius of 7 mm meets it at every half section, 0.5 mm from its ends, the box begins at 30 mm and the last wave reaches 7 mm at 31.
  auto* const wavy = new G4IntersectionSolid("wavy", bellows(63), new G4Box("end", 50, 50, 1), nullptr, G4ThreeVector(0, 0, 31));
  ray("through 60 waves to what is left of the last", wavy, {7, 0, -40}, {0, 0, 1}, false, 71);
  ray("to the twelfth face of a prism", polyhedra(12, twopi), {60 * std::cos(-pi / 12), 60 * std::sin(-pi / 12), 0}, {-std::cos(-pi / 12), -std::sin(-pi / 12), 0}, false, 20);
  return bad;
}

/// A G4Trd as the second operand of a boolean is met where it stands (docs/RISK.md V1269). By itself it goes through the closed form, as an operand through the general candidates,
/// whose faces at -x and -y leaned the wrong way: no ray that came in through one of them saw the solid. The box holds all of the trapezoid, so what they share is the trapezoid.
int trapezoid_as_operand() {
  int bad = 0, n = 0;
  unsigned long long state = 5;
  const auto u = [&state](double a, double b) { state = state * 6364136223846793005ULL + 1442695040888963407ULL; return a + (b - a) * (double(state >> 11) / 9007199254740992.0); };
  auto* const all = new G4Box("all", 200, 200, 200);
  for (int k = 0; k < 20; ++k) {
    auto* const t = new G4Trd("t", u(10, 40), u(10, 40), u(10, 40), u(10, 40), u(10, 40));
    const G4ThreeVector at(u(-20, 20), u(-20, 20), u(-20, 20));
    G4RotationMatrix turned;
    turned.rotateX(0.4 * k);
    turned.rotateZ(1.1 * k);
    const G4IntersectionSolid placed("placed", all, t, k % 2 ? &turned : nullptr, at);
    g4::SolidPool pool;
    const int alone = t->Build(pool), operand = placed.Build(pool);
    const auto st = pool.store();
    for (int i = 0; i < 1000; ++i, ++n) {
      const Vec3<double> p{u(-90, 90), u(-90, 90), u(-90, 90)}, to{u(-15, 15), u(-15, 15), u(-15, 15)};
      const Vec3<double> way = (1 / std::sqrt(dot(to - p, to - p))) * (to - p);
      const Vec3<double> off{at.x(), at.y(), at.z()};
      const geom::Transform<double>& x = pool.xforms[pool.solids[pool.solids[operand].b].xform];
      const Vec3<double> q = off + geom::dir_to_global(x, p), d = geom::dir_to_global(x, way);
      const bool in = geom::inside(st, pool.solids[alone], p);
      const double a = in ? geom::dist_out(st, pool.solids[alone], p, way) : geom::dist_in(st, pool.solids[alone], p, way);
      const double b = in ? geom::dist_out(st, pool.solids[operand], q, d) : geom::dist_in(st, pool.solids[operand], q, d);
      if (!(std::fabs(a - b) <= 1e-7)) { if (bad++ < 3) { std::printf("  FAIL a trapezoid from %s: %g mm by itself, %g as an operand\n", in ? "inside" : "outside", a, b); } }
    }
  }
  if (bad > 0) { std::printf("  FAIL %d of %d rays do not find a trapezoid that is an operand\n", bad, n); }
  return bad;
}

/// Geant4 takes the planes of a polycone or a polyhedra from below or from above, and it is the same solid. Here a point was looked for between a plane and the NEXT ONE UP, so
/// one written from above had no inside and no surface (docs/RISK.md V1272).
int from_above() {
  int bad = 0, met = 0;
  // With a step at -10, where two planes share their z: turned round they must change places too. Hollow, and full.
  const double z[4] = {-30, -10, -10, 25}, hollow[4] = {5, 8, 6, 4}, full[4] = {0, 0, 0, 0}, out[4] = {20, 35, 25, 30};
  const auto made = [&](int kind, bool down) -> G4VSolid* {
    const double* const in = kind & 1 ? full : hollow;
    double zf[4], inf[4], outf[4];
    for (int i = 0; i < 4; ++i) { const int k = down ? 3 - i : i; zf[i] = z[k]; inf[i] = in[k]; outf[i] = out[k]; }
    if (kind < 4) { return new G4Polycone("s", kind < 2 ? 0 : 0.7, kind < 2 ? 360 * deg : 200 * deg, 4, zf, inf, outf); }
    return new G4Polyhedra("s", 0.3, 360 * deg, 8, 4, zf, inf, outf);  // a part of the circle is refused, V1261
  };
  static const char* const names[6] = {"hollow polycone", "polycone", "hollow polycone over 200 degrees", "polycone over 200 degrees", "hollow polyhedra", "polyhedra"};
  for (int k = 0; k < 6; ++k) {
    G4VSolid *const up = made(k, false), *const down = made(k, true);
    g4::SolidPool pool;
    const int a = up->Build(pool), b = down->Build(pool);
    const auto st = pool.store();
    const auto& sa = pool.solids[a];
    const auto& sb = pool.solids[b];
    int here = 0;
    for (int i = 0; i < 2000; ++i) {
      const double u = 0.7548776662466927 * i, v = 0.5698402909980532 * i, w = 0.3247179572447460 * i;
      const Vec3<double> p{80 * (u - std::floor(u)) - 40, 80 * (v - std::floor(v)) - 40, 80 * (w - std::floor(w)) - 40}, to{15 - p.x, 10 - p.y, -5 - p.z};
      const Vec3<double> way = (1 / std::sqrt(dot(to, to))) * to;
      const bool ia = geom::inside(st, sa, p), ib = geom::inside(st, sb, p);
      const double ta = ia ? geom::dist_out(st, sa, p, way) : geom::dist_in(st, sa, p, way), tb = ib ? geom::dist_out(st, sb, p, way) : geom::dist_in(st, sb, p, way);
      const double na = ia ? geom::safety_out(st, sa, p) : geom::safety_in(st, sa, p), nb = ib ? geom::safety_out(st, sb, p) : geom::safety_in(st, sb, p);
      met += ta < 1e29;
      here += ia != ib || !(std::fabs(ta - tb) <= 1e-9) || !(std::fabs(na - nb) <= 1e-9);
    }
    G4VSolid::P3 la, ha, lb, hb;
    up->Limits(la, ha);
    down->Limits(lb, hb);
    if (here > 0) { std::printf("  FAIL a %s written from above is another solid for %d of 2000 rays\n", names[k], here); ++bad; }
    if (std::fabs(up->GetCubicVolume() / down->GetCubicVolume() - 1) > 1e-12) { std::printf("  FAIL a %s written from above has another volume\n", names[k]); ++bad; }
    if (std::fabs(la.x - lb.x) + std::fabs(la.y - lb.y) + std::fabs(la.z - lb.z) + std::fabs(ha.x - hb.x) + std::fabs(ha.y - hb.y) + std::fabs(ha.z - hb.z) > 1e-9) {
      std::printf("  FAIL a %s written from above has other limits\n", names[k]);
      ++bad;
    }
  }
  if (met < 9000) { std::printf("  FAIL only %d of 12000 rays meet the solids\n", met); ++bad; }
  return bad;
}

/// Numbers that Geant4 puts right without a word when it makes the solid, against the solid written out (docs/RISK.md V1273).
int put_right() {
  struct Pair {
    const char* what;
    G4VSolid *asked, *meant;
  };
  const double z[3] = {-30, 0, 30}, in[3] = {0, 5, 0}, out[3] = {30, 10, 30};
  const Pair pairs[] = {
      {"a sphere from 90 over 180 degrees of theta", new G4Sphere("s", 5, 30, 0, twopi, 90 * deg, 180 * deg), new G4Sphere("s", 5, 30, 0, twopi, 90 * deg, 90 * deg)},
      {"a sphere from 1 over 5 rad of theta, 2 of phi", new G4Sphere("s", 5, 30, 1, 2, 1, 5), new G4Sphere("s", 5, 30, 1, 2, 1, pi - 1)},
      {"a polycone over 0 degrees", new G4Polycone("s", 1, 0, 3, z, in, out), new G4Polycone("s", 0, twopi, 3, z, in, out)},
      {"a polyhedra over -1 rad", new G4Polyhedra("s", 1, -1, 6, 3, z, in, out), new G4Polyhedra("s", 1, twopi, 6, 3, z, in, out)},
      {"an elliptical cone cut above its tip", new G4EllipticalCone("s", 0.5, 0.7, 25, 60), new G4EllipticalCone("s", 0.5, 0.7, 25, 25)},
      {"a torus over 400 degrees", new G4Torus("s", 2, 10, 30, 1, 400 * deg), new G4Torus("s", 2, 10, 30, 0, twopi)}};
  int bad = 0;
  for (const Pair& s : pairs) {
    g4::SolidPool pool;
    const int a = s.asked->Build(pool), b = s.meant->Build(pool);
    const auto st = pool.store();
    int here = 0, held = 0;
    for (int i = 0; i < 2000; ++i) {
      const double u = 0.7548776662466927 * i, v = 0.5698402909980532 * i, w = 0.3247179572447460 * i;
      const Vec3<double> p{80 * (u - std::floor(u)) - 40, 80 * (v - std::floor(v)) - 40, 80 * (w - std::floor(w)) - 40}, to{15 - p.x, 10 - p.y, -5 - p.z};
      const Vec3<double> way = (1 / std::sqrt(dot(to, to))) * to;
      const bool ia = geom::inside(st, pool.solids[a], p), ib = geom::inside(st, pool.solids[b], p);
      const double ta = ia ? geom::dist_out(st, pool.solids[a], p, way) : geom::dist_in(st, pool.solids[a], p, way), tb = ib ? geom::dist_out(st, pool.solids[b], p, way) : geom::dist_in(st, pool.solids[b], p, way);
      held += ib;
      here += ia != ib || !(std::fabs(ta - tb) <= 1e-9);
    }
    const double off = s.asked->GetCubicVolume() / s.meant->GetCubicVolume() - 1;
    if (here > 0 || held < 20 || !(std::fabs(off) <= 1e-12)) { std::printf("  FAIL %s: %d of 2000 rays and %+.1f%% of the volume are another solid's (%d points inside)\n", s.what, here, 100 * off, held); ++bad; }
  }
  return bad;
}

/// The volumes that a dose is divided by (docs/RISK.md V1268). Sampled in a cube round the origin, a flat polyhedra of 3 sides had 14% too little, a thin plate with a hole 1.2%
/// too little, and what a long rod and a plate share none at all.
/// V1275: what the constructors of Geant4's solids end the program for is refused by name, and nothing else is.
int refused_as_geant4() {
  const double kFull = twopi, nan = std::nan(""), z[3] = {-30, 0, 30}, zero[3] = {0, 0, 0}, in[3] = {0, 5, 0}, out[3] = {30, 10, 30}, below[3] = {-5, 0, 0}, over[3] = {0, 15, 0};
  G4VSolid* const no[] = {
      new G4Box("s", 20, 0, 30), new G4Box("s", 20, -10, 30), new G4Box("s", 1.9e-9, 20, 20), new G4Box("s", nan, 20, 20), new G4Trd("s", 0, 0, 20, 20, 20), new G4Trd("s", 20, 10, 20, 10, 0), new G4Trd("s", -20, 10, 20, 10, 20),
      new G4Para("s", 20, 0, 10, 0.3, 0.2, 0.1), new G4Trap("s", 20, 15, 10, 15, 0, 0, 0), new G4Tet("s", {0, 0, 0}, {10, 0, 0}, {20, 10, 0}, {30, 5, 0}), new G4Tubs("s", 5, 30, 20, 0, 0), new G4Tubs("s", 30, 5, 20, 0, kFull),
      new G4Tubs("s", 30, 30, 20, 0, kFull), new G4Tubs("s", -5, 30, 20, 0, kFull), new G4Tubs("s", 5, 30, 0, 0, kFull), new G4Cons("s", 0, 30, 0, 20, 20, 0, -1), new G4Cons("s", 0, 30, 0, 20, -20, 0, kFull), new G4Cons("s", 0, 0, -1, 20, 20, 0, kFull),
      new G4Orb("s", 0), new G4Sphere("s", 5, 30, 0, 0, 0, pi), new G4Sphere("s", 5, 30, 0, kFull, 0, 0), new G4Sphere("s", 5, 30, 0, kFull, -1, 2), new G4Sphere("s", 5, 30, 0, kFull, 4, 1), new G4Sphere("s", 30, 5, 0, kFull, 0, pi),
      new G4Torus("s", 0, 20, 20, 0, kFull), new G4Torus("s", 10, 5, 30, 0, kFull), new G4Torus("s", 2, 10, 30, 0, 0), new G4EllipticalTube("s", 30, 0, 20), new G4Ellipsoid("s", 30, 20, 25, 15, -10), new G4Ellipsoid("s", 30, 20, 25, 30, 40),
      new G4Ellipsoid("s", 30, 0, 25), new G4EllipticalCone("s", 0.5, 0.7, 40, 0), new G4EllipticalCone("s", 0, 0.7, 40, 20), new G4Paraboloid("s", 20, 30, 30), new G4Paraboloid("s", 20, -10, 30), new G4Hype("s", 20, 10, 0.1, 0.1, 30),
      new G4Hype("s", 10, 20, 0.3, 0.5, 0), new G4Polycone("s", 0, kFull, 1, zero, zero, out), new G4Polycone("s", 0, kFull, 2, zero, zero, out), new G4Polycone("s", 0, kFull, 3, z, below, out), new G4Polycone("s", 0, kFull, 3, z, over, out),
      new G4Polyhedra("s", 0, kFull, 6, 3, z, below, out), new G4Polyhedra("s", 0, kFull, 6, 2, zero, zero, out)};
  G4VSolid* const yes[] = {
      new G4Box("s", 2.1e-9, 20, 20), new G4Trd("s", 0, 20, 0, 20, 20), new G4Tubs("s", 0, 30, 1e-9, 0, 1e-10), new G4Tubs("s", 5, 30, 20, 1, 7), new G4Cons("s", 20, 10, 5, 30, 20, 0, kFull), new G4Cons("s", 0, 0, 0, 30, 20, 0, kFull),
      new G4Sphere("s", 5, 30, -7, 1.5, 0.3, 7), new G4Torus("s", 0, 20, 20.1, 0, 7), new G4Ellipsoid("s", 30, 20, 25, 0, 0), new G4Ellipsoid("s", 30, 20, 25, -40, 10), new G4EllipticalCone("s", 0.5, 0.7, 25, 60), new G4Hype("s", 0, 20, 0, 0.5, 30),
      new G4Paraboloid("s", 20, 0, 30), new G4Polycone("s", 0, 0, 3, z, in, out), new G4Polyhedra("s", 1, -1, 6, 3, z, in, out)};
  int bad = 0;
  int k = 0;
  for (const G4VSolid* s : no) { if (s->Refusal().empty()) { std::printf("  FAIL a %s that Geant4 does not take is taken (no. %d)\n", s->GetEntityType().c_str(), k); ++bad; } ++k; }
  for (const G4VSolid* s : yes) { if (const G4String why = s->Refusal(); !why.empty()) { std::printf("  FAIL a %s that Geant4 takes is refused: %s\n", s->GetEntityType().c_str(), why.c_str()); ++bad; } }
  return bad;
}

/// V1274: the flat face of a half sphere is met from everywhere, by itself and as an operand, and the switch brings Geant4's fault back.
int half_sphere() {
  constexpr double kPi = 3.14159265358979323846;
  int bad = 0;
  for (const auto way : {g4::HalfSpheres::kRepaired, g4::HalfSpheres::k11_1_1}) {
    g4::half_spheres_choice() = way;
    const auto of = [kPi](double rmin, double start, double delta) { return new G4Sphere("half", rmin, 30, 0, 2 * kPi, start, delta); };
    // Upper, lower, hollow, a zone below, an edge written with too few digits, and one that is an operand. The last is the solid it should be.
    G4VSolid* const solids[7] = {of(0, 0, kPi / 2), of(0, kPi / 2, kPi / 2), of(5, 0, kPi / 2), of(0, kPi / 2, 0.6), of(0, 0, 1.5707963), new G4SubtractionSolid("cut", of(0, 0, kPi / 2), new G4Box("b", 3, 3, 60)),
                                 new G4Ellipsoid("e", 30, 30, 30, 0, 30)};
    unsigned long long state = 11;
    const auto u = [&state](double a, double b) { state = state * 6364136223846793005ULL + 1442695040888963407ULL; return a + (b - a) * (double(state >> 11) / 9007199254740992.0); };
    int lost = 0, other = 0;
    const int n = 2000;
    for (int k = 0; k < 7; ++k) {
      g4::SolidPool pool;
      const int at = solids[k]->Build(pool);
      const auto st = pool.store();
      const double z = (k == 1 || k == 3) ? -1 : 1;
      for (int i = 0; i < n; ++i) {
        const double rho = u(6, 28), f = u(0, 2 * kPi), h = u(0, 2 * kPi), a = i % 4 == 0 ? 0.0 : u(0, 1.4), back = i % 8 < 4 ? 50.0 : u(0.01, 500);
        const Vec3<double> d{std::sin(a) * std::cos(h), std::sin(a) * std::sin(h), z * std::cos(a)}, p = Vec3<double>{rho * std::cos(f), rho * std::sin(f), 0} - back * d;
        const bool met = std::fabs(geom::dist_in(st, pool.solids[at], p, d) - back) < 1e-5;
        if (k < 6) { lost += met ? 0 : 1; } else { other += met ? 0 : 1; }
      }
    }
    // Any ray, in and out, the upper half against the ellipsoid.
    g4::SolidPool pool;
    const int half = solids[0]->Build(pool), ell = solids[6]->Build(pool);
    const auto st = pool.store();
    for (int i = 0; i < 20000 && way == g4::HalfSpheres::kRepaired; ++i) {
      const Vec3<double> q{u(-30, 30), u(-30, 30), u(-30, 30)}, v{u(-1, 1), u(-1, 1), u(-1, 1)}, d = (1 / std::sqrt(dot(v, v))) * v, p = q - (i % 2 ? u(0, 200) : 0.0) * d;
      const bool in = geom::inside(st, pool.solids[half], p);
      const auto way_of = [&](int s) { return in ? geom::dist_out(st, pool.solids[s], p, d) : geom::dist_in(st, pool.solids[s], p, d); };
      const double x = way_of(half), y = way_of(ell);
      if (in != geom::inside(st, pool.solids[ell], p) || !(std::fabs(x - y) <= 1e-6 || (x > 1e29 && y > 1e29))) { ++other; }
    }
    const bool ok = other == 0 && (way == g4::HalfSpheres::kRepaired ? lost == 0 : lost > n / 2);
    if (!ok) { std::printf("  FAIL half spheres, %s: %d of %d rays go through the flat face, %d others\n", way == g4::HalfSpheres::kRepaired ? "repaired" : "as in 11.1.1", lost, 6 * n, other); ++bad; }
  }
  g4::half_spheres_choice() = g4::HalfSpheres::kRepaired;
  return bad;
}

int volumes() {
  int bad = 0;
  const auto see = [&bad](const char* what, const G4VSolid& s, double exact, double within) {
    const double off = s.GetCubicVolume() / exact - 1;
    if (!(std::fabs(off) <= within)) { std::printf("  FAIL the volume of %s: %+.4f%%\n", what, 100 * off); ++bad; }
  };
  const double z2[2] = {-10, 10}, none[2] = {0, 0}, r2[2] = {50, 50}, z3[3] = {-10, 5, 30}, in3[3] = {0, 10, 10}, out3[3] = {50, 40, 40};
  see("a flat polyhedra of 3 sides", G4Polyhedra("p", 0.3, twopi, 3, 2, z2, none, r2), 3 * std::tan(pi / 3) * 2500 * 20, 1e-12);
  see("a flat polyhedra of 4 sides", G4Polyhedra("p", 0.3, twopi, 4, 2, z2, none, r2), 200000, 1e-12);
  see("a hollow polycone", G4Polycone("p", 0, twopi, 3, z3, in3, out3), pi * (5. * (2500 + 2000 + 1600 - 100) + 25 * (1600 - 100)), 1e-12);
  see("a trap", G4Trap("t", 60, 0.2, 0.1, 20, 15, 18, 0.05, 30, 22.5, 27, 0.05), 60 * ((15 + 18 + 22.5 + 27) * 50 + (27 + 22.5 - 18 - 15) * 10 / 3), 1e-9);
  see("a tet", G4Tet("t", {5, 0, -30}, {80, 5, -20}, {-10, 60, -25}, {0, 10, 50}), 1. / 6 * std::fabs(G4ThreeVector(75, 5, 10).dot(G4ThreeVector(-15, 60, 5).cross(G4ThreeVector(-5, 10, 80)))), 1e-9);
  see("a para", G4Para("p", 10, 20, 30, 0.3, 0.2, 0.1), 48000, 1e-12);
  see("a hyperboloid with a hole", G4Hype("h", 10, 30, 0.1, 0.3, 40),
      2 * pi * 40 * (900 - 100 + (std::pow(std::tan(0.3), 2) - std::pow(std::tan(0.1), 2)) * 1600 / 3), 1e-12);
  G4Box plate("plate", 150, 150, 0.5), rod("rod", 1, 1, 100);
  G4Tubs hole("hole", 0, 20, 1, 0, twopi);
  G4RotationMatrix turn;
  turn.rotateY(pi / 2);
  see("a thin plate with a hole", G4SubtractionSolid("s", &plate, &hole, nullptr, G4ThreeVector(40, 30, 0)), 90000 - pi * 400, 3e-4);
  G4Trap flat("flat", 0.5, 0, 0, 150, 150, 150, 0, 150, 150, 150, 0);
  see("a thin trap with a hole", G4SubtractionSolid("s", &flat, &hole, nullptr, G4ThreeVector(40, 30, 0)), 90000 - pi * 400, 3e-4);
  G4Para slant("slant", 150, 150, 0.5, 0.3, 0.2, 0.1);
  see("a thin para with a hole", G4SubtractionSolid("s", &slant, &hole, nullptr, G4ThreeVector(40, 30, 0)), 90000 - pi * 400, 1e-3);
  see("a rod and one across its end", G4UnionSolid("u", &rod, &rod, &turn, G4ThreeVector(0, 0, 100)), 1596, 0.02);
  see("what a rod and the plate share", G4IntersectionSolid("i", &rod, &plate, nullptr, G4ThreeVector(0.5, 0, 0)), 4, 1e-3);
  return bad;
}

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
  if (n > 12 && n < 20) { limits(n, w); }
  if (n == 20) {
    const double z[3] = {0, 20, 10}, in[3] = {0, 15, 15}, out[3] = {30, 30, 18};
    new G4PVPlacement(nullptr, {0, -400, 0}, new G4LogicalVolume(new G4Polycone("cup", 0, twopi, 3, z, in, out), geometry_case::matter(0), "cup"), "cup", w, false, 0);
  }
  if (n == 21) { new G4PVPlacement(nullptr, {0, -400, 0}, new G4LogicalVolume(new G4Tubs("sheet", 0, 30, 0, 0, twopi), geometry_case::matter(0), "sheet"), "sheet", w, false, 0); }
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
  if (const int bad = at_the_limit(); bad > 0) { fails += bad; } else { std::printf("on the limits: 11 rays, every surface met\n"); }
  if (const int bad = from_above(); bad > 0) { fails += bad; } else { std::printf("planes from above: 12000 rays, the same solid as from below\n"); }
  if (const int bad = put_right(); bad > 0) { fails += bad; } else { std::printf("numbers that Geant4 puts right: 6 solids, the same as written out\n"); }
  if (const int bad = trapezoid_as_operand(); bad > 0) { ++fails; } else { std::printf("a trapezoid as an operand: 20000 rays, met where it stands\n"); }
  if (const int bad = refused_as_geant4(); bad > 0) { ++fails; } else { std::printf("refused as Geant4 does: 43 descriptions, and 15 taken as there\n"); }
  if (const int bad = half_sphere(); bad > 0) { ++fails; } else { std::printf("half spheres: 12000 rays, none goes through the flat face\n"); }
  if (const int bad = volumes(); bad > 0) { fails += bad; } else { std::printf("volumes: 7 by formula, 5 sampled, as they are\n"); }
  static const char* const says[21] = {"GeomVol0002", "GeomVol0002", "\"too thin\": its solid is not the cell", "\"too few\": its solid is not the cell", "\"rings\" along kRho with a volume in it",
                                       "a nested parameterisation", "\"a phantom\" with more than 100000 copies", "GeomMgt0002", "GeomVol0002", "GeomVol0002", "\"turned\": its solid is not the cell", "GeomSolids0002", "\"drilled\": 5 boolean operations deep, and the engine follows 4", "\"row\": 5 boolean operations deep", "\"row\": 5 boolean operations deep",
                                       "\"too wavy\": a line can cross its operands up to 130 times", "\"prism\": a G4Polyhedra of 13 sides", "\"prism\": a G4Polyhedra of 6 sides over 180 degrees", "\"with a prism\": its operand \"prism\": a G4Polyhedra of 17", "\"cup\": its z planes go up and down", "\"sheet\": a half length in z of zero"};
  for (int n = 1; n <= 21; ++n) {
    std::fflush(stdout);
    std::string all;
    FILE* const out = _popen((me + " " + std::to_string(n) + " 2>&1").c_str(), "r");
    for (char line[512]; out != nullptr && std::fgets(line, sizeof(line), out) != nullptr;) { all += line; }
    if (out == nullptr || _pclose(out) == 0 || all.find(says[n - 1]) == std::string::npos) { std::printf("  FAIL program %d is not refused with <%s>\n", n, says[n - 1]); ++fails; }
  }
  std::printf(fails == 0 ? "test_geometry_api: OK\n" : "test_geometry_api: %d FAILED\n", fails);
  return fails == 0 ? 0 : 1;
}
