// Solids of every kind with random measures, and three small geometries, for the isotropic safety. Compiled twice: against Geant4 11.1.1 (g4_safety.cc, the
// reference) and against the port (tests/test_safety.cu). The two draw the same numbers, so that only the points and the answers have to be written down.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace safety_case {
struct Dice {
  unsigned long long s;
  double u() {
    s += 0x9E3779B97F4A7C15ull;
    unsigned long long z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return ((z ^ (z >> 31)) >> 11) / 9007199254740992.0;
  }
  double in(double a, double b) { return a + (b - a) * u(); }
  int upto(int n) { return static_cast<int>(u() * n); }  ///< 0 to n - 1
  bool one_in(double n) { return u() * n < 1; }
};
constexpr double kPi = 3.14159265358979323846, kTurn = 2 * kPi;

inline const char* const kKinds[] = {"G4Box", "G4Trd", "G4Para", "G4Trap", "G4Tet", "G4Tubs", "G4Cons", "G4Orb", "G4Sphere", "G4Torus", "G4EllipticalTube", "G4Ellipsoid",
                                     "G4EllipticalCone", "G4Paraboloid", "G4Hype", "G4Polycone", "G4Polyhedra", "G4TessellatedSolid", "G4UnionSolid", "G4SubtractionSolid",
                                     "G4IntersectionSolid", "booleans of booleans"};
constexpr int kNumKinds = sizeof(kKinds) / sizeof(kKinds[0]), kMeshKind = 17, kFirstBoolean = 18;

/// A start and a part of the circle; all of it for one solid in two.
inline void wedge(Dice& d, double& start, double& part) {
  start = 0; part = kTurn;
  if (d.one_in(2)) { start = d.in(0, 6); part = d.in(0.1, 6.2); }
}

/// The outer face of a body turned about z in flat pieces, closed at both ends, or a plain polyhedron by its facets.
inline G4VSolid* facets(Dice& d) {
  auto* const s = new G4TessellatedSolid("mesh");
  const auto tri = [s](const G4ThreeVector& a, const G4ThreeVector& b, const G4ThreeVector& c) { s->AddFacet(new G4TriangularFacet(a, b, c, ABSOLUTE)); };
  const auto quad = [s](const G4ThreeVector& a, const G4ThreeVector& b, const G4ThreeVector& c, const G4ThreeVector& e) { s->AddFacet(new G4QuadrangularFacet(a, b, c, e, ABSOLUTE)); };
  const double x = d.in(5, 60), y = d.in(5, 60), z = d.in(5, 60);
  const G4ThreeVector off(d.in(-30, 30), d.in(-30, 30), d.in(-30, 30));
  const int what = d.upto(5);
  if (what <= 1) {  // a box: of six quadrangles, or of twelve triangles
    G4ThreeVector c[8];
    for (int i = 0; i < 8; ++i) { c[i] = off + G4ThreeVector(i & 1 ? x : -x, i & 2 ? y : -y, i & 4 ? z : -z); }
    const int f[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    for (const auto& q : f) {
      if (what == 0) { quad(c[q[0]], c[q[1]], c[q[2]], c[q[3]]); } else { tri(c[q[0]], c[q[1]], c[q[2]]); tri(c[q[0]], c[q[2]], c[q[3]]); }
    }
  } else if (what == 2) {  // four facets, which are not cut into voxels
    const G4ThreeVector a = off, b = off + G4ThreeVector(x, 0, 0), c = off + G4ThreeVector(0, y, 0), e = off + G4ThreeVector(0, 0, z);
    tri(a, c, b); tri(a, b, e); tri(a, e, c); tri(b, c, e);
  } else {  // a dented body of revolution
    const int around = 3 + d.upto(20), rings = 2 + d.upto(8);
    std::vector<std::vector<G4ThreeVector>> r(rings);
    for (int i = 0; i < rings; ++i) {
      const double at = d.in(0.3, 1), h = -z + 2 * z * i / (rings - 1);
      for (int k = 0; k < around; ++k) { r[i].push_back(off + G4ThreeVector(at * x * std::cos(kTurn * k / around), at * y * std::sin(kTurn * k / around), h)); }
    }
    const G4ThreeVector lo = off + G4ThreeVector(0, 0, -z), hi = off + G4ThreeVector(0, 0, z);
    for (int k = 0; k < around; ++k) {
      const int m = (k + 1) % around;
      tri(lo, r[0][m], r[0][k]);
      tri(hi, r[rings - 1][k], r[rings - 1][m]);
      for (int i = 0; i + 1 < rings; ++i) { tri(r[i][k], r[i][m], r[i + 1][m]); tri(r[i][k], r[i + 1][m], r[i + 1][k]); }
    }
  }
  s->SetSolidClosed(true);
  return s;
}

/// Planes along z with an inner and an outer radius, for G4Polycone and G4Polyhedra: steps, holes, tips.
inline void sections(Dice& d, std::vector<double>& z, std::vector<double>& in, std::vector<double>& out) {
  const int n = 2 + d.upto(6);
  const bool hollow = d.one_in(2);
  double at = d.in(-80, -20);
  for (int i = 0; i < n; ++i) {
    double b = d.in(8, 60), a = hollow ? b * d.in(0.05, 0.9) : 0;
    if (hollow && d.one_in(6)) { a = 0; }
    if (d.one_in(8) && !hollow && i > 0 && out.back() > 0) { b = 0; }
    if (i > 0) {
      const bool step = i > 1 && i + 1 < n && z[i - 1] != z[i - 2] && a < out.back() && in.back() < b && d.one_in(3);
      if (!step) { at += d.in(2, 40); }
    }
    z.push_back(at); in.push_back(a); out.push_back(b);
  }
}

inline G4VSolid* solid(int kind, Dice& d, bool from_above = false);

/// @p levels booleans one within the other, on either operand.
inline G4VSolid* boolean(int op, Dice& d, int levels, bool many) {
  // Among many operands none with more than six faces to a line: the port refuses a boolean that a line can cross more than 128 times (V1260).
  const auto plain = [&d, many] {
    int kind = d.upto(kMeshKind);
    if (many && (kind == 8 || kind == 9 || kind == 15 || kind == 16)) { kind = 5; }
    return solid(kind, d);
  };
  G4VSolid* a = levels > 1 ? boolean(d.upto(3), d, d.one_in(2) ? levels - 1 : 1, many) : plain();
  G4VSolid* b = levels > 1 ? boolean(d.upto(3), d, levels - 1, many) : plain();
  G4RotationMatrix* turn = nullptr;
  if (d.one_in(1.5)) { turn = new G4RotationMatrix; turn->rotateX(d.in(0, 6)); turn->rotateY(d.in(0, 6)); turn->rotateZ(d.in(0, 6)); }
  const double r = op == 2 ? 10 : 40;
  const G4ThreeVector at(d.in(-r, r), d.in(-r, r), d.in(-r, r));
  if (op == 0) { return new G4UnionSolid("union", a, b, turn, at); }
  if (op == 1) { return new G4SubtractionSolid("subtraction", a, b, turn, at); }
  return new G4IntersectionSolid("intersection", a, b, turn, at);
}

/// @p from_above: the planes of a polycone or a polyhedra are given with falling z, the same solid.
inline G4VSolid* solid(int kind, Dice& d, bool from_above) {
  const double x = d.in(3, 60), y = d.in(3, 60), z = d.in(3, 60);
  double start, part;
  switch (kind) {
    case 0: return new G4Box("s", x, y, z);
    case 1: return new G4Trd("s", x, d.in(3, 60), y, d.in(3, 60), z);
    case 2: return new G4Para("s", x, y, z, d.in(-0.8, 0.8), d.in(0, 0.8), d.in(0, 6));
    case 3: {  // the far face a smaller copy of the near one, so that the sides are planes
      const double k = d.in(0.3, 1.5), w = d.in(3, 60), tilt = d.in(-0.6, 0.6);
      return new G4Trap("s", z, d.in(0, 0.6), d.in(0, 6), y, x, w, tilt, k * y, k * x, k * w, tilt);
    }
    case 4: {
      const G4ThreeVector a(d.in(-40, 0), d.in(-40, 0), d.in(-40, 0));
      return new G4Tet("s", a, a + G4ThreeVector(x, d.in(0, 9), d.in(0, 9)), a + G4ThreeVector(d.in(0, 9), y, d.in(0, 9)), a + G4ThreeVector(d.in(0, 9), d.in(0, 9), z));
    }
    case 5: wedge(d, start, part); return new G4Tubs("s", d.one_in(2) ? 0 : x * d.in(0.05, 0.95), x, z, start, part);
    case 6: {
      wedge(d, start, part);
      const bool hollow = d.one_in(2);
      const double w = d.one_in(5) ? 0 : d.in(3, 60);
      return new G4Cons("s", hollow ? x * d.in(0, 0.95) : 0, x, hollow ? w * d.in(0.05, 0.95) : 0, w, z, start, part);
    }
    case 7: return new G4Orb("s", x);
    case 8: {
      wedge(d, start, part);
      double from = 0, open = kPi;
      const int cut = d.upto(4);
      if (cut == 1) { open = d.in(0.1, 3); }
      if (cut == 2) { from = d.in(0.1, 3); open = kPi - from; }
      if (cut == 3) { from = d.in(0.1, 2.5); open = d.in(0.1, 3.1 - from); }
      return new G4Sphere("s", d.one_in(2) ? 0 : x * d.in(0.05, 0.95), x, start, part, from, open);
    }
    case 9: wedge(d, start, part); return new G4Torus("s", d.one_in(2) ? 0 : x * d.in(0.05, 0.95), x, x + d.in(1, 60), start, part);
    case 10: return new G4EllipticalTube("s", x, y, z);
    case 11: {
      double lo = 0, hi = 0;  // no cut
      if (d.one_in(1.5)) { lo = z * d.in(-1.2, 0.6); hi = lo + (z - lo) * d.in(0.1, 1.2); }
      return new G4Ellipsoid("s", x, y, z, lo, hi);
    }
    case 12: return new G4EllipticalCone("s", x / 60, y / 60, z, z * d.in(0.1, 1));
    case 13: return new G4Paraboloid("s", z, d.one_in(4) ? 0 : x * d.in(0.05, 0.9), x);
    case 14: {
      const double in = d.one_in(3) ? 0 : x * d.in(0.1, 0.8), wide = d.one_in(5) ? 0 : d.in(0, 0.7);
      return new G4Hype("s", in, x, d.one_in(3) ? 0 : wide * d.in(0.1, 0.9), wide, z);
    }
    case 15: case 16: {
      std::vector<double> at, in, out;
      sections(d, at, in, out);
      if (from_above && d.one_in(3)) {  // two that G4GeomTools::TriangulatePolygon gives up from below and not from above, or the other way: their extents are far apart
        if (d.one_in(2)) { at = {-28, -22, -22, 6, 39, 67}; in = {0, 16, 6, 12, 0, 0}; out = {29, 60, 26, 36, 28, 39}; } else { at = {-17, 20, 25, 25, 36}; in = {13, 13, 0, 0, 0}; out = {35, 26, 23, 29, 45}; }
      }
      if (from_above) { std::reverse(at.begin(), at.end()); std::reverse(in.begin(), in.end()); std::reverse(out.begin(), out.end()); }
      wedge(d, start, part);
      const int n = static_cast<int>(at.size());
      if (kind == 15) { return new G4Polycone("s", start, part, n, at.data(), in.data(), out.data()); }
      return new G4Polyhedra("s", start, kTurn, 3 + d.upto(10), n, at.data(), in.data(), out.data());
    }
    case 17: return facets(d);
    case 18: case 19: case 20: return boolean(kind - 18, d, 1, false);
    default: {
      const int levels = 2 + d.upto(3);
      return boolean(d.upto(3), d, levels, levels > 2);
    }
  }
}

inline Dice dice_of(int kind, int number, int seed) { return Dice{static_cast<unsigned long long>(seed) * 1000003u + static_cast<unsigned long long>(kind) * 100000007u + static_cast<unsigned long long>(number) * 7919u}; }

// ---------------------------------------------------------------- the geometries

inline G4LogicalVolume* log(G4VSolid* s, const char* name, G4Material* m) { return new G4LogicalVolume(s, m, name); }
constexpr int kNumWorlds = 3;

/// 0: placed volumes, daughters of daughters among them; 1: replicas; 2: a phantom, whose cells `cells` makes.
template <typename Cells>
inline G4VPhysicalVolume* world(int which, Cells&& cells) {
  auto* const m = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
  auto* const top = log(new G4Box("top", 200, 200, 200), "top", m);
  auto* const pv = new G4PVPlacement(nullptr, G4ThreeVector(), top, "top", static_cast<G4LogicalVolume*>(nullptr), false, 0);
  const auto put = [](G4LogicalVolume* v, const G4ThreeVector& at, G4LogicalVolume* in, G4RotationMatrix* r = nullptr) { new G4PVPlacement(r, at, v, v->GetName(), in, false, 0); };
  if (which == 0) {
    G4VSolid* plate = new G4Box("plate", 80, 80, 10);  // 160 mm with four holes, as in a jig
    for (int i = 0; i < 4; ++i) { plate = new G4SubtractionSolid("plate", plate, new G4Tubs("hole", 0, 12, 11, 0, kTurn), nullptr, G4ThreeVector(i & 1 ? 30 : -30, i & 2 ? 30 : -30, 0)); }
    put(log(plate, "plate", m), G4ThreeVector(0, 0, -150), top);
    // A box that touches the sphere around it: along the diagonal the box says less than the sphere, and Geant4 asks the daughters only.
    auto* const ball = log(new G4Orb("ball", 60), "ball", m);
    auto* const heart = log(new G4Box("heart", 34, 34, 34), "heart", m);
    put(log(new G4Tubs("core", 3, 20, 25, 0.5, 4), "core", m), G4ThreeVector(5, 0, 0), heart);
    put(heart, G4ThreeVector(), ball);
    put(ball, G4ThreeVector(-100, 90, 0), top);
    // An angle of facets, and a rod in its corner: within its bounding box and not part of it.
    auto* const angle = new G4TessellatedSolid("angle");
    const double c[6][2] = {{0, 0}, {60, 0}, {60, 10}, {10, 10}, {10, 60}, {0, 60}};
    const auto at = [&c](int i, double z) { return G4ThreeVector(c[i % 6][0], c[i % 6][1], z); };
    for (int i = 0; i < 6; ++i) { angle->AddFacet(new G4QuadrangularFacet(at(i, -40), at(i + 1, -40), at(i + 1, 40), at(i, 40), ABSOLUTE)); }
    const int part[4][3] = {{0, 1, 2}, {0, 2, 3}, {0, 3, 4}, {0, 4, 5}};
    for (const auto& t : part) {
      angle->AddFacet(new G4TriangularFacet(at(t[2], -40), at(t[1], -40), at(t[0], -40), ABSOLUTE));
      angle->AddFacet(new G4TriangularFacet(at(t[0], 40), at(t[1], 40), at(t[2], 40), ABSOLUTE));
    }
    angle->SetSolidClosed(true);
    put(log(angle, "angle", m), G4ThreeVector(60, 40, 0), top);
    put(log(new G4Tubs("rod", 0, 15, 30, 0, kTurn), "rod", m), G4ThreeVector(100, 80, 0), top);
    const double z[4] = {-40, 0, 0, 40}, r0[4] = {0, 0, 10, 10}, r1[4] = {40, 30, 45, 20};
    auto* const turn = new G4RotationMatrix;
    turn->rotateX(1); turn->rotateY(0.4);
    put(log(new G4Polycone("spindle", 0, kTurn, 4, z, r0, r1), "spindle", m), G4ThreeVector(-60, -90, 40), top, turn);
    put(log(new G4Sphere("shell", 30, 50, 0, 5, 0.4, 2), "shell", m), G4ThreeVector(90, -90, 60), top, turn);
  } else if (which == 1) {
    auto* const stack = log(new G4Box("stack", 60, 60, 50), "stack", m);
    auto* const slab = log(new G4Box("slab", 60, 60, 5), "slab", m);
    auto* const bar = log(new G4Box("bar", 10, 60, 5), "bar", m);
    new G4PVReplica("slab", slab, stack, kZAxis, 10, 10);
    new G4PVReplica("bar", bar, slab, kXAxis, 6, 20);
    put(stack, G4ThreeVector(-100, 0, 0), top);
    auto* const drum = log(new G4Tubs("drum", 10, 60, 50, 0, kTurn), "drum", m);
    auto* const piece = log(new G4Tubs("piece", 10, 60, 50, -kTurn / 16, kTurn / 8), "piece", m);
    new G4PVReplica("piece", piece, drum, kPhi, 8, kTurn / 8);
    put(drum, G4ThreeVector(100, 0, 0), top);
  } else {
    cells(top);
  }
  return pv;
}

/// The phantom of world 2: 12 x 10 x 8 cells of 6 x 7 x 9 mm.
constexpr int kNx = 12, kNy = 10, kNz = 8;
constexpr double kHx = 3, kHy = 3.5, kHz = 4.5;
}  // namespace safety_case
