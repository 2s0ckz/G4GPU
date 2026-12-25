// Vectors, rotations, transformations, and volumes in every way a program can place them; the same program for Geant4 11.1.1 (g4_geometry.cc) and for the port
// (tests/test_geometry_api.cu; docs/RISK.md V1206). The numbers go to the last digit. The geometries are looked at along rays: which volumes, which copies, how far.
#include <cmath>
#include <cstdio>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace geometry_case {
using Print = std::function<void(const std::string&)>;

struct Draw {  // the same numbers on both sides
  unsigned long long s;
  double operator()() { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<double>(s >> 11) / 9007199254740992.; }
  double operator()(double a, double b) { const double u = (*this)(); return a + (b - a) * u; }
};

inline std::string str(const char* what, std::initializer_list<double> v) {
  std::string s = what; char t[40];
  for (double x : v) { std::snprintf(t, sizeof t, " %.17g", x); s += t; }
  return s;
}
inline std::string str(const char* what, const G4ThreeVector& v) { return str(what, {v.x(), v.y(), v.z()}); }
inline std::string str(const char* what, const G4RotationMatrix& r) { return str(what, {r.xx(), r.xy(), r.xz(), r.yx(), r.yy(), r.yz(), r.zx(), r.zy(), r.zz()}); }
inline std::string str(const char* what, const G4Transform3D& r) {
  return str(what, {r.xx(), r.xy(), r.xz(), r.dx(), r.yx(), r.yy(), r.yz(), r.dy(), r.zx(), r.zy(), r.zz(), r.dz()});
}

/// Trapezoids whose side faces are planes or not: what the constructor says, up to the dump of the solid. It asks the handler, which lets the program go on.
struct Hears : G4VExceptionHandler {
  std::string all;
  G4bool Notify(const char* origin, const char* code, G4ExceptionSeverity severity, const char* what) override {
    const std::string s = what;
    all += std::string(" | ") + origin + " " + code + " " + std::to_string(static_cast<int>(severity)) + " " + s.substr(0, s.find('\n')) + s.substr(s.find("\nDisc"), s.find(" mm") - s.find("\nDisc"));
    // The four corners are equally far off the plane through their centre, two on either side: which of them is the furthest, and so the sign, is the last bit's.
    for (std::size_t a; (a = all.find(": -")) != std::string::npos;) { all.erase(a + 2, 1); }
    for (char& c : all) { c = c == '\n' ? ' ' : c; }
    return false;
  }
};
inline void traps(const Print& print) {
  Draw u{99};
  Hears hears;
  for (int i = 0; i < 400; ++i) {
    const double dz = u(1, 90), theta = u(0, 1), phi = u(0, 6.3), dy1 = u(1, 50), dx1 = u(10, 50), dy2 = u(1, 50), dx3 = u(10, 50), slope = u(-0.15, 0.15), alpha = u(-0.9, 0.9);
    // By turns: planes; one length 1e-3 to 1e-9 mm off, on both sides of the tolerance; another angle; four free lengths.
    const double off = i % 4 == 1 ? std::pow(10., u(-9, -3)) : 0, dx2 = i % 4 == 3 ? u(10, 50) : dx1 + slope * dy1, dx4 = dx3 + slope * dy2 + off;
    const double alpha2 = i % 4 == 2 ? alpha + u(-0.1, 0.1) : alpha;
    hears.all.clear();
    G4Trap t("t" + std::to_string(i), dz, theta, phi, dy1, dx1, dx2, alpha, dy2, dx3, dx4, alpha2);
    print("trap " + std::to_string(i) + hears.all);
    hears.all.clear();
    t.SetAllParameters(dz, theta, phi, dy2, dx3, dx4, alpha2, dy1, dx1, dx2, alpha);
    print("the other way up" + hears.all);
  }
}

inline void vectors(const Print& print, bool with_angles) {
  Draw u{12345};
  std::vector<G4ThreeVector> some = {{0, 0, 0}, {0, 0, 1}, {0, 0, -2}, {1, 0, 0}, {-3, 0, 0}, {0, 4, 0}, {1, 1, 0}, {1e-9, 1e9, 3}};
  for (int i = 0; i < 12; ++i) { some.push_back({u(-10, 10), u(-10, 10), u(-10, 10)}); }
  for (std::size_t i = 0; i < some.size(); ++i) {
    const G4ThreeVector a = some[i], b = some[(i + 1) % some.size()];
    const double c = u(0.1, 7);
    print(str("sums", {a.mag(), a.mag2(), a.perp(), a.perp2(), a.r(), a.rho(), a.dot(b), a * b, a.cosTheta(), a.cos2Theta(), a.cosTheta(b), a.perp2(b), a.perp(b), a.diff2(b)}));
    print(str("unit", a.unit()) + str(" cross", a.cross(b)) + str(" orthogonal", a.orthogonal()));
    print(str("scaled", a * c) + str(" by", a / c) + str(" from left", c * a) + str(" minus", -a) + str(" plus", a + b) + str(" less", a - b));
    G4ThreeVector v = a; v += b; v *= c; v -= a; v /= c;
    print(str("in place", v) + (v == a ? " same" : " other") + (a != b ? " unequal" : " equal") + (a < b ? " less" : " not less") + (a > b ? " more" : " not more"));
    if (b.mag2() > 0) { print(str("project", a.project(b)) + str(" rest", a.perpPart(b))); }
    if (a.mag2() > 0) { v = a; v.setMag(c); print(str("setMag", v)); }
    v = a; v.setPerp(c); v[2] = v[0] + v(1); print(str("setPerp", v) + (a.isNear(b, 2) ? " near" : " far") + str("", {a.howNear(b)}));
    if (!with_angles) { continue; }
    const double w = u(-7, 7);
    print(str("angles", {a.theta(), a.phi(), a.angle(b), a.theta(b), a.deltaPhi(b)}));
    v = a; v.rotateX(w); print(str("rotateX", v)); v.rotateY(w); print(str("rotateY", v)); v.rotateZ(w); print(str("rotateZ", v));
    if (b.mag2() > 0) { v = a; v.rotateUz(b.unit()); print(str("rotateUz", v)); v.rotate(w, b); print(str("rotate", v)); v.rotate(b, w); print(str("rotate the other", v)); }
    v = a; v.setTheta(w); print(str("setTheta", v)); v.setPhi(w); print(str("setPhi", v));
    v.setRThetaPhi(c, w, c); print(str("setRThetaPhi", v)); v.setRhoPhiZ(c, w, c); print(str("setRhoPhiZ", v));
  }
  std::ostringstream o;
  o << some[9] << some[2] << 7. / 3; print(o.str());

  if (!with_angles) { return; }
  G4RotationMatrix r, whole;
  for (int i = 0; i < 12; ++i) {
    const G4ThreeVector a = some[8 + i], b = some[7 + i], c = a.cross(b);
    const double w = u(-7, 7), x = u(-7, 7), y = u(0, 3);
    r.rotateX(w); print(str("matrix X", r)); r.rotateY(x); print(str("matrix Y", r)); r.rotateZ(y); print(str("matrix Z", r));
    r.rotate(w, a); print(str("matrix axis", r)); r.rotate(x, &b);
    print(str("on a vector", r * a) + str(" ", r(b)) + str(" ", r.colX()) + str(" cols", r.colY()) + str(" ", r.colZ()) + str(" rows", r.rowX()) + str(" ", r.rowY()) + str(" ", r.rowZ()));
    print(str("inverse", r.inverse()) + (r == r.inverse().inverse() ? " same" : " other") + (r.isIdentity() ? " identity" : ""));
    print(str("angles of it", {r.phiX(), r.phiY(), r.phiZ(), r.thetaX(), r.thetaY(), r.thetaZ(), r(1, 2), r(2, 0)}));
    double angle; G4ThreeVector axis; r.getAngleAxis(angle, axis); print(str("angle and axis", {angle}) + str("", axis));
    const G4RotationMatrix e(w, y, x), f(a, x), g(a.unit(), b.unit(), c.unit()), h(a.unit(), c.cross(a).unit(), c.unit());
    print(str("Euler", e)); print(str("about", f)); print(str("columns", g)); print(str("straight columns", h));
    G4RotationMatrix k = e * f; print(str("product", k)); k *= g; print(str("product in place", k)); k.transform(e); print(str("transform", k)); k.invert(); print(str("invert", k));
    k.setRows(a.unit(), c.cross(a).unit(), c.unit()); print(str("rows", k)); k.set(x, y, w); print(str("set", k));
    G4ThreeVector v = a; v *= e; v.transform(f); print(str("vector", v));
    whole = r;

    const G4Transform3D s(e, a), t(f, b), p = s * t, q = p.inverse();
    print(str("transformation", p)); print(str("its inverse", q)); print(str("its rotation", p.getRotation()) + str(" shift", p.getTranslation()));
    print(str("simple ones", G4RotateX3D(w) * G4RotateY3D(x) * G4RotateZ3D(y)) + str(" ", G4Translate3D(a) * G4Rotate3D(w, b)) + str(" ", G4Rotate3D(e) * G4TranslateX3D(w) * G4TranslateY3D(x) * G4TranslateZ3D(y)));
    print(str("mirrors", G4ReflectX3D(w) * G4ReflectY3D(x) * G4ReflectZ3D(y)));
    print(std::string(s == t ? "same" : "other") + (p.isNear(q.inverse(), 1e-9) ? " near" : " far") + str("", {p(0, 3), p(3, 3), p(3, 0)}));
  }
  std::ostringstream m;
  m << whole << 7. / 3; print(m.str());
}

inline G4Material* matter(int i) {
  static G4Material* m[3] = {new G4Material("light", 6, 12 * g / mole, 1 * g / cm3), new G4Material("heavy", 82, 207 * g / mole, 11 * g / cm3), new G4Material("gas", 7, 14 * g / mole, 1.2 * mg / cm3)};
  return m[i];
}

struct Chambers : G4VPVParameterisation {  // tubes that grow, turned and of two materials; every fifth copy is a ball
  void ComputeTransformation(const G4int i, G4VPhysicalVolume* pv) const override {
    pv->SetTranslation({0, 2. * i, -450. + 100. * i});
    pv->SetRotation(turned[i % 3]);
  }
  using G4VPVParameterisation::ComputeDimensions;
  void ComputeDimensions(G4Tubs& t, const G4int i, const G4VPhysicalVolume*) const override {
    t.SetInnerRadius(5 + i); t.SetOuterRadius(50 + 10 * i); t.SetZHalfLength(20 + i); t.SetStartPhiAngle(0.3 * i); t.SetDeltaPhiAngle(4. + 0.2 * i);
  }
  G4VSolid* ComputeSolid(const G4int i, G4VPhysicalVolume* pv) override { return i % 5 == 4 ? ball : pv->GetName() == "chamber" ? tube : nullptr; }
  G4Material* ComputeMaterial(const G4int i, G4VPhysicalVolume*, const G4VTouchable*) override { return matter(i % 2); }
  G4VSolid* ball = new G4Orb("ball", 40);
  G4VSolid* tube = nullptr;
  G4RotationMatrix* turned[3] = {nullptr, new G4RotationMatrix, new G4RotationMatrix};
};

struct Boxes : G4VPVParameterisation {
  void ComputeTransformation(const G4int i, G4VPhysicalVolume* pv) const override { pv->SetTranslation({-90. + 60. * (i % 4), -80. + 80. * (i / 4), 0}); }
  using G4VPVParameterisation::ComputeDimensions;
  void ComputeDimensions(G4Box& b, const G4int i, const G4VPhysicalVolume*) const override { b.SetXHalfLength(10 + i); b.SetYHalfLength(30); b.SetZHalfLength(30 + 5 * i); }
};

/// Sets @p looked_at to the logical volumes whose masses are asked for.
inline G4VPhysicalVolume* build(int which, std::vector<G4LogicalVolume*>& looked_at) {
  auto* const world_lv = new G4LogicalVolume(new G4Box("world", 600, 600, 600), matter(2), "world");
  auto* const world = new G4PVPlacement(nullptr, G4ThreeVector(), world_lv, "world", nullptr, false, 0);
  looked_at = {world_lv};
  if (which == 0) {  // the four constructors of a placement, and a matrix that is turned after its use
    auto* const block = new G4LogicalVolume(new G4Box("block", 60, 90, 30), matter(0), "block");
    auto* const core = new G4LogicalVolume(new G4Trd("core", 20, 40, 10, 30, 25), matter(1), "core");
    auto* const r = new G4RotationMatrix; r->rotateX(0.4); r->rotateZ(1.1);
    G4RotationMatrix turned; turned.rotateY(-0.7);
    new G4PVPlacement(r, G4ThreeVector(-200, 0, 100), block, "one", world_lv, false, 1);
    new G4PVPlacement(G4Transform3D(turned, G4ThreeVector(200, 0, 100)), block, "two", world_lv, false, 2);
    new G4PVPlacement(r, G4ThreeVector(-200, 0, -200), "three", block, world, false, 3);
    new G4PVPlacement(G4Transform3D(turned, G4ThreeVector(200, 0, -200)), "four", block, world, false, 4);
    new G4PVPlacement(G4Translate3D(0, 0, 300) * G4RotateX3D(0.5) * G4RotateZ3D(0.25), block, "five", world_lv, false, 5);
    new G4PVPlacement(nullptr, G4ThreeVector(0, 20, 0), core, "core", block, false, 6);
    r->rotateX(0.3);
    auto* const later = new G4PVPlacement(nullptr, G4ThreeVector(), core, "later", world_lv, false, 7);
    later->SetTranslation(G4ThreeVector(0, 200, -50)); later->SetRotation(r); later->SetCopyNo(8);
    core->SetMaterial(matter(2));
    looked_at.push_back(block);
  } else if (which == 1) {  // layers of two plates, as in many calorimeters, inside a turned box
    auto* const r = new G4RotationMatrix; r->rotateY(0.2);
    auto* const calor = new G4LogicalVolume(new G4Box("calor", 100, 100, 150), matter(2), "calor");
    auto* const layer = new G4LogicalVolume(new G4Box("layer", 100, 100, 15), matter(2), "layer");
    auto* const plate = new G4LogicalVolume(new G4Box("plate", 100, 100, 10), matter(1), "plate");
    auto* const strip = new G4LogicalVolume(new G4Box("strip", 100, 5, 5), matter(0), "strip");
    auto* const gap = new G4LogicalVolume(new G4Box("gap", 100, 100, 5), matter(2), "gap");
    auto* const cell = new G4LogicalVolume(new G4Box("cell", 20, 5, 5), matter(0), "cell");
    new G4PVPlacement(r, G4ThreeVector(30, 0, 0), calor, "calor", world_lv, false, 0);
    new G4PVReplica("layer", layer, calor, kZAxis, 10, 30);
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -5), plate, "plate", layer, false, 0);
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 10), gap, "gap", layer, false, 0);
    new G4PVReplica("strip", strip, gap, kYAxis, 20, 10);
    new G4PVReplica("cell", cell, strip, kXAxis, 5, 40, 3);
    looked_at.insert(looked_at.end(), {calor, layer, gap});
  } else if (which == 2) {  // slices of a tube with rings, and sectors with a ball in each
    auto* const tube = new G4LogicalVolume(new G4Tubs("tube", 10, 90, 100, 0, twopi), matter(0), "tube");
    auto* const slice = new G4LogicalVolume(new G4Tubs("slice", 10, 90, 20, 0, twopi), matter(0), "slice");
    auto* const ring = new G4LogicalVolume(new G4Tubs("ring", 0, 20, 20, 0, twopi), matter(1), "ring");
    auto* const wheel = new G4LogicalVolume(new G4Tubs("wheel", 20, 120, 40, 0.5, 3.), matter(0), "wheel");
    auto* const sector = new G4LogicalVolume(new G4Tubs("sector", 20, 120, 40, -0.25, 0.5), matter(0), "sector");
    auto* const ball = new G4LogicalVolume(new G4Orb("ball", 15), matter(1), "ball");
    new G4PVPlacement(nullptr, G4ThreeVector(0, 150, 0), tube, "tube", world_lv, false, 0);
    auto* const slices = new G4PVReplica("slice", slice, tube, kZAxis, 5, 40);
    new G4PVReplica("ring", ring, slices, kRho, 4, 20, 10);
    auto* const r = new G4RotationMatrix; r->rotateX(1.2);
    new G4PVPlacement(r, G4ThreeVector(0, -150, 0), wheel, "wheel", world_lv, false, 0);
    new G4PVReplica("sector", sector, wheel, kPhi, 6, 0.5, 0.5);
    new G4PVPlacement(nullptr, G4ThreeVector(80, 0, 5), ball, "ball", sector, false, 0);
    looked_at.insert(looked_at.end(), {tube, slice, wheel});
  } else {
    auto* const p = new Chambers; p->turned[1]->rotateX(0.2); p->turned[2]->rotateY(-0.3);
    auto* const hall = new G4LogicalVolume(new G4Box("hall", 300, 300, 550), matter(2), "hall");
    p->tube = new G4Tubs("chamber", 0, 1, 1, 0, 1);
    auto* const chamber = new G4LogicalVolume(p->tube, matter(0), "chamber");
    auto* const hall_pv = new G4PVPlacement(nullptr, G4ThreeVector(-250, 0, 0), hall, "hall", world_lv, false, 0);
    new G4PVParameterised("chamber", chamber, hall_pv, kZAxis, 10, p);
    auto* const box = new G4LogicalVolume(new G4Box("frame", 130, 130, 100), matter(2), "frame");
    auto* const b = new G4LogicalVolume(new G4Box("b", 1, 1, 1), matter(1), "b");
    new G4PVPlacement(nullptr, G4ThreeVector(300, 0, 0), box, "frame", world_lv, false, 0);
    new G4PVParameterised("b", b, box, kUndefined, 12, new Boxes);
    looked_at.insert(looked_at.end(), {hall, box});
  }
  return world;
}

/// Follows a ray from a point along a direction and says where it goes.
using Follow = std::function<std::string(G4ThreeVector, G4ThreeVector)>;
inline void rays(int which, const Follow& follow, const Print& print) {
  Draw u{777ull + which};
  for (int i = 0; i < 150; ++i) {
    // Aimed at the middle region: most rays that start and end anywhere miss everything.
    const G4ThreeVector from(u(-590, 590), u(-590, 590), u(-590, 590)), to(u(-250, 250), u(-180, 180), u(-220, 220));
    print("ray " + std::to_string(which) + "." + std::to_string(i) + follow(from, (to - from).unit()));
  }
}
inline void step(std::string& s, const std::string& name, int copy, double at) {
  char t[60];
  std::snprintf(t, sizeof t, " %.5f %s", at, name.c_str());
  s += t; s += "#" + std::to_string(copy);
}
inline void masses(const std::vector<G4LogicalVolume*>& lv, const Print& print) {
  for (G4LogicalVolume* l : lv) {
    char t[200];
    std::snprintf(t, sizeof t, "mass of %s %.10g, without what is in it %.10g, volume %.10g, daughters %d, %s", l->GetName().c_str(), l->GetMass(true) / kg, l->GetMass(true, false) / kg,
                  l->GetSolid()->GetCubicVolume(), static_cast<int>(l->GetNoDaughters()), l->GetSolid()->GetEntityType().c_str());
    print(t);
  }
}
/// How a volume looks and which detector it has: what is set and what is asked. A null pointer means that there is none.
inline void looks(const Print& print) {
  const auto say = [&print](const char* what, const G4VisAttributes* v) {
    if (v == nullptr) { print(std::string(what) + " none"); return; }
    char t[200];
    const G4Colour& c = v->GetColour();
    std::snprintf(t, sizeof t, "%s visible %d %d colour %g %g %g %g forced %d %d wide %g line %d edges %d parts %d", what, v->IsVisible(), v->IsDaughtersInvisible(), c.GetRed(), c.GetGreen(),
                  c.GetBlue(), c.GetAlpha(), v->IsForceDrawingStyle(), int(v->GetForcedDrawingStyle()), v->GetLineWidth(), int(v->GetLineStyle()), v->IsForcedAuxEdgeVisible(),
                  v->GetForcedLineSegmentsPerCircle());
    print(t);
  };
  auto* const lv = new G4LogicalVolume(new G4Box("seen", 1, 2, 3), matter(0), "seen");
  say("at first", lv->GetVisAttributes());
  G4VisAttributes given(G4Colour::Brown());
  lv->SetVisAttributes(given);
  given.SetVisibility(false); given.SetColour(G4Colour::Red());
  say("a copy", lv->GetVisAttributes());
  G4VisAttributes mine(G4Color(0.1, 0.2, 0.3, 0.4));
  lv->SetVisAttributes(&mine);
  mine.SetForceSolid(); mine.SetLineWidth(2); mine.SetLineStyle(G4VisAttributes::dashed); mine.SetDaughtersInvisible();
  say("changed afterwards", lv->GetVisAttributes());
  mine.SetForceSolid(false); mine.SetForceAuxEdgeVisible(); mine.SetForceLineSegmentsPerCircle(24); mine.SetColour(1, 0, 0.5);
  say("solid no more", lv->GetVisAttributes());
  mine.SetForceWireframe(); mine.SetForceSolid(false); mine.SetColor(0, 1, 0, 0.5);
  say("wires no more", lv->GetVisAttributes());
  lv->SetVisAttributes(G4VisAttributes::GetInvisible());
  say("invisible", lv->GetVisAttributes());
  for (const char* name : {"brown", "Magenta", "GREY", "ochre"}) {
    G4Colour c(0.5, 0.25, 0.125);
    const bool known = G4Colour::GetColour(name, c);
    const G4VisAttributes v(c);
    say(known ? name : "unknown", &v);
  }
  G4ThreeVector by(1, 2, 3); by(1) = 5;
  print("by number " + std::to_string(by(0)) + " " + std::to_string(by[1]) + " " + std::to_string(const_cast<const G4ThreeVector&>(by)(2)) +
        (G4VVisManager::GetConcreteInstance() == nullptr ? " nobody draws" : ""));
  auto* const a = new G4MultiFunctionalDetector("a");
  auto* const b = new G4MultiFunctionalDetector("b");
  const auto has = [&](const char* what) { print(std::string(what) + (lv->GetSensitiveDetector() == nullptr ? " none" : " " + lv->GetSensitiveDetector()->GetName())); };
  has("detector"); lv->SetSensitiveDetector(a); has("detector"); lv->SetSensitiveDetector(b); has("another"); lv->SetSensitiveDetector(nullptr); has("taken away");
  auto* const with = new G4LogicalVolume(new G4Box("with", 1, 2, 3), matter(0), "with", nullptr, a, nullptr, false);
  print("in the constructor " + with->GetSensitiveDetector()->GetName() + " " + std::to_string(with->IsToOptimise()) + " " + std::to_string(lv->IsToOptimise()));
}
}  // namespace geometry_case
