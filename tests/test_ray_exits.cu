// Every solid is entered and left by rays, step by step as a track goes (step_to_boundary, the push, resolve_after_step), in double, the transport's precision. Host only.
//
// Of each piece of the way seven points are asked for their volume and material (locate, material_at), which know nothing of the steps. A ray that does not end at the
// world's face is lost. Until V1207 that happened behind the phi faces of a solid of more than 100 mm radius and at one exit in some ten thousand of any curved or slanted
// one, and a daughter flush with its mother was not met at all (docs/RISK.md V1207).
//
//   test_ray_exits [rays]   G4GPU_RAYS_SEED=n other rays, G4GPU_RAYS_EVEN=1 uniform ones only
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "g4/G4Flatten.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4Solids.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4SystemOfUnits.hh"

using namespace g4gpu;
namespace {
int fails = 0;
struct Draw {
  unsigned long long s;
  double operator()(double a, double b) { s = s * 6364136223846793005ull + 1442695040888963407ull; return a + (b - a) * (static_cast<double>(s >> 11) / 9007199254740992.); }
};

/// @p build fills the world, a box of 600 mm half length. Rays go from anywhere in it to a point within @p reach of the middle; one in four is parallel to an axis and one in four nearly so,
/// for a daughter's faces are often that way and a grazing ray leaves by the last digits.
///
/// Every way is gone twice: as it is, and with the last bit of each coordinate moved at random after each step, as another order of additions or contracted ones may do on a card.
void rays(const char* name, double reach, int n, const std::function<void(G4LogicalVolume*)>& build) {
  G4VPhysicalVolume::Registry().clear();
  G4LogicalVolume::Registry().clear();
  static auto* const air = new G4Material("air", 7, 14 * g / mole, 1 * mg / cm3);
  auto* const world = new G4LogicalVolume(new G4Box("world", 600, 600, 600), air, "world");
  new G4PVPlacement(nullptr, G4ThreeVector(), world, "world", nullptr, false, 0);
  build(world);
  const g4::FlatScene s = g4::flatten();
  geom::Geometry<double> g{};
  g.volumes = s.volumes.data(); g.n_volumes = static_cast<int>(s.volumes.size()); g.world = s.world; g.store = s.pool.store(); g.voxels = s.pool.voxel_store();
  const bool even = std::getenv("G4GPU_RAYS_EVEN") != nullptr;  // anywhere and any way only, to count what a run would meet
  const char* const seed = std::getenv("G4GPU_RAYS_SEED");
  for (const bool shaken : {false, true}) {
    Draw bit{815};
    Draw u{seed != nullptr ? std::strtoull(seed, nullptr, 10) : 4711};
    long lost = 0, wrong = 0, pieces = 0, long_ones = 0, most = 0;
    for (int i = 0; i < n; ++i) {
      Vec3<double> p{u(-599, 599), u(-599, 599), u(-599, 599)};
      const Vec3<double> to{u(-reach, reach), u(-reach, reach), u(-reach, reach)};
      Vec3<double> d = to - p;
      if (even ? i % 2 != 0 : i % 4 != 0) {
        const int k = i / 4 % 3, kind = even ? 3 : i % 4;
        const double a = kind == 1 ? 0 : kind == 2 ? std::pow(10., u(-9, -1)) : 1;
        p = {k == 0 ? p.x : to.x, k == 1 ? p.y : to.y, k == 2 ? p.z : to.z};
        if (kind == 3) { p = to; }  // from within, anywhere
        d = kind == 3 ? Vec3<double>{u(-1, 1), u(-1, 1), u(-1, 1)} : Vec3<double>{k == 0 ? 1 : a * u(-1, 1), k == 1 ? 1 : a * u(-1, 1), k == 2 ? 1 : a * u(-1, 1)};
      }
      d = normalize(d);
      int v = geom::locate(g, p), steps = 0;
      while (v != geom::kOutsideWorld) {
        int next = 0;
        const double l = geom::step_to_boundary(g, v, p, d, next);
        if (l > 1e29) { ++lost; if (lost <= 3) { std::printf("    lost in %s from %.12g %.12g %.12g along %.12g %.12g %.12g\n", s.names[static_cast<std::size_t>(v)].c_str(), p.x, p.y, p.z, d.x, d.y, d.z); } break; }
        if (++steps > 20000) { ++long_ones; break; }
        if (l > 1e-4) {  // in a shorter piece the middle is within the bands of the surfaces
          ++pieces;
          // A voxel grid is one volume of many materials: the whole piece must have that of its beginning.
          const int stuff = geom::material_at(g, v, p);
          int there = v;
          bool other = false;
          for (int k = 1; k < 8 && !other; ++k) {
            const Vec3<double> q = p + (0.125 * k * l) * d;
            there = geom::locate(g, q);
            other = there != v || geom::material_at(g, there, q) != stuff;
          }
          if (other && ++wrong <= 3) {
            std::printf("    %.9g mm in %s that are in %s, from %.12g %.12g %.12g along %.12g %.12g %.12g\n", l, s.names[static_cast<std::size_t>(v)].c_str(),
                        there < 0 ? "nothing" : s.names[static_cast<std::size_t>(there)].c_str(), p.x, p.y, p.z, d.x, d.y, d.z);
          }
        }
        p = p + (l + geom::kPushDistance<double>()) * d;
        if (shaken) { for (double* x : {&p.x, &p.y, &p.z}) { const double r = bit(0, 3); *x = r < 1 ? *x : std::nextafter(*x, r < 2 ? 1e9 : -1e9); } }
        v = geom::resolve_after_step(g, next, p);
      }
      most = std::max<long>(most, steps);
    }
    const bool ok = lost == 0 && wrong == 0 && long_ones == 0;
    std::printf("  %-4s %-46s%s %d rays, %ld pieces: %ld lost, %ld in the wrong volume, %ld without an end, %ld steps at most\n", ok ? "ok" : "FAIL", name, shaken ? " shaken" : "       ", n, pieces, lost,
                wrong, long_ones, most);
    std::fflush(stdout);
    fails += !ok;
  }
}

/// Tracks on a slanted face, going out nearly along it: 1e-10 to 0.1 rad. No ray from elsewhere meets a face so flat, but what is made on the face or scattered there can. A photon of a
/// run on lead went 20,000 steps of 1e-7 mm along the trapezoid of example B1 (docs/RISK.md V1030). @p out points out of the solid.
/// Every row twice, the second time far from the origin: there the last digit of a coordinate is larger than what the push does across the face (P63).
void grazing(const char* name, G4VSolid* solid, int n, const std::function<void(Draw&, Vec3<double>&, Vec3<double>&, Vec3<double>&)>& on_face, int allowed = 10) {
  static auto* const air = new G4Material("air", 7, 14 * g / mole, 1 * mg / cm3);
  for (const bool moved : {false, true}) {
    G4VPhysicalVolume::Registry().clear();
    G4LogicalVolume::Registry().clear();
    auto* const world = new G4LogicalVolume(new G4Box("world", 600, 600, 600), air, "world");
    auto* const it = new G4LogicalVolume(solid, air, "it");
    new G4PVPlacement(nullptr, G4ThreeVector(), world, "world", nullptr, false, 0);
    const Vec3<double> at = moved ? Vec3<double>{313.7, -210, 470} : Vec3<double>{0, 0, 0};
    new G4PVPlacement(nullptr, G4ThreeVector(at.x, at.y, at.z), it, "it", world, false, 0);
    const g4::FlatScene s = g4::flatten();
    geom::Geometry<double> g{};
    g.volumes = s.volumes.data(); g.n_volumes = static_cast<int>(s.volumes.size()); g.world = s.world; g.store = s.pool.store(); g.voxels = s.pool.voxel_store();
    Draw u{815};
    long most = 0, slow = 0;
    double way = 0;
    for (int i = 0; i < n; ++i) {
      Vec3<double> p, along, out;
      on_face(u, p, along, out);
      p = p + at;
      const Vec3<double> d = normalize(along + std::pow(10., u(-10, -1)) * out);
      const int first = geom::locate(g, p);
      int v = first, steps = 0;
      double l = 0;
      // As long as it is in the solid it was on: the way through the world is what the other rays are for.
      while (v == first && v != s.world && steps < 1000) {
        int next = 0;
        const double t = geom::step_to_boundary(g, v, p, d, next) + geom::kPushDistance<double>();
        l += t;
        p = p + t * d;
        v = geom::resolve_after_step(g, next, p);
        ++steps;
      }
      most = std::max<long>(most, steps);
      slow += steps > allowed;
      way = std::max(way, l);
    }
    // As good as parallel to the face the way ends at another one of the solid, none of which is larger than 400 mm. The cone's way out was once 400 m.
    const bool ok = slow == 0 && way < 400;
    std::printf("  %-4s %-46s%s %d tracks: %ld steps until outside at most, %ld with more than %d, %.3g mm at most\n", ok ? "ok" : "FAIL", name, moved ? " moved" : "      ", n, most, slow, allowed, way);
    std::fflush(stdout);
    fails += !ok;
  }
}
}  // namespace

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 20000;
  static auto* const water = new G4Material("water", 8, 16 * g / mole, 1 * g / cm3);
  // Each solid by itself, and three deep in itself, so that every face of the daughter lies on one of its mother: the innermost must own all of it. The nest is turned by
  // 90 degrees, a matrix whose zeros are 6e-17.
  static auto* const quarter = new G4RotationMatrix(); quarter->rotateX(halfpi);
  const auto alone = [n](const char* name, double reach, G4VSolid* solid, int fewer = 1) {
    rays(name, reach, n / fewer, [solid](G4LogicalVolume* w) { new G4PVPlacement(nullptr, G4ThreeVector(3, -7, 11), new G4LogicalVolume(solid, water, "it"), "it", w, false, 0); });
    rays((std::string(name) + ", 3 deep").c_str(), reach, n / fewer, [solid](G4LogicalVolume* w) {
      auto* const a = new G4LogicalVolume(solid, water, "outer"); auto* const b = new G4LogicalVolume(solid, water, "middle"); auto* const c = new G4LogicalVolume(solid, water, "inner");
      new G4PVPlacement(nullptr, G4ThreeVector(), c, "inner", b, false, 0); new G4PVPlacement(nullptr, G4ThreeVector(), b, "middle", a, false, 0);
      new G4PVPlacement(quarter, G4ThreeVector(3, -7, 11), a, "outer", w, false, 0);
    });
  };
  alone("G4Box", 60, new G4Box("s", 50, 40, 30));
  alone("G4Trd", 60, new G4Trd("s", 20, 50, 30, 40, 30));
  alone("G4Para", 60, new G4Para("s", 30, 40, 30, 0.3, 0.2, 0.7));
  alone("G4Trap", 60, new G4Trap("s", 30, 0.2, 0.3, 30, 20, 25, 0.1, 36, 24, 30, 0.1));
  alone("G4Tet", 60, new G4Tet("s", {0, 0, 50}, {-40, -40, -20}, {40, -40, -20}, {0, 50, -20}));
  alone("G4Tubs", 60, new G4Tubs("s", 0, 50, 40, 0, twopi));
  alone("G4Tubs, hollow", 60, new G4Tubs("s", 30, 50, 40, 0, twopi));
  alone("G4Tubs, wedge of 50 mm", 60, new G4Tubs("s", 10, 50, 40, 0.3, 1.3));
  alone("G4Tubs, wedge of 400 mm", 420, new G4Tubs("s", 100, 400, 200, 0.3, 1.3));
  alone("G4Tubs, more than half", 420, new G4Tubs("s", 100, 400, 200, 0.3, 4.3));
  alone("G4Cons", 60, new G4Cons("s", 0, 50, 0, 20, 40, 0, twopi));
  alone("G4Cons, wedge of 400 mm", 420, new G4Cons("s", 100, 400, 50, 200, 200, -0.3, 2));
  alone("G4Orb", 60, new G4Orb("s", 50));
  alone("G4Sphere, a part of 400 mm", 420, new G4Sphere("s", 100, 400, 0.4, 2, 0.5, 1.5));
  alone("G4Torus, a part", 420, new G4Torus("s", 10, 60, 300, 0.4, 2));
  alone("G4Torus, thin", 310, new G4Torus("s", 0, 3, 300, 0, twopi));
  alone("G4EllipticalTube", 60, new G4EllipticalTube("s", 50, 30, 40));
  alone("G4Ellipsoid", 60, new G4Ellipsoid("s", 50, 30, 40, -20, 30));
  alone("G4EllipticalCone", 60, new G4EllipticalCone("s", 0.5, 0.7, 60, 30));
  alone("G4Paraboloid", 60, new G4Paraboloid("s", 40, 20, 50));
  alone("G4Hype", 60, new G4Hype("s", 20, 40, 0.3, 0.4, 40));
  const G4double z[4] = {-40, 0, 0, 50}, in[4] = {10, 10, 0, 0}, out[4] = {30, 50, 40, 20};
  alone("G4Polycone", 60, new G4Polycone("s", 0, twopi, 4, z, in, out));
  const G4double zz[4] = {-200, 0, 0, 250}, i4[4] = {100, 100, 0, 0}, o4[4] = {300, 400, 350, 200};
  alone("G4Polycone, a part of 400 mm", 420, new G4Polycone("s", 0.4, 2, 4, zz, i4, o4));
  alone("G4Polyhedra", 60, new G4Polyhedra("s", 0, twopi, 6, 4, z, in, out));
  // Not a part of the circle: it was right by its own `inside` here and not the shape of Geant4, and is refused (docs/RISK.md V1261).
  alone("G4Polyhedra of 400 mm and 12 sides", 420, new G4Polyhedra("s", 0.4, twopi, 12, 4, zz, i4, o4));
  alone("G4UnionSolid", 60, new G4UnionSolid("s", new G4Tubs("a", 0, 30, 20, 0, twopi), new G4Orb("b", 25), nullptr, G4ThreeVector(20, 0, 10)));
  alone("G4SubtractionSolid", 60, new G4SubtractionSolid("s", new G4Tubs("a", 0, 50, 40, 0, twopi), new G4Tubs("b", 0, 20, 50, 0, twopi), nullptr, G4ThreeVector(10, 0, 0)));
  alone("G4IntersectionSolid", 60, new G4IntersectionSolid("s", new G4Box("a", 40, 40, 40), new G4Orb("b", 50)));
  {
    auto* const mesh = new G4TessellatedSolid("s");  // eight faces, one corner pulled out
    const G4ThreeVector c[6] = {{70, 0, 0}, {0, 40, 0}, {-40, 0, 0}, {0, -40, 0}, {0, 0, 40}, {0, 0, -40}};
    for (int i = 0; i < 4; ++i) {
      mesh->AddFacet(new G4TriangularFacet(c[i], c[(i + 1) % 4], c[4], ABSOLUTE));
      mesh->AddFacet(new G4TriangularFacet(c[(i + 1) % 4], c[i], c[5], ABSOLUTE));
    }
    mesh->SetSolidClosed(true);
    alone("G4TessellatedSolid", 60, mesh);
  }

  const auto lv = [](G4VSolid* s, const char* name) { return new G4LogicalVolume(s, water, name); };
  const auto put = [](G4LogicalVolume* l, G4ThreeVector at, G4LogicalVolume* in_it) { new G4PVPlacement(nullptr, at, l, l->GetName(), in_it, false, 0); };
  // Voxel phantoms: 20 x 16 x 24 cells of three materials in blobs, with runs of equal cells.
  static auto* const bone = new G4Material("bone", 13, 27 * g / mole, 2 * g / cm3);
  static auto* const lung = new G4Material("lung", 7, 14 * g / mole, 0.3 * g / cm3);
  const auto phantom = [](double hx, double hy, double hz) {
    auto* const grid = new G4VoxelGrid("grid", hx, hy, hz, 20, 16, 24);
    grid->SetCellMaterials({water, bone, lung});
    for (int k = 0; k < 24; ++k) { for (int j = 0; j < 16; ++j) { for (int i = 0; i < 20; ++i) {
      const double f = std::sin(0.7 * i) + std::sin(0.9 * j + 1) + std::sin(0.5 * k + 2);
      grid->SetCell(i, j, k, f > 0.8 ? 1 : f < -0.6 ? 2 : 0);
    } } }
    return grid;
  };
  static auto* const turn = new G4RotationMatrix(); turn->rotateX(0.4); turn->rotateZ(0.7);
  rays("a phantom in a large world", 60, n, [&](G4LogicalVolume* w) { put(lv(phantom(50, 40, 60), "phantom"), {3, -7, 11}, w); });
  rays("a phantom, turned", 60, n, [&](G4LogicalVolume* w) {
    new G4PVPlacement(turn, G4ThreeVector(3, -7, 11), lv(phantom(50, 40, 60), "phantom"), "phantom", w, false, 0);
  });
  rays("a phantom that fills its box", 60, n, [&](G4LogicalVolume* w) {
    auto* const box = lv(new G4Box("b", 50, 40, 60), "box"); put(lv(phantom(50, 40, 60), "phantom"), {}, box); put(box, {3, -7, 11}, w);
  });
  rays("a phantom that fills a turned box", 60, n, [&](G4LogicalVolume* w) {
    auto* const box = lv(new G4Box("b", 50, 40, 60), "box"); put(lv(phantom(50, 40, 60), "phantom"), {}, box);
    new G4PVPlacement(turn, G4ThreeVector(3, -7, 11), box, "box", w, false, 0);
  });
  rays("a phantom that fills the world", 600, n, [&](G4LogicalVolume* w) { put(lv(phantom(600, 600, 600), "phantom"), {}, w); });
  rays("a phantom as long as its tube", 60, n, [&](G4LogicalVolume* w) {
    auto* const tube = lv(new G4Tubs("t", 0, 70, 60, 0, twopi), "tube"); put(lv(phantom(40, 40, 60), "phantom"), {}, tube); put(tube, {3, -7, 11}, w);
  });
  // Meshes as an import makes them: a ball of 1280 triangles, and a box of twelve, which can be flush.
  const auto ball = [](double r) {
    auto* const m = new G4TessellatedSolid("m");
    std::vector<double> t;
    const auto on = [r](G4ThreeVector a) { return (r / a.mag()) * a; };
    const std::function<void(G4ThreeVector, G4ThreeVector, G4ThreeVector, int)> split = [&](G4ThreeVector a, G4ThreeVector b, G4ThreeVector c, int more) {
      if (more == 0) { for (const G4ThreeVector& q : {a, b, c}) { t.push_back(q.x()); t.push_back(q.y()); t.push_back(q.z()); } return; }
      const G4ThreeVector ab = on(a + b), bc = on(b + c), ca = on(c + a);
      split(a, ab, ca, more - 1); split(ab, b, bc, more - 1); split(ca, bc, c, more - 1); split(ab, bc, ca, more - 1);
    };
    const G4ThreeVector c[4] = {{r, 0, 0}, {0, r, 0}, {-r, 0, 0}, {0, -r, 0}}, up{0, 0, r}, down{0, 0, -r};
    for (int i = 0; i < 4; ++i) { split(c[i], c[(i + 1) % 4], up, 4); split(c[(i + 1) % 4], c[i], down, 4); }
    m->AddTriangles(t); m->SetSolidClosed(true);
    return m;
  };
  const auto cube = [](double x, double y, double z) {
    auto* const m = new G4TessellatedSolid("m");
    const auto quad = [m](G4ThreeVector a, G4ThreeVector b, G4ThreeVector c, G4ThreeVector d) { m->AddFacet(new G4QuadrangularFacet(a, b, c, d, ABSOLUTE)); };
    const G4ThreeVector p[8] = {{-x, -y, -z}, {x, -y, -z}, {x, y, -z}, {-x, y, -z}, {-x, -y, z}, {x, -y, z}, {x, y, z}, {-x, y, z}};
    quad(p[3], p[2], p[1], p[0]); quad(p[4], p[5], p[6], p[7]); quad(p[0], p[1], p[5], p[4]); quad(p[1], p[2], p[6], p[5]); quad(p[2], p[3], p[7], p[6]); quad(p[3], p[0], p[4], p[7]);
    m->SetSolidClosed(true);
    return m;
  };
  rays("a mesh in a box", 60, n, [&](G4LogicalVolume* w) { auto* const box = lv(new G4Box("b", 60, 60, 60), "box"); put(lv(ball(50), "mesh"), {}, box); put(box, {3, -7, 11}, w); });
  rays("a mesh that fills its box", 60, n, [&](G4LogicalVolume* w) { auto* const box = lv(new G4Box("b", 50, 40, 60), "box"); put(lv(cube(50, 40, 60), "mesh"), {}, box); put(box, {3, -7, 11}, w); });
  rays("a mesh on one face of its box", 60, n, [&](G4LogicalVolume* w) { auto* const box = lv(new G4Box("b", 60, 50, 60), "box"); put(lv(cube(40, 30, 30), "mesh"), {0, 0, -30}, box); put(box, {3, -7, 11}, w); });
  rays("a mesh in the same mesh", 60, n, [&](G4LogicalVolume* w) { auto* const outer = lv(ball(50), "outer"); put(lv(ball(50), "inner"), {}, outer); put(outer, {3, -7, 11}, w); });

  rays("the volumes of example B1", 100, n, [&](G4LogicalVolume* w) {
    auto* const envelope = lv(new G4Box("e", 100, 100, 150), "envelope");
    put(lv(new G4Cons("s1", 0, 20, 0, 40, 30, 0, twopi), "shape 1"), {0, 20, -70}, envelope); put(lv(new G4Trd("s2", 60, 60, 50, 80, 30), "shape 2"), {0, -10, 70}, envelope); put(envelope, {}, w);
  });
  rays("a rod in a pipe of the same length", 60, n, [&](G4LogicalVolume* w) {
    auto* const pipe = lv(new G4Tubs("p", 0, 50, 40, 0, twopi), "pipe");
    put(lv(new G4Tubs("r", 0, 30, 40, 0, twopi), "rod"), {}, pipe); put(pipe, {5, 6, 7}, w);
  });
  // One kind of shared face at a time.
  const auto pair = [&](const char* name, G4VSolid* mother, G4VSolid* daughter, G4ThreeVector at, G4RotationMatrix* turned = nullptr) {
    rays(name, 60, n, [&](G4LogicalVolume* w) {
      auto* const m = lv(mother, "mother");
      new G4PVPlacement(turned, at, lv(daughter, "daughter"), "daughter", m, false, 0); put(m, {5, 6, 7}, w);
    });
  };
  static auto* const about_z = new G4RotationMatrix(); about_z->rotateZ(halfpi);
  pair("a ring on the outer radius", new G4Tubs("m", 10, 50, 40, 0, twopi), new G4Tubs("d", 40, 50, 20, 0, twopi), {});
  pair("a ring on the inner radius", new G4Tubs("m", 10, 50, 40, 0, twopi), new G4Tubs("d", 10, 20, 20, 0, twopi), {});
  pair("a disc on an end face", new G4Tubs("m", 10, 50, 40, 0, twopi), new G4Tubs("d", 20, 40, 10, 0, twopi), {0, 0, 30});
  pair("a wedge on a phi face", new G4Tubs("m", 10, 50, 40, 0.3, 2), new G4Tubs("d", 20, 40, 20, 0.3, 0.5), {});
  pair("a wedge turned onto a phi face", new G4Tubs("m", 10, 50, 40, 0, halfpi), new G4Tubs("d", 20, 40, 20, halfpi, 0.5), {}, about_z);
  pair("a cylinder turned in its like", new G4Tubs("m", 0, 50, 40, 0, twopi), new G4Tubs("d", 0, 50, 40, 0, twopi), {}, about_z);
  pair("a box turned in its like", new G4Box("m", 40, 40, 40), new G4Box("d", 40, 40, 40), {}, quarter);
  pair("a trd on a face of a box", new G4Box("m", 40, 40, 40), new G4Trd("d", 10, 20, 10, 20, 15), {0, 0, 25});
  pair("a ball that touches a box", new G4Box("m", 50, 40, 40), new G4Orb("d", 40), {});
  pair("a tube in a box, end to end", new G4Box("m", 50, 40, 40), new G4Tubs("d", 10, 30, 40, 0, twopi), {});
  pair("a cut box, filled", new G4SubtractionSolid("m", new G4Box("a", 50, 40, 40), new G4Tubs("b", 0, 20, 50, 0, twopi)), new G4Tubs("d", 20, 40, 40, 0, twopi), {});
  rays("slices of a tube", 60, n, [&](G4LogicalVolume* w) {
    auto* const tube = lv(new G4Tubs("p", 0, 50, 40, 0, twopi), "tube");
    for (int i = 0; i < 4; ++i) { put(lv(new G4Tubs("r", 0, 50, 10, 0, twopi), ("slice " + std::to_string(i)).c_str()), {0, 0, -30. + 20 * i}, tube); }
    put(tube, {5, 6, 7}, w);
  });
  rays("a cone in a cone, two balls", 60, n, [&](G4LogicalVolume* w) {
    auto* const outer = lv(new G4Cons("p", 0, 50, 0, 20, 40, 0, twopi), "outer");
    auto* const inner = lv(new G4Cons("p", 0, 50, 0, 20, 40, 0, twopi), "inner");
    put(lv(new G4Trd("t", 10, 5, 10, 5, 40), "trd"), {}, inner); put(inner, {}, outer); put(outer, {5, 6, 40}, w);
    auto* const a = lv(new G4Orb("a", 30), "ball"); put(lv(new G4Orb("b", 30), "same ball"), {}, a); put(a, {0, 0, -40}, w);
  });
  rays("sectors with a turned box", 420, n, [&](G4LogicalVolume* w) {
    auto* const wheel = lv(new G4Tubs("p", 100, 400, 50, 0, twopi), "wheel");
    auto* const sector = lv(new G4Tubs("p", 100, 400, 50, -pi / 8, pi / 4), "sector");
    put(lv(new G4Box("x", 60, 30, 50), "box"), {250, 0, 0}, sector);
    for (int i = 0; i < 8; ++i) { auto* const r = new G4RotationMatrix(); r->rotateZ(-i * pi / 4); new G4PVPlacement(r, G4ThreeVector(), sector, "sector", wheel, false, i); } put(wheel, {5, 6, 40}, w);
  });
  {  // A point put on a phi face, of a gun say, is in the solid, on the face where phi begins as on the other: the last digit of a sine may be a digit outside.
    long off = 0;
    Draw u{99};
    const geom::SolidStore<double> none{};
    for (int i = 0; i < 10000; ++i) {
      geom::Solid<double> s{};
      s.type = geom::SolidType::kTubs;
      s.p[1] = 500; s.p[2] = 10; s.p[3] = u(-3, 3); s.p[4] = u(0.1, 3);
      const double r = u(1, 499);
      for (const double a : {s.p[3], s.p[3] + s.p[4]}) { off += !geom::inside(none, s, Vec3<double>{r * std::cos(a), r * std::sin(a), 0}); }
    }
    std::printf("  %-4s points on the phi faces: %ld of 20000 outside\n", off == 0 ? "ok" : "FAIL", off);
    fails += off != 0;
  }

  // Sisters that share a face, and copies turned by 90 degrees. This list and the shaken run are those of the test of the same name for the hybrid (hybrid/geometry/test).
  const auto turned = [](double x, double y, double z) { auto* const r = new G4RotationMatrix(); r->rotateX(x); r->rotateY(y); r->rotateZ(z); return r; };
  const auto sisters = [&](const char* name, double reach, int count, const std::function<G4VSolid*(int)>& solid, const std::function<G4RotationMatrix*(int)>& turn_of = {}) {
    rays(name, reach, n, [&](G4LogicalVolume* w) {
      for (int i = 0; i < count; ++i) { new G4PVPlacement(turn_of ? turn_of(i) : nullptr, G4ThreeVector(3, -7, 11), lv(solid(i), ("part " + std::to_string(i)).c_str()), "part", w, false, i); }
    });
  };
  rays("sisters: boxes face to face", 100, n, [&](G4LogicalVolume* w) {
    for (int i = 0; i < 27; ++i) { put(lv(new G4Box("b", 20, 30, 25), ("box " + std::to_string(i)).c_str()), {40. * (i % 3 - 1), 60. * (i / 3 % 3 - 1), 50. * (i / 9 - 1)}, w); }
  });
  sisters("sisters: wedges of 400 mm phi to phi", 420, 5, [](int i) { return new G4Tubs("t", 100, 400, 200, 0.3 + i * twopi / 5, twopi / 5); });
  sisters("sisters: a wedge of 400 mm turned five times", 420, 5, [](int) { return new G4Tubs("t", 0, 400, 200, 0.3, twopi / 5); }, [&](int i) { return turned(0, 0, i * twopi / 5); });
  sisters("sisters: parts of a ball of 400 mm", 420, 6, [](int i) { return new G4Sphere("t", 0, 400, i / 2 * twopi / 3, twopi / 3, i % 2 != 0 ? 1.1 : 0, i % 2 != 0 ? pi - 1.1 : 1.1); });
  sisters("sisters: shells and a core", 60, 4, [](int i) { return new G4Tubs("t", 12.5 * i, 12.5 * (i + 1), 40, 0, twopi); });
  sisters("sisters: cones of 400 mm phi to phi", 420, 4, [](int i) { return new G4Cons("t", 50, 400, 20, 200, 200, i * halfpi, halfpi); });
  sisters("sisters: four quarters turned by 90", 420, 4, [](int) { return new G4Tubs("t", 100, 400, 200, 0, halfpi); }, [&](int i) { return turned(0, 0, i * halfpi); });
  const auto slices = [&] {
    auto* const tube = lv(new G4Tubs("p", 0, 50, 40, 0, twopi), "tube");
    for (int i = 0; i < 4; ++i) { put(lv(new G4Tubs("r", 0, 50, 10, 0, twopi), ("slice " + std::to_string(i)).c_str()), {0, 0, -30. + 20 * i}, tube); }
    return tube;
  };
  const auto wheel = [&] {
    auto* const all = lv(new G4Tubs("p", 100, 400, 50, 0, twopi), "wheel");
    auto* const sector = lv(new G4Tubs("p", 100, 400, 50, -pi / 8, pi / 4), "sector");
    put(lv(new G4Box("x", 60, 30, 50), "box"), {250, 0, 0}, sector);
    for (int i = 0; i < 8; ++i) { new G4PVPlacement(turned(0, 0, -i * pi / 4), G4ThreeVector(), sector, "sector", all, false, i); }
    return all;
  };
  rays("3 deep: wedges of 400 mm on one phi", 420, n, [&](G4LogicalVolume* w) {
    auto* const a = lv(new G4Tubs("a", 100, 400, 200, 0.3, 1.3), "a"); auto* const b = lv(new G4Tubs("a", 100, 400, 200, 0.3, 0.9), "b");
    put(lv(new G4Tubs("a", 200, 400, 200, 0.3, 0.4), "c"), {}, b); put(b, {}, a); put(a, {3, -7, 11}, w);
  });
  rays("3 deep: slices in a pipe in a box", 60, n, [&](G4LogicalVolume* w) { auto* const b = lv(new G4Box("b", 50, 50, 40), "box"); put(slices(), {}, b); put(b, {5, 6, 7}, w); });
  rays("3 deep: the wheel in a box", 420, n, [&](G4LogicalVolume* w) { auto* const b = lv(new G4Box("b", 400, 400, 50), "box"); put(wheel(), {}, b); put(b, {5, 6, 40}, w); });
  const auto by_90 = [&](const char* name, double reach, G4RotationMatrix* r, const std::function<G4LogicalVolume*()>& make) {
    rays(name, reach, n, [&](G4LogicalVolume* w) { new G4PVPlacement(r, G4ThreeVector(5, 6, 7), make(), "it", w, false, 0); });
  };
  by_90("by 90: slices of a tube, about y", 60, turned(0, halfpi, 0), slices);
  by_90("by 90: the wheel, about x and z", 420, turned(halfpi, 0, halfpi), wheel);
  by_90("by 90: a wedge from 0 to 90 degrees, about z", 420, turned(0, 0, halfpi), [&] { return lv(new G4Tubs("s", 100, 400, 200, 0, halfpi), "wedge"); });
  by_90("by 90: a phantom that fills its box, about x", 60, turned(halfpi, 0, 0), [&] { auto* const b = lv(new G4Box("b", 50, 40, 60), "box"); put(lv(phantom(50, 40, 60), "phantom"), {}, b); return b; });
  by_90("by 90: a turned box flush in a box", 60, turned(halfpi, 0, 0), [&] {
    auto* const b = lv(new G4Box("b", 50, 40, 30), "box"); new G4PVPlacement(turned(0, 0, halfpi), G4ThreeVector(), lv(new G4Box("i", 40, 50, 30), "inner"), "inner", b, false, 0); return b;
  });
  const double c = 2 / std::sqrt(5.), s5 = 1 / std::sqrt(5.);
  grazing("grazing: the slanted face of B1's trapezoid", new G4Trd("s", 60, 60, 50, 80, 30), n, [&](Draw& u, Vec3<double>& p, Vec3<double>& along, Vec3<double>& out) {
    const double z = u(-29, 29), f = u(0, twopi);
    p = {u(-59, 59), 65 + z / 2, z}; along = {std::cos(f), std::sin(f) * s5, std::sin(f) * c}; out = {0, c, -s5};
  });
  grazing("grazing: its upper end", new G4Trd("s", 60, 60, 50, 80, 30), n, [&](Draw& u, Vec3<double>& p, Vec3<double>& along, Vec3<double>& out) {
    const double f = u(0, twopi);
    p = {u(-59, 59), u(-79, 79), 30}; along = {std::cos(f), std::sin(f), 0}; out = {0, 0, 1};
  });
  grazing("grazing: a box", new G4Box("s", 50, 40, 30), n, [&](Draw& u, Vec3<double>& p, Vec3<double>& along, Vec3<double>& out) {
    const double f = u(0, twopi);
    p = {u(-49, 49), u(-39, 39), 30}; along = {std::cos(f), std::sin(f), 0}; out = {0, 0, 1};
  });
  grazing("grazing: a phantom of 20 x 16 x 24 cells", phantom(50, 40, 30), n, [&](Draw& u, Vec3<double>& p, Vec3<double>& along, Vec3<double>& out) {
    const double f = u(0, twopi);
    p = {u(-49, 49), u(-39, 39), 30}; along = {std::cos(f), std::sin(f), 0}; out = {0, 0, 1};
  }, 40);  // a step a cell
  grazing("grazing: the slanted side of B1's cone", new G4Cons("s", 0, 20, 0, 40, 30, 0, twopi), n, [&](Draw& u, Vec3<double>& p, Vec3<double>& along, Vec3<double>& out) {
    const double z = u(-29, 29), f = u(0, twopi), r = 30 + z / 3, h = u(0, twopi), k = 1 / std::sqrt(10.);
    const Vec3<double> up{std::cos(f) * k, std::sin(f) * k, 3 * k}, round{-std::sin(f), std::cos(f), 0};
    p = {r * std::cos(f), r * std::sin(f), z}; along = std::cos(h) * up + std::sin(h) * round; out = {std::cos(f) * 3 * k, std::sin(f) * 3 * k, -k};
  });
  // Steeper than 45 degrees the wide end of a solid with all lengths larger by the same is inside the solid (P64).
  for (const double b : {0.9, 1.1, 3.5, 10.}) {
    const double dz = 10, mid = 10 * b + 10, len = std::sqrt(1 + b * b);
    // Two in 20,000 needed the look beyond the push on the trapezoid of slope 3.5.
    grazing(("grazing: G4Trd, slope " + std::to_string(b).substr(0, 4)).c_str(), new G4Trd("s", 60, 60, mid - b * dz, mid + b * dz, dz), b == 3.5 ? 20 * n : n,
            [&](Draw& u, Vec3<double>& p, Vec3<double>& along, Vec3<double>& out) {
      const double z = u(-9.9, 9.9), f = u(0, twopi);
      p = {u(-59, 59), mid + b * z, z}; along = {std::cos(f), std::sin(f) * b / len, std::sin(f) / len}; out = {0, 1 / len, -b / len};
    });
    grazing(("grazing: G4Cons, slope " + std::to_string(b).substr(0, 4)).c_str(), new G4Cons("s", 0, mid - b * dz, 0, mid + b * dz, dz, 0, twopi), n,
            [&](Draw& u, Vec3<double>& p, Vec3<double>& along, Vec3<double>& out) {
      const double z = u(-9.9, 9.9), f = u(0, twopi), r = mid + b * z, h = u(0, twopi);
      const Vec3<double> up{std::cos(f) * b / len, std::sin(f) * b / len, 1 / len}, round{-std::sin(f), std::cos(f), 0};
      p = {r * std::cos(f), r * std::sin(f), z}; along = std::cos(h) * up + std::sin(h) * round; out = {std::cos(f) / len, std::sin(f) / len, -b / len};
    });
  }
  // The flat ends of the solids that have no closed form of their own.
  const std::pair<const char*, G4VSolid*> ends[] = {
      {"grazing: the end of a tube", new G4Tubs("s", 0, 50, 30, 0, twopi)}, {"grazing: the end of a hollow cone", new G4Cons("s", 5, 50, 10, 40, 30, 0, twopi)},
      {"grazing: the end of a cone", new G4Cons("s", 0, 50, 0, 40, 30, 0, twopi)}, {"grazing: the end of an elliptical tube", new G4EllipticalTube("s", 50, 40, 30)},
      {"grazing: the end of a para", new G4Para("s", 60, 50, 30, 0.1, 0.1, 0.1)},
      {"grazing: a plate with a hole", new G4SubtractionSolid("s", new G4Box("b", 50, 40, 30), new G4Tubs("t", 0, 5, 50, 0, twopi))}};
  for (const auto& e : ends) {
    grazing(e.first, e.second, n, [&](Draw& u, Vec3<double>& p, Vec3<double>& along, Vec3<double>& out) {
      const double f = u(0, twopi), r = u(15, 30), h = u(0, twopi);
      p = {r * std::cos(h), r * std::sin(h), 30}; along = {std::cos(f), std::sin(f), 0}; out = {0, 0, 1};
    });
  }
  std::printf(fails == 0 ? "test_ray_exits: OK\n" : "test_ray_exits: %d FAILED\n", fails);
  return fails == 0 ? 0 : 1;
}
