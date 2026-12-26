// Mothers full of daughters, for the smart voxels and the safety that Geant4 takes from them. Compiled twice, as safety.inc: against Geant4 11.1.1
// (g4_slices.cc, the reference) and against the port (tests/test_slices.cu).
//
// Each scene is a world and what is directly in it. Daughters may lie across each other and stick out: no particle flies here, and the
// slices are cut from the extents alone.
#include <cstdio>
#include "safety.inc"

namespace slice_case {
using safety_case::Dice;
using safety_case::kTurn;
constexpr int kNumKinds = 6;  ///< placed solids of all kinds; placed cells wall to wall; copies of all kinds; copies wall to wall; a mother of any kind; polycones and polyhedra from above

/// Copies one by one, each with a solid and a place of its own.
struct Copies : G4VPVParameterisation {
  std::vector<G4VSolid*> solid;
  std::vector<G4ThreeVector> at;
  std::vector<G4RotationMatrix*> turn;
  G4VSolid* ComputeSolid(const G4int i, G4VPhysicalVolume*) override { return solid[static_cast<std::size_t>(i)]; }
  void ComputeTransformation(const G4int i, G4VPhysicalVolume* pv) const override {
    pv->SetTranslation(at[static_cast<std::size_t>(i)]);
    pv->SetRotation(turn[static_cast<std::size_t>(i)]);
  }
};

struct Scene {
  G4VPhysicalVolume* top;
  int copies;  ///< of the one daughter, or 0: placed ones
  int axis;    ///< that the parameterisation names, 6: none
};

inline G4RotationMatrix* some_turn(Dice& d) {
  if (!d.one_in(2)) { return nullptr; }
  auto* const r = new G4RotationMatrix;
  if (d.one_in(3)) { r->rotateZ(d.upto(4) * kTurn / 4); return r; }  // a quarter turn keeps the walls along the axes, but for the last bits
  r->rotateX(d.in(0, 6));
  r->rotateY(d.in(0, 6));
  r->rotateZ(d.in(0, 6));
  return r;
}

inline Scene scene(int kind, int number, int seed) {
  Dice d = safety_case::dice_of(100 + kind, number, seed);
  auto* const m = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
  G4VSolid* const mother = kind == 4 ? safety_case::solid(d.upto(safety_case::kMeshKind), d) : new G4Box("top", d.in(100, 200), d.in(100, 200), d.in(100, 200));
  auto* const top = new G4LogicalVolume(mother, m, "top");
  Scene s{new G4PVPlacement(nullptr, G4ThreeVector(), top, "top", static_cast<G4LogicalVolume*>(nullptr), false, 0), 0, 6};
  G4ThreeVector lo, hi;
  mother->BoundingLimits(lo, hi);
  const G4ThreeVector mid = 0.5 * (lo + hi), half = 0.5 * (hi - lo);
  std::vector<G4VSolid*> solid;
  std::vector<G4ThreeVector> at;
  std::vector<G4RotationMatrix*> turn;
  if (kind == 1 || kind == 3) {  // cells from wall to wall, whose faces are the edges of the slices, or not, by the last bit
    const int n[3] = {1 + d.upto(9), 1 + d.upto(9), 1 + d.upto(12)};
    const G4ThreeVector h(half.x() / n[0], half.y() / n[1], half.z() / n[2]);
    const double fill = d.one_in(2) ? 1 : d.in(0.5, 1);
    G4VSolid* const cell = d.one_in(3) ? static_cast<G4VSolid*>(new G4Tubs("cell", 0, fill * std::min(h.x(), h.y()), fill * h.z(), 0, kTurn))
                                       : new G4Box("cell", fill * h.x(), fill * h.y(), fill * h.z());
    for (int k = 0; k < n[2]; ++k) {
      for (int j = 0; j < n[1]; ++j) {
        for (int i = 0; i < n[0]; ++i) {
          solid.push_back(cell);
          at.push_back(mid + G4ThreeVector((2 * i + 1 - n[0]) * h.x(), (2 * j + 1 - n[1]) * h.y(), (2 * k + 1 - n[2]) * h.z()));
          turn.push_back(nullptr);
        }
      }
    }
  } else {
    const int n = 2 + d.upto(d.one_in(3) ? 60 : 12);
    for (int i = 0; i < n; ++i) {
      // Of a G4PVParameterised only solids that Geant4 can give new measures (G4VSolid::ComputeDimensions).
      constexpr int kCopied[13] = {0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 14, 15, 16};
      solid.push_back(kind == 5 ? safety_case::solid(15 + d.upto(2), d, true) : safety_case::solid(kind == 2 ? kCopied[d.upto(13)] : d.upto(safety_case::kFirstBoolean + 3), d));
      at.push_back(mid + G4ThreeVector(half.x() * d.in(-0.9, 0.9), half.y() * d.in(-0.9, 0.9), half.z() * d.in(-0.9, 0.9)));
      turn.push_back(some_turn(d));
    }
  }
  if (kind == 2 || kind == 3) {
    auto* const p = new Copies;
    p->solid = solid;
    p->at = at;
    p->turn = turn;
    s.copies = static_cast<int>(solid.size());
    const EAxis axis[4] = {kXAxis, kYAxis, kZAxis, kUndefined};
    s.axis = axis[d.upto(4)];
    new G4PVParameterised("copy", new G4LogicalVolume(solid[0], m, "copy"), top, axis[s.axis == 6 ? 3 : s.axis], s.copies, p);
  } else {
    for (std::size_t i = 0; i < solid.size(); ++i) { new G4PVPlacement(turn[i], at[i], new G4LogicalVolume(solid[i], m, "d"), "d", top, false, static_cast<G4int>(i)); }
  }
  return s;
}

/// A number for all of a header, bit by bit, and its first lines to look at.
struct Print {
  unsigned long long h = 14695981039346656037ull;
  int headers = 0, nodes = 0, held = 0;
  bool show = false;
  void add(unsigned long long x) { for (int i = 0; i < 8; ++i) { h = (h ^ ((x >> (8 * i)) & 255)) * 1099511628211ull; } }
  void add(double x) { unsigned long long b; static_assert(sizeof b == sizeof x); std::memcpy(&b, &x, sizeof b); add(b); }
  void header(int depth, int axis, double lo, double hi, int n, int eq_lo, int eq_hi) {
    ++headers;
    add(static_cast<unsigned long long>(axis)); add(lo); add(hi); add(static_cast<unsigned long long>(n)); add(static_cast<unsigned long long>(eq_lo)); add(static_cast<unsigned long long>(eq_hi));
    if (show) { std::printf("%*sheader axis %d from %.17g to %.17g in %d, slices %d to %d of the one above\n", 2 * depth, "", axis, lo, hi, n, eq_lo, eq_hi); }
  }
  template <typename Nos>
  void node(int depth, const Nos& nos, int eq_lo, int eq_hi) {
    ++nodes;
    held += static_cast<int>(nos.size());
    add(static_cast<unsigned long long>(eq_lo)); add(static_cast<unsigned long long>(eq_hi));
    for (const auto i : nos) { add(static_cast<unsigned long long>(i)); }
    if (show) {
      std::printf("%*sslices %d to %d:", 2 * depth + 2, "", eq_lo, eq_hi);
      for (const auto i : nos) { std::printf(" %d", static_cast<int>(i)); }
      std::printf("\n");
    }
  }
};
}  // namespace slice_case
