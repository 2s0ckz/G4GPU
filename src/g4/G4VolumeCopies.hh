// The copies of a volume, one after another, as Geant4's navigators make them on the way: for a G4PVReplica from the axis and the width
// (G4ReplicaNavigation::ComputeTransformation), for a G4PVParameterised by asking the program (G4ParameterisedNavigation::IdentifyAndPlaceSolid).
//
// Geant4 keeps one volume and changes it at each step. The card has a list of volumes, so each copy becomes one of the list. The list is searched from end to end at
// every step: right for some hundreds of copies, far too slow for a phantom, which is what G4VoxelGrid is for.
//
// A REPLICA'S SOLID IS NOT WHAT GEANT4 TRACKS IN. The cell is a piece of the mother cut off by the width, whatever the solid says. Here the solid is the volume, so the
// two must be the same shape; where they are not, or where that is not known, the program ends and says so.
#pragma once
#include <cmath>
#include <string>
#include "g4/G4Exception.hh"
#include "g4/G4LogicalVolume.hh"
#include "g4/G4Refusal.hh"
#include "g4/G4Solids.hh"
#include "g4/G4VPVParameterisation.hh"
#include "g4/G4VPhysicalVolume.hh"

inline G4VSolid* G4VPVParameterisation::ComputeSolid(const G4int, G4VPhysicalVolume* pv) { return pv->GetLogicalVolume()->GetSolid(); }
inline G4Material* G4VPVParameterisation::ComputeMaterial(const G4int, G4VPhysicalVolume* pv, const G4VTouchable*) { return pv->GetLogicalVolume()->GetMaterial(); }

namespace g4gpu::g4 {

template <typename First, typename... Rest>
bool ask_dimensions(const G4VPVParameterisation* par, G4VSolid* s, G4int copy, const G4VPhysicalVolume* pv) {
  if (auto* one = dynamic_cast<First*>(s)) { par->ComputeDimensions(*one, copy, pv); return true; }
  if constexpr (sizeof...(Rest) > 0) { return ask_dimensions<Rest...>(par, s, copy, pv); } else { return false; }
}

/// Whether the solid of a replica is the piece that Geant4 cuts out of the mother.
inline void check_replica(const G4VPhysicalVolume* pv, EAxis axis, G4int n, G4double width, G4double offset) {
  const G4VSolid *const mother = pv->GetMotherLogical()->GetSolid(), *const own = pv->GetLogicalVolume()->GetSolid();
  const auto same = [](G4double a, G4double b) { return std::fabs(a - b) <= 1e-9 * std::fmax(1., std::fabs(b)); };
  const std::string what = "the G4PVReplica \"" + pv->GetName() + "\"";
  bool fits = false;
  if (const auto *m = dynamic_cast<const G4Box*>(mother), *b = dynamic_cast<const G4Box*>(own); m != nullptr && b != nullptr && axis <= kZAxis) {
    const G4double of_m[3] = {m->GetXHalfLength(), m->GetYHalfLength(), m->GetZHalfLength()}, of_b[3] = {b->GetXHalfLength(), b->GetYHalfLength(), b->GetZHalfLength()};
    fits = same(n * width, 2 * of_m[axis]);
    for (int i = 0; i < 3; ++i) { fits = fits && same(of_b[i], i == axis ? width / 2 : of_m[i]); }
  } else if (const auto *t = dynamic_cast<const G4Tubs*>(mother), *c = dynamic_cast<const G4Tubs*>(own); t != nullptr && c != nullptr) {
    const bool r = same(c->GetInnerRadius(), t->GetInnerRadius()) && same(c->GetOuterRadius(), t->GetOuterRadius()), z = same(c->GetZHalfLength(), t->GetZHalfLength());
    const bool phi = same(c->GetStartPhiAngle(), t->GetStartPhiAngle()) && same(c->GetDeltaPhiAngle(), t->GetDeltaPhiAngle());
    constexpr G4double turn = 2 * 3.14159265358979323846;
    if (axis == kZAxis) { fits = r && phi && same(c->GetZHalfLength(), width / 2) && same(n * width, 2 * t->GetZHalfLength()); }
    if (axis == kPhi) {
      const G4double away = std::remainder(t->GetStartPhiAngle() - offset, turn);
      fits = r && z && same(n * width, t->GetDeltaPhiAngle()) && (same(n * width, turn) || same(away, 0)) &&
             (n == 1 || (same(std::remainder(c->GetStartPhiAngle() + width / 2, turn), 0) && same(c->GetDeltaPhiAngle(), width)));
    }
    // The radii of the solid are not looked at: every ring gets its own.
    if (axis == kRho) {
      fits = z && phi && same(offset, t->GetInnerRadius()) && same(offset + n * width, t->GetOuterRadius());
      if (pv->GetLogicalVolume()->GetNoDaughters() != 0) { Refuse((what + " along kRho with a volume in it").c_str(), "Place the rings one by one, each a G4Tubs of its own with its daughters."); }
    }
  }
  if (!fits) {
    Refuse((what + ": its solid is not the cell that Geant4 cuts out of the mother").c_str(),
           "Known are a G4Box in a G4Box along x, y or z and a G4Tubs in a G4Tubs along z, phi or rho. The copies have to fill the mother along the axis, and the solid has to have the "
           "width of one copy there and the mother's size elsewhere (in phi from -width/2 on). Place copies with gaps one by one, or with a G4PVParameterised.");
  }
}

/// Sets @p pv to its parameterisation's copy @p i, all but the number, and gives that copy's solid.
inline G4VSolid* copy_of(G4VPhysicalVolume* pv, G4int i) {
  G4VPVParameterisation* const par = pv->GetParameterisation();
  G4VSolid* const s = par->ComputeSolid(i, pv);
  ask_dimensions<G4Box, G4Tubs, G4Trd, G4Trap, G4Cons, G4Sphere, G4Orb, G4Ellipsoid, G4Torus, G4Para, G4Polycone, G4Polyhedra, G4Hype>(par, s, i, pv);
  par->ComputeTransformation(i, pv);
  return s;
}
/// G4AffineTransform(GetRotation(), GetTranslation()): from the volume's frame to its mother's.
inline extent::Affine place_of(const G4VPhysicalVolume* pv) {
  extent::Affine a;
  if (pv->GetRotation() != nullptr) { for (int k = 0; k < 9; ++k) { a.r[k] = pv->GetRotation()->data()[k]; } }
  for (int k = 0; k < 3; ++k) { a.t[k] = pv->GetTranslation()[k]; }
  return a;
}

/// Calls fn(solid, material) for each copy, with the volume's place, matrix and number set to that copy's. Once, and with nothing changed, for a simple placement.
template <typename Fn>
void for_each_copy(G4VPhysicalVolume* pv, Fn&& fn) {
  G4LogicalVolume* const lv = pv->GetLogicalVolume();
  if (!pv->IsReplicated()) { fn(lv->GetSolid(), lv->GetMaterial()); return; }
  constexpr G4int kMostCopies = 100000;  // some hundred bytes each, in the computer and on the card
  const G4int n = pv->GetMultiplicity();
  if (n > kMostCopies) { Refuse(("\"" + pv->GetName() + "\" with more than 100000 copies").c_str(), "A grid of boxes is a G4VoxelGrid (g4/G4VoxelGrid.hh)."); }

  if (G4VPVParameterisation* const par = pv->GetParameterisation()) {
    if (par->IsNested()) { Refuse("a nested parameterisation", "The material of a copy may hang on its own number alone. A phantom is a G4VoxelGrid (g4/G4VoxelGrid.hh)."); }
    for (G4int i = 0; i < n; ++i) {
      G4VSolid* const s = copy_of(pv, i);
      pv->SetCopyNo(i);
      fn(s, par->ComputeMaterial(i, pv));
    }
    return;
  }

  EAxis axis = kUndefined;
  G4int same_n = 0;
  G4double width = 0, offset = 0;
  G4bool consuming = false;
  pv->GetReplicationData(axis, same_n, width, offset, consuming);
  check_replica(pv, axis, n, width, offset);
  for (G4int i = 0; i < n; ++i) {
    pv->SetCopyNo(i);
    const G4double along = -width * 0.5 * (n - 1) + width * i;
    if (axis == kRho) {
      const auto* const t = static_cast<const G4Tubs*>(lv->GetSolid());
      G4Tubs ring(t->GetName(), offset + i * width, offset + (i + 1) * width, t->GetZHalfLength(), t->GetStartPhiAngle(), t->GetDeltaPhiAngle());
      fn(&ring, lv->GetMaterial());
      continue;
    }
    if (axis == kPhi) {
      G4RotationMatrix r;
      r.rotateZ(-(offset + width * (i + 0.5)));
      *pv->GetRotation() = r;
    } else {
      pv->SetTranslation({axis == kXAxis ? along : 0, axis == kYAxis ? along : 0, axis == kZAxis ? along : 0});
    }
    fn(lv->GetSolid(), lv->GetMaterial());
  }
}

}  // namespace g4gpu::g4

inline G4double G4LogicalVolume::GetMass(G4bool forced, G4bool propagate, G4Material* parMaterial) const {
  (void)forced;
  const G4Material* const mat = parMaterial != nullptr ? parMaterial : material_;
  if (mat == nullptr) { return 0; }
  G4double mass = GetCubicVolume() * mat->GetDensity();
  for (G4VPhysicalVolume* d : daughters_) {
    g4gpu::g4::for_each_copy(d, [&](const G4VSolid* solid, G4Material* own) {
      // Geant4 takes the solid as it was given, also for the rings of a replica along kRho, which have another volume each.
      mass -= (d->IsParameterised() ? solid : d->GetLogicalVolume()->GetSolid())->GetCubicVolume() * mat->GetDensity();
      if (propagate) { mass += d->GetLogicalVolume()->GetMass(true, true, own); }
    });
  }
  return mass;
}
