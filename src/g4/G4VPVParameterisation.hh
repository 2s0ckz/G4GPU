// G4VPVParameterisation: the place, the shape and the material of every copy of a G4PVParameterised, by its number.
//
// Asked once for each copy, when the geometry goes to the card, and not at each step as in Geant4. It gives the same as long as the answer hangs on the number alone.
#pragma once
#include "g4/G4Types.hh"

class G4VPhysicalVolume;
class G4VSolid;
class G4Material;
class G4VTouchable;
class G4Box;
class G4Tubs;
class G4Trd;
class G4Trap;
class G4Cons;
class G4Sphere;
class G4Orb;
class G4Ellipsoid;
class G4Torus;
class G4Para;
class G4Polycone;
class G4Polyhedra;
class G4Hype;

class G4VPVParameterisation {
 public:
  virtual ~G4VPVParameterisation() = default;
  virtual void ComputeTransformation(const G4int copy, G4VPhysicalVolume* pv) const = 0;
  /// The solid and the material of the logical volume, unless the program says otherwise.
  virtual G4VSolid* ComputeSolid(const G4int copy, G4VPhysicalVolume* pv);
  virtual G4Material* ComputeMaterial(const G4int copy, G4VPhysicalVolume* pv, const G4VTouchable* mother = nullptr);
  /// Whether the material hangs on the mother's copies as well. Such a one is refused.
  virtual G4bool IsNested() const { return false; }
  virtual void ComputeDimensions(G4Box&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Tubs&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Trd&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Trap&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Cons&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Sphere&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Orb&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Ellipsoid&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Torus&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Para&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Polycone&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Polyhedra&, const G4int, const G4VPhysicalVolume*) const {}
  virtual void ComputeDimensions(G4Hype&, const G4int, const G4VPhysicalVolume*) const {}
};

#include "g4/G4VolumeCopies.hh"  // the two that need the logical volume; behind the class, for it is needed there
