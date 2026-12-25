// The world of the recordings "solids" of lepton_steps.cc and hadron_steps.cc (docs/RISK.md V1263, V1243), in Geant4: step_solids.hh, with the phantom in the
// form of Geant4's own examples, a G4PhantomParameterisation in the regular navigation. The port's half is tests/solid_scene.cuh.
#pragma once
#include <cstddef>
#include <vector>

#include "G4Box.hh"
#include "G4Cons.hh"
#include "G4Ellipsoid.hh"
#include "G4EllipticalCone.hh"
#include "G4EllipticalTube.hh"
#include "G4Hype.hh"
#include "G4IntersectionSolid.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4PVParameterised.hh"
#include "G4PVPlacement.hh"
#include "G4Para.hh"
#include "G4Paraboloid.hh"
#include "G4PhantomParameterisation.hh"
#include "G4PhysicalConstants.hh"
#include "G4Polycone.hh"
#include "G4Polyhedra.hh"
#include "G4RotationMatrix.hh"
#include "G4Sphere.hh"
#include "G4SubtractionSolid.hh"
#include "G4SystemOfUnits.hh"
#include "G4TessellatedSolid.hh"
#include "G4Tet.hh"
#include "G4ThreeVector.hh"
#include "G4Torus.hh"
#include "G4Trap.hh"
#include "G4Trd.hh"
#include "G4TriangularFacet.hh"
#include "G4Tubs.hh"
#include "G4UnionSolid.hh"
#include "step_solids.hh"

inline G4VPhysicalVolume* build_solid_world() {
  using namespace step_solids;
  return world([](G4LogicalVolume* in) {
    auto* nist = G4NistManager::Instance();
    auto* water = nist->FindOrBuildMaterial("G4_WATER");
    auto* all = new G4LogicalVolume(new G4Box("phantom", kPhantom, kPhantom, kPhantom), water, "phantom");
    auto* placed = new G4PVPlacement(nullptr, G4ThreeVector(), all, "phantom", in, false, 0);
    constexpr double cell = kPhantom / kCells;
    constexpr int n = kCells * kCells * kCells;
    auto* how = new G4PhantomParameterisation;
    how->SetVoxelDimensions(cell, cell, cell);
    how->SetNoVoxels(kCells, kCells, kCells);
    std::vector<G4Material*> of{water, nist->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU")};
    how->SetMaterials(of);
    auto* which = new std::size_t[n];
    for (int i = 0; i < n; ++i) { which[i] = is_bone(i % kCells, i / kCells % kCells, i / kCells / kCells) ? 1 : 0; }
    how->SetMaterialIndices(which);
    // Every cell's wall ends a step, as in a G4VoxelGrid that is scored cell by cell. Where Geant4 may skip the walls between equal materials, which is its
    // default, a step that crosses one and is then ended by a process comes out as ended by geometry; the process acts in a next step of no length
    // that begins "on a face", and Urban starts anew there (docs/RISK.md V1243). The port has the walls or does not have them.
    how->SetSkipEqualMaterials(false);
    how->BuildContainerSolid(placed);
    how->CheckVoxelsFillContainer(kPhantom, kPhantom, kPhantom);
    auto* cells = new G4PVParameterised("cells", new G4LogicalVolume(new G4Box("cell", cell, cell, cell), water, "cell"), all, kXAxis, n, how);
    cells->SetRegularStructureId(1);
  });
}
