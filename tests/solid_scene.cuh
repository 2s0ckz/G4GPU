// The world of the recordings "solids" (ref/settings/step_solids.hh, docs/RISK.md V1263, V1243), built by the port's own G4 classes and flattened as a
// program's geometry is. The phantom is a G4VoxelGrid here, in Geant4 a G4PhantomParameterisation (ref/settings/solid_world.hh).
#pragma once
#include <cmath>
#include <string>
#include <vector>

#include "g4/G4Box.hh"
#include "g4/G4Cons.hh"
#include "g4/G4Ellipsoid.hh"
#include "g4/G4EllipticalCone.hh"
#include "g4/G4EllipticalTube.hh"
#include "g4/G4Flatten.hh"
#include "g4/G4Hype.hh"
#include "g4/G4IntersectionSolid.hh"
#include "g4/G4LogicalVolume.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4Orb.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4Para.hh"
#include "g4/G4Paraboloid.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4Polycone.hh"
#include "g4/G4Polyhedra.hh"
#include "g4/G4RotationMatrix.hh"
#include "g4/G4Solids.hh"
#include "g4/G4Sphere.hh"
#include "g4/G4SubtractionSolid.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Tet.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/G4Torus.hh"
#include "g4/G4Trap.hh"
#include "g4/G4Trd.hh"
#include "g4/G4Tubs.hh"
#include "g4/G4UnionSolid.hh"
#include "geometry/navigator.cuh"
#include "../ref/settings/step_solids.hh"

struct SolidScene {
  g4gpu::g4::FlatScene flat;
  std::vector<std::string> name;  ///< of the solid in each box of water, for the report

  /// The phantom is the same with a scorer that wants its cells one by one and with one that does not (V1244). A program has one world, so it is made once.
  void build(bool by_cell, bool many = false) {
    if (many) {
      G4VPhysicalVolume::Registry().clear();  // one world at a time
      G4LogicalVolume::Registry().clear();
      name = {"32 daughters of four kinds", "a lattice of 32"};
      step_solids::many();
      flat = g4gpu::g4::flatten(0.7 * mm);
      for (auto& v : flat.volumes) { v.score_index = 0; }
      return;
    }
    static SolidScene made;
    if (made.name.empty()) { made.make_world(); }
    *this = made;
    for (auto& v : flat.volumes) {
      v.score_index = 0;  // every deposit is looked at
      v.score_per_voxel = by_cell && v.solid.type == g4gpu::geom::SolidType::kVoxelGrid;
    }
  }
  void make_world() {
    using namespace step_solids;
    for (const G4VSolid* s : make()) { name.push_back(s->GetName()); }
    name.push_back("the ball with a turned box beside it, and that");
    name.push_back("phantom");
    world([](G4LogicalVolume* in) {
      auto* nist = G4NistManager::Instance();
      auto* grid = new G4VoxelGrid("phantom", kPhantom, kPhantom, kPhantom, kCells, kCells, kCells);
      grid->SetCellMaterials({nist->FindOrBuildMaterial("G4_WATER"), nist->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU")});
      for (int i = 0; i < kCells * kCells * kCells; ++i) {
        const int x = i % kCells, y = i / kCells % kCells, z = i / kCells / kCells;
        grid->SetCell(x, y, z, is_bone(x, y, z) ? 1 : 0);
      }
      new G4PVPlacement(nullptr, G4ThreeVector(), new G4LogicalVolume(grid, nist->FindOrBuildMaterial("G4_WATER"), "s"), "s", in, false, 0);
    });
    flat = g4gpu::g4::flatten(0.7 * mm);
  }
  g4gpu::geom::Geometry<double> geometry() const {
    g4gpu::geom::Geometry<double> g{flat.volumes.data(), static_cast<int>(flat.volumes.size()), flat.world};
    g.store = flat.pool.store();
    g.voxels = flat.pool.voxel_store();
    g.daughter = flat.daughter.data();
    g.slices = flat.slices.view();
    return g;
  }
  /// Where a step along @p dir begins. -1 if it has no length and that place is not of @p material: scattering at a face turned the track back. Geant4 has given
  /// it to the volume behind the face by then and takes a step of no length there; the port asks for the volume after the turn, so none of its tracks begins like
  /// that. A track along a face, or born on one, may be within the tolerance of the volume it is not in: 1e-6 mm further on it is where it belongs. -2 if not.
  int volume_of(const std::string& material, const g4gpu::Vec3<double>& p, const g4gpu::Vec3<double>& dir, double length) const {
    const auto g = geometry();
    const int m = G4NistManager::Instance()->FindOrBuildMaterial(material)->device_index;
    for (const double on : {0., 1e-6}) {
      const g4gpu::Vec3<double> q = p + on * dir;
      const int v = g4gpu::geom::locate(g, q);
      if (g4gpu::geom::material_at(g, v, q) == m) { return v; }
      if (length == 0) { return -1; }
    }
    return -2;
  }
  bool inside_a_solid(int v) const { return flat.volumes[static_cast<std::size_t>(v)].solid.type != g4gpu::geom::SolidType::kBox || flat.names[static_cast<std::size_t>(v)] == "s"; }
  std::string place(int v, double x) const {
    return (inside_a_solid(v) ? "in " : "beside ") + name[static_cast<std::size_t>(std::floor(x / step_solids::kApart + 0.5))];
  }
};

/// Whether the steps a test left out are the ones it names, in order. Another list is printed.
inline bool same_exceptions(bool solids, const std::vector<std::string>& got, const std::vector<std::string>& want) {
  if (!solids || got == want) { return true; }
  std::printf("FAIL: left out are other steps than the test names:");
  for (const std::string& s : got) { std::printf(" \"%s\",", s.c_str()); }
  std::printf("\n");
  return false;
}
