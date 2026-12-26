// The mass of what a scored volume has for itself: its solid, less what volumes of a higher layer (its daughters among them) take away, and for a voxel grid the sum over
// its cells.
//
// Where nothing takes anything away it is the volume times the density, without a sampling error: example B1's dose is measured against Geant4 with that number. Else it is
// sampled, because the rest has no formula.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include "g4/G4Flatten.hh"
#include "geometry/volume_of.cuh"

namespace g4gpu::g4 {

struct OwnMass {
  G4double kg = 0;
  G4double solid_mm3 = 0, own_mm3 = 0;
  int in = 0, own = 0;  ///< samples in the solid, and in its own part; 0 where none were taken
};

/// Whether two volumes certainly share no point: the boxes around their solids, each in its solid's own directions, have a gap or touch along one of those directions.
///
/// Until V1217 the test was a sphere of solid_half_extent, which bounds each coordinate and not the distance: a daughter in a corner of its mother was no neighbour,
/// and the mother's mass still had it. And cells side by side were neighbours, so that a row of n replicas took n times n samplings.
inline G4bool apart(const FlatScene& s, int i, int j) {
  const auto store = s.pool.store();
  const geom::Volume<G4double>* const v[2] = {&s.volumes[static_cast<std::size_t>(i)], &s.volumes[static_cast<std::size_t>(j)]};
  G4double half[2][3];
  for (int a = 0; a < 2; ++a) {
    const G4double* const p = v[a]->solid.p;
    switch (v[a]->solid.type) {
      case geom::SolidType::kBox:
      case geom::SolidType::kVoxelGrid: for (int k = 0; k < 3; ++k) { half[a][k] = p[k]; } break;
      case geom::SolidType::kTubs: half[a][0] = half[a][1] = p[1]; half[a][2] = p[2]; break;
      default: half[a][0] = half[a][1] = half[a][2] = geom::solid_half_extent(store, v[a]->solid);
    }
  }
  const auto d = v[1]->xform.trans - v[0]->xform.trans;
  for (int a = 0; a < 2; ++a) {
    for (int k = 0; k < 3; ++k) {
      const G4double* const n = v[a]->xform.rot + 3 * k;  // a direction of the solid, in the world
      G4double reach = 0;
      for (int b = 0; b < 2; ++b) {
        for (int m = 0; m < 3; ++m) {
          const G4double* const e = v[b]->xform.rot + 3 * m;
          reach += half[b][m] * std::fabs(n[0] * e[0] + n[1] * e[1] + n[2] * e[2]);
        }
      }
      if (std::fabs(d.x * n[0] + d.y * n[1] + d.z * n[2]) >= reach * (1 - 1e-9)) { return true; }
    }
  }
  return false;
}

inline OwnMass own_mass(const FlatScene& s, int i) {
  const auto& v = s.volumes[static_cast<std::size_t>(i)];
  const auto store = s.pool.store();
  const G4bool grid = v.solid.type == geom::SolidType::kVoxelGrid;
  OwnMass r;
  r.solid_mm3 = r.own_mm3 = geom::solid_volume(store, v.solid);
  const auto kg = [&s](G4double mm3, int material) { return mm3 * 1e-3 * s.materials.m[material].density * 1e-3; };  // mm3 -> cm3 -> g -> kg

  // The volumes that a point of this one may be in as well. A grid can have a layer for each class of its cells, so the highest and the lowest are asked.
  geom::Geometry<G4double> all{};
  all.volumes = s.volumes.data();
  all.n_volumes = static_cast<int>(s.volumes.size());
  all.voxels = s.pool.voxel_store();
  G4bool taken = false;
  std::vector<geom::Volume<G4double>> beside;  // not `near`: windows.h makes that word empty, and the viewer includes it
  int me = 0, world = 0;
  for (int j = 0; j < all.n_volumes; ++j) {
    if (j != i && j != s.world && apart(s, i, j)) { continue; }
    if (j == i) { me = static_cast<int>(beside.size()); }
    if (j == s.world) { world = static_cast<int>(beside.size()); }
    beside.push_back(s.volumes[static_cast<std::size_t>(j)]);
    taken = taken || (j != i && geom::volume_rank(geom::layer_hi_of(all, j), j) > geom::volume_rank(geom::layer_lo_of(all, i), i));
  }

  if (taken) {
    geom::Geometry<G4double> g{};
    g.volumes = beside.data();
    g.n_volumes = static_cast<int>(beside.size());
    g.world = world;
    g.store = store;
    g.voxels = all.voxels;
    constexpr int kSamples = 200000;
    unsigned int state = 0x2545F491u + static_cast<unsigned int>(i) * 2654435761u;
    const auto u = [&state]() {
      state = state * 1664525u + 1013904223u;
      return static_cast<G4double>(state >> 8) / static_cast<G4double>(1u << 24);
    };
    const geom::SolidBox<G4double> b = geom::solid_box(store, v.solid);
    const G4double* const t = v.xform.rot;
    std::vector<int> of(static_cast<std::size_t>(s.materials.count), 0);
    int there = 0;  // in the solid, and not in a cell that is not in the scene
    for (int k = 0; k < kSamples; ++k) {
      G4double c[3];
      for (int a = 0; a < 3; ++a) { c[a] = b.lo[a] + u() * (b.hi[a] - b.lo[a]); }
      const G4double x = c[0], y = c[1], z = c[2];
      // The stored matrix is world -> local, so its transpose is the inverse.
      const Vec3<G4double> p{t[0] * x + t[3] * y + t[6] * z + v.xform.trans.x, t[1] * x + t[4] * y + t[7] * z + v.xform.trans.y, t[2] * x + t[5] * y + t[8] * z + v.xform.trans.z};
      if (!geom::inside(store, v.solid, geom::to_local(v.xform, p))) { continue; }
      ++r.in;
      if (!geom::inside_volume(g, me, p)) { continue; }
      ++there;
      if (geom::locate(g, p) != me) { continue; }
      ++r.own;
      ++of[static_cast<std::size_t>(geom::material_at(g, me, p))];
    }
    // The samples say what share of the solid is its own; how large the solid is, is known. A neighbour that takes no point takes nothing: until V1132 two boxes side by side
    // had a mass that was 0.4% off.
    if (r.own < there) {
      r.own_mm3 = r.solid_mm3 * r.own / r.in;
      for (int m = 0; m < s.materials.count; ++m) { if (of[static_cast<std::size_t>(m)] > 0) { r.kg += kg(r.solid_mm3 * of[static_cast<std::size_t>(m)] / r.in, m); } }
      return r;
    }
  }

  if (!grid) { r.kg = kg(r.solid_mm3, v.material); return r; }
  // Until V1217 every cell counted with the density of the volume's own material.
  const geom::VoxelGrid<G4double> cells = geom::voxel_grid_of(v.solid);
  const long long n = static_cast<long long>(cells.n[0]) * cells.n[1] * cells.n[2];
  std::vector<long long> of(static_cast<std::size_t>(s.materials.count), 0);
  long long there = 0;
  for (long long c = 0; c < n; ++c) {
    const int at = cells.offset + static_cast<int>(c);
    if (geom::voxel_cell_absent(all.voxels, cells, at)) { continue; }
    ++there;
    const int m = all.voxels.material != nullptr && at < all.voxels.count ? all.voxels.material[at] : -1;
    ++of[static_cast<std::size_t>(m >= 0 ? m : v.material)];
  }
  r.own_mm3 = r.solid_mm3 * (static_cast<G4double>(there) / static_cast<G4double>(n));
  for (int m = 0; m < s.materials.count; ++m) {
    if (of[static_cast<std::size_t>(m)] > 0) { r.kg += kg(r.solid_mm3 * (static_cast<G4double>(of[static_cast<std::size_t>(m)]) / static_cast<G4double>(n)), m); }
  }
  return r;
}

}  // namespace g4gpu::g4
