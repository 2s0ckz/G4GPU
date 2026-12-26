// Turns the authored Geant4 object graph into the flat scene the GPU navigates.
//
// The mother/daughter tree is a *description*, not a runtime structure. Flattening walks it
// once and produces:
//   - one geom::Volume per placement, each with an absolute world transform and a layer index
//     one deeper than its mother's;
//   - one device material record per G4Material actually used;
//   - the shared solid, transform and aux pools that boolean solids index into.
//
// Repeated placement expands the way Geant4's touchables do: a logical volume placed twice,
// with daughters, yields two independent copies of the whole subtree. That is what makes
// "define once, place N times" behave as expected under a model that has no hierarchy at
// runtime.
//
// Anchors are resolved here too, before the tree walk, by folding an anchor's transform into
// the placements that name it.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <vector>
#include "data/materials.cuh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4Solids.hh"   // G4VoxelGrid, for a grid's own cell materials
#include "g4/G4SDManager.hh"
#include "g4/G4SmartVoxels.hh"
#include "geometry/navigator.cuh"
#include "geometry/volume_of.cuh"

namespace g4gpu::g4 {

/// Everything a run needs, in device-ready form (still on the host).
struct FlatScene {
  std::vector<geom::Volume<G4double>> volumes;
  std::vector<int> daughter;  ///< geom::Volume::daughters
  SliceTables slices;
  /// The first volume whose daughters or slices are not in the two tables above, -1: all are. A scene copied without them would be navigated the same and
  /// scatter otherwise, and no number would say so.
  int lost_table() const {
    const int n = static_cast<int>(volumes.size());
    for (int i = 0; i < n; ++i) {
      const auto& v = volumes[static_cast<std::size_t>(i)];
      bool lost = (v.mother != geom::kNoMother && v.n_daughters < 0) || v.slices >= static_cast<int>(slices.header.size());
      if (v.n_daughters > 0) {
        lost = lost || v.daughters < 0 || v.daughters + v.n_daughters > static_cast<int>(daughter.size());
        for (int k = 0; k < v.n_daughters && !lost; ++k) {
          const int d = daughter[static_cast<std::size_t>(v.daughters + k)];
          lost = d < 0 || d >= n || d == i || volumes[static_cast<std::size_t>(d)].mother != i;
        }
      }
      if (lost) { return i; }
    }
    return -1;
  }
  SolidPool pool;
  data::MaterialTable<G4double> materials;
  int world = 0;
  /// Volumes whose logical volume was marked sensitive; dose is summed over these.
  std::vector<int> scoring_volumes;
  /// The production cut as a *range*, mm - the number SetCutValue was given, not the
  /// per-material energy it converts to. G4WentzelVIModel's step limit reads it in these
  /// units, so it has to survive the flattening rather than be thrown away once the
  /// materials' thresholds are derived from it.
  double range_cut_mm = 0.7;
  /// Per-volume colour and visibility, parallel to `volumes`, for the renderer.
  struct Style {
    float r = 0.8f, g = 0.8f, b = 0.8f;
    /// 1 is opaque. Carried through the flattened scene because the renderer composites
    /// front to back and needs it per volume, and because G4VisAttributes has it too.
    float opacity = 1.0f;
    bool visible = true;
    bool wireframe = false;
  };
  std::vector<Style> styles;
  std::vector<G4String> names;
  std::vector<int> copies;  ///< the copy number of each, parallel to `volumes`
  /// Each volume whose slot is to be split by copies (G4VPrimitiveScorer::split_depth), as it was when it was emitted: a replica's placement and a parameterised solid are
  /// changed from copy to copy.
  struct ScoredCopy {
    int volume;
    G4VPhysicalVolume* pv;
    const G4Material* material;
    std::vector<G4int> numbers;  ///< the copy numbers of the volume, its mother, and so on up to the world
    G4double mass;               ///< density times the solid's volume, with nothing taken off for the daughters, as Geant4's dose scorer has it; 0 if nobody asked
  };
  std::vector<ScoredCopy> scored_copies;
};

/// Composes two world->local transforms: first @p parent, then @p child expressed in the
/// parent's frame.
///
/// With local = R (p - t), applying the parent then the child gives
///     R = Rc Rp,   t = tp + Rp^T tc,
/// i.e. the child's offset has to be rotated into world coordinates by the parent's
/// orientation before it can be added. Adding tc directly is correct only when the parent is
/// unrotated, which is why a bug here hides until the first rotated mother.
inline geom::Transform<G4double> compose(const geom::Transform<G4double>& parent,
                                         const geom::Transform<G4double>& child) {
  geom::Transform<G4double> out{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      G4double sum = 0;
      for (int k = 0; k < 3; ++k) { sum += child.rot[3 * i + k] * parent.rot[3 * k + j]; }
      out.rot[3 * i + j] = sum;
    }
  }
  // Rp^T tc
  const Vec3<G4double>& tc = child.trans;
  const G4double* rp = parent.rot;
  const Vec3<G4double> rotated{rp[0] * tc.x + rp[3] * tc.y + rp[6] * tc.z,
                               rp[1] * tc.x + rp[4] * tc.y + rp[7] * tc.z,
                               rp[2] * tc.x + rp[5] * tc.y + rp[8] * tc.z};
  out.trans = parent.trans + rotated;
  out.identity = parent.identity && child.identity;
  return out;
}

/// The world->local transform a placement contributes, in its mother's frame.
inline geom::Transform<G4double> placement_transform(const G4VPhysicalVolume* p) {
  geom::Transform<G4double> x{};
  const Vec3<G4double> t{p->GetTranslation().x(), p->GetTranslation().y(),
                         p->GetTranslation().z()};
  if (p->GetRotation() == nullptr) { return geom::make_translation<G4double>(t); }
  // Geant4 hands over the mother->daughter matrix already, which is exactly the world->local
  // map this representation stores. No transpose.
  const G4double* m = p->GetRotation()->data();
  for (int i = 0; i < 9; ++i) { x.rot[i] = m[i]; }
  x.trans = t;
  x.identity = false;
  return x;
}

/// The slices that Geant4 11.1.1 makes for @p lv when a run closes the geometry (G4GeometryManager::BuildOptimisations), or -1: it has too few
/// daughters, or the program has said SetOptimisation(false), or the daughters are the copies of a G4PVReplica, which fill the mother
/// from wall to wall and are found by a division.
inline int slices_of(const G4LogicalVolume* lv, SliceTables& out) {
  const std::size_t n = lv->GetNoDaughters();
  if (n == 0) { return -1; }
  if (G4VPhysicalVolume* const only = lv->GetDaughter(0); n == 1 && only->IsReplicated()) {
    G4VPVParameterisation* const par = only->GetParameterisation();
    if (par == nullptr) { return -1; }
    EAxis axis = kUndefined;
    G4int copies = 0;
    G4double width = 0, offset = 0;
    G4bool consuming = false;
    only->GetReplicationData(axis, copies, width, offset, consuming);
    SmartVoxels cut(out, *lv->GetSolid(), copies, [=](int i) {
      G4VSolid* const s = copy_of(only, i);
      return SmartVoxels::Daughter{s, place_of(only)};
    });
    return axis == kUndefined ? cut.build() : cut.build_along(axis);
  }
  if (n < 2 || !lv->IsToOptimise()) { return -1; }  // kMinVoxelVolumesLevel1
  return SmartVoxels(out, *lv->GetSolid(), static_cast<int>(n), [=](int i) {
    const G4VPhysicalVolume* const d = lv->GetDaughter(static_cast<std::size_t>(i));
    return SmartVoxels::Daughter{d->GetLogicalVolume()->GetSolid(), place_of(d)};
  }).build();
}

/// Flattens every registered placement. @p range_cut_mm is the production cut used to derive
/// each material's secondary-production thresholds.
inline FlatScene flatten(G4double range_cut_mm = 0.7 /*mm*/) {
  FlatScene out;
  out.range_cut_mm = range_cut_mm;
  auto& placements = G4VPhysicalVolume::Registry();
  G4SDManager::GetSDMpointer()->AssignIndices();

  // Materials first, so every volume can carry an index rather than a pointer.
  std::map<G4Material*, int> mat_index;
  auto build_material = [&](G4Material* mat) {
    if (mat == nullptr || mat_index.find(mat) != mat_index.end()) { return; }
    const int idx = mat->Build(out.materials, range_cut_mm);
    if (idx < 0) {
      std::printf("\nFATAL: material table full at \"%s\" (limit %d).\n",
                  mat->GetName().c_str(), data::kMaxMaterials);
      std::exit(2);
    }
    mat->device_index = idx;
    mat_index[mat] = idx;
  };
  for (G4VPhysicalVolume* p : placements) {
    for_each_copy(p, [&](const G4VSolid*, G4Material* mat) {
      if (mat == nullptr) {
        std::printf("\nFATAL: logical volume \"%s\" has no material.\n",
                    p->GetLogicalVolume()->GetName().c_str());
        std::exit(2);
      }
      build_material(mat);
    });
    // AND THE MATERIALS OF ITS CELLS, if it is a voxel grid that named them.
    //
    // A volume's own material is not the whole story for a voxel grid: the point of one is
    // that its cells have materials of their own, and for a segmented phantom those are
    // mostly materials no ordinary volume uses. Walking placements alone left them unbuilt,
    // with device_index -1, while the cells went to the device holding numbers that indexed a
    // table those materials were not in. See G4VoxelGrid::SetCellMaterials and RISK.md V20.
    if (const auto* grid = dynamic_cast<const G4VoxelGrid*>(p->GetLogicalVolume()->GetSolid())) {
      for (G4Material* cm : grid->CellMaterials()) { build_material(cm); }
    }
  }

  // The world is the placement with no mother and no explicit layer.
  //
  // "No explicit layer" is spelled as a NEGATIVE layer, so every negative number reads as
  // "this is the world" - which makes geom::kNullLayerTag, the model's tag for "not in the
  // scene", indistinguishable from it here. A caller that places such a volume instead of
  // skipping it gets "two placements have no mother", which is true and is no help at all:
  // the mistake was placing it. Said plainly instead, and before the world test, so the
  // message names the thing that happened.
  for (G4VPhysicalVolume* p : placements) {
    if (p->GetMotherLogical() == nullptr && p->ExplicitLayer() == geom::kNullLayerTag) {
      std::printf("\nFATAL: \"%s\" was placed on the null layer.\n"
                  "  That layer means the volume is not in the scene, so it should not have\n"
                  "  been placed at all - see builder::kNullLayer and the skip in\n"
                  "  build_scene.hh's placement loop.\n",
                  p->GetName().c_str());
      std::exit(2);
    }
  }
  G4VPhysicalVolume* world = nullptr;
  for (G4VPhysicalVolume* p : placements) {
    if (p->GetMotherLogical() == nullptr && p->ExplicitLayer() < 0) {
      if (world != nullptr) {
        std::printf("\nFATAL: two placements have no mother (\"%s\" and \"%s\").\n"
                    "  Exactly one is the world; give the other a mother, or an explicit\n"
                    "  layer with the G4PVPlacement(rot, tlate, logical, name, layer) form.\n",
                    world->GetName().c_str(), p->GetName().c_str());
        std::exit(2);
      }
      world = p;
    }
  }
  if (world == nullptr) {
    std::printf("\nFATAL: no world volume - every placement names a mother.\n");
    std::exit(2);
  }

  std::vector<G4int> above;  // the copy numbers from the world down to the mother of what is emitted next
  // A solid without a formula takes millions of samples, so each is asked once. Not a parameterised one, which has another size in each copy.
  std::map<const G4VSolid*, G4double> volume_of;

  // Without an explicit layer a volume lies in its mother and beside its sisters, as Geant4 wants it. A layer may
  // put a volume across any other, so with one of them in the scene no mother is told. So may a phantom whose classes have layers, or are absent:
  // in some of its cells it owns the place of a sister, and in others the sister owns its. And a volume tied to a sister (AnchorTo) may stand in her.
  const bool tree = std::none_of(placements.begin(), placements.end(), [](const G4VPhysicalVolume* p) {
    const auto* const grid = dynamic_cast<const G4VoxelGrid*>(p->GetLogicalVolume()->GetSolid());
    return p->ExplicitLayer() >= 0 || p->GetAnchor() != nullptr || (grid != nullptr && (!grid->ClassLayers().empty() || !grid->ClassAbsent().empty()));
  });

  // Once for each logical volume, however often it is placed.
  std::map<const G4LogicalVolume*, int> slices;
  // What Geant4 needs in a mother: its daughters in their order, and its slices. Not in the copies of a G4PVReplica, where its navigator uses none.
  const auto tell_daughters = [&](int index, const G4VPhysicalVolume* p, const std::vector<int>& own) {
    geom::Volume<G4double>& v = out.volumes[static_cast<std::size_t>(index)];
    v.daughters = static_cast<int>(out.daughter.size());
    v.n_daughters = static_cast<int>(own.size());
    out.daughter.insert(out.daughter.end(), own.begin(), own.end());
    if (own.empty() || (p->IsReplicated() && !p->IsParameterised())) { return; }
    const G4LogicalVolume* const lv = p->GetLogicalVolume();
    auto known = slices.find(lv);
    if (known == slices.end()) { known = slices.emplace(lv, slices_of(lv, out.slices)).first; }
    v.slices = known->second;
    v.copies = lv->GetDaughter(0)->IsParameterised();
    if (v.slices >= 0 && !v.copies && lv->GetSolid()->NeverInside()) { v.slices = geom::kAlwaysOnWall; }
  };

  // Emit one volume - one copy of @p p, with the solid and the material of that copy - returning its index.
  auto emit = [&](G4VPhysicalVolume* p, G4VSolid* solid, const G4Material* material, const geom::Transform<G4double>& x, int layer, int mother) {
    geom::Volume<G4double> v{};
    v.mother = !tree ? geom::kNoMother : mother != geom::kNoMother ? mother : static_cast<int>(out.volumes.size());
    // A GRID HAS TO KNOW ITS OWN LAYER BEFORE IT IS BUILT, because Build writes one layer per
    // class and a class that named none gets the volume's. The solid does not otherwise know
    // where it was placed - this is the only point at which both facts are in hand.
    if (auto* grid = dynamic_cast<G4VoxelGrid*>(solid)) {
      grid->SetLayerHint(layer);
    }
    v.solid = out.pool.solids[solid->Build(out.pool)];
    // Build appended a copy; the Volume carries it by value, so drop the pool entry's role as
    // the top-level solid but keep it - boolean children reference the pool by index and the
    // indices must stay stable.
    v.xform = x;
    v.layer = layer;
    // The range of layers this volume can have anywhere. For everything but a grid whose
    // classes named layers, that is one number and the flag stays off - see
    // geom::Volume::has_class_layers for why the flag matters more than the numbers.
    if (const auto* grid = dynamic_cast<const G4VoxelGrid*>(solid)) {
      const std::vector<int>& cl = grid->ClassLayers();
      if (!cl.empty()) {
        v.has_class_layers = true;
        v.layer_lo = layer;   // a cell with no class gets the volume's own layer
        v.layer_hi = layer;
        // Over every class, with no exception needed: build_scene never puts the null tag in
        // this array. An absent class carries the volume's own layer here, which is inside the
        // range already, so the minimum and the maximum are over the layers that exist.
        for (int L : cl) {
          if (L < v.layer_lo) { v.layer_lo = L; }
          if (L > v.layer_hi) { v.layer_hi = L; }
        }
      }
      // Absence is its own fact, and it is the flag inside_volume reads.
      v.has_absent_classes = !grid->ClassAbsent().empty();
    }
    v.material = material->device_index;
    const int idx = static_cast<int>(out.volumes.size());
    out.volumes.push_back(v);
    p->device_index = idx;

    FlatScene::Style st;
    if (const G4VisAttributes* va = p->GetLogicalVolume()->GetVisAttributes()) {
      st.r = static_cast<float>(va->GetColour().GetRed());
      st.g = static_cast<float>(va->GetColour().GetGreen());
      st.b = static_cast<float>(va->GetColour().GetBlue());
      // G4Colour carries alpha, and Geant4 means transparency by it. Now that the renderer
      // composites, it is used rather than dropped.
      st.opacity = static_cast<float>(va->GetColour().GetAlpha());
      st.visible = va->IsVisible();
      st.wireframe = va->IsForceWireframe();
    }
    out.styles.push_back(st);
    out.names.push_back(p->GetName());
    out.copies.push_back(p->GetCopyNo());
    v.score_index = G4SDManager::GetSDMpointer()->SlotFor(p->GetLogicalVolume());
    out.volumes[idx].score_index = v.score_index;
    // Per-cell scoring, and only where it means something: a G4PSEnergyDeposit3D attached to
    // something that is not a voxel volume has no cells to key by, so it scores the volume as
    // a whole rather than silently doing nothing.
    v.score_per_voxel = v.score_index >= 0 && v.solid.type == geom::SolidType::kVoxelGrid
                        && G4SDManager::GetSDMpointer()->PerVoxelFor(p->GetLogicalVolume());
    out.volumes[idx].score_per_voxel = v.score_per_voxel;
    if (v.score_index >= 0) { out.scoring_volumes.push_back(idx); }
    const G4VPrimitiveScorer* const scorer = G4SDManager::GetSDMpointer()->SlotScorer(p->GetLogicalVolume());
    if (v.score_index >= 0 && scorer->split_depth >= 0) {
      FlatScene::ScoredCopy c{idx, p, material, {p->GetCopyNo()}, 0};
      c.numbers.insert(c.numbers.end(), above.rbegin(), above.rend());
      if (scorer->split_mass) {
        if (p->IsParameterised()) {
          c.mass = solid->GetCubicVolume() * material->GetDensity();
        } else {  // the solid as the program gave it, also for the rings of a replica along kRho
          const G4VSolid* const own = p->GetLogicalVolume()->GetSolid();
          auto known = volume_of.find(own);
          if (known == volume_of.end()) { known = volume_of.emplace(own, own->GetCubicVolume()).first; }
          c.mass = known->second * material->GetDensity();
        }
      }
      out.scored_copies.push_back(std::move(c));
    }
    return idx;
  };

  // Depth-first over the mother relation. Recursion depth is the depth of the detector
  // description, which is small; a cycle would be a construction error and is caught by the
  // depth guard rather than by hanging.
  std::function<void(const G4VPhysicalVolume*, const geom::Transform<G4double>&, int, int, int)> descend =
      [&](const G4VPhysicalVolume* in, const geom::Transform<G4double>& parent_x, int layer,
          int depth, int index) {
        if (depth > 32) {
          std::printf("\nFATAL: volume hierarchy deeper than 32, or a cycle in it.\n");
          std::exit(2);
        }
        G4LogicalVolume* const mother = in->GetLogicalVolume();
        std::vector<int> mine;
        for (G4VPhysicalVolume* p : placements) {
          if (p->GetMotherLogical() != mother) { continue; }
          for_each_copy(p, [&](G4VSolid* solid, const G4Material* material) {
            geom::Transform<G4double> x = placement_transform(p);
            if (const G4VPhysicalVolume* anchor = p->GetAnchor()) {
              x = compose(placement_transform(anchor), x);
            }
            const geom::Transform<G4double> world_x = compose(parent_x, x);
            const int own = emit(p, solid, material, world_x, layer, index);
            mine.push_back(own);
            above.push_back(p->GetCopyNo());
            descend(p, world_x, layer + 1, depth + 1, own);
            above.pop_back();
          });
        }
        if (tree) { tell_daughters(index, in, mine); }
      };

  const geom::Transform<G4double> world_x = placement_transform(world);
  out.world = emit(world, world->GetLogicalVolume()->GetSolid(), world->GetLogicalVolume()->GetMaterial(), world_x, kWorldLayer, geom::kNoMother);
  above = {world->GetCopyNo()};
  descend(world, world_x, kWorldLayer + 1, 0, out.world);

  // Placements with an explicit layer sit directly in the world frame.
  for (G4VPhysicalVolume* p : placements) {
    if (p->ExplicitLayer() < 0) { continue; }
    const geom::Transform<G4double> x = placement_transform(p);
    const int own = emit(p, p->GetLogicalVolume()->GetSolid(), p->GetLogicalVolume()->GetMaterial(), x, p->ExplicitLayer(), geom::kNoMother);
    above.push_back(p->GetCopyNo());
    descend(p, x, p->ExplicitLayer() + 1, 0, own);
    above.pop_back();
  }

  return out;
}

}  // namespace g4gpu::g4
