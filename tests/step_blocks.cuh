// The geometry of the whole-step recordings (ref/settings/{lepton,gamma,hadron}_steps.cc) and its materials (P52, V1064).
//
// Air, 100 mm of block a from z = 0, 30 mm of block b behind it, and a tank c. The first recording has water, bone and
// water there; the second, "metals", lead, aluminium and polyethylene, built as G4NistManager builds them for a user.
#pragma once
#include <cstdio>
#include <cstring>
#include <string>

#include "data/materials.cuh"
#include "data/nist_materials.hh"
#include "physics/scene.cuh"

namespace step_blocks {
using namespace g4gpu;
using real_t = double;

/// The index of the NIST material @p name, added to @p t; -1 if there is none.
inline int add_nist(data::MaterialTable<real_t>& t, const char* name) {
  for (const g4::nist::NistMaterial& e : g4::nist::kNistMaterials) {
    if (std::strcmp(e.name, name) != 0 || e.n_components > data::kMaxElements) { continue; }
    int z[data::kMaxElements];
    real_t w[data::kMaxElements];
    for (int k = 0; k < e.n_components; ++k) { z[k] = e.components[k].z; w[k] = e.components[k].fraction; }
    const auto state = e.state == 1 ? data::MaterialState::kSolid : e.state == 2 ? data::MaterialState::kLiquid
                       : e.state == 3 ? data::MaterialState::kGas : data::MaterialState::kAuto;
    const int i = data::add_material<real_t>(t, e.density_g_cm3, e.n_components, z, w, e.mean_excitation_eV, real_t(0.7), state);
    if (i >= 0) {
      if (e.has_sternheimer) { data::set_sternheimer<real_t>(t.m[i], e.cbar, e.x0, e.x1, e.a, e.m, e.delta0); }
      data::set_nist_stopping<real_t>(t.m[i], e.name, nullptr);
    }
    return i;
  }
  return -1;
}

struct Blocks {
  data::MaterialTable<real_t> table{};
  geom::Volume<real_t> vol[4];
  std::string name[4] = {"G4_AIR", "G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_WATER"};

  bool build(bool metals) {
    data::build_b1_materials<real_t>(table.m);
    table.count = data::kNumMaterials;
    int m[4] = {data::kAir, data::kWater, data::kBoneCompact, data::kWater};
    if (metals) {
      const char* const other[3] = {"G4_Pb", "G4_Al", "G4_POLYETHYLENE"};
      for (int i = 0; i < 3; ++i) {
        name[i + 1] = other[i];
        m[i + 1] = add_nist(table, other[i]);
        if (m[i + 1] < 0) { return false; }
      }
    }
    vol[0] = {{geom::SolidType::kBox, {3000, 1000, 1000}}, geom::make_translation<real_t>({0, 0, 0}), 0, m[0], 0};
    vol[1] = {{geom::SolidType::kBox, {100, 100, 50}}, geom::make_translation<real_t>({0, 0, 50}), 1, m[1], 0};
    vol[2] = {{geom::SolidType::kBox, {100, 100, 15}}, geom::make_translation<real_t>({0, 0, 115}), 1, m[2], 0};
    vol[3] = {{geom::SolidType::kBox, {700, 700, 700}}, geom::make_translation<real_t>({2000, 0, 0}), 1, m[3], 0};
    return true;
  }
  /// The volume a recorded step is in: its material names it, and x tells the water of block a from the tank's.
  int volume_of(const std::string& material, double x) const {
    if (material == name[0]) { return 0; }
    if (material == name[2]) { return 2; }
    if (x > 1000 && material == name[3]) { return 3; }
    return material == name[1] ? 1 : -1;
  }
};
}  // namespace step_blocks
