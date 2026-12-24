// P52 (docs/RISK.md V1053): makes the element selectors of `em/element_selectors.cuh` for the scene's materials,
// checks them and uploads them. In every run, whatever the integral-approach switches say.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "core/stop.cuh"
#include "data/brems_data.cuh"
#include "data/materials.cuh"
#include "data/rayleigh_data.cuh"
#include "host/pe_upload.cuh"  // the data directories
#include "physics/em/element_selectors.cuh"

namespace g4gpu::host {

/// The selectors, from the Seltzer-Berger and Rayleigh files of the materials' own elements. False, with a
/// reason printed, if they cannot be made or do not pass the check.
template <typename real_t>
inline bool make_element_selectors(const data::Material<real_t>* mats, int n, real_t range_cut,
                                   em::EmElementSelectors<real_t>& out) {
  std::vector<int> zs;
  for (int m = 0; m < n; ++m) {
    for (int i = 0; i < mats[m].n_elements; ++i) {
      const int z = static_cast<int>(mats[m].z[i] + real_t(0.5));
      if (std::find(zs.begin(), zs.end(), z) == zs.end()) { zs.push_back(z); }
    }
  }
  std::sort(zs.begin(), zs.end());
  const int nz = static_cast<int>(zs.size());
  auto sb = std::make_unique<data::SBTableSet<real_t>>();
  auto ray = std::make_unique<data::RayleighTable<real_t>>();
  std::vector<real_t> ray_e, ray_v;
  if (!data::load_sb_tables<real_t>(default_sb_dir(), zs.data(), nz, *sb)
      || !data::load_rayleigh<real_t>(default_rayl_dir(), zs.data(), nz, *ray, ray_e, ray_v)) {
    std::printf("FATAL: element selectors: the Seltzer-Berger or the Rayleigh tables are not in %s, %s\n",
                default_sb_dir().c_str(), default_rayl_dir().c_str());
    return false;
  }
  ray->table_e = ray_e.data();
  ray->table_v = ray_v.data();
  return em::build_element_selectors<real_t>(mats, n, *sb, *ray, range_cut, out)
         && em::check_element_selectors<real_t>(mats, n, out);
}

#ifdef __CUDACC__
/// Never null: a run without them stops here.
template <typename real_t>
inline em::EmElementSelectors<real_t>* upload_element_selectors(const data::Material<real_t>* h_mats,
                                                                int n_materials, real_t range_cut) {
  auto h = std::make_unique<em::EmElementSelectors<real_t>>();
  if (!make_element_selectors<real_t>(h_mats, n_materials, range_cut, *h)) { ::g4gpu::seats::leave(1); }
  em::EmElementSelectors<real_t>* d = nullptr;
  if (cudaMalloc(&d, sizeof(*h)) != cudaSuccess
      || cudaMemcpy(d, h.get(), sizeof(*h), cudaMemcpyHostToDevice) != cudaSuccess) {
    std::printf("FATAL: element selectors: device upload of %zu bytes failed\n", sizeof(*h));
    ::g4gpu::exit_after_cuda_error(1);
  }
  return d;
}
#endif

}  // namespace g4gpu::host
