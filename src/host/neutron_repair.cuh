#pragma once
//
// Which neutrons a run has: those of Geant4 11.1.1 as released, or, by default, those without its two faults (docs/RISK.md V977,
// docs/G4_FINDINGS.md 12 and 13). Both are in G4NeutronGeneralProcess, which QBBC of 11.0 to 11.3 uses:
//
//   1. its tables begin at 1 keV and a slower neutron reads their first node, so its capture stays at the share it has at 1 keV
//      instead of growing as 1/v: 200 times too small at thermal energy;
//   2. it charges a step that ended on a boundary at the mean free path of the material BEHIND the boundary, because it looks the new
//      cross section up first. A neutron that crosses air or a thin foil towards something dense interacts on the surface: 224.9 nGy
//      against 133.5 in example B1 at 100 MeV.
//
// `G4GPU_NEUTRONS=11.1.1` brings both back, for a comparison with that release; tools and gates that hold the engine to it set it. Geant4 has
// had three separate processes by default again since 11.4, and they have neither fault: they are what the repaired neutron is tested against.
//
// Everything here is host code: the kernels read the length of a table from the table and the order from the launch's wiring, so the
// choice compiles no kernel. That is also why the longer tables are built here and not in `upload_neutron_tables`, whose header every
// stepping unit includes.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "host/neutron_upload.cuh"
#include "physics/hadronic/wiring.cuh"

namespace g4gpu::host {

enum class Neutrons : int { kRepaired, k11_1_1 };

/// What this process has. Read once from the environment; a test sets it.
inline Neutrons& neutrons_choice() {
  static Neutrons choice = [] {
    const char* v = std::getenv("G4GPU_NEUTRONS");
    if (v == nullptr || *v == 0 || std::strcmp(v, "repaired") == 0) { return Neutrons::kRepaired; }
    if (std::strcmp(v, "11.1.1") == 0) { return Neutrons::k11_1_1; }
    std::printf("FATAL: G4GPU_NEUTRONS=%s: it is 11.1.1 or repaired (docs/RISK.md V977)\n", v);
    ::g4gpu::seats::leave(2);
  }();
  return choice;
}

/// The order of the step's bookkeeping that belongs to the choice.
inline had::NeutronGeneralOrder neutron_order_of(Neutrons which) {
  return which == Neutrons::kRepaired ? had::NeutronGeneralOrder::kReordered : had::NeutronGeneralOrder::kGeant4_11_1_1;
}

/// Where the repaired tables begin, MeV: 1e-10 eV, the last point of G4NeutronCaptureXS (its `elimit`), below which its capture is constant too. The
/// files of G4PARTICLEXS end at 1e-5 eV and the class goes on as 1/v from there. Neutrons do get there: QBBC's elastic scattering has targets at rest,
/// so a neutron cools below room temperature. Tables from 1e-5 eV gave 99 captures between 1e-6 and 1e-5 eV where 168 were due (V977).
template <typename real_t>
constexpr real_t repaired_min_energy() { return real_t(1e-16); }

/// G4NeutronGeneralProcess's three tables below 20 MeV from @p e_min on, with the 100 bins per decade its PreparePhysicsTable
/// gives them: what the class builds after `SetMinEnergyLimit(e_min)`. @p t has all five tables already.
template <typename real_t>
inline void ngp_extend_low(const hadronic::xs::PxsDataSet<real_t>& el, const hadronic::xs::PxsDataSet<real_t>& inel,
                           const hadronic::xs::PxsDataSet<real_t>& cap, const data::Material<real_t>* mats, int n_mat, real_t e_min,
                           hadronic::xs::NeutronGeneralTable<real_t>& t) {
  namespace hxs = hadronic::xs;
  const real_t e_max = hxs::ngp_middle_energy<real_t>();
  const int bins = 100 * static_cast<int>(std::lrint(std::log10(double(e_max) / double(e_min))));
  // The grid in double also for float: added up in float over 17 decades its last nodes are off by 4e-6, and beside a resonance the value there by 7e-4.
  std::vector<double> grid;
  hxs::ngp_build_log_grid<double>(double(e_min), double(e_max), bins, grid);
  t.e_low.assign(grid.begin(), grid.end());
  const std::size_t n = t.e_low.size();
  t.n_low = static_cast<int>(n);
  for (auto* v : {&t.t0, &t.t1, &t.t2}) { v->assign(n * n_mat, real_t(0)); }
  for (int m = 0; m < n_mat; ++m) {
    for (std::size_t j = 0; j < n; ++j) {
      const real_t e = t.e_low[j], loge = std::log(e);
      const real_t s_el = hxs::ngp_material_xs<real_t>(el, mats[m], e, loge);
      const real_t s_inel = hxs::ngp_material_xs<real_t>(inel, mats[m], e, loge);
      const real_t sum = s_el + s_inel + hxs::ngp_material_xs<real_t>(cap, mats[m], e, loge);
      t.t0[m * n + j] = sum;
      t.t1[m * n + j] = s_el / sum;
      t.t2[m * n + j] = (s_el + s_inel) / sum;
    }
  }
  auto view = [&](const std::vector<real_t>& values, std::vector<hxs::PhysVec<real_t>>& out, const hxs::PhysVec<real_t>*& p) {
    out.assign(n_mat, hxs::PhysVec<real_t>{});
    for (int m = 0; m < n_mat; ++m) {
      out[m].e = t.e_low.data();
      out[m].v = values.data() + m * n;
      out[m].n = t.n_low;
      out[m].type = hxs::kLogVector;
      hxs::phys_vec_initialise(out[m]);
    }
    p = out.data();
  };
  view(t.t0, t.v0, t.p0);
  view(t.t1, t.v1, t.p1);
  view(t.t2, t.v2, t.p2);
}

/// Puts the longer tables in the place of those `upload_neutron_tables` has just put on the device. 19 kB more a material in single precision.
template <typename real_t>
inline void repair_neutron_tables(NeutronTableOwner<real_t>& own, const data::Material<real_t>* mats, int n_mat, bool verbose = true) {
  namespace hxs = hadronic::xs;
  if (own.d_general == nullptr) { return; }
  const std::string dir = g4particlexs_subdir("neutron");
  data::ParticleXsTable<real_t> files[3];
  hxs::PxsDataSet<real_t> sets[3];
  const hxs::PxsKind kinds[3] = {hxs::PxsKind::kNeutronElastic, hxs::PxsKind::kNeutronInelastic, hxs::PxsKind::kNeutronCapture};
  for (int i = 0; i < 3; ++i) {
    if (!hxs::pxs_load<real_t>(kinds[i], hxs::neutron<real_t>(), dir, files[i], sets[i])) {
      std::printf("\nFATAL: G4PARTICLEXS4.0/neutron could be read a moment ago and cannot now (%s)\n", dir.c_str());
      ::g4gpu::seats::leave(1);
    }
  }
  hxs::NeutronGeneralTable<real_t> t;
  ngp_extend_low<real_t>(sets[0], sets[1], sets[2], mats, n_mat, repaired_min_energy<real_t>(), t);

  auto up = [&](const void* from, std::size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      std::printf("\nFATAL: could not put %zu bytes of the neutron's tables on the device\n", bytes);
      ::g4gpu::exit_after_cuda_error(1);
    }
    own.allocs.push_back(p);
    own.bytes += bytes;
    return p;
  };
  const auto* grid = static_cast<const real_t*>(up(t.e_low.data(), t.e_low.size() * sizeof(real_t)));
  auto row = [&](const std::vector<real_t>& values, std::vector<hxs::PhysVec<real_t>> v) {
    const auto* d = static_cast<const real_t*>(up(values.data(), values.size() * sizeof(real_t)));
    for (int m = 0; m < n_mat; ++m) {
      v[m].e = grid;
      v[m].v = d + std::size_t(m) * t.n_low;
    }
    return static_cast<const hxs::PhysVec<real_t>*>(up(v.data(), v.size() * sizeof v[0]));
  };
  had::NeutronGeneralXs<real_t> view;
  bool ok = cudaMemcpy(&view, own.d_general, sizeof view, cudaMemcpyDeviceToHost) == cudaSuccess;
  view.t0 = row(t.t0, t.v0);
  view.t1 = row(t.t1, t.v1);
  view.t2 = row(t.t2, t.v2);
  ok = ok && cudaMemcpy(own.d_general, &view, sizeof view, cudaMemcpyHostToDevice) == cudaSuccess;
  if (!ok) {
    std::printf("\nFATAL: could not replace the neutron's tables on the device\n");
    ::g4gpu::exit_after_cuda_error(1);
  }
  own.n_low = t.n_low;
  if (verbose) {
    std::printf("neutron tables: from %.3g eV on instead of 1 keV, %d nodes, %.3f MB in all (G4GPU_NEUTRONS=11.1.1 for the release's)\n",
                double(repaired_min_energy<real_t>()) * 1e6, t.n_low, double(own.bytes) / 1048576.0);
  }
}

/// The line of every run whose stage has the neutron's general process, so that no neutron number, and no dose of a beam that makes neutrons,
/// is without it.
/// @param n_low the length of the tables the run read, which says whose they are.
/// @param stepped a neutron, primary or secondary, was alive in this run.
inline void print_neutrons(had::NeutronGeneralOrder order, int n_low, bool stepped, std::FILE* out = stdout) {
  const bool tables = n_low != had::kNeutronXsLowNodes, charge = order == had::NeutronGeneralOrder::kReordered;
  const char* what = tables && charge     ? "repaired: capture below 1 keV and the step up to a boundary"
                     : !tables && !charge ? "of Geant4 11.1.1 as released, with its two faults"
                     : tables             ? "capture below 1 keV repaired, the step up to a boundary as released in Geant4 11.1.1"
                                          : "the step up to a boundary repaired, capture below 1 keV as released in Geant4 11.1.1";
  std::fprintf(out, "neutrons: %s (docs/RISK.md V977)%s\n", what, stepped ? "" : "; none in this run");
}

}  // namespace g4gpu::host
