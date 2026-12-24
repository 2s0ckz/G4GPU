// P52 (docs/RISK.md V1040-): builds the lambda tables and the hadronic cross-section peaks of
// `em/hadron_lambda.cuh` for the scene's materials, and uploads them. Null - with
// `G4GPU_HADRON_INTEGRAL=0`, or with P44's `G4GPU_EM_INTEGRAL=0` - is the arithmetic before P52:
// every model and cross section at the step's own energy.
//
// `G4GPU_HADRON_INTEGRAL=em` keeps only the electromagnetic half and `=had` only the hadronic one.
// They are study switches: a moved dose is put down to one or the other by running both.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include "core/stop.cuh"
#include "data/materials.cuh"
#include "host/g4data.cuh"
#include "host/lepton_lambda_upload.cuh"
#include "physics/em/hadron_lambda.cuh"
#include "physics/hadronic/elastic_wiring.cuh"
#include "physics/hadronic/inelastic_wiring.cuh"

namespace g4gpu::host {

/// `G4HadronicProcess::BuildPhysicsTable` for the elastic and inelastic processes of p, pi+-, K+:
/// the peaks of the port's own cross sections - the functions the stepper calls - in each material.
/// The tables those functions read are rebuilt here because the engine's are device pointers. False
/// when G4PARTICLEXSDATA cannot be resolved; the inelastic half is then `kNone`, as the engine
/// then gives no charged hadron an inelastic process.
template <typename real_t>
inline bool build_hadronic_peaks(const data::Material<real_t>* mats, int n,
                                 em::HadronLambdaTables<real_t>& out) {
  namespace hxs = g4gpu::hadronic::xs;
  auto nuc_el = std::make_unique<hxs::BggNucleonTable<real_t>>();
  auto pi_el = std::make_unique<hxs::BggPionTable<real_t>>();
  auto pi_in = std::make_unique<hxs::BggPionTable<real_t>>();
  hxs::bgg_build_nucleon_table<real_t>(/*is_elastic=*/true, *nuc_el, /*built_for_proton=*/true);
  hxs::bgg_build_pion_table<real_t>(/*is_elastic=*/true, *pi_el);
  hxs::bgg_build_pion_table<real_t>(/*is_elastic=*/false, *pi_in);
  had::ElasticTables<real_t> et{};
  et.bgg_nucleon = nuc_el.get();
  et.bgg_pion = pi_el.get();
  had::InelasticTables<real_t> it{};
  it.bgg_pion = pi_in.get();
  auto pxs = std::make_unique<data::ParticleXsTable<real_t>>();
  hxs::PxsDataSet<real_t> ds;
  const std::string dir = g4particlexs_subdir("proton");
  const bool ok = !dir.empty()
                  && hxs::pxs_load<real_t>(hxs::PxsKind::kParticleInelastic,
                                           hxs::proton<real_t>(), dir, *pxs, ds);
  if (ok) { it.particle[0] = &ds; }

  const ParticleType species[em::kNumHadPeakRows] = {
      ParticleType::kProton, ParticleType::kPionPlus, ParticleType::kPionMinus,
      ParticleType::kKaonPlus};
  for (int r = 0; r < em::kNumHadPeakRows; ++r) {
    const ParticleType t = species[r];
    const auto shape = static_cast<em::XsShape>(static_cast<int>(
        had::inelastic_xs_type<real_t>(had::inelastic_projectile<real_t>(t, 0, 0))));
    em::find_hadronic_peaks<real_t>(n, shape, [&](int m, double e) {
      hxs::MaterialXs<real_t> mxs{};
      return static_cast<double>(had::elastic_xs_per_volume<real_t>(
          et, mats[m], t, static_cast<real_t>(e), mxs, 0, 0));
    }, out.elastic[r]);
    if (!ok) { continue; }
    em::find_hadronic_peaks<real_t>(n, shape, [&](int m, double e) {
      hxs::MaterialXs<real_t> mxs{};
      return static_cast<double>(had::inelastic_xs_per_volume<real_t>(
          it, mats[m], t, static_cast<real_t>(e), 0, 0, mxs));
    }, out.inelastic[r]);
  }
  return ok;
}

#ifdef __CUDACC__
template <typename real_t>
inline em::HadronLambdaTables<real_t>* upload_hadron_lambda(const data::Material<real_t>* h_mats,
                                                            int n_materials, real_t range_cut) {
  const char* env = std::getenv("G4GPU_HADRON_INTEGRAL");
  const std::string mode = (env != nullptr) ? env : "";
  if (mode == "0" || !lepton_integral_requested()) {
    std::printf("mu/hadron/ion integral approach: OFF - every rate at the step's own energy\n");
    return nullptr;
  }
  if (!mode.empty() && mode != "1" && mode != "em" && mode != "had") {
    std::printf("FATAL: G4GPU_HADRON_INTEGRAL=%s; it takes 0, 1, em or had\n", mode.c_str());
    ::g4gpu::seats::leave(1);
  }
  auto h = std::make_unique<em::HadronLambdaTables<real_t>>();
  h->em_on = (mode != "had");
  h->hadronic_on = (mode != "em");
  if (!em::build_hadron_lambda_tables<real_t>(h_mats, n_materials, range_cut, *h)) {
    std::printf("FATAL: mu/hadron/ion lambda tables could not be built\n");
    ::g4gpu::seats::leave(1);
  }
  build_hadronic_peaks<real_t>(h_mats, n_materials, *h);
  em::HadronLambdaTables<real_t>* d = nullptr;
  if (cudaMalloc(&d, sizeof(*h)) != cudaSuccess
      || cudaMemcpy(d, h.get(), sizeof(*h), cudaMemcpyHostToDevice) != cudaSuccess) {
    std::printf("FATAL: mu/hadron/ion lambda tables: device upload of %zu bytes failed\n",
                sizeof(*h));
    ::g4gpu::exit_after_cuda_error(1);
  }
  std::printf("mu/hadron/ion integral approach: %d ionisation, %d CoulombScat and 2 muon radiative "
              "tables for %d materials (%zu kB)%s\n",
              em::kNumHadIoniRows, em::kNumHadCoulRows, n_materials, sizeof(*h) / 1024,
              h->em_on && h->hadronic_on ? ""
              : h->em_on                 ? " - G4GPU_HADRON_INTEGRAL=em: hadronic part OFF"
                                         : " - G4GPU_HADRON_INTEGRAL=had: electromagnetic part OFF");
  return d;
}
#endif

}  // namespace g4gpu::host
