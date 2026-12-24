// G4EmElementSelector: which element of a compound an electromagnetic model interacts with
// (P52, docs/RISK.md V1050).
//
// `G4VEmModel::SelectTargetAtom` does not weigh the elements by their cross sections at the energy of the
// interaction. `G4EmUtility::InitialiseElementSelectors` gives every model one selector per material-cuts
// couple, and a selector holds, for every element but the last, the CUMULATIVE SHARE of the cross section at the
// nodes of a G4PhysicsLogVector without a spline - linear in the energy between nodes that are nearly a decade
// apart: `lrint(NumberOfBinsPerDecade * ln(emax/emin) / (6 ln 10))` bins, so the 7 "bins per decade" are 7 bins
// in SIX decades. That table is what is transcribed; the shares at the energy itself would be another choice.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "data/materials.cuh"
#include "physics/em/em_lambda_table.cuh"

namespace g4gpu::em {

/// The longest is Rayleigh's, 0.1 keV to 100 TeV in 14 bins; the builder refuses more by name.
constexpr int kElmSelNodes = 16;

/// An interaction asks for an element and there is no selector: the run stops. Every other answer would be a
/// quiet one - the first element, or shares Geant4 does not use, as Z^2 was for bremsstrahlung until V1050.
/// `check_element_selectors` (em/element_selectors.cuh) refuses such a table by name before any track moves;
/// this is for a scene that never went through it.
__host__ __device__ inline void element_selector_missing() {
#ifdef __CUDA_ARCH__
  __trap();
#else
  std::printf("FATAL: an electromagnetic interaction has no element selector (Scene::elements, docs/RISK.md V1053)\n");
  std::exit(3);
#endif
}

/// `G4EmElementSelector` of one model, one particle and one couple.
template <typename real_t>
struct EmElementSelector {
  int n_elm_minus_one = 0;  ///< `nElmMinusOne`
  int n = 0;                ///< nodes
  real_t edge_min = 0, edge_max = 0, inv_dbin = 0, log_emin = 0;
  real_t e[kElmSelNodes];
  real_t share[data::kMaxElements - 1][kElmSelNodes];  ///< `xSections`, normalised

  /// `SelectRandomAtom(e, loge)` for the uniform @p x: the index of the element in the material.
  /// The bin is `G4PhysicsVector::ComputeLogVectorBin`, the value `Interpolation` without its spline.
  __host__ __device__ int select(real_t en, real_t loge, real_t x) const {
    if (n < 2) { element_selector_missing(); }
    const bool inside = en > edge_min && en < edge_max;
    int idx = 0;
    real_t b = real_t(0);
    if (inside) {
      idx = static_cast<int>((loge - log_emin) * inv_dbin);
      if (idx > n - 2) { idx = n - 2; }
      b = (en - e[idx]) / (e[idx + 1] - e[idx]);
    } else if (en >= edge_max) {
      idx = n - 1;
    }
    for (int i = 0; i < n_elm_minus_one; ++i) {
      const real_t y = share[i][idx];
      if (x <= (inside ? y + b * (share[i][idx + 1] - y) : y)) { return i; }
    }
    return n_elm_minus_one;
  }
};

/// `G4EmUtility::InitialiseElementSelectors` for one couple and `G4EmElementSelector::Initialise`.
/// @param elow, ehigh  the model's own limits; @param min_primary  its `MinPrimaryEnergy`.
/// @param xs  `xs(i, e)`: `ComputeCrossSectionPerAtom` of the material's element i above the cut.
template <typename real_t, typename XsFn>
__host__ inline bool build_element_selector(const data::Material<real_t>& mat, double elow, double ehigh,
                                            double min_primary, XsFn xs, EmElementSelector<real_t>& out) {
  const double emin = std::fmax(elow, min_primary);
  const double emax = std::fmax(ehigh, 10 * emin);
  const double invlog106 = 1.0 / (6 * std::log(10.));
  int nbins = g4_lrint(kEmParamBinsPerDecade * std::log(emax / emin) * invlog106);
  if (nbins < 3) { nbins = 3; }
  if (nbins + 1 > kElmSelNodes) {
    std::printf("FATAL: an element selector of %d nodes is past kElmSelNodes = %d\n", nbins + 1, kElmSelNodes);
    return false;
  }
  LogVecHost h;
  h.make(emin, emax, nbins, /*use_spline=*/false);
  out.n = h.n();
  out.n_elm_minus_one = mat.n_elements - 1;
  out.edge_min = static_cast<real_t>(h.edge_min);
  out.edge_max = static_cast<real_t>(h.edge_max);
  out.inv_dbin = static_cast<real_t>(h.inv_dbin);
  out.log_emin = static_cast<real_t>(h.log_emin);
  double cum[data::kMaxElements][kElmSelNodes] = {};
  const int last = mat.n_elements - 1;
  for (int j = 0; j <= nbins; ++j) {
    double cross = 0.0;
    for (int i = 0; i <= last; ++i) {
      cross += static_cast<double>(mat.n_atoms[i]) * xs(i, h.e[static_cast<std::size_t>(j)]);
      cum[i][j] = cross;
    }
  }
  // "xSections start from null, so use probabilities from the next bin", and the same at the end.
  const bool no_first = cum[last][0] == 0.0, no_last = cum[last][nbins] == 0.0;
  for (int i = 0; no_first && i <= last; ++i) { cum[i][0] = cum[i][1]; }
  if (no_last && cum[last][nbins] == 0.0) {
    for (int i = 0; i <= last; ++i) { cum[i][nbins] = cum[i][nbins - 1]; }
  }
  for (int j = 0; j <= nbins; ++j) {
    out.e[j] = static_cast<real_t>(h.e[static_cast<std::size_t>(j)]);
    const double cross = cum[last][j];
    for (int i = 0; i < last; ++i) {
      out.share[i][j] = static_cast<real_t>((cross > 0.0) ? cum[i][j] / cross : cum[i][j]);
    }
  }
  return true;
}

}  // namespace g4gpu::em
