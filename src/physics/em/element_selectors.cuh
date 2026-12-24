// Which element of a compound each electromagnetic interaction happens on (P52, docs/RISK.md V1050, V1051,
// V1053): the G4EmElementSelector of every model that has one, in one table of the engine's own.
//
// APART FROM THE LAMBDA TABLES, and uploaded in every run. A rate may come from a table, from a model at the
// step's energy (`G4GPU_EM_INTEGRAL=0`) or from a running Geant4 (the hybrid, which overwrites the engine's lambda
// tables on the card). The element is the same question in all three, and while the selectors were part of the
// lambda tables, two of the three lost them and fell back on Z^2 without a word.
//
// Without a selector, as in Geant4: the photoelectric effect (G4LivermorePhotoElectricModel asks the material
// and not the couple; `step_gamma` weighs its elements at the energy) and Compton scattering (no element).
#pragma once
#include <cmath>
#include <cstdio>

#include "core/units.cuh"
#include "data/brems_data.cuh"
#include "data/materials.cuh"
#include "data/rayleigh_data.cuh"
#include "physics/em/brems_rel.cuh"
#include "physics/em/coulomb_scattering.cuh"
#include "physics/em/em_element_selector.cuh"
#include "physics/em/hadron_lambda.cuh"
#include "physics/em/muon_radiative.cuh"
#include "physics/em/pair_production.cuh"

namespace g4gpu::em {

/// The selectors of one material.
template <typename real_t>
struct EmElementSelectorRow {
  using Selector = EmElementSelector<real_t>;
  Selector brem[2][2];                  ///< [e-, e+][G4SeltzerBergerModel, G4eBremsstrahlungRelModel]
  Selector conv;                        ///< G4PairProductionRelModel
  Selector rayl;                        ///< G4LivermoreRayleighModel
  Selector coul_lepton[2];              ///< G4eCoulombScatteringModel of e- and e+, from 100 MeV
  Selector coul_hadron[kNumHadCoulRows];  ///< the same of `hadron_coul_row`'s species
  Selector rad_brem[kNumRadiativeRows];  ///< G4MuBremsstrahlungModel, G4hBremsstrahlungModel of `radiative_row`'s species
  Selector rad_pair[kNumRadiativeRows];  ///< G4MuPairProductionModel, G4hPairProductionModel

  /// Calls @p f(name, selector) for every selector; the one list of them, for the check and the tests.
  template <typename F>
  __host__ void each(F f) {
    f("eBrem of e-, G4SeltzerBergerModel", brem[0][0]);
    f("eBrem of e-, G4eBremsstrahlungRelModel", brem[0][1]);
    f("eBrem of e+, G4SeltzerBergerModel", brem[1][0]);
    f("eBrem of e+, G4eBremsstrahlungRelModel", brem[1][1]);
    f("conversion", conv);
    f("Rayleigh scattering", rayl);
    f("CoulombScat of e-", coul_lepton[0]);
    f("CoulombScat of e+", coul_lepton[1]);
    f("CoulombScat of the proton", coul_hadron[0]);
    f("CoulombScat of the antiproton", coul_hadron[1]);
    f("CoulombScat of pi+-", coul_hadron[2]);
    f("CoulombScat of K+-", coul_hadron[3]);
    f("CoulombScat of mu+-", coul_hadron[4]);
    f("muBrems", rad_brem[0]);
    f("muPairProd", rad_pair[0]);
    f("hBrems of pi+-", rad_brem[1]);
    f("hPairProd of pi+-", rad_pair[1]);
    f("hBrems of K+-", rad_brem[2]);
    f("hPairProd of K+-", rad_pair[2]);
    f("hBrems of p and pbar", rad_brem[3]);
    f("hPairProd of p and pbar", rad_pair[3]);
  }
};
static_assert(kNumHadCoulRows == 5 && kNumRadiativeRows == 4, "EmElementSelectorRow::each names the selectors");

template <typename real_t>
struct EmElementSelectors : data::MaterialRows<EmElementSelectors<real_t>, EmElementSelectorRow<real_t>> {
  int n_materials = 0;

  /// `SelectTargetAtom` of the brems model that answers at @p e: the element's index in the material.
  /// Geant4 draws no uniform for a one-element material; the selector returns 0 for any.
  __host__ __device__ int brem_element(int mat, bool pos, real_t e, real_t x) const {
    const int model = (e > data::kSeltzerBergerLimit<real_t>()) ? 1 : 0;
    return this->row(mat).brem[pos ? 1 : 0][model].select(e, log(e), x);
  }
};

/// `G4EmUtility::InitialiseElementSelectors` for all of them. False, with a reason, if one cannot be made.
template <typename real_t>
__host__ inline bool build_element_selectors(const data::Material<real_t>* mats, int n,
                                             const data::SBTableSet<real_t>& sb,
                                             const data::RayleighTable<real_t>& ray,
                                             EmElementSelectors<real_t>& out) {
  out.need(n, "the element selectors");
  out.n_materials = n;
  const auto zi = [](const data::Material<real_t>& m, int i) { return static_cast<int>(m.z[i] + real_t(0.5)); };
  const double two_me = 2.0 * units::electron_mass_c2<double>();
  return data::for_each_material(n, [&](int m) {
    const data::Material<real_t>& mat = mats[m];
    EmElementSelectorRow<real_t>& row = out.row(m);
    const real_t lpm = mat.radiation_length * lpm_constant<real_t>();
    for (int i = 0; i < mat.n_elements; ++i) {
      if (sb.z_to_index[zi(mat, i)] < 0) {
        std::printf("FATAL: element selectors: no Seltzer-Berger table for Z = %d of material %d\n", zi(mat, i), m);
        return false;
      }
    }
    bool ok = build_element_selector<real_t>(
        mat, two_me, kEmParamMaxKinEnergy, 0.0,
        [&](int i, double e) {
          return static_cast<double>(pair_xs_per_atom_rel<real_t>(static_cast<real_t>(e), mat.z[i], lpm));
        },
        row.conv);
    ok = ok && build_element_selector<real_t>(
        mat, kEmParamMinKinEnergy, kEmParamMaxKinEnergy, 0.0,
        [&](int i, double e) {
          return static_cast<double>(data::rayleigh_xs_per_atom<real_t>(ray, zi(mat, i), static_cast<real_t>(e)));
        },
        row.rayl);
    for (int p = 0; ok && p < 2; ++p) {
      ok = build_coulomb_selector<real_t>(mat, p == 0 ? ParticleType::kElectron : ParticleType::kPositron,
                                          static_cast<double>(kMscEnergyLimit<real_t>()),
                                          row.coul_lepton[p]);
    }
    for (int r = 0; ok && r < kNumHadCoulRows; ++r) {
      ok = build_coulomb_selector<real_t>(mat, hadron_coul_row_species(r), kEmParamMinKinEnergy,
                                          row.coul_hadron[r]);
    }
    for (int r = 0; ok && r < kNumRadiativeRows; ++r) {
      ok = build_radiative_selector<real_t>(mat, r, false, mat.cut_gamma, row.rad_brem[r])
           && build_radiative_selector<real_t>(mat, r, true, mat.cut_positron, row.rad_pair[r]);
    }
    // eBrem: each model over its own range; MinPrimaryEnergy is the gamma cut for both, and the factor that
    // joins the two at 1 GeV is the same for every element.
    const double gcut = static_cast<double>(mat.cut_gamma);
    const double split = data::kSeltzerBergerLimit<double>();
    for (int p = 0; ok && p < 2; ++p) {
      const auto sb_xs = [&](int i, double e) {
        const int z = zi(mat, i);
        if (!(gcut < e)) { return 0.0; }
        const real_t t = static_cast<real_t>(e), total = t + units::electron_mass_c2<real_t>();
        const real_t dc = data::migdal_constant<real_t>() * mat.electron_density * total * total;
        return static_cast<double>(real_t(z) * real_t(z)
                                   * data::sb_xsection(sb.elements[sb.z_to_index[z]], t, mat.cut_gamma, dc, p == 1));
      };
      const auto rel_xs = [&](int i, double e) {
        const real_t t = static_cast<real_t>(e);
        return static_cast<double>(rel_brem_xs_per_atom(mat, zi(mat, i), t, mat.cut_gamma, t));
      };
      ok = build_element_selector<real_t>(mat, 1e-3, split, gcut, sb_xs, row.brem[p][0])
           && build_element_selector<real_t>(mat, split, kEmParamMaxKinEnergy, gcut, rel_xs, row.brem[p][1]);
    }
    return ok;
  });
}

/// Refuses, by name, a table in which a selector is missing or is not one for its material: no nodes, another
/// number of elements, shares outside [0, 1] or falling from one element to the next. Run on what is about to be
/// uploaded, before any track moves.
template <typename real_t>
__host__ inline bool check_element_selectors(const data::Material<real_t>* mats, int n,
                                             EmElementSelectors<real_t>& t) {
  bool ok = true;
  if (t.n_materials != n) {
    std::printf("FATAL: element selectors for %d materials in a scene of %d\n", t.n_materials, n);
    return false;
  }
  for (int m = 0; m < n; ++m) {
    t.row(m).each([&](const char* name, const EmElementSelector<real_t>& s) {
      const char* why = nullptr;
      if (s.n < 2 || s.n > kElmSelNodes) {
        why = "is missing";
      } else if (s.n_elm_minus_one != mats[m].n_elements - 1) {
        why = "has another number of elements than the material";
      }
      for (int j = 0; why == nullptr && j < s.n; ++j) {
        real_t before = real_t(0);
        for (int i = 0; i < s.n_elm_minus_one; ++i) {
          if (!(s.share[i][j] >= before && s.share[i][j] <= real_t(1))) { why = "has shares that are none"; }
          before = s.share[i][j];
        }
      }
      if (why != nullptr) {
        std::printf("FATAL: the element selector of %s in material %d %s\n", name, m, why);
        ok = false;
      }
    });
  }
  return ok;
}

}  // namespace g4gpu::em
