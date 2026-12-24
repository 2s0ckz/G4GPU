// The meson-baryon elastic cross section - the first channel in this package a PION can reach.
//
// Transcribed from G4XAqmTotal, G4XAqmElastic and G4XMesonBaryonElastic (im_r_matrix, 11.1.1),
// with `G4Pow::powN` and `G4VCollision::GetNumberOfPartons`.
//
// QBBC gives `G4BinaryCascade` every pi+ and pi- from 0 to 1.5 GeV, and
// `G4BinaryCascade::ApplyYourself`'s first statement is an `&&` on the species, so a pion enters
// the cascade at EVERY energy (bic/binary_cascade.cuh). `G4Scatterer`'s second channel is
// `G4CollisionMesonBaryon`, a composite of `G4CollisionMesonBaryonToResonance` and
// `G4CollisionMesonBaryonElastic`; this file is the second of those two.
//
// ## G4XMesonBaryonElastic does not use its own tracks' identities
//
// It builds a DUMMY pi+ and a DUMMY proton carrying the real four-momenta, evaluates
// `G4XPDGElastic` on that pair, and scales the answer by the ratio of two AQM cross sections:
//
//     sigma = G4XPDGElastic(pi+ dummy, p dummy) * G4XAqmElastic(trk1, trk2)
//                                              / G4XAqmElastic(pi+ dummy, p dummy)
//
// The dummy tracks carry the real momenta and the PDG masses of a pi+ and a proton, so the
// `pLab` the PDG fit is read at is built from the real kinematics and the reference masses. The
// species enter only through the ratio.
//
// **The ratio is 1 for a pion, and for every meson without strange quarks.** `G4XAqmTotal` depends on nothing but
// the quark content: the number of strange quarks, the number of others, and whether a particle has two. The cascade
// also makes rho, omega, eta, K, K* and f2, as daughters of its resonances; they are in charge here like a pion
// (docs/RISK.md V961). A kaon's ratio is (1 - 0.4)^1.5.
//
// ## Two things in G4XAqmTotal that are wrong and cannot bite here
//
// **The strangeness ratio is an INTEGER division.** `G4int sTrk1`, `G4int qTrk1`, and
// `G4double sRatio1 = sTrk1 / qTrk1;` - so a Lambda (one strange quark, two non-strange) gets
// 1/2 = 0 where the physical ratio is 0.5, and the `(1 - 0.4*sRatio)` suppression is skipped
// entirely. Only a particle with at least as many strange quarks as non-strange - a kaon, a Xi,
// an Omega - gets a non-zero ratio. A phi has no non-strange quark, so its ratio stays 0.
//
// **`G4XAqmElastic` raises a dimensioned quantity to a non-integer power.**
// `sigma = 0.39 * powA(sigmaTot, 1.5)` with `sigmaTot` in Geant4's internal area units, about
// 2.7e-24 mm^2, so the result is about 4e-36 - nine orders below the cross section it is
// compared against in the `if (sigma > sigmaTot) throw` that follows, which is why the throw
// never fires. The number is meaningless on its own and is only ever used as a ratio, where the
// units and the 0.39 cancel. Reproduced exactly, because the ratio is only exactly 1 if both
// sides are computed the same way.
//
// ## REFUSED, by name
//
//   * a code with no quark digits, a lepton say. The gamma has its own case below.
//   * `G4XAqmTotal`'s **gamma** case, which `G4XMesonBaryonElastic` tests for separately and
//     answers with a zero cross section. That branch IS transcribed, because the test is on the
//     LIGHTER of the two tracks and a photon is lighter than a pion.
#ifndef G4GPU_BIC_IMR_XSEC_MESON_CUH
#define G4GPU_BIC_IMR_XSEC_MESON_CUH

#include <cmath>

#include "physics/hadronic/bic/im_r/xsec_nn.cuh"

namespace g4gpu::bic::imr {

/// PDG codes this file knows the quark content of.
enum : int { kPdgPiZero = 111, kPdgGamma = 22 };

/// `G4VCollision::GetNumberOfPartons` split into the two counts `G4XAqmTotal` reads: `ns` is
/// `GetQuarkContent(3) + GetAntiQuarkContent(3)` (strange) and `nq` is the same sum over
/// flavours 1, 2, 4, 5 and 6.
///
/// Returns false and sets the refusal for a species it does not know, rather than answering
/// (0, 0) - which `G4XAqmTotal` would turn into a perfectly plausible 40 mb.
__host__ __device__ inline bool parton_counts(int pdg, int& nq, int& ns, XsecRefusal& ref) {
  nq = 0;
  ns = 0;
  bool n_bad = false;
  switch (pdg) {
    case kPdgProton:
    case kPdgNeutron:
      nq = 3;
      return true;
    case kPdgPiPlus:
    case kPdgPiMinus:
    case kPdgPiZero:
      nq = 2;
      return true;
    case kPdgGamma:
      return true;  // no quarks at all; G4XMesonBaryonElastic tests for it before it gets here
    default:
      break;
  }
  // Every other hadron, by the quark digits of its code: nq2 nq3 of a meson, nq1 nq2 nq3 of a baryon, before the last digit 2J+1
  // and behind the digits of its excitation. K0L and K0S, 130 and 310, are one s and one d there too.
  const int c = ((pdg < 0) ? -pdg : pdg) / 10;
  const int digit[3] = {c % 10, (c / 10) % 10, (c / 100) % 10};
  const int n = (digit[2] != 0) ? 3 : 2;
  for (int i = 0; i < n; ++i) {
    if (digit[i] == 0 || digit[i] > 6) {
      nq = ns = 0;
      n_bad = true;
      break;
    }
    if (digit[i] == 3) { ++ns; } else { ++nq; }
  }
  if (!n_bad) { return true; }
  ref.pair = true;
  ref.pdg1 = pdg;
  return false;
}

/// `G4Pow::powN(x, n)` for the small non-negative `n` this file uses - a loop of multiplications
/// below |n| = 9 and `std::pow` above it, with zero base giving zero.
__host__ __device__ inline double g4pow_pow_n(double x, int n) {
  if (x == 0.0) { return 0.0; }
  const int an = (n >= 0) ? n : -n;
  if (an > 8) { return std::pow(x, static_cast<double>(n)); }
  double res = 1.0;
  if (n >= 0) {
    for (int i = 0; i < n; ++i) { res *= x; }
  } else {
    const double y = 1.0 / x;
    for (int i = 0; i < an; ++i) { res *= y; }
  }
  return res;
}

/// `G4XAqmTotal::CrossSection` - the additive quark model's total cross section, which depends on
/// nothing but the two quark contents.
///
/// `s_ratio` is computed as Geant4 computes it: an INTEGER division assigned to a double. See the
/// file header.
__host__ __device__ inline double x_aqm_total(int nq1, int ns1, int nq2, int ns2) {
  double s_ratio1 = 0.0;
  if (nq1 != 0) { s_ratio1 = static_cast<double>(ns1 / nq1); }
  double s_ratio2 = 0.0;
  if (nq2 != 0) { s_ratio2 = static_cast<double>(ns2 / nq2); }
  int n_mesons = 0;
  if (ns1 + nq1 == 2) { ++n_mesons; }
  if (ns2 + nq2 == 2) { ++n_mesons; }
  return 40.0 * g4pow_pow_n(2.0 / 3.0, n_mesons) * (1.0 - 0.4 * s_ratio1) *
         (1.0 - 0.4 * s_ratio2) * millibarn();
}

/// `G4XAqmElastic::CrossSection` - `0.39 * powA(sigmaTot, 1.5)`, in whatever units that leaves.
///
/// Geant4 throws a `G4HadronicException` if the result exceeds the total; it cannot, by nine
/// orders of magnitude, for the reason the file header gives. The comparison is transcribed as a
/// flag rather than a throw.
__host__ __device__ inline double x_aqm_elastic(int nq1, int ns1, int nq2, int ns2,
                                                bool& exceeds_total) {
  const double sigma_tot = x_aqm_total(nq1, ns1, nq2, ns2);
  const double sigma = 0.39 * g4gpu::data::g4pow_pow_a<double>(sigma_tot, 1.5);
  exceeds_total = (sigma > sigma_tot);
  return sigma;
}

/// `G4XMesonBaryonElastic::CrossSection`.
///
/// `m_pi_plus` and `m_proton` are the two PDG masses the dummy tracks are built with; they are
/// parameters because there is no particle table in a kernel, and they are what the PDG elastic
/// fit is then read at.
__host__ __device__ inline double x_meson_baryon_elastic(int pdg1, int pdg2, double m1, double m2,
                                                         const LorentzVector& p1,
                                                         const LorentzVector& p2,
                                                         double m_pi_plus, double m_proton,
                                                         XsecRefusal& ref) {
  // `FindLightParticle` compares the two PDG masses; a photon is lighter than a pion and gives
  // a zero cross section.
  const int light_pdg = (m1 < m2) ? pdg1 : pdg2;
  if (light_pdg == kPdgGamma) { return 0.0; }

  int nq1 = 0, ns1 = 0, nq2 = 0, ns2 = 0;
  if (!parton_counts(pdg1, nq1, ns1, ref) || !parton_counts(pdg2, nq2, ns2, ref)) { return 0.0; }
  // The dummy pair is always (pi+, proton): two non-strange partons and three.
  bool dummy_exceeds = false;
  bool real_exceeds = false;
  const double x_aqm_dummy = x_aqm_elastic(2, 0, 3, 0, dummy_exceeds);
  const double x_aqm = x_aqm_elastic(nq1, ns1, nq2, ns2, real_exceeds);
  double factor = 1.0;
  if (x_aqm_dummy != 0.0) { factor = x_aqm / x_aqm_dummy; }

  // The two dummy tracks carry the REAL four-momenta and the reference masses, so `sqrt(s)` is
  // built from the real kinematics and the PDG fit is keyed on (pi+, p).
  const double sqrt_s = (p1 + p2).mag();
  XsecRefusal pdg_ref;
  const double sigma =
      x_pdg_elastic(kPdgPiPlus, kPdgProton, m_pi_plus, m_proton, sqrt_s, pdg_ref);
  if (pdg_ref.any()) { ref = pdg_ref; }
  return sigma * factor;
}

}  // namespace g4gpu::bic::imr

#endif
