// Energy-loss fluctuations: G4UrbanFluctuation, and G4UniversalFluctuation for G4IonFluctuations.
//
// The stopping power is a mean. A real particle crossing a real step loses a *sample* from a
// distribution whose mean is that number, and the width of that distribution is what gives a
// Bragg peak its distal edge. Without this a proton beam's protons all stop at the same depth
// to within the step size: the first comparison of this port's depth-dose curve against
// Geant4's had the peak in the right place, the plateau right to a per cent, and a falloff
// three bins wide against Geant4's twelve.
//
// Transcribed from G4UniversalFluctuation::SampleFluctuations and the two forms of ::SampleGlandz
// (11.1.1): the loss is a sum over excitations at fixed energies plus an ionisation term sampled
// from a 1/E^2 spectrum between e0 and the production cut.
//
// WHICH OF THE TWO. G4EmParameters' default is fUniversalFluctuation, and until V929 this port used
// that model for everything. But G4EmStandardPhysics' constructor (line 93, QBBC's EM physics) sets
// fUrbanFluctuation - and so do option3, option4, Livermore and Penelope - and
// G4EmStandUtil::ModelOfFluctuations hands G4UrbanFluctuation to eIoni, muIoni and hIoni. It is a
// G4UniversalFluctuation with its own SampleGlandz: two excitation levels in place of one, and a
// narrower low side in thin layers. `sample_fluctuation` is that model. The universal one remains
// for the only place in QBBC that has it: G4IonFluctuations.cc:80 makes one for its fast ions.
//
// Two things this file needs that the transport did not already have: a Poisson deviate and a
// Gamma deviate. Both are below, and both are transcriptions rather than inventions - G4Poisson
// exactly, G4RandGamma by algorithm rather than by line, since its result only has to have the
// right distribution and its internal rejection sequence is not observable.
//
// The Gaussian is NOT made here. SampleFluctuations (G4UniversalFluctuation.cc:138) and
// SampleGauss (G4UniversalFluctuation.hh:156) both call `G4RandGauss::shoot(rndm, mean, sigma)`,
// and `G4RandGauss` is `CLHEP::RandGaussQ` (Randomize.hh:47): one uniform per value, through the
// shared transcription in core/rand_gauss_q.cuh. Until P17 this file drew a Box-Muller pair at
// both sites, under a comment calling it "the same distribution by a different route"; it is
// not the same distribution (RandGaussQ's variance is 1.000135) and it was two uniforms where
// Geant4 takes one. docs/RISK.md V180 and V185.
#pragma once
#include <cmath>

/// __noinline__ where the device compiler understands it, nothing on the host.
#if defined(__CUDACC__)
#define G4GPU_NOINLINE __noinline__
#else
#define G4GPU_NOINLINE
#endif

#include "core/particle.cuh"
#include "core/rand_gauss_q.cuh"
#include "core/units.cuh"
#include "data/materials.cuh"
#include "physics/em/electron_processes.cuh"  // twopi_mc2_rcl2

namespace g4gpu::em {

/// Verbatim from G4Poisson (G4Poisson.hh): a direct inversion below a mean of 16 and a
/// Gaussian approximation above it. The cutover and the +0.5 rounding are Geant4's.
template <typename real_t, typename Rng>
__host__ __device__ inline int g4_poisson(real_t mean, Rng& rng) {
  constexpr real_t kBorder = real_t(16);
  constexpr real_t kLimit = real_t(2e9);
  if (mean <= kBorder) {
    const real_t position = rng.uniform();
    real_t value = exp(-mean);
    real_t sum = value;
    int n = 0;
    // Bounded where Geant4's while is not. The inversion terminates with probability one, but
    // a device kernel that can spin forever on a denormal is a hang with no diagnostic; at a
    // mean of 16 the chance of needing more than 200 terms is far below any floating-point
    // resolution.
    while (sum <= position && n < 200) {
      ++n;
      value *= mean / real_t(n);
      sum += value;
    }
    return n;
  }
  real_t t = sqrt(real_t(-2) * log(rng.uniform()));
  const real_t y = units::twopi<real_t>() * rng.uniform();
  t *= cos(y);
  const real_t value = mean + t * sqrt(mean) + real_t(0.5);
  if (value <= real_t(0)) { return 0; }
  return static_cast<int>(fmin(value, kLimit));
}

/// The standard normal inside `g4_gamma`'s Marsaglia-Tsang rejection, by Box-Muller - and NOT a
/// `G4RandGauss` site, which is why it is not `rand_gauss_q`.
///
/// `G4RandGamma` is `CLHEP::RandGamma`, and `RandGamma::genGamma` draws the normal its
/// algorithm GD needs INLINE, by the polar method (RandGamma.cc:130-134); nothing in it calls
/// `G4RandGauss`. `g4_gamma` below is a surrogate for that function by distribution, not a
/// transcription of it, and Marsaglia-Tsang is exact only on an exact normal, which RandGaussQ
/// is not (docs/RISK.md V185). So this stays what it was - `g4_gauss(0, 1)` before P17, the
/// same Box-Muller pair to the bit - and the surrogate itself is refused by name there rather
/// than changed here.
template <typename real_t, typename Rng>
__host__ __device__ inline real_t gamma_box_muller_normal(Rng& rng) {
  const real_t u1 = rng.uniform(), u2 = rng.uniform();
  return sqrt(real_t(-2) * log(u1)) * cos(units::twopi<real_t>() * u2);
}

/// Gamma deviate with shape @p a and unit scale, standing in for G4RandGamma::shoot(a, 1).
///
/// Marsaglia and Tsang (2000) for a >= 1, with the standard a < 1 boost. Chosen over
/// transcribing CLHEP's own rejection because only the distribution is observable and this one
/// has a bounded expected iteration count - CLHEP's RandGamma uses a loop whose worst case is
/// not obviously bounded, which on a device is the difference between slow and hung.
template <typename real_t, typename Rng>
__host__ __device__ inline real_t g4_gamma(real_t a, Rng& rng) {
  if (!(a > real_t(0))) { return real_t(0); }
  real_t boost = real_t(1);
  if (a < real_t(1)) {
    boost = pow(rng.uniform(), real_t(1) / a);
    a += real_t(1);
  }
  const real_t d = a - real_t(1) / real_t(3);
  const real_t c = real_t(1) / sqrt(real_t(9) * d);
  for (int i = 0; i < 100; ++i) {
    real_t x, v;
    do {
      x = gamma_box_muller_normal<real_t>(rng);
      v = real_t(1) + c * x;
    } while (v <= real_t(0));
    v = v * v * v;
    const real_t u = rng.uniform();
    if (u < real_t(1) - real_t(0.0331) * x * x * x * x) { return boost * d * v; }
    if (log(u) < real_t(0.5) * x * x + d * (real_t(1) - v + log(v))) { return boost * d * v; }
  }
  return boost * d;  // the mean, if the rejection somehow never accepts
}

// ---------------------------------------------------------------- the model's constants
//
// G4UniversalFluctuation's members, none of which a stock physics list changes.
template <typename real_t> __host__ __device__ constexpr real_t kFlucMinLoss() {
  return real_t(1e-5);  // 10 eV
}
template <typename real_t> __host__ __device__ constexpr real_t kFlucE0() {
  return real_t(1e-5);  // G4IonisParamMat::GetEnergy0fluct(), 10 eV for every material
}
template <typename real_t> __host__ __device__ constexpr real_t kFlucMinNBohr() {
  return real_t(10);  // minNumberInteractionsBohr
}
template <typename real_t> __host__ __device__ constexpr real_t kFlucNmaxCont() {
  return real_t(8);
}
template <typename real_t> __host__ __device__ constexpr real_t kFlucRate() {
  return real_t(0.56);
}
template <typename real_t> __host__ __device__ constexpr real_t kFlucFw() { return real_t(4); }
template <typename real_t> __host__ __device__ constexpr real_t kFlucA0() { return real_t(42); }

/// G4UniversalFluctuation::AddExcitation.
template <typename real_t, typename Rng>
__host__ __device__ inline void fluc_add_excitation(real_t ax, real_t ex, real_t& eav,
                                                    real_t& eloss, real_t& esig2, Rng& rng) {
  if (ax > kFlucNmaxCont<real_t>()) {
    eav += ax * ex;
    esig2 += ax * ex * ex;
  } else {
    const int p = g4_poisson(ax, rng);
    if (p > 0) { eloss += (real_t(p + 1) - real_t(2) * rng.uniform()) * ex; }
  }
}

/// G4UniversalFluctuation::SampleGauss. Note the small-mean branch, which replaces the
/// Gaussian by a uniform: a truncated Gaussian whose mean is under a quarter of its width is
/// not a Gaussian, and sampling one by rejection would spin.
///
/// The Gaussian is `G4RandGauss::shoot(rndm, eav, sig)` (G4UniversalFluctuation.hh:156), which
/// is `CLHEP::RandGaussQ`: ONE uniform per trial of the rejection loop, as Geant4 draws it.
/// tests/test_rand_gauss_q.cu counts them. docs/RISK.md V185.
template <typename real_t, typename Rng>
__host__ __device__ inline void fluc_sample_gauss(real_t eav, real_t esig2, real_t& eloss,
                                                  Rng& rng) {
  const real_t sig = sqrt(esig2);
  real_t x = eav;
  if (eav < real_t(0.25) * sig) {
    x += (real_t(2) * rng.uniform() - real_t(1)) * eav;
  } else {
    bool ok = false;
    for (int i = 0; i < 100 && !ok; ++i) {
      x = rand_gauss_q(rng, eav, sig);
      ok = (x >= real_t(0) && x <= real_t(2) * eav);
    }
    if (!ok) { x = eav; }
  }
  eloss += x;
}

/// The ionisation part, the same in both SampleGlandz: a Poisson number of transfers drawn from 1/E^2 between w3 and
/// tcut, with the bulk of them replaced by a Gaussian once there are more than nmaxCont.
///
/// @param alone  there was no excitation part, and this one carries the whole mean
template <typename real_t, typename Rng>
__host__ __device__ inline real_t fluc_ionisation(real_t mean_loss, real_t tcut, bool alone, Rng& rng) {
  const real_t e0 = kFlucE0<real_t>();
  const real_t rate = kFlucRate<real_t>();
  const real_t w1 = tcut / e0;
  real_t a3 = rate * mean_loss * (tcut - e0) / (e0 * tcut * log(w1));
  if (alone) { a3 /= rate; }
  real_t loss = real_t(0);
  if (!(a3 > real_t(0))) { return loss; }
  real_t emean = real_t(0), sig2e = real_t(0);
  real_t p3 = a3;
  real_t alfa = real_t(1);
  if (a3 > kFlucNmaxCont<real_t>()) {
    const real_t nmax = kFlucNmaxCont<real_t>();
    alfa = w1 * (nmax + a3) / (w1 * nmax + a3);
    const real_t alfa1 = alfa * log(alfa) / (alfa - real_t(1));
    const real_t namean = a3 * w1 * (alfa - real_t(1)) / ((w1 - real_t(1)) * alfa);
    emean += namean * e0 * alfa1;
    sig2e += e0 * e0 * namean * (alfa - alfa1 * alfa1);
    p3 = a3 - namean;
  }

  const real_t w3 = alfa * e0;
  if (tcut > w3) {
    const real_t w = (tcut - w3) / tcut;
    // Geant4 draws the whole Poisson count; here it is capped. The cap is not a physics
    // choice - it bounds a device thread's work, and p3 is at most nmaxCont plus the
    // Poisson tail, so 512 is far beyond anything a step produces.
    int nnb = g4_poisson(p3, rng);
    if (nnb > 512) { nnb = 512; }
    for (int k = 0; k < nnb; ++k) { loss += w3 / (real_t(1) - w * rng.uniform()); }
  }
  if (sig2e > real_t(0)) { fluc_sample_gauss(emean, sig2e, loss, rng); }
  return loss;
}

/// G4UniversalFluctuation::SampleGlandz.
///
/// @param mean_loss  already divided by `scaling` by the caller, as the model does.
template <typename real_t, typename Rng>
__host__ __device__ inline real_t fluc_sample_glandz(real_t mean_loss, real_t tcut,
                                                     real_t ipot, Rng& rng) {
  const real_t rate = kFlucRate<real_t>();
  const real_t fw = kFlucFw<real_t>();
  const real_t a0 = kFlucA0<real_t>();

  real_t a1 = real_t(0);
  real_t loss = real_t(0);
  real_t e1 = ipot;

  if (tcut > e1) {
    a1 = mean_loss * (real_t(1) - rate) / e1;
    if (a1 < a0) {
      const real_t fwnow = real_t(0.1) + (fw - real_t(0.1)) * sqrt(a1 / a0);
      a1 /= fwnow;
      e1 *= fwnow;
    } else {
      a1 /= fw;
      e1 *= fw;
    }
  }

  real_t emean = real_t(0), sig2e = real_t(0);
  if (a1 > real_t(0)) { fluc_add_excitation(a1, e1, emean, loss, sig2e, rng); }
  if (sig2e > real_t(0)) { fluc_sample_gauss(emean, sig2e, loss, rng); }
  loss += fluc_ionisation<real_t>(mean_loss, tcut, a1 <= real_t(0), rng);
  return loss;
}

/// G4UrbanFluctuation::SampleGlandz: the excitations are of two kinds, and the ionisation part is the universal one's.
///
/// @param mean_loss  already divided by `scaling` by the caller, as the model does.
/// @param w2         SampleFluctuations' ln(2 m beta^2 gamma^2) - beta^2, or 0 for a cut below the mean excitation
template <typename real_t, typename Rng>
__host__ __device__ inline real_t fluc_sample_glandz_urban(real_t mean_loss, real_t tcut,
                                                           const data::Material<real_t>& m, real_t w2,
                                                           Rng& rng) {
  const real_t rate = kFlucRate<real_t>();
  const real_t fw = kFlucFw<real_t>();
  const real_t a0 = kFlucA0<real_t>();

  real_t a1 = real_t(0), a2 = real_t(0);
  real_t loss = real_t(0);
  real_t e1 = m.e1_fluct;
  if (tcut > m.mean_excitation && w2 > m.log_excitation) {
    if (w2 > m.log_e2_fluct) {
      const real_t c = mean_loss * (real_t(1) - rate) / (w2 - m.log_excitation);
      a1 = c * m.f1_fluct * (w2 - m.log_e1_fluct) / m.e1_fluct;
      a2 = c * m.f2_fluct * (w2 - m.log_e2_fluct) / m.e2_fluct;
    } else {
      a1 = mean_loss * (real_t(1) - rate) / e1;
    }
    if (a1 < a0) {
      const real_t fwnow = real_t(0.5) + (fw - real_t(0.5)) * sqrt(a1 / a0);
      a1 /= fwnow;
      e1 *= fwnow;
    } else {
      a1 /= fw;
      e1 *= fw;
    }
  }
  real_t emean = real_t(0), sig2e = real_t(0);
  if (a1 > real_t(0)) { fluc_add_excitation(a1, e1, emean, loss, sig2e, rng); }
  if (a2 > real_t(0)) { fluc_add_excitation(a2, m.e2_fluct, emean, loss, sig2e, rng); }
  if (sig2e > real_t(0)) { fluc_sample_gauss(emean, sig2e, loss, rng); }
  return loss + fluc_ionisation<real_t>(mean_loss, tcut, a1 + a2 <= real_t(0), rng);
}

/// The sampled loss for one step, given the mean the stopping power predicted.
///
/// Verbatim from G4UniversalFluctuation::SampleFluctuations, including the shortcut for a loss
/// under 10 eV and the two regimes: a Gaussian (or Gamma) for a heavy particle whose mean loss
/// is large compared with the production cut, and the Glandz sampling otherwise.
///
/// @param tcut  min(production cut, tmax), as G4VEnergyLossProcess::AlongStepDoIt passes it
/// @param tmax  the model's own MaxSecondaryKinEnergy at this energy
/// `__noinline__` on the device, and it is a workaround for a compiler crash rather than a
/// performance choice. Inlined into step_lepton - which already carries Urban MSC, the
/// Seltzer-Berger sampler and the recursive solid engine - this function's two rejection loops
/// and three nested samplers took ptxas past whatever internal limit it has, and CUDA 11.6's
/// ptxas died with an access violation rather than diagnosing anything. Not inlining it is the
/// smallest change that compiles; it costs a call per step, against a kernel whose limit is
/// already register pressure.
///
/// kUrban: G4UrbanFluctuation; without it G4UniversalFluctuation, for G4IonFluctuations alone.
template <bool kUrban, typename real_t, typename Rng>
__host__ __device__ G4GPU_NOINLINE inline real_t sample_loss_fluctuation(
    const data::Material<real_t>& m, const ParticleDef<real_t>& pd, real_t kinetic, real_t tcut,
    real_t tmax, real_t length, real_t mean_loss, real_t charge_square, Rng& rng) {
  if (mean_loss < kFlucMinLoss<real_t>()) { return mean_loss; }
  if (length <= real_t(0) || pd.mass <= real_t(0)) { return mean_loss; }

  const real_t etot = kinetic + pd.mass;
  const real_t beta2 = kinetic * (kinetic + real_t(2) * pd.mass) / (etot * etot);
  if (!(beta2 > real_t(0))) { return mean_loss; }

  // The Gaussian regime, for a heavy particle over a step long enough that many collisions
  // happened and short enough that none of them could have been a delta ray.
  if (pd.mass > units::electron_mass_c2<real_t>()
      && mean_loss >= kFlucMinNBohr<real_t>() * tcut && tmax <= real_t(2) * tcut) {
    const real_t siga = sqrt((tmax / beta2 - real_t(0.5) * tcut) * twopi_mc2_rcl2<real_t>()
                             * length * charge_square * m.electron_density);
    if (!(siga > real_t(0))) { return mean_loss; }
    const real_t sn = mean_loss / siga;
    if (sn >= real_t(2)) {
      // Truncated Gaussian on (0, 2*mean). `G4RandGauss::shoot(rndmEngineF, meanLoss, siga)`
      // (G4UniversalFluctuation.cc:138) is RandGaussQ: one uniform per trial. docs/RISK.md V185.
      const real_t two_mean = mean_loss + mean_loss;
      for (int i = 0; i < 100; ++i) {
        const real_t loss = rand_gauss_q(rng, mean_loss, siga);
        if (loss >= real_t(0) && loss <= two_mean) { return loss; }
      }
      return mean_loss;
    }
    // Too few effective collisions for a Gaussian: a Gamma with the same relative width.
    const real_t neff = sn * sn;
    return mean_loss * g4_gamma(neff, rng) / neff;
  }

  const real_t e0 = kFlucE0<real_t>();
  if (tcut <= e0) { return mean_loss; }

  // The small-cut width correction, and it is applied to the *mean* before sampling and undone
  // on the result - the model widens the distribution by narrowing what it samples around.
  const real_t scaling = fmin(real_t(1) + real_t(0.5) * real_t(1e-3) / tcut, real_t(1.5));
  if constexpr (kUrban) {
    const real_t gam = kinetic / pd.mass + real_t(1);
    const real_t w2 = (tcut > m.mean_excitation)
                          ? log(real_t(2) * units::electron_mass_c2<real_t>() * beta2 * gam * gam) - beta2
                          : real_t(0);
    return fluc_sample_glandz_urban(mean_loss / scaling, tcut, m, w2, rng) * scaling;
  } else {
    return fluc_sample_glandz(mean_loss / scaling, tcut, m.mean_excitation, rng) * scaling;
  }
}

/// eIoni, hIoni and muIoni: G4UrbanFluctuation.
template <typename real_t, typename Rng>
__host__ __device__ inline real_t sample_fluctuation(
    const data::Material<real_t>& m, const ParticleDef<real_t>& pd, real_t kinetic, real_t tcut,
    real_t tmax, real_t length, real_t mean_loss, real_t charge_square, Rng& rng) {
  return sample_loss_fluctuation<true>(m, pd, kinetic, tcut, tmax, length, mean_loss, charge_square, rng);
}

/// The G4UniversalFluctuation that G4IonFluctuations holds.
template <typename real_t, typename Rng>
__host__ __device__ inline real_t sample_universal_fluctuation(
    const data::Material<real_t>& m, const ParticleDef<real_t>& pd, real_t kinetic, real_t tcut,
    real_t tmax, real_t length, real_t mean_loss, real_t charge_square, Rng& rng) {
  return sample_loss_fluctuation<false>(m, pd, kinetic, tcut, tmax, length, mean_loss, charge_square, rng);
}

}  // namespace g4gpu::em
