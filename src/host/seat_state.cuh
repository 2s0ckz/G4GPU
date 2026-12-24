// What a track between two of its steps carries for its processes, in the engine's TrackState and in the scheduler's Track.
// TrackState has four fields for all of it, and a field means another thing for another species (core/track_buffer.cuh, mfp_ioni):
// `msc_tlimitmin` is a length for an electron and, for a proton, the energy its ionisation was last asked at. The other side,
// Geant4 above all, has a name for each. Copied field by field, an alpha handed over in mid-flight took Urban's smallest step, 1e-5 mm,
// for that energy, 1e-5 MeV, and made no delta electrons until it had lost a fifth of its energy.
#pragma once
#include "core/track_buffer.cuh"
#include "host/seats.hh"

namespace g4gpu {

/// Which entry of seats::Track::process_energy is whose.
enum ProcessEnergy : int { kEnergyIonisation = 0, kEnergyCoulomb = 1, kEnergyElastic = 2, kEnergyInelastic = 3 };

/// Every species but the photon, e+- and the neutron: P52's four energies.
inline bool keeps_process_energies(ParticleType t) { return carries_step_state(t) && t != ParticleType::kNeutron; }

template <typename real_t>
inline void step_state_in(const seats::Track& h, TrackState<real_t>* t) {
  if (!keeps_process_energies(t->species)) {
    t->msc_tlimit = real_t(h.msc_tlimit);
    t->msc_tlimitmin = real_t(h.msc_tlimitmin);
    t->ngp_left = real_t(h.neutron_lengths_left);
    t->ngp_prev_step = real_t(h.previous_step);
    return;
  }
  const auto energy = [&h](int k) { return real_t(h.process_energy[k] > 0 ? h.process_energy[k] : 0); };
  if (uses_wentzel_msc(t->species)) { t->mfp_coulomb() = energy(kEnergyCoulomb); }
  else { t->msc_tlimit = real_t(h.msc_tlimit); }  // Urban's, and no Coulomb scattering
  t->mfp_ioni() = energy(kEnergyIonisation);
  t->mfp_elastic() = energy(kEnergyElastic);
  t->mfp_inelastic() = h.process_energy[kEnergyInelastic] > 0 ? real_t(h.process_energy[kEnergyInelastic]) : real_t(-1);
}

/// On a face into another material the energies are gone already (`forget_mfp_energies`), as in Geant4 at its next question.
template <typename real_t>
inline void step_state_out(TrackState<real_t> t, seats::Track* h) {
  if (!keeps_process_energies(t.species)) {
    h->msc_tlimit = t.msc_tlimit;
    h->msc_tlimitmin = t.msc_tlimitmin;
    h->neutron_lengths_left = t.ngp_left;
    h->previous_step = t.ngp_prev_step;
    return;
  }
  const auto energy = [](real_t e) { return e > real_t(0) ? double(e) : -1.; };
  if (uses_wentzel_msc(t.species)) { h->process_energy[kEnergyCoulomb] = energy(t.mfp_coulomb()); }
  else { h->msc_tlimit = t.msc_tlimit; }
  h->process_energy[kEnergyIonisation] = energy(t.mfp_ioni());
  h->process_energy[kEnergyElastic] = energy(t.mfp_elastic());
  h->process_energy[kEnergyInelastic] = energy(t.mfp_inelastic());
}

}  // namespace g4gpu
