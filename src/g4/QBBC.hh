// QBBC: the reference physics list example B1 uses.
//
// In Geant4 QBBC is G4EmStandardPhysics with decay and a hadronic set: elastic scattering, the Binary cascade,
// Bertini and FTFP by energy, the capture at rest, photonuclear and lepton-nuclear reactions and the neutron's
// general process. All of it is in the transport here. The constructor says once what is carried and what is not,
// because a run that quietly left a process out would still print a plausible number. G4RunManager::BeamOn refuses
// a primary that the transport does not carry, for the same reason.
//
// THE SPECIES ARE WALKED OVER, NOT TYPED, and what is missing is only what docs/PORTED.md and the README's "Not
// implemented" still call missing. Until V1126 this text said that the inelastic reactions, the captures and the
// neutron's process were not there, months after they were. Whoever closes one of the gaps takes its line out here.
#pragma once
#include <cstdio>
#include "core/track_buffer.cuh"
#include "g4/G4VModularPhysicsList.hh"

class QBBC : public G4VModularPhysicsList {
 public:
  G4bool IsWhole() const override { return true; }
  /// The type is ignored in Geant4 too. The text below is printed at level 0 as well: it says what is not here.
  explicit QBBC(G4int verbose = 1, const G4String& = "QBBC") {
    SetVerboseLevel(verbose);
    RegisterPhysics(new G4EmStandardPhysics(verbose));
    std::printf(
        "QBBC of Geant4 11.1.1: standard electromagnetic physics, decay, elastic and inelastic hadronic\n"
        "      reactions, capture at rest, photonuclear and lepton-nuclear reactions, and the neutron's\n"
        "      general process.\n"
        "      Transported:");
    // Every species a kernel steps, walked over the enum rather than over the dispatch indices:
    // since P23a two indices are GROUPS of eight, and `species_of_index` names only the first.
    int shown = 0;
    for (int t = 0; t < static_cast<int>(g4gpu::ParticleType::kNumTypes); ++t) {
      const auto pt = static_cast<g4gpu::ParticleType>(t);
      if (g4gpu::species_index(pt) < 0) { continue; }
      std::printf("%s %s", (shown % 8 == 0 && shown > 0) ? "\n                  " : "",
                  g4gpu::particle_name(pt));
      ++shown;
    }
    std::printf(
        "\n"
        "      NOT here: bremsstrahlung and pair production of pions, kaons, protons and antiprotons (a run\n"
        "      in which that is more than 0.1%% of the energy loss says so; Geant4 gives ions and hyperons\n"
        "      neither), and nuclear reactions of electrons, positrons and muons that transfer 10 GeV or\n"
        "      more. A reaction that cannot be finished is counted by name and\n"
        "      printed with its energy at the end of the run; a primary that is not in the list above is refused.\n"
        "      Neutrinos carry their energy away. docs/PORTED.md has every class.\n");
  }
};
