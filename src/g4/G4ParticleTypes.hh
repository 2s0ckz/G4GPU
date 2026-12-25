// G4Gamma, G4Electron, ... : one class a particle, with Geant4's three ways to ask for its definition. In Geant4 these return a pointer to the class; here one to G4ParticleDefinition,
// which is what a program keeps it in.
#pragma once
#include "g4/G4ParticleDefinition.hh"

#define G4GPU_PARTICLE(cls, name) \
  class G4##cls { \
   public: \
    static G4ParticleDefinition* cls() { static G4ParticleDefinition* const d = G4ParticleTable::GetParticleTable()->FindParticle(name); return d; } \
    static G4ParticleDefinition* cls##Definition() { return cls(); } \
    static G4ParticleDefinition* Definition() { return cls(); } \
  };
G4GPU_PARTICLE(GenericIon, "GenericIon")
G4GPU_PARTICLE(He3, "He3")
G4GPU_PARTICLE(Alpha, "alpha")
G4GPU_PARTICLE(AntiHe3, "anti_He3")
G4GPU_PARTICLE(AntiAlpha, "anti_alpha")
G4GPU_PARTICLE(AntiDeuteron, "anti_deuteron")
G4GPU_PARTICLE(AntiLambda, "anti_lambda")
G4GPU_PARTICLE(AntiNeutron, "anti_neutron")
G4GPU_PARTICLE(AntiNeutrinoE, "anti_nu_e")
G4GPU_PARTICLE(AntiNeutrinoMu, "anti_nu_mu")
G4GPU_PARTICLE(AntiNeutrinoTau, "anti_nu_tau")
G4GPU_PARTICLE(AntiOmegaMinus, "anti_omega-")
G4GPU_PARTICLE(AntiProton, "anti_proton")
G4GPU_PARTICLE(AntiSigmaPlus, "anti_sigma+")
G4GPU_PARTICLE(AntiSigmaMinus, "anti_sigma-")
G4GPU_PARTICLE(AntiSigmaZero, "anti_sigma0")
G4GPU_PARTICLE(AntiTriton, "anti_triton")
G4GPU_PARTICLE(AntiXiMinus, "anti_xi-")
G4GPU_PARTICLE(AntiXiZero, "anti_xi0")
G4GPU_PARTICLE(ChargedGeantino, "chargedgeantino")
G4GPU_PARTICLE(Deuteron, "deuteron")
G4GPU_PARTICLE(Positron, "e+")
G4GPU_PARTICLE(Electron, "e-")
G4GPU_PARTICLE(Eta, "eta")
G4GPU_PARTICLE(EtaPrime, "eta_prime")
G4GPU_PARTICLE(Gamma, "gamma")
G4GPU_PARTICLE(Geantino, "geantino")
G4GPU_PARTICLE(KaonPlus, "kaon+")
G4GPU_PARTICLE(KaonMinus, "kaon-")
G4GPU_PARTICLE(KaonZeroLong, "kaon0L")
G4GPU_PARTICLE(KaonZeroShort, "kaon0S")
G4GPU_PARTICLE(Lambda, "lambda")
G4GPU_PARTICLE(MuonPlus, "mu+")
G4GPU_PARTICLE(MuonMinus, "mu-")
G4GPU_PARTICLE(Neutron, "neutron")
G4GPU_PARTICLE(NeutrinoE, "nu_e")
G4GPU_PARTICLE(NeutrinoMu, "nu_mu")
G4GPU_PARTICLE(NeutrinoTau, "nu_tau")
G4GPU_PARTICLE(OmegaMinus, "omega-")
G4GPU_PARTICLE(OpticalPhoton, "opticalphoton")
G4GPU_PARTICLE(PionPlus, "pi+")
G4GPU_PARTICLE(PionMinus, "pi-")
G4GPU_PARTICLE(PionZero, "pi0")
G4GPU_PARTICLE(Proton, "proton")
G4GPU_PARTICLE(SigmaPlus, "sigma+")
G4GPU_PARTICLE(SigmaMinus, "sigma-")
G4GPU_PARTICLE(SigmaZero, "sigma0")
G4GPU_PARTICLE(Triton, "triton")
G4GPU_PARTICLE(XiMinus, "xi-")
G4GPU_PARTICLE(XiZero, "xi0")
#undef G4GPU_PARTICLE
