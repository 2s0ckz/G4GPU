// G4SingleParticleSource: one source of G4GeneralParticleSource, with its distributions of position, angle and energy.
#pragma once
#include <cmath>
#include "g4/G4SPSAngDistribution.hh"
#include "g4/G4SPSEneDistribution.hh"
#include "g4/G4SPSPosDistribution.hh"
#include "g4/G4UserActions.hh"
#include "g4/G4VPrimaryGenerator.hh"

class G4SingleParticleSource : public G4VPrimaryGenerator {
 public:
  G4SingleParticleSource() {
    pos_.SetBiasRndm(&rndm_);
    ang_.SetBiasRndm(&rndm_);
    ang_.SetPosDistribution(&pos_);
    ene_.SetBiasRndm(&rndm_);
  }
  G4SingleParticleSource(const G4SingleParticleSource&) = delete;
  G4SingleParticleSource& operator=(const G4SingleParticleSource&) = delete;

  /// One vertex. The particles share its place; each has its own direction and energy.
  void GeneratePrimaryVertex(G4Event* event) override {
    if (definition_ == nullptr) {
      g4gpu::g4::Refuse("G4GeneralParticleSource without a particle", "Geant4's is the geantino, which nothing here transports. Name one: /gps/particle proton.");
    }
    at_ = pos_.GenerateOne();
    G4PrimaryVertex& vertex = event->NewPrimaryVertex(at_, time_);
    for (G4int i = 0; i < number_; ++i) {
      direction_ = ang_.GenerateOne();
      energy_ = ene_.GenerateOne(definition_);
      // NaN and infinity fail the comparisons, as does the zero direction of a focused source that stands in its focus.
      if (!(std::fabs(direction_.mag2() - 1) < 1e-6 && at_.mag2() < 1e60 && energy_ >= 0 && energy_ < 1e30)) {
        G4cerr << "G4GeneralParticleSource: position " << at_.x() << " " << at_.y() << " " << at_.z() << ", direction " << direction_.x() << " " << direction_.y() << " "
               << direction_.z() << ", energy " << energy_ << " MeV" << G4endl;
        g4gpu::g4::Refuse("a primary that is none", "The source's settings give these numbers; 11.1.1 would shoot it.");
      }
      weight_ = ene_.GetWeight() * rndm_.GetBiasWeight();
      if (ene_.IfApplyEnergyWeight()) { weight_ *= ene_.GetArbEneWeight(energy_); }
      G4PrimaryParticle one(definition_, direction_, energy_);
      one.SetWeight(weight_);
      vertex.SetPrimary(one);
    }
  }

  G4SPSPosDistribution* GetPosDist() { return &pos_; }
  G4SPSAngDistribution* GetAngDist() { return &ang_; }
  G4SPSEneDistribution* GetEneDist() { return &ene_; }
  G4SPSRandomGenerator* GetBiasRndm() { return &rndm_; }
  const G4SPSPosDistribution* GetPosDist() const { return &pos_; }
  const G4SPSAngDistribution* GetAngDist() const { return &ang_; }
  const G4SPSEneDistribution* GetEneDist() const { return &ene_; }
  void SetVerbosity(G4int) {}
  void SetParticleDefinition(G4ParticleDefinition* d) { definition_ = d; }
  G4ParticleDefinition* GetParticleDefinition() const { return definition_; }
  /// Not used, see G4ParticleGun::SetParticleCharge.
  void SetParticleCharge(G4double) {}
  void SetParticlePolarization(const G4ThreeVector& p) {
    if (p.mag2() != 0) { g4gpu::g4::Refuse("G4SingleParticleSource::SetParticlePolarization", "No process here reads a polarisation."); }
  }
  G4ThreeVector GetParticlePolarization() const { return G4ThreeVector(); }
  void SetParticleTime(G4double t) { time_ = t; }
  G4double GetParticleTime() const { return time_; }
  void SetNumberOfParticles(G4int n) { number_ = n; }
  G4int GetNumberOfParticles() const { return number_; }
  /// Of the last primary.
  G4ThreeVector GetParticlePosition() const { return at_; }
  G4ThreeVector GetParticleMomentumDirection() const { return direction_; }
  G4double GetParticleEnergy() const { return energy_; }

 private:
  G4SPSRandomGenerator rndm_;
  G4SPSPosDistribution pos_;
  G4SPSAngDistribution ang_;
  G4SPSEneDistribution ene_;
  G4ParticleDefinition* definition_ = nullptr;
  G4ThreeVector at_, direction_{1, 0, 0};
  G4double energy_ = 1. * MeV, time_ = 0, weight_ = 1;
  G4int number_ = 1;
};
