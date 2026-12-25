// G4PrimaryParticle: one particle of a primary vertex.
#pragma once
#include <cmath>

#include "g4/G4IonTable.hh"
#include "g4/G4ParticleDefinition.hh"
#include "g4/G4Refusal.hh"
#include "g4/G4ThreeVector.hh"

/// What it is, where it goes and how fast. The arithmetic is that of 11.1.1, down to the order of its operations (test_particles).
///
/// It may have a mass of its own: Set4Momentum makes it of the four numbers. The transport has the mass of the particle only, so a primary whose own mass
/// is another one is refused in the run (G4RunManager). Not here: daughters given beforehand, a proper time, user information, chains (SetNext).
class G4PrimaryParticle {
 public:
  G4PrimaryParticle() = default;
  explicit G4PrimaryParticle(G4int pdg) { SetPDGcode(pdg); }
  G4PrimaryParticle(G4int pdg, G4double px, G4double py, G4double pz) : G4PrimaryParticle(pdg) { SetMomentum(px, py, pz); }
  G4PrimaryParticle(G4int pdg, G4double px, G4double py, G4double pz, G4double e) : G4PrimaryParticle(pdg) { Set4Momentum(px, py, pz, e); }
  explicit G4PrimaryParticle(const G4ParticleDefinition* def) { SetParticleDefinition(def); }
  G4PrimaryParticle(const G4ParticleDefinition* def, G4double px, G4double py, G4double pz) : G4PrimaryParticle(def) { SetMomentum(px, py, pz); }
  G4PrimaryParticle(const G4ParticleDefinition* def, G4double px, G4double py, G4double pz, G4double e) : G4PrimaryParticle(def) { Set4Momentum(px, py, pz, e); }
  /// Of the port, not of Geant4: what the guns have in hand.
  G4PrimaryParticle(const G4ParticleDefinition* def, const G4ThreeVector& direction, G4double kinetic_energy) : G4PrimaryParticle(def) {
    direction_ = direction;
    kinetic_energy_ = kinetic_energy;
  }

  const G4ParticleDefinition* GetParticleDefinition() const { return definition_; }
  void SetParticleDefinition(const G4ParticleDefinition* d) {
    definition_ = d;
    if (d == nullptr) { return; }
    pdg_ = d->GetPDGEncoding();
    mass_ = d->GetPDGMass();
    charge_ = d->GetPDGCharge();
  }
  G4ParticleDefinition* GetG4code() const { return const_cast<G4ParticleDefinition*>(definition_); }
  void SetG4code(const G4ParticleDefinition* d) { SetParticleDefinition(d); }
  G4int GetPDGcode() const { return pdg_; }
  void SetPDGcode(G4int pdg) {
    G4ParticleDefinition* d = G4ParticleTable::GetParticleTable()->FindParticle(pdg);
    if (d == nullptr && pdg > 1000000000) { d = G4IonTable::GetIonTable()->GetIon(pdg); }
    SetParticleDefinition(d);
    definition_ = d;
    pdg_ = pdg;
  }

  const G4ThreeVector& GetMomentumDirection() const { return direction_; }
  void SetMomentumDirection(const G4ThreeVector& d) { direction_ = d.unit(); }
  G4double GetKineticEnergy() const { return kinetic_energy_; }
  void SetKineticEnergy(G4double e) { kinetic_energy_ = e; }
  G4double GetTotalEnergy() const { return mass_ < 0 ? kinetic_energy_ : kinetic_energy_ + mass_; }
  void SetTotalEnergy(G4double e) { kinetic_energy_ = mass_ < 0 ? e : e - mass_; }
  G4double GetTotalMomentum() const { return mass_ < 0 ? kinetic_energy_ : std::sqrt(kinetic_energy_ * (kinetic_energy_ + 2. * mass_)); }
  G4ThreeVector GetMomentum() const { return direction_ * GetTotalMomentum(); }
  G4double GetPx() const { return GetTotalMomentum() * direction_.x(); }
  G4double GetPy() const { return GetTotalMomentum() * direction_.y(); }
  G4double GetPz() const { return GetTotalMomentum() * direction_.z(); }
  void SetMomentum(G4double px, G4double py, G4double pz) {
    if (mass_ < 0 && definition_ != nullptr) { mass_ = definition_->GetPDGMass(); }
    Aim(px, py, pz);
    kinetic_energy_ = std::sqrt(px * px + py * py + pz * pz + mass_ * mass_) - mass_;
  }
  void Set4Momentum(G4double px, G4double py, G4double pz, G4double e) {
    const G4double p = Aim(px, py, pz);
    const G4double m2 = e * e - p * p;
    if (m2 >= 0) {
      mass_ = std::sqrt(m2);
    } else {
      if (definition_ != nullptr) { mass_ = definition_->GetPDGMass(); }
      e = std::sqrt(p * p + mass_ * mass_);
    }
    kinetic_energy_ = e - mass_;
  }

  G4double GetMass() const { return mass_; }
  void SetMass(G4double m) { mass_ = m; }
  /// The charge at the start. Nothing here reads it, for the reason that stands at G4ParticleGun::SetParticleCharge.
  G4double GetCharge() const { return charge_; }
  void SetCharge(G4double q) { charge_ = q; }
  /// Whether the mass is the particle's own but for the rounding of the four numbers that it was made of.
  G4bool HasMassOfParticle() const {
    if (definition_ == nullptr || mass_ < 0) { return true; }
    const G4double m = definition_->GetPDGMass(), e = kinetic_energy_ + mass_;
    return mass_ == m || std::fabs(mass_ * mass_ - m * m) <= 1e-12 * e * e;
  }

  /// How many particles this one stands for. Its track and all that comes of it have this weight times that of the vertex.
  G4double GetWeight() const { return weight_; }
  void SetWeight(G4double w) { weight_ = w; }

  /// No process here reads a polarisation, so one that is not zero ends the program.
  void SetPolarization(const G4ThreeVector& p) {
    if (p.mag2() != 0) { g4gpu::g4::Refuse("G4PrimaryParticle::SetPolarization", "No process here reads a polarisation."); }
  }
  void SetPolarization(G4double x, G4double y, G4double z) { SetPolarization(G4ThreeVector(x, y, z)); }
  G4ThreeVector GetPolarization() const { return G4ThreeVector(); }

 private:
  G4double Aim(G4double px, G4double py, G4double pz) {
    const G4double p = std::sqrt(px * px + py * py + pz * pz);
    if (p > 0) { direction_ = G4ThreeVector(px / p, py / p, pz / p); }
    return p;
  }
  const G4ParticleDefinition* definition_ = nullptr;
  G4ThreeVector direction_{0, 0, 1};
  G4double kinetic_energy_ = 0, mass_ = -1, charge_ = 0, weight_ = 1;
  G4int pdg_ = 0;
};
