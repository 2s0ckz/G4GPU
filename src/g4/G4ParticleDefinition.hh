// G4ParticleDefinition and G4ParticleTable.
#pragma once
#include <cstdlib>
#include <memory>
#include <vector>

#include "core/particle.cuh"
#include "core/track_buffer.cuh"      // ion_za_of: the nuclide's encoding on a track
#include "data/nuclei_mass_ame12.hh"  // G4NucleiProperties::GetNuclearMass, an ion's mass
#include "g4/G4ParticleProperties.hh"
#include "g4/G4Refusal.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Types.hh"

class G4IonTable;

/// A particle: its species in the transport, and what Geant4 says of it.
///
/// The numbers are those of 11.1.1, from the table next door. The kernels have masses and charges of their own (particle_def), which test_particles compares with these:
/// kaon+- and sigma+- differ in the last digit.
///
/// A REAL NUCLEUS IS A DEFINITION OF ITS OWN (P30), as `G4IonTable::CreateIon` makes one per (Z, A): the species is `kGenericIon` - the one the transport
/// steps every nucleus heavier than an alpha as - and the definition adds the nuclide, which is what the species cannot say. Its mass is
/// `G4IonTable::GetNucleusMass(Z, A)`, i.e. G4NucleiProperties::GetNuclearMass (`data::get_nuclear_mass`, every level P24 transcribed), and its PDG charge Z.
///
/// Three particles of Geant4 have a definition here and no species: geantino, chargedgeantino and opticalphoton. Many generators set one of them and leave
/// the choice to the macro, so that the name must not end the program; a primary of them does (G4RunManager::SpeciesOf).
class G4ParticleDefinition {
 public:
  G4ParticleDefinition(const G4String& name, g4gpu::ParticleType type) : name_(name), type_(type) {
    for (const auto& p : g4gpu::g4::kParticleProperties) {
      if (name == p.name) { of_ = &p; }
    }
  }
  G4ParticleDefinition(const G4String& name, G4int z, G4int a) : name_(name), type_(g4gpu::ParticleType::kGenericIon), z_(z), a_(a), ion_za_(g4gpu::ion_za_of(z, a)),
        ion_mass_(g4gpu::data::get_nuclear_mass(a, z) * MeV) {}
  G4ParticleDefinition(const G4ParticleDefinition&) = delete;  // two particles are the same if their pointers are
  G4ParticleDefinition& operator=(const G4ParticleDefinition&) = delete;
  G4bool operator==(const G4ParticleDefinition& o) const { return this == &o; }
  G4bool operator!=(const G4ParticleDefinition& o) const { return this != &o; }

  const G4String& GetParticleName() const { return name_; }
  G4double GetPDGMass() const {
    if (ion_za_ != 0) { return ion_mass_; }
    return of_->mass;
  }
  G4double GetPDGCharge() const {
    if (ion_za_ != 0) { return static_cast<G4double>(z_); }
    return of_->charge;
  }
  /// Z and A of a nucleus and of an antinucleus, both positive there too; 1 and 1 for (anti)proton and GenericIon, 0 and 1 for the neutron, 0 for all others.
  G4int GetAtomicNumber() const { return ion_za_ != 0 ? z_ : Nucleus() / 10000 % 1000; }
  G4int GetAtomicMass() const { return ion_za_ != 0 ? a_ : Nucleus() / 10 % 1000; }

  G4String GetParticleType() const { return ion_za_ != 0 ? "nucleus" : of_->type; }
  G4String GetParticleSubType() const { return ion_za_ != 0 ? "generic" : of_->subtype; }
  G4int GetPDGEncoding() const { return ion_za_ != 0 ? 1000000000 + z_ * 10000 + a_ * 10 : of_->pdg; }
  G4int GetAntiPDGEncoding() const { return ion_za_ != 0 ? 0 : of_->anti_pdg; }
  G4int GetBaryonNumber() const { return ion_za_ != 0 ? a_ : of_->baryon; }
  G4int GetLeptonNumber() const { return ion_za_ != 0 ? 0 : of_->lepton; }
  G4bool IsShortLived() const { return ion_za_ == 0 && of_->short_lived != 0; }
  G4bool IsGeneralIon() const { return ion_za_ != 0 || of_->general_ion != 0; }
  // Of a nucleus these four are in Geant4's nuclide table, which is not here.
  G4bool GetPDGStable() const { return NoIon("G4ParticleDefinition::GetPDGStable").stable != 0; }
  G4double GetPDGLifeTime() const { return NoIon("G4ParticleDefinition::GetPDGLifeTime").life_time; }
  G4int GetPDGiSpin() const { return NoIon("G4ParticleDefinition::GetPDGiSpin").i_spin; }
  G4double GetPDGSpin() const { return NoIon("G4ParticleDefinition::GetPDGSpin").i_spin * 0.5; }
  G4double GetPDGMagneticMoment() const { return NoIon("G4ParticleDefinition::GetPDGMagneticMoment").magnetic_moment; }

  /// The species of the kernels; kNumTypes for a particle that nothing here transports.
  g4gpu::ParticleType GetType() const { return type_; }
  G4bool IsTransported() const { return type_ != g4gpu::ParticleType::kNumTypes; }
  /// The nuclide as `TrackState::ion_za` encodes it, for the run manager to put on the primary record (`g4gpu::Primary::ion_za`).
  /// Zero for every definition that is not a real nucleus.
  unsigned short GetIonZA() const { return ion_za_; }

 private:
  /// 100ZZZAAA0, or 0.
  G4int Nucleus() const {
    const G4int pdg = std::abs(of_->pdg);
    if (pdg == 2212 || type_ == g4gpu::ParticleType::kGenericIon) { return 1000010010; }
    if (of_->pdg == 2112) { return 1000000010; }
    return pdg > 1000000000 ? pdg : 0;
  }
  const g4gpu::g4::ParticleProperties& NoIon(const char* call) const {
    if (ion_za_ != 0) { g4gpu::g4::Refuse(call, "Geant4 looks a nucleus up in its table of nuclides, which is not here."); }
    return *of_;
  }
  G4String name_;
  g4gpu::ParticleType type_;
  const g4gpu::g4::ParticleProperties* of_ = nullptr;  // null for a nucleus of G4IonTable alone
  G4int z_ = 0;
  G4int a_ = 0;
  unsigned short ion_za_ = 0;
  G4double ion_mass_ = 0;  // kept, because the run asks for it twice an event, and the tables' search took 20 ns each time
};

class G4ParticleTable {
 public:
  static G4ParticleTable* GetParticleTable() {
    static G4ParticleTable inst;
    return &inst;
  }
  inline G4IonTable* GetIonTable() const;  // G4IonTable.hh

  /// Here in the order of the species; in Geant4 there are more particles, in the order of their names.
  G4int entries() const { return static_cast<G4int>(defs_.size()); }
  G4int size() const { return entries(); }
  G4ParticleDefinition* GetParticle(G4int i) const { return i >= 0 && i < entries() ? defs_[i].get() : nullptr; }
  const G4String& GetParticleName(G4int i) const {
    static const G4String none;
    return i >= 0 && i < entries() ? defs_[i]->GetParticleName() : none;
  }
  G4bool contains(const G4String& name) const { return Look(name) != nullptr; }
  G4bool contains(const G4ParticleDefinition* d) const { return d != nullptr && FindParticle(d) != nullptr; }

  /// Null for a name that is none, as in Geant4; a gun that is given it ends the program there and here. One of Geant4's that is missing here (tau+, the hadrons with
  /// charm) is null as well, so the name is printed.
  G4ParticleDefinition* FindParticle(const G4String& name) const {
    G4ParticleDefinition* const d = Look(name);
    if (d == nullptr) { std::printf("G4ParticleTable::FindParticle: no particle \"%s\" here\n", name.c_str()); }
    return d;
  }
  G4ParticleDefinition* FindParticle(const char* name) const { return FindParticle(G4String(name)); }
  /// By the PDG number; 0 finds nothing.
  G4ParticleDefinition* FindParticle(G4int pdg) const {
    for (const auto& p : defs_) {
      if (pdg != 0 && p->GetPDGEncoding() == pdg) { return p.get(); }
    }
    return nullptr;
  }
  G4ParticleDefinition* FindParticle(const G4ParticleDefinition* d) const {
    for (const auto& p : defs_) {
      if (p.get() == d) { return p.get(); }
    }
    return nullptr;
  }
  G4ParticleDefinition* FindAntiParticle(G4int pdg) const {
    const G4ParticleDefinition* const d = FindParticle(pdg);
    return d != nullptr ? FindParticle(d->GetAntiPDGEncoding()) : nullptr;
  }
  G4ParticleDefinition* FindAntiParticle(const G4String& name) const {
    const G4ParticleDefinition* const d = FindParticle(name);
    return d != nullptr ? FindParticle(d->GetAntiPDGEncoding()) : nullptr;
  }
  G4ParticleDefinition* FindAntiParticle(const G4ParticleDefinition* d) const { return d != nullptr ? FindParticle(d->GetAntiPDGEncoding()) : nullptr; }

 private:
  G4ParticleDefinition* Look(const G4String& name) const {
    for (const auto& p : defs_) {
      if (p->GetParticleName() == name) { return p.get(); }
    }
    return nullptr;
  }
  /// Every ParticleType under Geant4's own name for it, by walking the enum: a list written by hand stopped at GenericIon once, and `/gun/particle neutron` was unknown.
  /// Being in this table means that the name RESOLVES, not that the species is transported; what is not, is refused as a primary.
  G4ParticleTable() {
    using g4gpu::ParticleType;
    for (int t = 0; t < static_cast<int>(ParticleType::kNumTypes); ++t) {
      const ParticleType pt = static_cast<ParticleType>(t);
      defs_.emplace_back(new G4ParticleDefinition(g4gpu::particle_name(pt), pt));
    }
    for (const char* const name : {"geantino", "chargedgeantino", "opticalphoton"}) { defs_.emplace_back(new G4ParticleDefinition(name, ParticleType::kNumTypes)); }
  }
  std::vector<std::unique_ptr<G4ParticleDefinition>> defs_;
};
