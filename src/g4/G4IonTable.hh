// G4IonTable: nuclei by (Z, A).
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "g4/G4Exception.hh"
#include "g4/G4ParticleDefinition.hh"

/// G4IonTable, for the one thing a gun asks of it: the definition of a nucleus (Z, A).
///
/// `GetIon(Z, A, E)` is 11.1.1's `G4IonTable::GetIon(Z, A, E, flb, J)` for what this port
/// transports - a ground state:
///
///   - `(A<1) || (Z<=0) || (E<0.0) || (A>999)` returns nullptr, Geant4's own test (G4IonTable.cc
///     :642), and the messenger then prints Geant4's own "Ion with Z=.. A=..is not defined";
///   - Z <= 2 and one of (1,1) (1,2) (1,3) (2,4) (2,3) is `GetLightIon` - the proton, deuteron,
///     triton, alpha or He3 definition, a species of its own here as there;
///   - everything else is a definition named `GetIonName(Z, A, 0)` - "C12", "Fe56" - created
///     once and kept, as CreateIon does.
///
/// AND IT REFUSES BY NAME what the port cannot carry, where Geant4 would make a particle
/// (`RefusalReason` says which, and GetIon returns nullptr for it):
///
///   - an EXCITATION ENERGY: E > 0 makes an excited ion, `C12[4438.900]`, and the transport
///     steps ground states only - a track has no excitation field and no isomer decay;
///   - a (Z, A) whose nuclear mass G4NucleiProperties sets to zero (Z > A): Geant4 warns
///     "Wrong values for A = .. and Z = .." and builds an ion of mass zero, which this transport
///     would step at beta 1 (`step_hadron`'s `kIonWithoutNuclide`);
///   - Z >= 128 or A >= 512, past `ion_za_of`'s encoding (`TrackState::ion_za`). AME2012 stops
///     at Z 110, A 273 and the theoretical table at Z 136, A 339; Geant4 goes to A 999 on the
///     formula, which no B1 or AstroRad beam is.
///
/// A (Z, A) past AME2012 with a positive mass is NOT refused: since P24 (docs/RISK.md V238)
/// `data::get_nuclear_mass` is all four of GetNuclearMass's levels and gives the mass Geant4
/// gives, and a secondary of that nuclide is already transported on it.
class G4IonTable {
 public:
  static G4IonTable* GetIonTable() {
    static G4IonTable inst;
    return &inst;
  }

  /// Why `GetIon(Z, A, E)` returns nullptr when Geant4 would have made a particle, or nullptr
  /// when it would not refuse. Geant4's own illegal-argument test is not a refusal of this
  /// port's and returns nullptr here too - the messenger reports that one in Geant4's words.
  static const char* RefusalReason(G4int z, G4int a, G4double e) {
    if ((a < 1) || (z <= 0) || (e < 0.0) || (a > 999)) { return nullptr; }
    if (e > 0.0) {
      return "an excited ion (E > 0): the transport steps ground states only - a track carries "
             "no excitation energy and no isomer level";
    }
    if (!g4gpu::data::nuclear_mass_known(a, z)) {
      return "G4NucleiProperties::GetNuclearMass(A, Z) is zero for it (Z > A), and a nucleus "
             "of mass zero would be stepped at beta 1";
    }
    if (g4gpu::ion_za_of(z, a) == 0) {
      return "Z >= 128 or A >= 512 is past TrackState::ion_za's encoding";
    }
    return nullptr;
  }

  G4ParticleDefinition* GetIon(G4int z, G4int a, G4double e = 0.0) {
    if ((a < 1) || (z <= 0) || (e < 0.0) || (a > 999)) { return nullptr; }
    if (RefusalReason(z, a, e) != nullptr) { return nullptr; }
    // GetLightIon: the five light nuclei are particles of their own, in Geant4 and here.
    const g4gpu::ParticleType light = g4gpu::particle_type_of_nucleus(z, a);
    if (light != g4gpu::ParticleType::kGenericIon) {
      return G4ParticleTable::GetParticleTable()->FindParticle(g4gpu::particle_name(light));
    }
    const unsigned short za = g4gpu::ion_za_of(z, a);
    for (auto& d : ions_) {
      if (d->GetIonZA() == za) { return d.get(); }
    }
    ions_.emplace_back(new G4ParticleDefinition(GetIonName(z, a), z, a));
    return ions_.back().get();
  }

  /// G4IonTable::GetIonName(Z, A, lvl = 0): the element's symbol and the mass number, or
  /// "E<Z>-<A>" past the 118 elements G4IonTable names (G4IonTable.cc:1229).
  static G4String GetIonName(G4int z, G4int a) {
    // G4IonTable::elementName, 11.1.1, in order.
    static const char* const kElementName[118] = {
        "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si",
        "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni",
        "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo",
        "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba",
        "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
        "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf",
        "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
        "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};
    G4String name;
    if (z > 0 && z <= 118) {
      name = kElementName[z - 1];
    } else if (z > 118) {
      name = "E" + std::to_string(z) + "-";
    } else {
      return "?";
    }
    return name + std::to_string(a);
  }

  /// The ion of a PDG number 100ZZZAAA0; null for any other, 2212 and the excited levels included, with Geant4's warning.
  G4ParticleDefinition* GetIon(G4int encoding) {
    if (encoding < 1000000000 || encoding % 10 != 0) {
      G4Exception("G4IonTable::GetIon()", "PART106", JustWarning, "illegal encoding for an ion");
      return nullptr;
    }
    return GetIon(encoding / 10000 % 1000, encoding / 10 % 1000);
  }
  static G4int GetNucleusEncoding(G4int z, G4int a) { return z == 1 && a == 1 ? 2212 : 1000000000 + z * 10000 + a * 10; }
  static G4double GetNucleusMass(G4int z, G4int a) { return g4gpu::data::get_nuclear_mass(a, z) * MeV; }
  static G4double GetIonMass(G4int z, G4int a) { return GetNucleusMass(z, a); }
  G4int Entries() const { return static_cast<G4int>(ions_.size()); }

 private:
  std::vector<std::unique_ptr<G4ParticleDefinition>> ions_;
};

inline G4IonTable* G4ParticleTable::GetIonTable() const { return G4IonTable::GetIonTable(); }

