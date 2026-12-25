// G4NistManager: builds materials by their NIST name, the way `FindOrBuildMaterial("G4_WATER")`
// does in Geant4.
//
// The compositions come from src/data/nist_materials.hh, generated from Geant4's own
// G4NistManager by ref/dump/g4dump.cc - including the tabulated Sternheimer density-effect
// parameters, which matter: for water the analytic fallback gives Cbar = 3.5017 where Geant4
// computes 3.5801, and that is a visible shift in the electron stopping power.
//
// A name that is not in the table gives a null pointer, as in Geant4, whose programs ask for it; a line says so, which Geant4 does not. A volume without a material
// does not run (G4RunManager::CheckProgram).
#pragma once
#include <cstdio>
#include <cstdlib>
#include "data/nist_materials.hh"
#include "g4/G4Material.hh"

class G4NistManager {
 public:
  static G4NistManager* Instance() {
    static G4NistManager inst;
    return &inst;
  }

  /// The second argument does nothing in Geant4 either.
  G4Material* FindOrBuildMaterial(const G4String& asked, G4bool /*isotopes*/ = true, G4bool /*warning*/ = false) {
    const G4String name = asked == "G4_NYLON-6/6" ? "G4_NYLON-6-6" : asked == "G4_NYLON-6/10" ? "G4_NYLON-6-10" : asked;
    if (G4Material* existing = G4Material::GetMaterial(name, false)) { return existing; }
    const auto* entry = Find(name);
    if (entry == nullptr) {
      G4cout << "G4NistManager: there is no NIST material \"" << name << "\"; a null pointer is given back." << G4endl;
      return nullptr;
    }
    const auto state = (entry->state == 1)   ? kStateSolid
                       : (entry->state == 2) ? kStateLiquid
                       : (entry->state == 3) ? kStateGas
                                             : kStateUndefined;
    const G4bool empty_space = name == "G4_Galactic";  // the only one with a temperature and a pressure of its own
    auto* mat = new G4Material(name, entry->density_g_cm3 * g / cm3, entry->n_components, state, empty_space ? 2.73 * kelvin : NTP_Temperature,
                               empty_space ? 3.e-18 * hep_pascal : CLHEP::STP_Pressure);
    for (int i = 0; i < entry->n_components; ++i) {
      const int z = entry->components[i].z;
      mat->AddElement(FindOrBuildElement(z), entry->components[i].fraction);
    }
    mat->SetNist(entry);
    // After the composition, as there: it is for GetChemicalFormula and the stopping powers (data::set_nist_stopping).
    struct Of { const char *name, *formula; };
    static constexpr Of kFormulas[] = {{"G4_WATER", "H_2O"}, {"G4_ALUMINUM_OXIDE", "Al_2O_3"}, {"G4_CARBON_DIOXIDE", "CO_2"}, {"G4_POLYETHYLENE", "(C_2H_4)_N-Polyethylene"}, {"G4_POLYPROPYLENE", "(C_2H_4)_N-Polypropylene"}, {"G4_SILICON_DIOXIDE", "SiO_2"}, {"G4_WATER_VAPOR", "H_2O-Gas"}, {"G4_GRAPHITE", "Graphite"}, {"G4_GRAPHITE_POROUS", "Graphite"}};
    for (const Of& f : kFormulas) { if (name == f.name) { mat->SetChemicalFormula(f.formula); } }
    return mat;
  }
  G4Material* FindMaterial(const G4String& name) const { return G4Material::GetMaterial(name, false); }
  /// The material of one element: "G4_Fe" for 26.
  G4Material* FindOrBuildSimpleMaterial(G4int z, G4bool warning = false) {
    return z > 0 && z < 99 ? FindOrBuildMaterial(G4String("G4_") + g4gpu::data::kElementSymbols[z], true, warning) : nullptr;
  }

  /// An element by atomic number, with its standard atomic weight. The kernels have data up to 98.
  G4Element* FindOrBuildElement(G4int z, G4bool /*isotopes*/ = true) { return G4Element::Nist(z); }
  /// By its symbol: one of the program's own if there is one, as in Geant4.
  G4Element* FindOrBuildElement(const G4String& symbol, G4bool /*isotopes*/ = true) {
    for (G4Element* e : G4Element::Registry()) { if (e->GetSymbol() == symbol) { return e; } }
    return G4Element::Nist(GetZ(symbol));
  }
  G4Element* FindElement(G4int z) const { return G4Element::Nist(z); }
  G4int GetZ(const G4String& symbol) const {
    for (int z = 98; z > 0; --z) { if (symbol == g4gpu::data::kElementSymbols[z]) { return z; } }
    return 0;
  }
  G4double GetAtomicMassAmu(G4int z) const { return g4gpu::data::atomic_mass<G4double>(z); }
  G4double GetAtomicMassAmu(const G4String& symbol) const { return GetAtomicMassAmu(GetZ(symbol)); }
  G4double GetMeanIonisationEnergy(G4int z) const { return g4gpu::data::nist_element_excitation_eV(z) * eV; }

  /// Elements by symbol, and their numbers of atoms or their parts of the mass. A name that exists gives back what has it.
  G4Material* ConstructNewMaterial(const G4String& name, const std::vector<G4String>& elements, const std::vector<G4int>& atoms, G4double density, G4bool /*isotopes*/ = true,
                                   G4State state = kStateSolid, G4double temperature = NTP_Temperature, G4double pressure = CLHEP::STP_Pressure) {
    return Construct(name, elements, atoms, density, state, temperature, pressure);
  }
  G4Material* ConstructNewMaterial(const G4String& name, const std::vector<G4String>& elements, const std::vector<G4double>& weights, G4double density,
                                   G4bool /*isotopes*/ = true, G4State state = kStateSolid, G4double temperature = NTP_Temperature,
                                   G4double pressure = CLHEP::STP_Pressure) {
    return Construct(name, elements, weights, density, state, temperature, pressure);
  }

  /// Elements by symbol and their numbers of atoms, as an ideal gas of this temperature and pressure. The density is 11.1.1's, 6.9% under that of the ideal
  /// gas: it takes the atomic masses in MeV and divides by Avogadro's number, which leaves 931.494 where 1000 belongs (docs/RISK.md V1214).
  G4Material* ConstructNewIdealGasMaterial(const G4String& name, const std::vector<G4String>& elements, const std::vector<G4int>& atoms, G4bool /*isotopes*/ = true,
                                           G4double temperature = NTP_Temperature, G4double pressure = CLHEP::STP_Pressure) {
    G4double per_mole = 0;
    for (std::size_t i = 0; i < elements.size(); ++i) {
      if (const G4Element* e = G4Element::Nist(GetZ(elements[i]))) { per_mole += atoms[i] * GetAtomicMassAmu(e->GetZasInt()) * CLHEP::amu_c2; }
    }
    return Construct(name, elements, atoms, per_mole * pressure / (temperature * CLHEP::k_Boltzmann * CLHEP::Avogadro) * g / cm3, kStateGas, temperature, pressure);
  }
  /// The two that make a material with a base material: no run takes it (G4Material::NotHere).
  G4Material* ConstructNewGasMaterial(const G4String& name, const G4String& of, G4double temperature, G4double pressure, G4bool /*isotopes*/ = true) {
    const char* const who = "G4NistMaterialBuilder::ConstructNewGasMaterial:";
    if (G4Material* m = Known(name)) {
      G4cout << who << "  WARNING: the material <" << name << "> already exists." << G4endl << "      New material will NOT be built!" << G4endl;
      return m;
    }
    const G4Material* const b = Known(of);
    if (b == nullptr) { G4cout << who << "  WARNING: the Name <" << of << "> is NOT in the database: no new gas will be constructed." << G4endl; return nullptr; }
    if (b->GetState() != kStateGas) { G4cout << who << "  WARNING:  <" << of << "> is NOT a gas -  no new gas will be constructed." << G4endl; return nullptr; }
    return new G4Material(name, b->GetDensity() * pressure * b->GetTemperature() / (temperature * b->GetPressure()), b, kStateGas, temperature, pressure);
  }
  G4Material* BuildMaterialWithNewDensity(const G4String& name, const G4String& of, G4double density = 0, G4double temperature = NTP_Temperature,
                                          G4double pressure = CLHEP::STP_Pressure) {
    const G4Material* const b = Known(of);
    if (Known(name) != nullptr || b == nullptr) { G4Exception("G4NistManager::BuildMaterialWithNewDensity()", b == nullptr ? "mat102" : "mat101", FatalException, "Wrong material name"); }
    return density == 0 ? new G4Material(name, b->GetDensity(), b, b->GetState(), b->GetTemperature(), b->GetPressure())
                        : new G4Material(name, density, b, b->GetState(), temperature, pressure);
  }

  const std::vector<G4String>& GetNistMaterialNames() const {
    static const std::vector<G4String> names = [] {
      std::vector<G4String> v;
      for (const auto& m : g4gpu::g4::nist::kNistMaterials) { v.push_back(m.name); }
      return v;
    }();
    return names;
  }
  /// There is nothing it would print here.
  void SetVerbose(G4int v) { verbose_ = v; }
  G4int GetVerbose() const { return verbose_; }

  G4bool IsNistName(const G4String& name) const { return Find(name) != nullptr; }
  /// How many NIST materials this build knows about.
  G4int GetNumberOfNistMaterials() const { return g4gpu::g4::nist::kNumNistMaterials; }
  const g4gpu::g4::nist::NistMaterial* GetNistMaterials() const {
    return g4gpu::g4::nist::kNistMaterials;
  }

 private:
  G4Material* Known(const G4String& name) { return IsNistName(name) ? FindOrBuildMaterial(name) : FindMaterial(name); }
  template <typename Amount>
  G4Material* Construct(const G4String& name, const std::vector<G4String>& elements, const std::vector<Amount>& amounts, G4double density, G4State state,
                        G4double temperature, G4double pressure) {
    G4Material* m = FindMaterial(name);
    if (m == nullptr && IsNistName(name)) { m = FindOrBuildMaterial(name); }
    if (m != nullptr || elements.empty()) {
      G4cout << "G4NistMaterialBuilder::ConstructNewMaterial:"
             << (m != nullptr ? "  WARNING: the material <" + name + "> already exists." : "  WARNING: empty list of elements for " + name) << G4endl;
      G4cout << "      New material will NOT be built!" << G4endl;
      return m;
    }
    m = new G4Material(name, density, static_cast<G4int>(elements.size()), state, temperature, pressure);
    for (std::size_t i = 0; i < elements.size(); ++i) {
      G4Element* const e = G4Element::Nist(GetZ(elements[i]));
      if (e == nullptr) { g4gpu::g4::Refuse(("an element \"" + elements[i] + "\"").c_str(), "It is asked for by its symbol, H to Cf."); }
      m->AddElement(e, amounts[i]);
    }
    return m;
  }
  static const g4gpu::g4::nist::NistMaterial* Find(const G4String& name) {
    for (int i = 0; i < g4gpu::g4::nist::kNumNistMaterials; ++i) {
      if (name == g4gpu::g4::nist::kNistMaterials[i].name) {
        return &g4gpu::g4::nist::kNistMaterials[i];
      }
    }
    return nullptr;
  }
  G4int verbose_ = 0;
};
