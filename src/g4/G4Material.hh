// G4Element, G4Material and G4NistManager.
//
// Materials are described the way Geant4 describes them - by element, by mass fraction or
// atom count, with a density and a state - and converted to the flat device Material record
// only when the detector is finished. The conversion goes through data::add_material, which
// also derives the production thresholds from the range cut, so a user-defined material needs
// no hand-entered cut energies.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <vector>
#include "data/materials.cuh"
#include "data/nist_excitation.hh"
#include "data/nist_materials.hh"
#include "g4/G4EmParameters.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Types.hh"

enum G4State { kStateUndefined = 0, kStateSolid, kStateLiquid, kStateGas };

class G4Element {
 public:
  /// Geant4's signature: name, chemical symbol, atomic number, molar mass.
  G4Element(const G4String& name, const G4String& symbol, G4double zeff, G4double aeff)
      : name_(name), symbol_(symbol), z_(zeff), a_(aeff) {
    Registry().push_back(this);
  }

  const G4String& GetName() const { return name_; }
  const G4String& GetSymbol() const { return symbol_; }
  G4double GetZ() const { return z_; }
  G4int GetZasInt() const { return static_cast<G4int>(z_ + 0.5); }
  G4double GetA() const { return a_; }
  G4double GetAtomicMassAmu() const { return a_ / (g / mole); }

  static std::vector<G4Element*>& Registry() {
    static std::vector<G4Element*> r;
    return r;
  }
  static G4Element* GetElement(const G4String& name) {
    for (G4Element* e : Registry()) {
      if (e->name_ == name) { return e; }
    }
    return nullptr;
  }

 private:
  G4String name_, symbol_;
  G4double z_, a_;
};

class G4Material {
 public:
  /// A single-element material. @p a is not used, and Geant4 does not use it either: its constructor takes the NIST element of this Z.
  /// An element with a molar mass of its own is a G4Element, given to AddElement.
  G4Material(const G4String& name, G4double z, G4double a, G4double density,
             G4State state = kStateUndefined, G4double temp = 293.15 * kelvin, G4double pressure = 1.0 * atmosphere)
      : name_(name), temperature_(temp), pressure_(pressure) {
    (void)a;
    SetDensityAndState(density, state);
    const G4int iz = static_cast<G4int>(std::lrint(z));
    components_.push_back({nullptr, iz, g4gpu::data::atomic_mass<G4double>(iz), 1.0, /*by_atoms=*/false});
    Registry().push_back(this);
  }

  /// A compound, to be filled with AddElement / AddMaterial.
  G4Material(const G4String& name, G4double density, G4int ncomponents,
             G4State state = kStateUndefined, G4double temp = 293.15 * kelvin, G4double pressure = 1.0 * atmosphere)
      : name_(name), temperature_(temp), pressure_(pressure) {
    SetDensityAndState(density, state);
    components_.reserve(static_cast<std::size_t>(std::max(ncomponents, 1)));
    Registry().push_back(this);
  }

  void AddElement(G4Element* el, G4double fraction) {
    if (!(fraction >= 0 && fraction <= 1)) { Wrong("AddElement was given a mass fraction of " + std::to_string(fraction)); }
    Add({el, el->GetZasInt(), MolarMass(el), fraction, false});
  }
  void AddElement(G4Element* el, G4int natoms) {
    if (natoms <= 0) { Wrong("AddElement was given " + std::to_string(natoms) + " atoms"); }
    Add({el, el->GetZasInt(), MolarMass(el), static_cast<G4double>(natoms), true});
  }
  /// @p fraction of this material's mass is @p mat, whose own composition goes in by mass, also where it was given by numbers of atoms:
  /// until V1135 those numbers were taken for masses, and water in lead got nine times its hydrogen.
  void AddMaterial(G4Material* mat, G4double fraction) {
    if (!(fraction >= 0 && fraction <= 1)) { Wrong("AddMaterial was given a mass fraction of " + std::to_string(fraction)); }
    if (mat->components_.empty()) { Wrong("AddMaterial was given \"" + mat->name_ + "\", which has no elements yet"); }
    if (!mat->fault_.empty()) { Wrong("AddMaterial was given \"" + mat->name_ + "\": " + mat->fault_); }
    const std::vector<G4double> w = mat->MassFractions();
    for (std::size_t i = 0; i < w.size(); ++i) {
      Component c = mat->components_[i];
      c.amount = w[i] * fraction;
      c.by_atoms = false;
      Add(c);
    }
  }

  /// What Geant4 would have ended the program for while this material was made, or empty. It is kept and not acted on, so that the
  /// builder can show it: G4RunManager::Initialize asks, and refuses the run.
  const std::string& Fault() const { return fault_; }
  /// The sum of the mass fractions as they were given; 1 for a material by numbers of atoms.
  G4double FractionSum() const {
    G4double s = 0;
    for (const Component& c : components_) { s += c.amount; }
    return ByAtoms() ? 1.0 : s;
  }
  /// Made by the program and not by G4NistManager, which gives its materials their density effect.
  G4bool HasOwnComposition() const { return !has_sternheimer_; }
  G4double GetTemperature() const { return temperature_; }
  G4double GetPressure() const { return pressure_; }

  const G4String& GetName() const { return name_; }

  /// Geant4's chemical formula, which is not decoration: G4BraggModel matches on it to choose
  /// the ICRU 49 molecular stopping power for a compound that is not one of the 74 NIST
  /// materials. Set it to "H_2O", "SiO_2", "CO_2" and so on for a hand-built compound and the
  /// low-energy proton stopping power becomes Geant4's; leave it empty and the per-element
  /// Ziegler fit is used, which for water differs by up to 29% at the Bragg peak.
  ///
  /// The recognised strings are in data/nist_stopping_names.hh.
  void SetChemicalFormula(const G4String& f) { formula_ = f; }
  const G4String& GetChemicalFormula() const { return formula_; }
  G4double GetDensity() const { return density_; }
  G4State GetState() const { return state_; }
  std::size_t GetNumberOfElements() const { return components_.size(); }

  /// A tabulated mean excitation energy overrides the Bragg-rule estimate. Geant4 exposes the
  /// same override through G4IonisParamMat::SetMeanExcitationEnergy.
  void SetMeanExcitationEnergy(G4double i) { mean_excitation_ = i; }
  G4double GetMeanExcitationEnergy() const { return mean_excitation_; }

  /// The mean excitation energy actually in use: the one that was set, or the one Build()
  /// derived by Bragg additivity when none was.
  ///
  /// Zero until Build() has run, because until then there is nothing to report. Deriving it
  /// here on demand instead would be a second implementation of the same rule, correct right
  /// up until the day G4IonisParamMat changed and the two disagreed.
  G4double GetEffectiveMeanExcitationEnergy() const {
    return (mean_excitation_ > 0) ? mean_excitation_ : derived_excitation_;
  }

  /// Sternheimer density-effect parameters, when tabulated ones are known. Without them the
  /// analytic fallback is used, which for water is off by 2% in Cbar - enough to shift the
  /// electron stopping power in the fourth digit.
  void SetDensityEffectParameters(G4double C, G4double x0, G4double x1, G4double a, G4double mm_,
                                  G4double delta0 = 0) {
    has_sternheimer_ = true;
    ster_[0] = C; ster_[1] = x0; ster_[2] = x1; ster_[3] = a; ster_[4] = mm_; ster_[5] = delta0;
  }

  /// Emits this material into the device table, returning its index.
  G4int Build(g4gpu::data::MaterialTable<G4double>& table, G4double range_cut_mm) const;

  static std::vector<G4Material*>& Registry() {
    static std::vector<G4Material*> r;
    return r;
  }
  static G4Material* GetMaterial(const G4String& name) {
    for (G4Material* m : Registry()) {
      if (m->name_ == name) { return m; }
    }
    return nullptr;
  }

  /// Index in the device material table, filled in by the detector flattener.
  G4int device_index = -1;

 private:
  struct Component {
    G4Element* element;
    G4int z;
    G4double a;       ///< molar mass, g/mole
    G4double amount;  ///< mass fraction, or an atom count when by_atoms
    G4bool by_atoms;
  };

  /// As both of Geant4's constructors do it: no density of zero, and a state for a material that was given none.
  void SetDensityAndState(G4double density, G4State state) {
    density_ = std::max(density, 1e-25 * g / cm3);
    state_ = state != kStateUndefined ? state : density_ > 10 * mg / cm3 ? kStateSolid : kStateGas;
  }
  /// The element's molar mass in g/mole. Its natural one comes back as the table's own number, to the last bit, so that a material
  /// of natural elements is the same whether the program or G4NistManager made them.
  static G4double MolarMass(const G4Element* el) {
    const G4double a = el->GetA() / (g / mole), table = g4gpu::data::atomic_mass<G4double>(el->GetZasInt());
    return std::fabs(a / table - 1) < 1e-12 ? table : a;
  }
  void Wrong(const std::string& what) { if (fault_.empty()) { fault_ = what; } }
  void Add(const Component& c) {
    if (c.z < 1 || c.a < c.z) { Wrong("its element of Z " + std::to_string(c.z) + " has a molar mass of " + std::to_string(c.a) + " g/mole"); }
    if (!components_.empty() && components_[0].by_atoms != c.by_atoms) { Wrong("some of its elements are given by numbers of atoms and others by mass"); }
    // The same G4Element twice is one component, as in Geant4: the density effect asks for the share of an element's atoms.
    for (Component& have : components_) {
      if (c.element != nullptr && have.element == c.element) { have.amount += c.amount; return; }
    }
    components_.push_back(c);
  }
  G4bool ByAtoms() const { return !components_.empty() && components_[0].by_atoms; }
  std::vector<G4double> MassFractions() const {
    G4double total = 0;
    std::vector<G4double> w;
    for (const Component& c : components_) {
      w.push_back(ByAtoms() ? c.amount * c.a : c.amount);
      total += w.back();
    }
    if (total <= 0) { total = 1; }
    for (G4double& x : w) { x /= total; }
    return w;
  }
  void SetDensityEffect(g4gpu::data::Material<G4double>& m) const;

  G4String name_;
  G4String formula_;
  G4double density_;
  G4State state_;
  G4double temperature_, pressure_;
  std::string fault_;
  std::vector<Component> components_;
  G4double mean_excitation_ = 0;
  /// What Build() derived when mean_excitation_ was zero. Mutable because Build() is const:
  /// it fills a table rather than changing the material, and this records what it computed
  /// rather than changing what the material is.
  mutable G4double derived_excitation_ = 0;
  G4bool has_sternheimer_ = false;
  G4double ster_[6] = {0, 0, 0, 0, 0, 0};
};

inline G4int G4Material::Build(g4gpu::data::MaterialTable<G4double>& table,
                               G4double range_cut_mm) const {
  namespace data = g4gpu::data;
  std::vector<G4int> zs;
  std::vector<G4double> as;
  const std::vector<G4double> w = MassFractions();
  for (const Component& c : components_) {
    zs.push_back(c.z);
    as.push_back(c.a);
  }

  const auto state = (state_ == kStateGas)      ? data::MaterialState::kGas
                     : (state_ == kStateSolid)  ? data::MaterialState::kSolid
                     : (state_ == kStateLiquid) ? data::MaterialState::kLiquid
                                                : data::MaterialState::kAuto;

  // A material with no usable components cannot be built. Refused loudly rather than passed
  // on: `add_material` would produce a record with zero electron density, and the first
  // dE/dx would divide by it.
  if (zs.empty()) {
    std::printf("\nFATAL: material \"%s\" has no components.\n"
                "  Give it a NIST name (G4_WATER, ...), or add at least one element with a\n"
                "  non-zero fraction. A material with nothing in it has no stopping power,\n"
                "  and a run using it would score a NaN dose rather than fail.\n",
                name_.c_str());
    std::exit(2);
  }

  // The mean excitation energy, derived if it was not given.
  //
  // Geant4 derives it in G4IonisParamMat::ComputeMeanParameters when the material has no
  // tabulated value, as Bragg additivity in the logarithm over the elements. Passing zero
  // through instead put `log(0)` into the density-effect parameters, and every dose computed
  // with a user-built material came back NaN. See data/nist_excitation.hh.
  G4double excitation_eV = mean_excitation_ / eV;
  if (excitation_eV <= 0) {
    // The rule divides each mass fraction by a molar mass: with atoms in the place of masses it takes the number 1.
    std::vector<double> atoms;
    for (std::size_t i = 0; i < w.size(); ++i) { atoms.push_back(w[i] / as[i]); }
    excitation_eV = data::derive_mean_excitation_eV(static_cast<int>(zs.size()), zs.data(), atoms.data(), [](int) { return 1.0; });
    if (excitation_eV <= 0) {
      std::printf("\nFATAL: material \"%s\" has no mean excitation energy and none could be\n"
                  "  derived - no component has a tabulated value. Set one explicitly with\n"
                  "  SetMeanExcitationEnergy, or use elements with Z between 1 and 98.\n",
                  name_.c_str());
      std::exit(2);
    }
  }

  const G4int idx = data::add_material<G4double>(
      table, density_ / (g / cm3), static_cast<int>(zs.size()), zs.data(), w.data(),
      excitation_eV, range_cut_mm, state, as.data());
  derived_excitation_ = excitation_eV * eV;
  if (idx >= 0) {
    // Which tabulated stopping-power data this material has, by name and then by chemical
    // formula, exactly as G4BraggModel decides it. Done here because this is the last place a
    // material still has a name: the device record does not carry one.
    data::set_nist_stopping<G4double>(table[idx], name_.c_str(), formula_.c_str());
    // ICRU 90 replaces PSTAR/ASTAR for air, water and graphite when the user asked for it.
    // Read here rather than in the physics because this is where the material still has a
    // name, and consulted once per material because that is what G4BraggModel does.
    if (G4EmParameters::Instance()->UseICRU90Data()) {
      data::set_icru90<G4double>(table[idx], name_.c_str());
    }
  }
  if (idx >= 0 && has_sternheimer_) {
    data::set_sternheimer<G4double>(table[idx], ster_[0], ster_[1], ster_[2], ster_[3], ster_[4],
                                    ster_[5]);
  } else if (idx >= 0) {
    SetDensityEffect(table[idx]);
  }
  return idx;
}

/// The density effect of a material that the program built itself, by the rule of G4IonisParamMat::ComputeDensityEffectParameters. @p m comes
/// with the general formula of 1971 from add_material, which is right for most compounds, and was used for all until V1134.
///
/// A material of one element, or with more than 90% of its atoms of one, has that element's numbers of Sternheimer's table, moved by the
/// logarithm of the nominal density over its own, unless the two are further apart than a factor e. A gas that is not at 293.15 K and
/// 1 atm is moved once more, by its density over the one it would have there. The parameter a does not change with a move: x0, x1 and
/// C/(2 ln 10) move by the same.
inline void G4Material::SetDensityEffect(g4gpu::data::Material<G4double>& m) const {
  namespace nist = g4gpu::g4::nist;
  const auto move = [&m](G4double by) {
    m.c_density += by;
    m.x0_density += by / g4gpu::data::twoln10<G4double>();
    m.x1_density += by / g4gpu::data::twoln10<G4double>();
  };
  G4double n = 0;
  for (G4int i = 0; i < m.n_elements; ++i) { n += m.n_atoms[i]; }
  G4bool found = false;
  for (G4int i = 0; i < m.n_elements && !found; ++i) {
    const G4int z = components_[static_cast<std::size_t>(i)].z;
    if (m.n_elements > 1 && !(m.n_atoms[i] / n > 0.9)) { continue; }
    // indexZ of G4DensityEffectData.cc has no entry for these, and liquid hydrogen asks for number 0, which has none either.
    if (z == 85 || z == 87 || z > 97 || (z == 1 && m.n_elements == 1 && state_ == kStateLiquid)) { continue; }
    for (G4int k = 0; k < nist::kNumNistMaterials; ++k) {
      const nist::NistMaterial& e = nist::kNistMaterials[k];
      if (e.n_components != 1 || e.components[0].z != z || std::strlen(e.name) > 5) { continue; }  // the elements, not G4_lAr or G4_GRAPHITE
      const G4double corr = std::log(e.density_g_cm3 / m.density);
      if (std::fabs(corr) > 1) { break; }
      g4gpu::data::set_sternheimer<G4double>(m, e.cbar, e.x0, e.x1, e.a, e.m, e.delta0);
      move(corr);
      found = true;
      break;
    }
  }
  if (state_ == kStateGas && (temperature_ != 293.15 * kelvin || pressure_ != 1.0 * atmosphere)) {
    move(-std::log(pressure_ / (1.0 * atmosphere) * (293.15 * kelvin) / temperature_));
  }
}
