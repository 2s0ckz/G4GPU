// G4Material and G4IonisParamMat.
//
// Materials are described the way Geant4 describes them - by element, by mass fraction or
// atom count, with a density and a state - and converted to the flat device Material record
// only when the detector is finished. The conversion goes through data::add_material, which
// also derives the production thresholds from the range cut, so a user-defined material needs
// no hand-entered cut energies.
//
// What a program can ask of a material (GetRadlen, GetIonisation()->GetMeanExcitationEnergy(), the text of G4Material::GetMaterialTable()) is read out of that same
// record, so it is what the run uses (docs/RISK.md V1212).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <memory>
#include <vector>
#include "data/materials.cuh"
#include "data/nist_excitation.hh"
#include "data/nist_materials.hh"
#include "g4/G4Element.hh"
#include "g4/G4EmParameters.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4Refusal.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Types.hh"
#include "g4/G4UnitsTable.hh"

enum G4State { kStateUndefined = 0, kStateSolid, kStateLiquid, kStateGas };

static const G4double NTP_Temperature = 293.15 * kelvin;

class G4Material;
using G4MaterialTable = std::vector<G4Material*>;

/// The numbers of a material that the energy loss reads. A material has one as soon as its last component is in.
class G4IonisParamMat {
 public:
  explicit G4IonisParamMat(const G4Material* of) : of_(of) {}
  G4IonisParamMat(const G4IonisParamMat&) = delete;

  /// As in Geant4: the density effect of before is moved along, and not worked out anew with the new energy. A value of 0 or below does nothing.
  void SetMeanExcitationEnergy(G4double value);
  G4double GetMeanExcitationEnergy() const;
  G4double GetLogMeanExcEnergy() const { return std::log(GetMeanExcitationEnergy()); }

  /// Taken as they are, in the order that Geant4 has: C, m, a, x0, x1, delta0.
  void SetDensityEffectParameters(G4double cd, G4double md, G4double ad, G4double x0, G4double x1, G4double d0);
  G4double GetCdensity() const;
  G4double GetMdensity() const;
  G4double GetAdensity() const;
  G4double GetX0density() const;
  G4double GetX1density() const;
  G4double GetD0density() const;
  G4double GetDensityCorrection(G4double x) const;
  G4double DensityCorrection(G4double x) const { return GetDensityCorrection(x); }

  G4double GetF1fluct() const;
  G4double GetF2fluct() const;
  G4double GetEnergy1fluct() const;
  G4double GetEnergy2fluct() const;
  G4double GetZeffective() const;
  G4double GetFermiEnergy() const;
  G4double GetInvA23() const;

  /// Kept for the program, as in Geant4, whose processes do not read them either: a scorer of the program's own does.
  void SetBirksConstant(G4double value) { birks_ = value; }
  G4double GetBirksConstant() const { return birks_; }
  void SetMeanEnergyPerIonPair(G4double value) { per_ion_ = value; }
  G4double GetMeanEnergyPerIonPair() const { return per_ion_; }

 private:
  friend class G4Material;
  const G4Material* of_;
  G4double excitation_ = 0;  ///< as the program set it; 0: that of the composition
  G4bool own_effect_ = false;
  G4double effect_[6] = {0, 0, 0, 0, 0, 0};  ///< C, x0, x1, a, m, delta0
  G4double birks_ = 0, per_ion_ = 0;
};

class G4Material {
 public:
  /// A single-element material. @p a is not used, and Geant4 does not use it either: its constructor takes the NIST element of this Z.
  /// An element with a molar mass of its own is a G4Element, given to AddElement.
  G4Material(const G4String& name, G4double z, G4double a, G4double density,
             G4State state = kStateUndefined, G4double temp = 293.15 * kelvin, G4double pressure = 1.0 * atmosphere)
      : name_(name), temperature_(temp), pressure_(pressure), declared_(1) {
    (void)a;
    SetDensityAndState(density, state);
    Registry().push_back(this);
    const G4int iz = static_cast<G4int>(std::lrint(z));
    components_.push_back({G4Element::Nist(iz), iz, g4gpu::data::atomic_mass<G4double>(iz), 1.0, /*by_atoms=*/false});
    added_ = 1;
  }

  /// A compound, to be filled with AddElement / AddMaterial.
  G4Material(const G4String& name, G4double density, G4int ncomponents,
             G4State state = kStateUndefined, G4double temp = 293.15 * kelvin, G4double pressure = 1.0 * atmosphere)
      : name_(name), temperature_(temp), pressure_(pressure), declared_(ncomponents) {
    SetDensityAndState(density, state);
    components_.reserve(static_cast<std::size_t>(std::max(ncomponents, 1)));
    Registry().push_back(this);
  }
  /// Made, but no run takes it (NotHere): Geant4 has the tables of the base material times the ratio of the densities, if both are in the geometry, and other tables if not.
  /// The base has to be complete.
  G4Material(const G4String& name, G4double density, const G4Material* base, G4State state = kStateUndefined, G4double temp = 293.15 * kelvin, G4double pressure = 1.0 * atmosphere)
      : name_(name), temperature_(temp), pressure_(pressure), declared_(1), base_(base) {
    SetDensityAndState(density, state);
    state_ = state;
    while (base_->base_ != nullptr) { base_ = base_->base_; }
    Registry().push_back(this);
    formula_ = base_->GetChemicalFormula();
    AddMaterial(base_, 1.);
  }
  G4Material(const G4Material&) = delete;
  const G4Material& operator=(const G4Material&) = delete;

  void AddElementByMassFraction(const G4Element* el, G4double fraction) {
    if (!(fraction >= 0 && fraction <= 1)) { Wrong("AddElement was given a mass fraction of " + std::to_string(fraction)); }
    Add({el, el->GetZasInt(), MolarMass(el), fraction, false});
    ++added_;
  }
  void AddElementByNumberOfAtoms(const G4Element* el, G4int natoms) {
    if (natoms <= 0) { Wrong("AddElement was given " + std::to_string(natoms) + " atoms"); }
    Add({el, el->GetZasInt(), MolarMass(el), static_cast<G4double>(natoms), true});
    ++added_;
  }
  void AddElement(G4Element* el, G4double fraction) { AddElementByMassFraction(el, fraction); }
  void AddElement(G4Element* el, G4int natoms) { AddElementByNumberOfAtoms(el, natoms); }
  /// @p fraction of this material's mass is @p mat, whose own composition goes in by mass, also where it was given by numbers of atoms:
  /// until V1135 those numbers were taken for masses, and water in lead got nine times its hydrogen.
  void AddMaterial(const G4Material* mat, G4double fraction) {
    if (!(fraction >= 0 && fraction <= 1)) { Wrong("AddMaterial was given a mass fraction of " + std::to_string(fraction)); }
    if (mat->components_.empty()) { Wrong("AddMaterial was given \"" + mat->name_ + "\", which has no elements yet"); }
    if (!mat->Fault().empty()) { Wrong("AddMaterial was given \"" + mat->name_ + "\": " + mat->Fault()); }
    const std::vector<G4double> w = mat->MassFractions();
    for (std::size_t i = 0; i < w.size(); ++i) {
      Component c = mat->components_[i];
      c.amount = w[i] * fraction;
      c.by_atoms = false;
      Add(c);
    }
    ++added_;
  }

  /// What Geant4 would have ended the program for while this material was made, or empty. It is kept and not acted on, so that the
  /// builder can show it: G4RunManager::Initialize asks, and refuses the run.
  std::string Fault() const {
    if (!fault_.empty() || added_ == declared_) { return fault_; }
    return std::to_string(declared_) + " components were declared and " + std::to_string(added_) + " added";
  }
  /// What Geant4 has and the kernels have not, or empty.
  std::string NotHere() const {
    if (base_ != nullptr) { return "it has the base material \"" + base_->GetName() + "\""; }
    for (const Component& c : components_) {
      if (c.element != nullptr && !c.element->GetNaturalAbundanceFlag()) {
        return "its element \"" + c.element->GetName() + "\" is made of isotopes, and the nuclear reactions here draw the natural ones";
      }
    }
    return "";
  }
  /// The sum of the mass fractions as they were given; 1 for a material by numbers of atoms.
  G4double FractionSum() const {
    G4double s = 0;
    for (const Component& c : components_) { s += c.amount; }
    return ByAtoms() ? 1.0 : s;
  }
  /// Made by the program and not by G4NistManager, which gives its materials their density effect.
  G4bool HasOwnComposition() const { return nist_ == nullptr; }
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
  ///
  /// The mean excitation energy goes by it too, as in Geant4: a formula of ICRU 37's list that is there before the last component is added brings its own.
  void SetChemicalFormula(const G4String& f) { formula_ = f; made_.reset(); }
  const G4String& GetChemicalFormula() const { return formula_; }
  G4double GetDensity() const { return density_; }
  G4State GetState() const { return state_; }
  std::size_t GetNumberOfElements() const { return components_.size(); }

  const G4ElementVector* GetElementVector() const { return &Made().elements; }
  const G4Element* GetElement(G4int i) const { return components_[static_cast<std::size_t>(i)].element; }
  const G4double* GetFractionVector() const { return Made().fractions.data(); }
  const G4double* GetVecNbOfAtomsPerVolume() const { return Made().record.n_atoms; }
  const G4double* GetAtomicNumDensityVector() const { return Made().record.n_atoms; }
  G4double GetTotNbOfAtomsPerVolume() const { return Made().all_atoms; }
  G4double GetTotNbOfElectPerVolume() const { return Made().record.electron_density; }
  G4double GetElectronDensity() const { return Made().record.electron_density; }
  G4double GetRadlen() const { return Made().record.radiation_length; }
  G4double GetNuclearInterLength() const { return Made().nuclear_length; }
  /// Of a material of one element; Geant4 ends the program for another.
  G4double GetZ() const { return OnlyElement("G4Material::GetZ()", "GetZ()")->GetZ(); }
  G4double GetA() const { return OnlyElement("G4Material::GetA()", "GetA()")->GetA(); }
  const G4Material* GetBaseMaterial() const { return base_; }
  /// Null until the last component is in, and that of the base material, as in Geant4.
  G4IonisParamMat* GetIonisation() const { return base_ != nullptr ? base_->GetIonisation() : added_ >= declared_ && !components_.empty() ? &ionisation_ : nullptr; }

  /// This port's own short names, older than GetIonisation(). A Geant4 program has GetIonisation()->SetMeanExcitationEnergy.
  void SetMeanExcitationEnergy(G4double i) { ionisation_.SetMeanExcitationEnergy(i); }
  G4double GetEffectiveMeanExcitationEnergy() const { return ionisation_.GetMeanExcitationEnergy(); }

  /// For G4NistManager: the energy and the density effect are the table's, of Geant4's finished material.
  void SetNist(const g4gpu::g4::nist::NistMaterial* entry) { nist_ = entry; made_.reset(); }

  /// Emits this material into the device table, returning its index.
  G4int Build(g4gpu::data::MaterialTable<G4double>& table, G4double range_cut_mm) const;

  static G4MaterialTable& Registry() {
    static G4MaterialTable r;
    return r;
  }
  static G4MaterialTable* GetMaterialTable() { return &Registry(); }
  static size_t GetNumberOfMaterials() { return Registry().size(); }
  size_t GetIndex() const { return static_cast<size_t>(std::find(Registry().begin(), Registry().end(), this) - Registry().begin()); }
  /// The warning is Geant4's default; the port asks without.
  static G4Material* GetMaterial(const G4String& name, G4bool warning = true) {
    for (G4Material* m : Registry()) {
      if (m->name_ == name) { return m; }
    }
    if (warning) { G4cout << "G4Material::GetMaterial() WARNING: The material: " << name << " does not exist in the table. Return NULL pointer." << G4endl; }
    return nullptr;
  }
  static G4Material* GetMaterial(G4double z, G4double a, G4double density) {
    for (G4Material* m : Registry()) {
      if (m->GetNumberOfElements() == 1 && m->GetZ() == z && m->GetA() == a && m->density_ == density) { return m; }
    }
    return nullptr;
  }
  static G4Material* GetMaterial(size_t n_elements, G4double density) {
    for (G4Material* m : Registry()) {
      if (m->GetNumberOfElements() == n_elements && m->density_ == density) { return m; }
    }
    return nullptr;
  }

  friend std::ostream& operator<<(std::ostream& flux, const G4Material* m) {
    const std::ios::fmtflags mode = flux.flags();
    flux.setf(std::ios::fixed, std::ios::floatfield);
    const std::streamsize prec = flux.precision(3);
    flux << " Material: " << std::setw(8) << m->name_ << " " << m->formula_ << " " << "  density: " << std::setw(6) << std::setprecision(3)
         << G4BestUnit(m->density_, "Volumic Mass") << "  RadL: " << std::setw(7) << std::setprecision(3) << G4BestUnit(m->GetRadlen(), "Length")
         << "  Nucl.Int.Length: " << std::setw(7) << std::setprecision(3) << G4BestUnit(m->GetNuclearInterLength(), "Length") << "\n" << std::setw(30)
         << "  Imean: " << std::setw(7) << std::setprecision(3) << G4BestUnit((m->base_ != nullptr ? m->base_ : m)->ionisation_.GetMeanExcitationEnergy(), "Energy") << "  temperature: "
         << std::setw(6) << std::setprecision(2) << m->temperature_ / kelvin << " K" << "  pressure: " << std::setw(6) << std::setprecision(2)
         << m->pressure_ / atmosphere << " atm" << "\n";
    for (std::size_t i = 0; i < m->components_.size(); ++i) {
      flux << "\n   ---> " << m->components_[i].element << "\n          ElmMassFraction: " << std::setw(6) << std::setprecision(2)
           << m->GetFractionVector()[i] / perCent << " %" << "  ElmAbundance " << std::setw(6) << std::setprecision(2)
           << 100 * m->GetVecNbOfAtomsPerVolume()[i] / m->GetTotNbOfAtomsPerVolume() << " % \n";
    }
    flux.precision(prec);
    flux.setf(mode, std::ios::floatfield);
    return flux;
  }
  friend std::ostream& operator<<(std::ostream& flux, const G4Material& m) { return flux << &m; }

  /// Index in the device material table, filled in by the detector flattener.
  G4int device_index = -1;

 private:
  friend class G4IonisParamMat;
  struct Component {
    const G4Element* element;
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
  /// What the getters and the device record share. Made when it is asked for, and again after a change.
  struct Derived {
    g4gpu::data::Material<G4double> record;
    G4ElementVector elements;
    std::vector<G4double> fractions;
    G4double all_atoms = 0, nuclear_length = 0;
  };
  const Derived& Made() const;
  const G4Element* OnlyElement(const char* origin, const char* what) const {
    if (components_.size() != 1) {
      G4ExceptionDescription ed;
      ed << "For material " << name_ << " ERROR in " << what << " - Nelm=" << components_.size() << " > 1, which is not allowed";
      G4Exception(origin, "mat036", FatalException, ed, "");
    }
    return components_[0].element;
  }
  void Move(g4gpu::data::Material<G4double>& m, G4double to_eV) const;

  void Add(const Component& c) {
    made_.reset();
    if (added_ >= declared_) { Wrong("more than the declared " + std::to_string(declared_) + " components were added"); }
    if (added_ + 1 == declared_) { formula_at_last_ = formula_; }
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
  G4String formula_at_last_;  ///< when the composition was complete, and Geant4 worked out the energy
  G4int declared_ = 0, added_ = 0;
  const G4Material* base_ = nullptr;
  const g4gpu::g4::nist::NistMaterial* nist_ = nullptr;
  mutable G4IonisParamMat ionisation_{this};
  mutable std::shared_ptr<const Derived> made_;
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

  // The mean excitation energy of the composition: that of the table, or of the chemical formula, or else derived. What the program set comes after the density
  // effect, which Geant4 works out with this one and then moves (G4IonisParamMat::SetMeanExcitationEnergy).
  //
  // Geant4 derives it in G4IonisParamMat::ComputeMeanParameters when the material has no
  // tabulated value, as Bragg additivity in the logarithm over the elements. Passing zero
  // through instead put `log(0)` into the density-effect parameters, and every dose computed
  // with a user-built material came back NaN. See data/nist_excitation.hh.
  G4double excitation_eV = nist_ != nullptr ? nist_->mean_excitation_eV : g4gpu::data::formula_excitation_eV(formula_at_last_.c_str());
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
  if (idx < 0) { return idx; }
  if (nist_ != nullptr && nist_->has_sternheimer) {
    data::set_sternheimer<G4double>(table[idx], nist_->cbar, nist_->x0, nist_->x1, nist_->a, nist_->m, nist_->delta0);
  } else {
    SetDensityEffect(table[idx]);
  }
  if (ionisation_.excitation_ > 0) { Move(table[idx], ionisation_.excitation_ / eV); }
  if (ionisation_.own_effect_) {
    const G4double* const e = ionisation_.effect_;
    data::set_sternheimer<G4double>(table[idx], e[0], e[1], e[2], e[3], e[4], e[5]);
  }
  return idx;
}

/// Another mean excitation energy for a finished record: C, x0 and x1 move by the logarithm, a and m stay (G4IonisParamMat::SetMeanExcitationEnergy).
inline void G4Material::Move(g4gpu::data::Material<G4double>& m, G4double to_eV) const {
  const G4double to = to_eV * 1e-6;
  if (to == m.mean_excitation) { return; }
  const G4double by = 2 * (std::log(to) - m.log_excitation);
  m.c_density += by;
  m.x0_density += by / g4gpu::data::twoln10<G4double>();
  m.x1_density += by / g4gpu::data::twoln10<G4double>();
  m.mean_excitation = to;
  const std::vector<G4double> w = MassFractions();
  G4double z_by_mass = 0;
  for (std::size_t i = 0; i < w.size(); ++i) { z_by_mass += w[i] * components_[i].z; }
  g4gpu::data::set_fluctuation_levels<G4double>(m, z_by_mass);
}

inline const G4Material::Derived& G4Material::Made() const {
  if (made_ != nullptr) { return *made_; }
  auto d = std::make_shared<Derived>();
  g4gpu::data::MaterialTable<G4double> table;
  d->record = table[Build(table, 0.7)];
  d->fractions = MassFractions();
  G4double inverse = 0;
  for (std::size_t i = 0; i < components_.size(); ++i) {
    const Component& c = components_[i];
    const G4double n = d->record.n_atoms[i];
    d->elements.push_back(c.element);
    d->all_atoms += n;
    inverse += n * (c.z == 1 ? c.a : std::exp(2.0 / 3.0 * std::log(c.a)));
  }
  inverse *= amu / (35 * g / cm2);
  d->nuclear_length = inverse > 0 ? 1 / inverse : DBL_MAX;
  made_ = d;
  return *made_;
}

inline void G4IonisParamMat::SetMeanExcitationEnergy(G4double value) {
  if (value <= 0) { return; }
  const G4double before = excitation_;
  if (own_effect_) {
    const G4double by = 2 * std::log(value / GetMeanExcitationEnergy());
    effect_[0] += by;
    effect_[1] += by / g4gpu::data::twoln10<G4double>();
    effect_[2] += by / g4gpu::data::twoln10<G4double>();
  }
  excitation_ = value;
  if (excitation_ != before) { of_->made_.reset(); }
}
inline void G4IonisParamMat::SetDensityEffectParameters(G4double cd, G4double md, G4double ad, G4double x0, G4double x1, G4double d0) {
  own_effect_ = true;
  effect_[0] = cd; effect_[1] = x0; effect_[2] = x1; effect_[3] = ad; effect_[4] = md; effect_[5] = d0;
  of_->made_.reset();
}
inline G4double G4IonisParamMat::GetMeanExcitationEnergy() const { return of_->Made().record.mean_excitation; }
inline G4double G4IonisParamMat::GetCdensity() const { return of_->Made().record.c_density; }
inline G4double G4IonisParamMat::GetMdensity() const { return of_->Made().record.m_density; }
inline G4double G4IonisParamMat::GetAdensity() const { return of_->Made().record.a_density; }
inline G4double G4IonisParamMat::GetX0density() const { return of_->Made().record.x0_density; }
inline G4double G4IonisParamMat::GetX1density() const { return of_->Made().record.x1_density; }
inline G4double G4IonisParamMat::GetD0density() const { return of_->Made().record.delta0_density; }
inline G4double G4IonisParamMat::GetDensityCorrection(G4double x) const { return g4gpu::data::density_correction<G4double>(of_->Made().record, x); }
inline G4double G4IonisParamMat::GetF1fluct() const { return of_->Made().record.f1_fluct; }
inline G4double G4IonisParamMat::GetF2fluct() const { return of_->Made().record.f2_fluct; }
inline G4double G4IonisParamMat::GetEnergy1fluct() const { return of_->Made().record.e1_fluct; }
inline G4double G4IonisParamMat::GetEnergy2fluct() const { return of_->Made().record.e2_fluct; }
inline G4double G4IonisParamMat::GetZeffective() const { return of_->Made().record.z_eff; }
inline G4double G4IonisParamMat::GetFermiEnergy() const { return of_->Made().record.fermi_energy; }
inline G4double G4IonisParamMat::GetInvA23() const { return of_->Made().record.inv_a23; }

inline std::ostream& operator<<(std::ostream& flux, const G4MaterialTable& table) {
  flux << "\n***** Table : Nb of materials = " << table.size() << " *****\n" << G4endl;
  for (const G4Material* m : table) { flux << m << G4endl << G4endl; }
  return flux;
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
