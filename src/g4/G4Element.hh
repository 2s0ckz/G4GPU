// G4Isotope and G4Element, with the names, numbers and the text of Geant4 11.1.1 (docs/RISK.md V1212).
//
// The kernels know an element by its atomic number and its molar mass, and draw the nucleus of a reaction from the natural isotopes. That is what Geant4 does for every
// element but one that is put together from isotopes by the program; a material with such an element does not run here (G4Material::NotHere).
#pragma once
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <vector>
#include "data/isotope_masses.hh"
#include "data/materials.cuh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Types.hh"
#include "g4/G4ios.hh"

class G4Isotope;
class G4Element;
using G4IsotopeVector = std::vector<G4Isotope*>;
using G4IsotopeTable = std::vector<G4Isotope*>;
using G4ElementVector = std::vector<const G4Element*>;
using G4ElementTable = std::vector<G4Element*>;

class G4Isotope {
 public:
  /// @p n is the number of nucleons, as in Geant4. A molar mass of 0 is replaced by the table's.
  G4Isotope(const G4String& name, G4int z, G4int n, G4double a = 0., G4int mlevel = 0) : name_(name), z_(z), n_(n), m_(mlevel), a_(a) {
    if (a <= 0) {
      a_ = 0;
      for (const auto& i : g4gpu::data::kNaturalIsotopes) { if (i.z == z && i.n == n) { a_ = i.a * g / mole; } }
    }
    index_ = GetIsotopeTable()->size();
    Table().push_back(this);
  }
  G4Isotope(const G4Isotope&) = delete;
  const G4String& GetName() const { return name_; }
  G4int GetZ() const { return z_; }
  G4int GetN() const { return n_; }
  G4double GetA() const { return a_; }
  G4int Getm() const { return m_; }
  size_t GetIndex() const { return index_; }
  static const G4IsotopeTable* GetIsotopeTable() { return &Table(); }
  static size_t GetNumberOfIsotopes() { return Table().size(); }
  static G4Isotope* GetIsotope(const G4String& name, G4bool warning = false) {
    for (G4Isotope* i : Table()) { if (i->name_ == name) { return i; } }
    if (warning) { G4cout << "\n---> warning from G4Isotope::GetIsotope(). The isotope: " << name << " does not exist in the table. Return NULL pointer." << G4endl; }
    return nullptr;
  }

  friend std::ostream& operator<<(std::ostream& flux, const G4Isotope* i) {
    const std::ios::fmtflags mode = flux.flags();
    flux.setf(std::ios::fixed, std::ios::floatfield);
    const std::streamsize prec = flux.precision(3);
    flux << " Isotope: " << std::setw(5) << i->name_ << "   Z = " << std::setw(2) << i->z_ << "   N = " << std::setw(3) << i->n_ << "   A = " << std::setw(6)
         << std::setprecision(2) << i->a_ / (g / mole) << " g/mole";
    flux.precision(prec);
    flux.setf(mode, std::ios::floatfield);
    return flux;
  }
  friend std::ostream& operator<<(std::ostream& flux, const G4Isotope& i) { return flux << &i; }

 private:
  static G4IsotopeTable& Table() { static G4IsotopeTable t; return t; }
  G4String name_;
  G4int z_, n_, m_;
  G4double a_;
  size_t index_ = 0;
};

class G4Element {
 public:
  /// Geant4's signature: name, chemical symbol, atomic number, molar mass. An empty symbol is replaced by the table's.
  G4Element(const G4String& name, const G4String& symbol, G4double zeff, G4double aeff) : name_(name), symbol_(symbol), z_(zeff), a_(aeff), natural_(true) {
    const int z = GetZasInt();
    if (symbol_.empty()) { symbol_ = z > 0 && z < 99 ? g4gpu::data::kElementSymbols[z] : name_.c_str(); }
    Listed();
  }
  /// An element to be filled by AddIsotope.
  G4Element(const G4String& name, const G4String& symbol, G4int n_isotopes) : name_(name), symbol_(symbol), declared_(n_isotopes) {}
  G4Element(const G4Element&) = delete;

  void AddIsotope(G4Isotope* isotope, G4double abundance) {
    if (natural_ || static_cast<G4int>(isotopes_.size()) >= declared_) { return; }
    z_ = isotope->GetZ();
    isotopes_.push_back(isotope);
    abundances_.push_back(abundance);
    if (static_cast<G4int>(isotopes_.size()) < declared_) { return; }
    G4double sum = 0;
    a_ = 0;
    for (std::size_t i = 0; i < isotopes_.size(); ++i) { a_ += abundances_[i] * isotopes_[i]->GetA(); sum += abundances_[i]; }
    if (sum > 0) { a_ /= sum; }
    if (sum != 1) { for (G4double& w : abundances_) { w /= sum; } }
    Listed();
  }

  const G4String& GetName() const { return name_; }
  const G4String& GetSymbol() const { return symbol_; }
  void SetName(const G4String& name) { name_ = name; }
  G4double GetZ() const { return z_; }
  G4int GetZasInt() const { return static_cast<G4int>(z_ + 0.5); }
  /// The mean number of nucleons, which is the molar mass in g/mole.
  G4double GetN() const { return std::fmax(a_ / (g / mole), 1.); }
  G4double GetA() const { return a_; }
  G4double GetAtomicMassAmu() const { return a_ / (g / mole); }
  G4bool GetNaturalAbundanceFlag() const { return natural_; }
  size_t GetNumberOfIsotopes() const { return Isotopes().size(); }
  G4IsotopeVector* GetIsotopeVector() const { return &Isotopes(); }
  G4double* GetRelativeAbundanceVector() const { Isotopes(); return abundances_.data(); }
  const G4Isotope* GetIsotope(G4int i) const { return Isotopes()[static_cast<std::size_t>(i)]; }
  size_t GetIndex() const { return index_; }
  G4double GetfCoulomb() const { return g4gpu::data::coulomb_factor<G4double>(z_); }
  G4double GetfRadTsai() const { return g4gpu::data::element_rad_tsai<G4double>(GetZasInt()); }

  static G4ElementTable& Registry() { static G4ElementTable r; return r; }
  static G4ElementTable* GetElementTable() { return &Registry(); }
  static size_t GetNumberOfElements() { return Registry().size(); }
  static G4Element* GetElement(const G4String& name, G4bool warning = false) {
    for (G4Element* e : Registry()) { if (e->name_ == name) { return e; } }
    if (warning) { G4cout << "\n---> warning from G4Element::GetElement(). The element: " << name << " does not exist in the table. Return NULL pointer." << G4endl; }
    return nullptr;
  }

  /// G4NistManager's element of this atomic number, made once: not one of the program's, whatever its symbol. Null for those that the kernels have no data for.
  static G4Element* Nist(G4int z) {
    static G4Element* made[99] = {};
    if (z < 1 || z > 98) { return nullptr; }
    const G4ElementTable& all = Registry();  // the builder and the tests empty it between two scenes
    if (std::find(all.begin(), all.end(), made[z]) == all.end()) {
      made[z] = new G4Element(g4gpu::data::kElementSymbols[z], g4gpu::data::kElementSymbols[z], static_cast<G4double>(z), g4gpu::data::atomic_mass<G4double>(z) * g / mole);
    }
    return made[z];
  }

  friend std::ostream& operator<<(std::ostream& flux, const G4Element* e) {
    const std::ios::fmtflags mode = flux.flags();
    flux.setf(std::ios::fixed, std::ios::floatfield);
    const std::streamsize prec = flux.precision(3);
    flux << " Element: " << e->name_ << " (" << e->symbol_ << ")" << "   Z = " << std::setw(4) << std::setprecision(1) << e->z_ << "   N = " << std::setw(5)
         << std::setprecision(1) << std::lrint(e->GetN()) << "   A = " << std::setw(6) << std::setprecision(3) << e->a_ / (g / mole) << " g/mole";
    for (std::size_t i = 0; i < e->GetNumberOfIsotopes(); ++i) {
      flux << "\n         ---> " << e->isotopes_[i] << "   abundance: " << std::setw(6) << std::setprecision(3) << e->abundances_[i] / perCent << " %";
    }
    flux.precision(prec);
    flux.setf(mode, std::ios::floatfield);
    return flux;
  }
  friend std::ostream& operator<<(std::ostream& flux, const G4Element& e) { return flux << &e; }

 private:
  void Listed() { index_ = Registry().size(); Registry().push_back(this); }
  /// The natural ones are made when somebody asks: a program that does not would carry some hundred.
  G4IsotopeVector& Isotopes() const {
    if (natural_ && isotopes_.empty()) {
      for (const auto& i : g4gpu::data::kNaturalIsotopes) {
        if (i.z != GetZasInt()) { continue; }
        isotopes_.push_back(new G4Isotope(symbol_ + std::to_string(i.n), i.z, i.n, i.a * g / mole));
        abundances_.push_back(i.abundance);
      }
    }
    return isotopes_;
  }
  G4String name_, symbol_;
  G4double z_ = 0, a_ = 0;
  G4bool natural_ = false;
  G4int declared_ = 0;
  size_t index_ = 0;
  mutable G4IsotopeVector isotopes_;
  mutable std::vector<G4double> abundances_;
};

inline std::ostream& operator<<(std::ostream& flux, const G4ElementTable& table) {
  flux << "\n***** Table : Nb of elements = " << table.size() << " *****\n" << G4endl;
  for (const G4Element* e : table) { flux << e << G4endl << G4endl; }
  return flux;
}
