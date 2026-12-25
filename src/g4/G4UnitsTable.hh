// The units table, and G4BestUnit.
//
// Geant4 keeps a registry of named units grouped into categories - Length, Energy, Dose - and
// G4BestUnit picks the one that makes a number readable: 427.4 picoGy rather than
// 4.274e-10 gray. Examples use it in every print, and B1's RunAction registers the dose
// sub-multiples itself, so the registry has to accept new units into a category at runtime
// rather than being a fixed table.
#pragma once
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>
#include "g4/G4Exception.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/G4Types.hh"
#include "g4/G4ios.hh"

class G4UnitDefinition {
 public:
  struct Entry {
    G4String name;
    G4String symbol;
    G4String category;
    G4double value;
  };

  /// Registering a unit is the whole purpose of constructing one, exactly as in Geant4 where
  /// examples write `new G4UnitDefinition("picogray", "picoGy", "Dose", picogray);` and never
  /// touch the returned object. A category that does not exist yet is created. Of two units with one name
  /// the first is found, as in Geant4.
  G4UnitDefinition(const G4String& name, const G4String& symbol, const G4String& category,
                   G4double value) {
    Table().push_back(Entry{name, symbol, category, value});
  }

  static std::vector<Entry>& Table() {
    static std::vector<Entry> t = BuiltIn();
    return t;
  }

  static G4bool IsUnitDefined(const G4String& name) { return Find(name) != nullptr; }
  /// The value of a unit by its name or symbol. One that does not exist ends the program, as in Geant4. (Until V1137 it gave a warning and 0.)
  static G4double GetValueOf(const G4String& name) { return Known(name, "G4UnitDefinition::GetValueOf()").value; }
  static G4String GetCategory(const G4String& name) { return Known(name, "G4UnitDefinition::GetCategory()").category; }

  static void BuildUnitsTable() { (void)Table(); }

  static void PrintUnitsTable() {
    G4cout << "----- The units table -----" << G4endl;
    for (const Entry& e : Table()) {
      G4cout << "  " << e.category << ": " << e.name << " (" << e.symbol << ") = " << e.value
             << G4endl;
    }
  }

 private:
  static const Entry* Find(const G4String& name) {
    for (const Entry& e : Table()) { if (e.name == name || e.symbol == name) { return &e; } }
    return nullptr;
  }
  static const Entry& Known(const G4String& name, const char* who) {
    const Entry* e = Find(name);
    if (e == nullptr) { G4Exception(who, "InvalidUnit", FatalException, ("The unit '" + name + "' does not exist in the Units Table!").c_str()); }
    return *e;
  }
  /// G4UnitDefinition::BuildUnitsTable of 11.1.1, in its order: G4UIcommand::UnitsList names the units of a category in it.
  static std::vector<Entry> BuiltIn() {
    // Not in G4SystemOfUnits.hh, which every unit of the engine reads.
    constexpr G4double parsec = 3.0856775807e+16 * meter, kilometer2 = kilometer * kilometer, kilometer3 = kilometer2 * kilometer, liter = 1.e+3 * cm3,
                       dL = 1.e-1 * liter, cL = 1.e-2 * liter, mL = 1.e-3 * liter, nanobarn = 1.e-9 * barn, picobarn = 1.e-12 * barn, watt = joule / second,
                       millielectronvolt = 1.e-9 * megaelectronvolt, hep_pascal = newton / m2, ampere = coulomb / second, milliampere = 1.e-3 * ampere,
                       microampere = 1.e-6 * ampere, nanoampere = 1.e-9 * ampere, weber = volt * second;
    return {
        {"parsec", "pc", "Length", parsec}, {"kilometer", "km", "Length", kilometer}, {"meter", "m", "Length", meter},
        {"centimeter", "cm", "Length", centimeter}, {"millimeter", "mm", "Length", millimeter}, {"micrometer", "um", "Length", micrometer},
        {"nanometer", "nm", "Length", nanometer}, {"angstrom", "Ang", "Length", angstrom}, {"fermi", "fm", "Length", fermi},
        {"kilometer2", "km2", "Surface", kilometer2}, {"meter2", "m2", "Surface", meter2}, {"centimeter2", "cm2", "Surface", centimeter2},
        {"millimeter2", "mm2", "Surface", millimeter2}, {"barn", "barn", "Surface", barn}, {"millibarn", "mbarn", "Surface", millibarn},
        {"microbarn", "mubarn", "Surface", microbarn}, {"nanobarn", "nbarn", "Surface", nanobarn}, {"picobarn", "pbarn", "Surface", picobarn},
        {"kilometer3", "km3", "Volume", kilometer3}, {"meter3", "m3", "Volume", meter3}, {"centimeter3", "cm3", "Volume", centimeter3},
        {"millimeter3", "mm3", "Volume", millimeter3}, {"liter", "L", "Volume", liter}, {"dL", "dL", "Volume", dL}, {"cL", "cL", "Volume", cL},
        {"mL", "mL", "Volume", mL},
        {"radian", "rad", "Angle", radian}, {"milliradian", "mrad", "Angle", milliradian}, {"degree", "deg", "Angle", degree},
        {"steradian", "sr", "Solid angle", steradian}, {"millisteradian", "msr", "Solid angle", steradian * 0.001},
        {"second", "s", "Time", second}, {"millisecond", "ms", "Time", millisecond}, {"microsecond", "us", "Time", microsecond},
        {"nanosecond", "ns", "Time", nanosecond}, {"picosecond", "ps", "Time", picosecond}, {"minute", "min", "Time", minute},
        {"hour", "h", "Time", hour}, {"day", "d", "Time", day}, {"year", "y", "Time", year},
        {"hertz", "Hz", "Frequency", hertz}, {"kilohertz", "kHz", "Frequency", kilohertz}, {"megahertz", "MHz", "Frequency", megahertz},
        {"cm/ns", "cm/ns", "Velocity", cm/ns}, {"mm/ns", "mm/ns", "Velocity", mm/ns}, {"cm/us", "cm/us", "Velocity", cm/us},
        {"km/s", "km/s", "Velocity", km/s}, {"cm/ms", "cm/ms", "Velocity", cm/ms}, {"m/s", "m/s", "Velocity", m/s}, {"cm/s", "cm/s", "Velocity", cm/s},
        {"mm/s", "mm/s", "Velocity", mm/s},
        {"eplus", "e+", "Electric charge", eplus}, {"coulomb", "C", "Electric charge", coulomb},
        {"electronvolt", "eV", "Energy", electronvolt}, {"kiloelectronvolt", "keV", "Energy", kiloelectronvolt},
        {"megaelectronvolt", "MeV", "Energy", megaelectronvolt}, {"gigaelectronvolt", "GeV", "Energy", gigaelectronvolt},
        {"teraelectronvolt", "TeV", "Energy", teraelectronvolt}, {"petaelectronvolt", "PeV", "Energy", petaelectronvolt},
        {"millielectronVolt", "meV", "Energy", millielectronvolt}, {"joule", "J", "Energy", joule},
        {"eV/c", "eV/c", "Momentum", eV}, {"keV/c", "keV/c", "Momentum", keV}, {"MeV/c", "MeV/c", "Momentum", MeV}, {"GeV/c", "GeV/c", "Momentum", GeV},
        {"TeV/c", "TeV/c", "Momentum", TeV},
        {"GeV/cm", "GeV/cm", "Energy/Length", GeV / cm}, {"MeV/cm", "MeV/cm", "Energy/Length", MeV / cm},
        {"keV/cm", "keV/cm", "Energy/Length", keV / cm}, {"eV/cm", "eV/cm", "Energy/Length", eV / cm},
        {"milligram", "mg", "Mass", milligram}, {"gram", "g", "Mass", gram}, {"kilogram", "kg", "Mass", kilogram},
        {"g/cm3", "g/cm3", "Volumic Mass", g / cm3}, {"mg/cm3", "mg/cm3", "Volumic Mass", mg / cm3}, {"kg/m3", "kg/m3", "Volumic Mass", kg / m3},
        {"g/cm2", "g/cm2", "Mass/Surface", g / cm2}, {"mg/cm2", "mg/cm2", "Mass/Surface", mg / cm2}, {"kg/cm2", "kg/cm2", "Mass/Surface", kg / cm2},
        {"cm2/g", "cm2/g", "Surface/Mass", cm2 / g},
        {"eV*cm2/g", " eV*cm2/g", "Energy*Surface/Mass", eV * cm2 / g}, {"keV*cm2/g", "keV*cm2/g", "Energy*Surface/Mass", keV * cm2 / g},
        {"MeV*cm2/g", "MeV*cm2/g", "Energy*Surface/Mass", MeV * cm2 / g}, {"GeV*cm2/g", "GeV*cm2/g", "Energy*Surface/Mass", GeV * cm2 / g},
        {"watt", "W", "Power", watt},
        {"newton", "N", "Force", newton},
        {"pascal", "Pa", "Pressure", hep_pascal}, {"bar", "bar", "Pressure", bar}, {"atmosphere", "atm", "Pressure", atmosphere},
        {"ampere", "A", "Electric current", ampere}, {"milliampere", "mA", "Electric current", milliampere},
        {"microampere", "muA", "Electric current", microampere}, {"nanoampere", "nA", "Electric current", nanoampere},
        {"volt", "V", "Electric potential", volt}, {"kilovolt", "kV", "Electric potential", kilovolt},
        {"megavolt", "MV", "Electric potential", megavolt},
        {"volt/m", "V/m", "Electric field", volt / m}, {"kilovolt/m", "kV/m", "Electric field", kilovolt / m},
        {"megavolt/m", "MV/m", "Electric field", megavolt / m},
        {"weber", "Wb", "Magnetic flux", weber},
        {"tesla", "T", "Magnetic flux density", tesla}, {"kilogauss", "kG", "Magnetic flux density", kilogauss},
        {"gauss", "G", "Magnetic flux density", gauss},
        {"kelvin", "K", "Temperature", kelvin},
        {"mole", "mol", "Amount of substance", mole},
        {"g/mole", "g/mol", "Molar mass", g / mole},
        {"becquerel", "Bq", "Activity", becquerel}, {"curie", "Ci", "Activity", curie},
        {"gray", "Gy", "Dose", gray},
    };
  }
};

/// A value plus the category to print it in. Streaming it writes the number in whichever unit
/// of that category makes it readable, with the symbol.
///
///     G4cout << G4BestUnit(dose, "Dose") << G4endl;    ->    427.385 picoGy
class G4BestUnit {
 public:
  G4BestUnit(G4double value, const G4String& category) : value_{value, 0, 0}, n_(1), category_(category) { Check(); }
  G4BestUnit(const G4ThreeVector& v, const G4String& category) : value_{v.x(), v.y(), v.z()}, n_(3), category_(category) { Check(); }

  /// Geant4 defines this, which is what makes `someG4String += G4BestUnit(e, "Energy")` compile in an example.
  operator G4String() const {
    std::ostringstream os;
    os << *this;
    return os.str();
  }
  friend std::ostream& operator<<(std::ostream& os, const G4BestUnit& b) {
    const auto* u = b.Best();
    const G4double f = u != nullptr ? u->value : 1;
    for (int i = 0; i < b.n_; ++i) { os << b.value_[i] / f << " "; }
    const auto flags = os.flags();
    os.setf(std::ios::left, std::ios::adjustfield);
    os << std::setw(b.Width()) << (u != nullptr ? u->symbol : G4String("eV"));
    os.flags(flags);
    return os;
  }

 private:
  void Check() const {
    for (const auto& e : G4UnitDefinition::Table()) { if (e.category == category_) { return; } }
    G4Exception("G4BestUnit::G4BestUnit()", "InvalidCall", FatalException, ("Missing unit category ! <" + category_ + ">").c_str());
  }
  /// The symbols of a category stand in a column of its widest one.
  int Width() const {
    std::size_t w = 0;
    for (const auto& e : G4UnitDefinition::Table()) { if (e.category == category_) { w = std::max(w, e.symbol.size()); } }
    return static_cast<int>(w);
  }
  /// The largest unit that is not larger than the largest value; if all are, the smallest. Null
  /// for an energy of zero, which is "0 eV" whatever units there are. A NaN or an infinity takes the first one, as in Geant4.
  const G4UnitDefinition::Entry* Best() const {
    const G4double v = std::max(std::max(std::fabs(value_[0]), std::fabs(value_[1])), std::fabs(value_[2]));
    if (category_ == "Energy" && v == 0) { return nullptr; }
    const G4UnitDefinition::Entry *below = nullptr, *above = nullptr, *first = nullptr;
    for (const auto& e : G4UnitDefinition::Table()) {
      if (e.category != category_) { continue; }
      if (first == nullptr) { first = &e; }
      if (v / e.value >= 1 && (below == nullptr || e.value > below->value)) { below = &e; }
      if (v / e.value < 1 && (above == nullptr || e.value < above->value)) { above = &e; }
    }
    return !std::isfinite(v) ? first : below != nullptr ? below : above;
  }

  G4double value_[3];
  int n_;
  G4String category_;
};

/// "(1,2,3)", as CLHEP writes it.
inline std::ostream& operator<<(std::ostream& os, const G4ThreeVector& v) { return os << "(" << v.x() << "," << v.y() << "," << v.z() << ")"; }
/// Reads "1 2 3", "1, 2, 3" and "(1, 2, 3)", as CLHEP does.
inline std::istream& operator>>(std::istream& is, G4ThreeVector& v) {
  G4double c[3] = {0, 0, 0};
  const G4bool brackets = (is >> std::ws).peek() == '(';
  if (brackets) { is.get(); }
  for (int i = 0; i < 3; ++i) {
    if (i > 0 && (is >> std::ws).peek() == ',') { is.get(); }
    is >> c[i];
  }
  if (brackets && (is >> std::ws).get() != ')') { is.setstate(std::ios::failbit); }
  v.set(c[0], c[1], c[2]);
  return is;
}
