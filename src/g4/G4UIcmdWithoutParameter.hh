// The commands of one or three values, each with the functions that read its value back (G4UIcommand.hh). The header is named for the first of them.
#pragma once
#include "g4/G4UIcommand.hh"

class G4UIcmdWithoutParameter : public G4UIcommand {
 public:
  G4UIcmdWithoutParameter(const G4String& path, G4UImessenger* m) : G4UIcommand(path, m) { SetCommandType(WithoutParameterCmd); }
};

class G4UIcmdWithAString : public G4UIcommand {
 public:
  G4UIcmdWithAString(const G4String& path, G4UImessenger* m) : G4UIcommand(path, m) { SetParameter(new G4UIparameter('s')); SetCommandType(WithAStringCmd); }
  void SetParameterName(const G4String& n, G4bool omittable, G4bool current_as_default = false) { Name(0, n, omittable, current_as_default); }
  void SetCandidates(const G4String& c) { GetParameter(0)->SetParameterCandidates(c); }
  void SetDefaultValue(const G4String& v) { GetParameter(0)->SetDefaultValue(v); }
};

class G4UIcmdWithABool : public G4UIcommand {
 public:
  G4UIcmdWithABool(const G4String& path, G4UImessenger* m) : G4UIcommand(path, m) { SetParameter(new G4UIparameter('b')); SetCommandType(WithABoolCmd); }
  static G4bool GetNewBoolValue(const G4String& s) { return ConvertToBool(s); }
  void SetParameterName(const G4String& n, G4bool omittable, G4bool current_as_default = false) { Name(0, n, omittable, current_as_default); }
  void SetDefaultValue(G4bool v) { GetParameter(0)->SetDefaultValue(static_cast<G4int>(v)); }
};

class G4UIcmdWithAnInteger : public G4UIcommand {
 public:
  G4UIcmdWithAnInteger(const G4String& path, G4UImessenger* m) : G4UIcommand(path, m) { SetParameter(new G4UIparameter('i')); SetCommandType(WithAnIntegerCmd); }
  static G4int GetNewIntValue(const G4String& s) { return ConvertToInt(s); }
  void SetParameterName(const G4String& n, G4bool omittable, G4bool current_as_default = false) { Name(0, n, omittable, current_as_default); }
  void SetDefaultValue(G4int v) { GetParameter(0)->SetDefaultValue(v); }
};

class G4UIcmdWithALongInt : public G4UIcommand {
 public:
  G4UIcmdWithALongInt(const G4String& path, G4UImessenger* m) : G4UIcommand(path, m) { SetParameter(new G4UIparameter('l')); SetCommandType(WithALongIntCmd); }
  static G4long GetNewLongIntValue(const G4String& s) { return ConvertToLongInt(s); }
  void SetParameterName(const G4String& n, G4bool omittable, G4bool current_as_default = false) { Name(0, n, omittable, current_as_default); }
  void SetDefaultValue(G4long v) { GetParameter(0)->SetDefaultValue(v); }
};

class G4UIcmdWithADouble : public G4UIcommand {
 public:
  G4UIcmdWithADouble(const G4String& path, G4UImessenger* m) : G4UIcommand(path, m) { SetParameter(new G4UIparameter('d')); SetCommandType(WithADoubleCmd); }
  static G4double GetNewDoubleValue(const G4String& s) { return ConvertToDouble(s); }
  void SetParameterName(const G4String& n, G4bool omittable, G4bool current_as_default = false) { Name(0, n, omittable, current_as_default); }
  void SetDefaultValue(G4double v) { GetParameter(0)->SetDefaultValue(v); }
};

/// With a default unit the value reaches the messenger in that unit, in six digits: 1 inch as "2.54 cm", 1/3 mm as "0.333333 mm". So in 11.1.1.
class G4UIcmdWithADoubleAndUnit : public G4UIcommand {
 public:
  G4UIcmdWithADoubleAndUnit(const G4String& path, G4UImessenger* m) : G4UIcommand(path, m) {
    SetParameter(new G4UIparameter('d'));
    SetParameter(new G4UIparameter("Unit", 's', false));
    SetCommandType(WithADoubleAndUnitCmd);
  }
  G4int DoIt(G4String s) override { return InDefaultUnit(s, 1) ? G4UIcommand::DoIt(s) : fParameterOutOfCandidates + 1; }
  static G4double GetNewDoubleValue(const G4String& s) { return ConvertToDimensionedDouble(s); }
  static G4double GetNewDoubleRawValue(const G4String& s) { return ConvertToDouble(s); }
  static G4double GetNewUnitValue(const G4String& s) {
    G4Tokenizer t(s);
    t();
    return ValueOf(t());
  }
  G4String ConvertToStringWithBestUnit(G4double v) { return G4BestUnit(v, CategoryOf(G4Tokenizer(GetParameter(1)->GetParameterCandidates())())); }
  G4String ConvertToStringWithDefaultUnit(G4double v) {
    return GetParameter(1)->IsOmittable() ? ConvertToString(v, GetParameter(1)->GetDefaultValue()) : ConvertToStringWithBestUnit(v);
  }
  void SetParameterName(const G4String& n, G4bool omittable, G4bool current_as_default = false) { Name(0, n, omittable, current_as_default); }
  void SetDefaultValue(G4double v) { GetParameter(0)->SetDefaultValue(v); }
  void SetUnitCategory(const G4String& c) { SetUnitCandidates(UnitsList(c)); }
  void SetUnitCandidates(const G4String& c) { GetParameter(1)->SetParameterCandidates(c); }
  void SetDefaultUnit(const G4String& u) { GetParameter(1)->SetOmittable(true); GetParameter(1)->SetDefaultUnit(u); }
};

class G4UIcmdWith3Vector : public G4UIcommand {
 public:
  G4UIcmdWith3Vector(const G4String& path, G4UImessenger* m) : G4UIcommand(path, m) {
    for (int i = 0; i < 3; ++i) { SetParameter(new G4UIparameter('d')); }
    SetCommandType(With3VectorCmd);
  }
  static G4ThreeVector GetNew3VectorValue(const G4String& s) { return ConvertTo3Vector(s); }
  void SetParameterName(const G4String& x, const G4String& y, const G4String& z, G4bool omittable, G4bool current_as_default = false) {
    Name(0, x, omittable, current_as_default);
    Name(1, y, omittable, current_as_default);
    Name(2, z, omittable, current_as_default);
  }
  void SetDefaultValue(const G4ThreeVector& v) { GetParameter(0)->SetDefaultValue(v.x()); GetParameter(1)->SetDefaultValue(v.y()); GetParameter(2)->SetDefaultValue(v.z()); }
};

class G4UIcmdWith3VectorAndUnit : public G4UIcommand {
 public:
  G4UIcmdWith3VectorAndUnit(const G4String& path, G4UImessenger* m) : G4UIcommand(path, m) {
    for (int i = 0; i < 3; ++i) { SetParameter(new G4UIparameter('d')); }
    SetParameter(new G4UIparameter("Unit", 's', false));
    SetCommandType(With3VectorAndUnitCmd);
  }
  G4int DoIt(G4String s) override { return InDefaultUnit(s, 3) ? G4UIcommand::DoIt(s) : fParameterOutOfCandidates + 3; }
  static G4ThreeVector GetNew3VectorValue(const G4String& s) { return ConvertToDimensioned3Vector(s); }
  static G4ThreeVector GetNew3VectorRawValue(const G4String& s) { return ConvertTo3Vector(s); }
  static G4double GetNewUnitValue(const G4String& s) {
    G4Tokenizer t(s);
    t(); t(); t();
    return ValueOf(t());
  }
  G4String ConvertToStringWithBestUnit(const G4ThreeVector& v) { return G4BestUnit(v, CategoryOf(G4Tokenizer(GetParameter(3)->GetParameterCandidates())())); }
  G4String ConvertToStringWithDefaultUnit(const G4ThreeVector& v) {
    return GetParameter(3)->IsOmittable() ? ConvertToString(v, GetParameter(3)->GetDefaultValue()) : ConvertToStringWithBestUnit(v);
  }
  void SetParameterName(const G4String& x, const G4String& y, const G4String& z, G4bool omittable, G4bool current_as_default = false) {
    Name(0, x, omittable, current_as_default);
    Name(1, y, omittable, current_as_default);
    Name(2, z, omittable, current_as_default);
  }
  void SetDefaultValue(const G4ThreeVector& v) { GetParameter(0)->SetDefaultValue(v.x()); GetParameter(1)->SetDefaultValue(v.y()); GetParameter(2)->SetDefaultValue(v.z()); }
  void SetUnitCategory(const G4String& c) { SetUnitCandidates(UnitsList(c)); }
  void SetUnitCandidates(const G4String& c) { GetParameter(3)->SetParameterCandidates(c); }
  void SetDefaultUnit(const G4String& u) { GetParameter(3)->SetOmittable(true); GetParameter(3)->SetDefaultUnit(u); }
};
