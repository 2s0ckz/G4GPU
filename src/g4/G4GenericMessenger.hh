// G4GenericMessenger: commands for a class without a messenger of its own. A command sets a variable of it or calls a method.
//
// As in 11.1.1, also in this: DeclareMethod reads its arguments with operator>>, which takes 1 and 0 for a bool and nothing else, and a string only up to the next blank. A
// value with a unit reaches the variable in six digits.
#pragma once
#include <map>
#include <memory>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>
#include "g4/G4UIcmdWithoutParameter.hh"

/// A reference to a variable of any type that has >> and <<.
class G4AnyType {
 public:
  G4AnyType() = default;
  template <typename T, std::enable_if_t<!std::is_same_v<std::remove_const_t<T>, G4AnyType>, int> = 0>
  G4AnyType(T& v) : type_(&typeid(T)), address_(&v), get_([&v] { std::ostringstream os; os << v; return os.str(); }), set_([&v](const G4String& s) { Assign(v, s); }) {}
  G4bool Empty() const { return address_ == nullptr; }
  const std::type_info& TypeInfo() const { return *type_; }
  void* Address() const { return const_cast<void*>(address_); }
  G4String ToString() const { return get_(); }
  void FromString(const G4String& s) { set_(s); }

 private:
  template <typename T>
  static void Assign(T& v, const G4String& s) { std::istringstream is(s); is >> v; }
  static void Assign(G4bool& v, const G4String& s) { v = G4UIcommand::ConvertToBool(s); }
  static void Assign(G4String& v, const G4String& s) { v = !s.empty() && s[0] == '"' ? s.substr(1, s.size() - 2) : s; }
  static void Assign(G4ThreeVector& v, const G4String& s) { v = G4UIcommand::ConvertTo3Vector(s); }

  const std::type_info* type_ = &typeid(void);
  const void* address_ = nullptr;
  std::function<G4String()> get_;
  std::function<void(const G4String&)> set_;
};

/// A method of a class, called with arguments that are read from a string.
class G4AnyMethod {
 public:
  G4AnyMethod() = default;
  template <class S, class T, class... A>
  G4AnyMethod(S (T::*f)(A...)) : types_{&typeid(A)...}, call_([f](void* o, const G4String& s) {
    std::tuple<std::decay_t<A>...> a{};
    std::istringstream is(s);
    std::apply([&is](auto&... v) { (void)(is >> ... >> v); }, a);
    std::apply([f, o](auto&... v) { (static_cast<T*>(o)->*f)(v...); }, a);
  }) {}
  G4bool Empty() const { return !call_; }
  void operator()(void* o) { call_(o, ""); }
  void operator()(void* o, const G4String& s) { call_(o, s); }
  std::size_t NArg() const { return types_.size(); }
  const std::type_info& ArgType(std::size_t i = 0) const { return i < types_.size() ? *types_[i] : typeid(void); }

 private:
  std::vector<const std::type_info*> types_;
  std::function<void(void*, const G4String&)> call_;
};

class G4GenericMessenger : public G4UImessenger {
 public:
  struct Command {
    enum UnitSpec { UnitCategory, UnitDefault };
    Command() = default;
    Command(G4UIcommand* c, const std::type_info& t) : command(c), type(&t) {}
    template <typename... S>
    Command& SetStates(S... s) { command->AvailableForStates(s...); return *this; }
    Command& SetRange(const G4String& r) { command->SetRange(r); return *this; }
    Command& SetGuidance(const G4String& g) { command->SetGuidance(g); return *this; }
    Command& SetUnitCategory(const G4String& u) { return SetUnit(u, UnitCategory); }
    Command& SetDefaultUnit(const G4String& u) { return SetUnit(u, UnitDefault); }
    /// Makes the command one with a unit. The name of its parameter, its guidance and its range stay.
    Command& SetUnit(const G4String& unit, UnitSpec spec = UnitDefault) {
      const G4bool one = *type == typeid(G4float) || *type == typeid(G4double), three = *type == typeid(G4ThreeVector);
      if (!one && !three) { G4cerr << "Only parameters of type <double> or <float> can be associated with units" << G4endl; return *this; }
      const G4String path = command->GetCommandPath(), range = command->GetRange(), name = command->GetParameter(0)->GetParameterName();
      const G4bool omittable = command->GetParameter(0)->IsOmittable();
      G4UImessenger* const m = command->GetMessenger();
      std::vector<G4String> guidance;
      for (std::size_t i = 0; i < command->GetGuidanceEntries(); ++i) { guidance.push_back(command->GetGuidanceLine(static_cast<G4int>(i))); }
      delete command;
      const auto with = [&](auto* c) {
        if (spec == UnitDefault) { c->SetDefaultUnit(unit); } else { c->SetUnitCategory(unit); }
        command = c;
      };
      if (one) {
        auto* c = new G4UIcmdWithADoubleAndUnit(path, m);
        c->SetParameterName(name, omittable);
        with(c);
      } else {
        with(new G4UIcmdWith3VectorAndUnit(path, m));
      }
      for (const G4String& g : guidance) { command->SetGuidance(g); }
      command->SetRange(range);
      return *this;
    }
    Command& SetParameterName(const G4String& n, G4bool omittable, G4bool current_as_default = false) { return SetParameterName(0, n, omittable, current_as_default); }
    Command& SetParameterName(G4int i, const G4String& n, G4bool omittable, G4bool current_as_default = false) {
      if (G4UIparameter* p = Parameter(i)) { p->SetParameterName(n); p->SetOmittable(omittable); p->SetCurrentAsDefault(current_as_default); }
      return *this;
    }
    Command& SetParameterName(const G4String& x, const G4String& y, const G4String& z, G4bool omittable, G4bool current_as_default = false) {
      if (*type != typeid(G4ThreeVector)) { G4cerr << "This SetParameterName method is for G4ThreeVector!! Method ignored." << G4endl; return *this; }
      return SetParameterName(0, x, omittable, current_as_default).SetParameterName(1, y, omittable, current_as_default).SetParameterName(2, z, omittable, current_as_default);
    }
    Command& SetDefaultValue(const G4String& v) { return SetDefaultValue(0, v); }
    Command& SetDefaultValue(G4int i, const G4String& v) { if (G4UIparameter* p = Parameter(i)) { p->SetDefaultValue(v); } return *this; }
    Command& SetCandidates(const G4String& c) { return SetCandidates(0, c); }
    Command& SetCandidates(G4int i, const G4String& c) { if (G4UIparameter* p = Parameter(i)) { p->SetParameterCandidates(c); } return *this; }
    Command& SetToBeBroadcasted(G4bool b) { command->SetToBeBroadcasted(b); return *this; }
    Command& SetToBeFlushed(G4bool b) { command->SetToBeFlushed(b); return *this; }
    Command& SetWorkerThreadOnly(G4bool b) { command->SetWorkerThreadOnly(b); return *this; }

    G4UIcommand* command = nullptr;
    const std::type_info* type = nullptr;

   private:
    G4UIparameter* Parameter(G4int i) const {
      if (i >= 0 && i < static_cast<G4int>(command->GetParameterEntries())) { return command->GetParameter(i); }
      G4cerr << "Invalid parameter index : " << i << "\nMethod ignored." << G4endl;
      return nullptr;
    }
  };
  struct Property : Command {
    Property() = default;
    Property(const G4AnyType& v, G4UIcommand* c) : Command(c, v.TypeInfo()), variable(v) {}
    G4AnyType variable;
  };
  struct Method : Command {
    Method() = default;
    Method(const G4AnyMethod& f, void* o, G4UIcommand* c) : Command(c, f.ArgType()), method(f), object(o) {}
    G4AnyMethod method;
    void* object = nullptr;
  };

  G4GenericMessenger(void* object, const G4String& directory = "", const G4String& guidance = "")
      : directory_cmd_(new G4UIdirectory(directory)), directory_(directory), object_(object) {
    directory_cmd_->SetGuidance(guidance);
  }
  ~G4GenericMessenger() override {
    for (auto& p : properties_) { delete p.second.command; }
    for (auto& m : methods_) { delete m.second.command; }
  }

  Command& DeclareProperty(const G4String& name, const G4AnyType& v, const G4String& guidance = "") {
    G4UIcommand* c;
    if (v.TypeInfo() == typeid(G4ThreeVector)) {
      auto* three = new G4UIcmdWith3Vector(directory_ + name, this);
      three->SetParameterName("valueX", "valueY", "valueZ", false, false);
      c = three;
    } else {
      c = new G4UIcommand(directory_ + name, this);
      c->SetParameter(new G4UIparameter("value", Letter(v.TypeInfo()), false));
    }
    if (!guidance.empty()) { c->SetGuidance(guidance); }
    return properties_[name] = Property(v, c);
  }
  Command& DeclarePropertyWithUnit(const G4String& name, const G4String& unit, const G4AnyType& v, const G4String& guidance = "") {
    const G4bool three = v.TypeInfo() == typeid(G4ThreeVector);
    if (!three && v.TypeInfo() != typeid(G4float) && v.TypeInfo() != typeid(G4double)) { return DeclareProperty(name, v, guidance); }
    G4UIcommand* c;
    if (three) {
      auto* t = new G4UIcmdWith3VectorAndUnit(directory_ + name, this);
      t->SetParameterName("valueX", "valueY", "valueZ", false, false);
      t->SetDefaultUnit(unit);
      c = t;
    } else {
      c = WithUnit(name, unit);
    }
    if (!guidance.empty()) { c->SetGuidance(guidance); }
    return properties_[name] = Property(v, c);
  }
  Command& DeclareMethod(const G4String& name, const G4AnyMethod& f, const G4String& guidance = "") {
    auto* c = new G4UIcommand(directory_ + name, this);
    if (!guidance.empty()) { c->SetGuidance(guidance); }
    for (std::size_t i = 0; i < f.NArg(); ++i) { c->SetParameter(new G4UIparameter("arg" + ItoS(static_cast<G4int>(i)), Letter(f.ArgType(i)), false)); }
    return methods_[name] = Method(f, object_, c);
  }
  Command& DeclareMethodWithUnit(const G4String& name, const G4String& unit, const G4AnyMethod& f, const G4String& guidance = "") {
    if (f.NArg() != 1) {
      G4Exception("G4GenericMessenger::DeclareMethodWithUnit()", "Intercom70002", FatalException,
                  ("a method of one argument is needed for <" + directory_ + name + ">. Use DeclareMethod.").c_str());
    }
    G4UIcommand* c = WithUnit(name, unit);
    if (!guidance.empty()) { c->SetGuidance(guidance); }
    return methods_[name] = Method(f, object_, c);
  }
  void SetDirectory(const G4String& d) { directory_ = d; }
  void SetGuidance(const G4String& g) { directory_cmd_->SetGuidance(g); }
  void Sort(G4bool s = true) { directory_cmd_->Sort(s); }

  G4String GetCurrentValue(G4UIcommand* c) override {
    const auto p = properties_.find(c->GetCommandName());
    if (p != properties_.end()) { return p->second.variable.ToString(); }
    G4cout << " GetCurrentValue() is not available for a command defined by G4GenericMessenger::DeclareMethod()." << G4endl;
    return "";
  }
  void SetNewValue(G4UIcommand* c, G4String s) override {
    if (c->GetCommandType() == G4UIcommand::WithADoubleAndUnitCmd) { s = G4UIcommand::ConvertToString(G4UIcommand::ConvertToDimensionedDouble(s)); }
    if (c->GetCommandType() == G4UIcommand::With3VectorAndUnitCmd) { s = G4UIcommand::ConvertToString(G4UIcommand::ConvertToDimensioned3Vector(s)); }
    const auto p = properties_.find(c->GetCommandName());
    if (p != properties_.end()) { p->second.variable.FromString(s); return; }
    const auto m = methods_.find(c->GetCommandName());
    if (m != methods_.end()) { m->second.method(m->second.object, s); }
  }

 private:
  static char Letter(const std::type_info& t) {
    if (t == typeid(int) || t == typeid(long) || t == typeid(unsigned int) || t == typeid(unsigned long)) { return 'i'; }
    if (t == typeid(float) || t == typeid(double)) { return 'd'; }
    return t == typeid(bool) ? 'b' : 's';
  }
  G4UIcommand* WithUnit(const G4String& name, const G4String& unit) {
    auto* c = new G4UIcmdWithADoubleAndUnit(directory_ + name, this);
    c->SetParameterName("value", false, false);
    c->SetDefaultUnit(unit);
    return c;
  }

  std::map<G4String, Property> properties_;
  std::map<G4String, Method> methods_;
  std::unique_ptr<G4UIdirectory> directory_cmd_;
  G4String directory_;
  void* object_;
};
