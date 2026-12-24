// G4UIcommand and what belongs to it: a program's own commands (docs/RISK.md V1137).
//
// A Geant4 program declares them in a G4UImessenger and has them back in SetNewValue as one string of checked parameters. The rules are those of 11.1.1: which parameter
// may be missing and what stands in for it, the types, the candidates, the ranges, the units and the state of the program. What was accepted reaches the messenger as the
// same string, since the values are read back from it.
//
// DIFFERENT FROM 11.1.1
//  - A unit that does not exist ("5 kmm") is out of the candidates; there the program dumps core.
//  - G4String is std::string, which does not turn into a const char*. All functions here take a const G4String&, so `cmd->GetNewDoubleValue(newValue)` compiles.
//  - SetToBeBroadcasted and its like do nothing: there are no worker threads.
#pragma once
#include <cstddef>
#include <functional>
#include <iomanip>
#include <sstream>
#include <type_traits>
#include <vector>
#include "g4/G4ApplicationState.hh"
#include "g4/G4Exception.hh"
#include "g4/G4StateManager.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/G4Tokenizer.hh"
#include "g4/G4Types.hh"
#include "g4/G4UIcommandStatus.hh"
#include "g4/G4UIparameter.hh"
#include "g4/G4UnitsTable.hh"
#include "g4/G4ios.hh"

class G4UIcommand;

/// The program's own commands. G4UImanager asks it; it has a header of its own because G4UImanager.hh reads the run manager, and a messenger is part of what that one reads.
class G4UIcommandTree {
 public:
  /// Never destroyed, for a messenger may be a static object and takes its commands back when it goes.
  static G4UIcommandTree& Own() {
    static G4UIcommandTree* const t = new G4UIcommandTree;
    return *t;
  }
  void AddNewCommand(G4UIcommand* c);
  /// For a command that Geant4 has itself: it stands in the place of one that the program declared before the G4UImanager was made.
  void Claim(G4UIcommand* c);
  /// By the path, as in 11.1.1: of two messengers with the same commands the first has them, and they are gone when either is destroyed.
  void RemoveCommand(G4UIcommand* c);
  G4UIcommand* FindPath(const G4String& path) const;
  /// @return whether a command or directory of the program lies in @p directory, or is it
  G4bool HasDirectory(const G4String& directory) const;
  /// Prints the directory: its guidance, its commands and those below it.
  void List(const G4String& directory) const;

 private:
  std::vector<G4UIcommand*> commands_, directories_;  ///< in the order of their declaration
};

class G4UImessenger;

class G4UIcommand {
 public:
  enum CommandType {
    BaseClassCmd, WithoutParameterCmd, WithABoolCmd, WithAnIntegerCmd, WithALongIntCmd, WithADoubleCmd, WithADoubleAndUnitCmd, With3VectorCmd, With3VectorAndUnitCmd,
    WithAStringCmd, CmdDirectory = -1
  };

  G4UIcommand(const G4String& path, G4UImessenger* messenger, G4bool broadcast = true) : messenger_(messenger), path_(path), broadcast_(broadcast) {
    name_ = path_.substr(path_.rfind('/') + 1);
    G4UIcommandTree::Own().AddNewCommand(this);
  }
  virtual ~G4UIcommand() {
    G4UIcommandTree::Own().RemoveCommand(this);
    for (G4UIparameter* p : parameters_) { delete p; }
  }
  G4UIcommand(const G4UIcommand&) = delete;
  G4UIcommand& operator=(const G4UIcommand&) = delete;
  G4bool operator==(const G4UIcommand& o) const { return path_ == o.path_; }
  G4bool operator!=(const G4UIcommand& o) const { return path_ != o.path_; }

  /// Checks the parameters, completes them and hands them to the messenger. @return 0 or a G4UIcommandStatus plus the parameter's number
  virtual G4int DoIt(G4String parameters);
  G4String GetCurrentValue();
  G4bool IsAvailable() const {
    const G4ApplicationState now = G4StateManager::GetStateManager()->GetCurrentState();
    for (G4ApplicationState s : states_) { if (s == now) { return true; } }
    return false;
  }
  template <typename... S>
  void AvailableForStates(G4ApplicationState first, S... more) { states_ = {first, more...}; }

  virtual void List() const {
    G4cout << G4endl << G4endl;
    if (path_.back() != '/') { G4cout << "Command " << path_ << G4endl; }
    G4cout << "Guidance :" << G4endl;
    for (const G4String& g : guidance_) { G4cout << g << G4endl; }
    if (!range_.empty()) { G4cout << " Range of parameters : " << range_ << G4endl; }
    for (const G4UIparameter* p : parameters_) { p->List(); }
    G4cout << G4endl;
  }

  static G4String ConvertToString(G4bool b) { return b ? "1" : "0"; }
  static G4String ConvertToString(G4int v) { return Text(v); }
  static G4String ConvertToString(G4long v) { return Text(v); }
  /// Six digits, as Geant4 writes a number unless /control/useDoublePrecision asked for all of them.
  static G4bool& DoublePrecisionStr() { static G4bool all = false; return all; }
  static G4String ConvertToString(G4double v) { return Text(v); }
  static G4String ConvertToString(G4double v, const G4String& unit) { return Text(v / ValueOf(unit)) + " " + unit; }
  static G4String ConvertToString(const G4ThreeVector& v) { return Text(v.x()) + " " + Text(v.y()) + " " + Text(v.z()); }
  static G4String ConvertToString(const G4ThreeVector& v, const G4String& unit) {
    const G4double u = ValueOf(unit);
    return Text(v.x() / u) + " " + Text(v.y() / u) + " " + Text(v.z() / u) + " " + unit;
  }
  static G4bool ConvertToBool(const G4String& s) {
    const G4String v = g4gpu::g4::ui::upper(s);
    return v == "Y" || v == "YES" || v == "1" || v == "T" || v == "TRUE";
  }
  static G4int ConvertToInt(const G4String& s) { return Read<G4int>(s); }
  static G4long ConvertToLongInt(const G4String& s) { return Read<G4long>(s); }
  static G4double ConvertToDouble(const G4String& s) { return Read<G4double>(s); }
  static G4double ConvertToDimensionedDouble(const G4String& s) {
    std::istringstream is(s);
    G4double v = 0;
    G4String u;
    is >> v >> u;
    return v * ValueOf(u);
  }
  static G4ThreeVector ConvertTo3Vector(const G4String& s) {
    std::istringstream is(s);
    G4double x = 0, y = 0, z = 0;
    is >> x >> y >> z;
    return G4ThreeVector(x, y, z);
  }
  static G4ThreeVector ConvertToDimensioned3Vector(const G4String& s) {
    std::istringstream is(s);
    G4double x = 0, y = 0, z = 0;
    G4String u;
    is >> x >> y >> z >> u;
    const G4double f = ValueOf(u);
    return G4ThreeVector(x * f, y * f, z * f);
  }
  static G4double ValueOf(const G4String& unit) { return G4UnitDefinition::GetValueOf(unit); }
  static G4String CategoryOf(const G4String& unit) { return G4UnitDefinition::GetCategory(unit); }
  /// The symbols of a category's units and then their names, which are the candidates of a parameter that names one.
  static G4String UnitsList(const G4String& category) {
    G4String symbols, names;
    for (const auto& e : G4UnitDefinition::Table()) {
      if (e.category == category) { symbols += (symbols.empty() ? "" : " ") + e.symbol; names += " " + e.name; }
    }
    if (symbols.empty()) { G4cerr << "Unit category <" << category << "> is not defined." << G4endl; }
    return symbols + names;
  }

  void SetRange(const G4String& r) { range_ = r; }
  const G4String& GetRange() const { return range_; }
  std::size_t GetGuidanceEntries() const { return guidance_.size(); }
  const G4String& GetGuidanceLine(G4int i) const { return guidance_[i]; }
  const G4String& GetCommandPath() const { return path_; }
  const G4String& GetCommandName() const { return name_; }
  std::size_t GetParameterEntries() const { return parameters_.size(); }
  G4UIparameter* GetParameter(G4int i) const { return parameters_[i]; }
  std::vector<G4ApplicationState>* GetStateList() { return &states_; }
  G4UImessenger* GetMessenger() const { return messenger_; }
  /// The command owns @p p.
  void SetParameter(G4UIparameter* p) { parameters_.push_back(p); }
  void SetGuidance(const G4String& g) { guidance_.push_back(g); }
  G4String GetTitle() const { return guidance_.empty() ? G4String("...Title not available...") : guidance_[0]; }
  void SetToBeBroadcasted(G4bool b) { broadcast_ = b; }
  G4bool ToBeBroadcasted() const { return broadcast_; }
  void SetToBeFlushed(G4bool b) { flushed_ = b; }
  G4bool ToBeFlushed() const { return flushed_; }
  void SetWorkerThreadOnly(G4bool b = true) { worker_only_ = b; }
  G4bool IsWorkerThreadOnly() const { return worker_only_; }

  /// For SetNewValue, when it could not do what it was asked: the command fails with this code.
  void CommandFailed(G4int code, G4ExceptionDescription& why) { failure_ = code; why_ = why.str(); }
  void CommandFailed(G4ExceptionDescription& why) { CommandFailed(1, why); }
  G4int IfCommandFailed() const { return failure_; }
  const G4String& GetFailureDescription() const { return why_; }
  void ResetFailure() { failure_ = 0; why_.clear(); }

  CommandType GetCommandType() const { return kind_; }
  void SetCommandType(CommandType t) { kind_ = t; }
  void SetDefaultSortFlag(G4bool s) { sort_ = s; }

 protected:
  /// Whether @p unit is of the category of @p like. An unknown one is of none.
  static G4bool SameCategory(const G4String& unit, const G4String& like) {
    return G4UnitDefinition::IsUnitDefined(unit) && CategoryOf(unit) == CategoryOf(like);
  }
  /// The @p n numbers at the start of @p parameters in the command's default unit, if a unit follows them: the range is written for that one.
  /// @return false if the unit does not fit
  G4bool InDefaultUnit(G4String& parameters, std::size_t n) const {
    std::vector<G4String> t;
    G4Tokenizer next(parameters);
    for (G4String s = next(); !s.empty(); s = next()) { t.push_back(s); }
    const G4String& unit = GetParameter(static_cast<G4int>(n))->GetDefaultValue();
    if (unit.empty() || t.size() <= n) { return true; }
    if (!SameCategory(t[n], unit)) { return false; }
    parameters.clear();
    for (std::size_t i = 0; i < n; ++i) { parameters += ConvertToString(ConvertToDouble(t[i]) * ValueOf(t[n]) / ValueOf(unit)) + " "; }
    parameters += unit;
    for (std::size_t i = n + 1; i < t.size(); ++i) { parameters += " " + t[i]; }
    return true;
  }
  void Name(G4int i, const G4String& name, G4bool omittable, G4bool current_as_default) {
    G4UIparameter* p = GetParameter(i);
    p->SetParameterName(name);
    p->SetOmittable(omittable);
    p->SetCurrentAsDefault(current_as_default);
  }

  G4bool sort_ = false;

 private:
  template <typename T>
  static G4String Text(T v) {
    std::ostringstream os;
    if (std::is_same<T, G4double>::value && DoublePrecisionStr()) { os.precision(17); }
    os << v;
    return os.str();
  }
  template <typename T>
  static T Read(const G4String& s) {
    T v{};
    std::istringstream is(s);
    is >> v;
    return v;
  }
  /// The next parameter: a word, or all up to the closing quotation mark if it begins with one. @return false if that mark is missing
  static G4bool Quoted(G4Tokenizer& t, G4String& word) {
    if (word.empty() || word[0] != '"') { return true; }
    while (word.back() != '"' || word.size() == 1) {
      const G4String more = t();
      if (more.empty()) { return false; }
      word += " " + more;
    }
    return true;
  }

  CommandType kind_ = BaseClassCmd;
  G4UImessenger* messenger_ = nullptr;
  G4String path_, name_, range_, why_;
  std::vector<G4UIparameter*> parameters_;
  std::vector<G4String> guidance_;
  std::vector<G4ApplicationState> states_ = {G4State_PreInit, G4State_Init, G4State_Idle, G4State_GeomClosed, G4State_EventProc, G4State_Abort};
  G4int failure_ = 0;
  G4bool broadcast_ = true, flushed_ = false, worker_only_ = false;
};

/// A directory of commands: its guidance.
class G4UIdirectory : public G4UIcommand {
 public:
  explicit G4UIdirectory(const G4String& path, G4bool broadcast = true) : G4UIcommand(path.empty() || path.back() != '/' ? path + "/" : path, nullptr, broadcast) {
    SetCommandType(CmdDirectory);
  }
  void Sort(G4bool s = true) { sort_ = s; }
  G4bool IfSort() const { return sort_; }
};

/// Whose commands are a program's own: it declares them in its constructor and gets their values in SetNewValue.
class G4UImessenger {
 public:
  G4UImessenger() = default;
  G4UImessenger(const G4String& path, const G4String& guidance, G4bool broadcast = true) { CreateDirectory(path, guidance, broadcast); }
  virtual ~G4UImessenger() { delete baseDir; }
  virtual G4String GetCurrentValue(G4UIcommand*) { return ""; }
  virtual void SetNewValue(G4UIcommand*, G4String) {}
  G4bool operator==(const G4UImessenger& m) const { return this == &m; }
  G4bool operator!=(const G4UImessenger& m) const { return this != &m; }
  G4bool CommandsShouldBeInMaster() const { return commandsShouldBeInMaster; }

 protected:
  G4String ItoS(G4int i) { return G4UIcommand::ConvertToString(i); }
  /// Six digits always.
  G4String DtoS(G4double d) {
    std::ostringstream os;
    os << d;
    return os.str();
  }
  G4String BtoS(G4bool b) { return b ? "true" : "0"; }
  G4int StoI(const G4String& s) { return G4UIcommand::ConvertToInt(s); }
  G4long StoL(const G4String& s) { return G4UIcommand::ConvertToLongInt(s); }
  G4double StoD(const G4String& s) { return G4UIcommand::ConvertToDouble(s); }
  G4bool StoB(const G4String& s) { return G4UIcommand::ConvertToBool(s); }
  void CreateDirectory(const G4String& path, const G4String& guidance, G4bool broadcast = true) {
    baseDirName = path.empty() || path.back() != '/' ? path + "/" : path;
    if (!G4UIcommandTree::Own().HasDirectory(baseDirName)) {
      baseDir = new G4UIdirectory(baseDirName, broadcast);
      baseDir->SetGuidance(guidance);
    }
  }
  /// (An absolute path gives an unusable command in 11.1.1, whose `path` stays empty then. Here it is taken.)
  template <typename T>
  T* CreateCommand(const G4String& name, const G4String& guidance) {
    G4String path = !name.empty() && name[0] == '/' ? name : baseDirName + name;
    if (path[0] != '/') { path = "/" + path; }
    T* c = new T(path.c_str(), this);
    c->SetGuidance(guidance);
    return c;
  }

  G4UIdirectory* baseDir = nullptr;
  G4String baseDirName;
  G4bool commandsShouldBeInMaster = false;
};

inline G4String G4UIcommand::GetCurrentValue() { return messenger_->GetCurrentValue(this); }

inline G4int G4UIcommand::DoIt(G4String given) {
  G4String all;
  G4Tokenizer next(given);
  for (std::size_t i = 0; i < parameters_.size(); ++i) {
    const G4UIparameter& p = *parameters_[i];
    if (i > 0) { all += " "; }
    G4String word = next();
    if (!word.empty() && word[0] == '"') {
      if (!Quoted(next, word)) { return static_cast<G4int>(fParameterUnreadable + i); }
    } else if (i + 1 == parameters_.size() && p.GetParameterType() == 's') {
      // The last parameter takes the rest of the line, up to a '#', if it is a string.
      for (G4String more = next(); !more.empty(); more = next()) {
        const std::size_t hash = more.find('#');
        if (hash != 0) { word += " " + more.substr(0, hash); }
        if (hash != G4String::npos) { break; }
      }
    }
    if (!word.empty() && word != "!") {
      const G4int wrong = p.CheckNewValue(word);
      if (wrong != 0) { return wrong + static_cast<G4int>(i); }
      all += word;
      continue;
    }
    if (!p.IsOmittable()) { return static_cast<G4int>(fParameterUnreadable + i); }
    if (!p.GetCurrentAsDefault()) { all += p.GetDefaultValue(); continue; }
    // The i-th of the messenger's present values.
    G4Tokenizer present(messenger_->GetCurrentValue(this));
    G4String value;
    for (std::size_t k = 0; k <= i; ++k) {
      value = present();
      if (!Quoted(present, value)) { return static_cast<G4int>(fParameterUnreadable + i); }
    }
    all += value;
  }
  if (!range_.empty()) {
    std::vector<g4gpu::g4::ui::Value> values;
    std::istringstream is(all);
    for (const G4UIparameter* p : parameters_) {
      values.push_back(p->Read(is));
    }
    if (!g4gpu::g4::ui::Range(range_, values, false).holds()) { return fParameterOutOfRange + 99; }
  }
  messenger_->SetNewValue(this, all);
  return fCommandSucceeded;
}

inline void G4UIparameter::SetDefaultUnit(const G4String& unit) {
  if (std::toupper(static_cast<unsigned char>(type_)) != 'S') {
    G4Exception("G4UIparameter::SetDefaultUnit", "INTERCOM2010", FatalException,
                ("This method can be used only for a string-type parameter that is used to specify a unit. <" + name_ + "> is none.").c_str());
  }
  SetDefaultValue(unit);
  SetParameterCandidates(G4UIcommand::UnitsList(G4UIcommand::CategoryOf(unit)));
}

inline void G4UIcommandTree::AddNewCommand(G4UIcommand* c) {
  std::vector<G4UIcommand*>& list = c->GetCommandPath().back() == '/' ? directories_ : commands_;
  for (const G4UIcommand* o : list) { if (o->GetCommandPath() == c->GetCommandPath()) { return; } }
  list.push_back(c);
}
inline void G4UIcommandTree::Claim(G4UIcommand* c) {
  RemoveCommand(c);
  AddNewCommand(c);
}
inline void G4UIcommandTree::RemoveCommand(G4UIcommand* c) {
  std::vector<G4UIcommand*>& list = c->GetCommandPath().back() == '/' ? directories_ : commands_;
  for (std::size_t i = 0; i < list.size(); ++i) { if (list[i]->GetCommandPath() == c->GetCommandPath()) { list.erase(list.begin() + i); return; } }
}
inline G4UIcommand* G4UIcommandTree::FindPath(const G4String& path) const {
  for (G4UIcommand* c : commands_) { if (c->GetCommandPath() == path && path[0] == '/') { return c; } }
  return nullptr;
}
inline G4bool G4UIcommandTree::HasDirectory(const G4String& d) const {
  for (const auto* list : {&commands_, &directories_}) { for (const G4UIcommand* c : *list) { if (c->GetCommandPath().rfind(d, 0) == 0) { return true; } } }
  return false;
}
inline void G4UIcommandTree::List(const G4String& d) const {
  G4cout << "Command directory path : " << d << G4endl;
  for (const G4UIcommand* c : directories_) { if (c->GetCommandPath() == d) { c->List(); } }
  for (const auto* list : {&directories_, &commands_}) {
    for (const G4UIcommand* c : *list) { if (c->GetCommandPath() != d && c->GetCommandPath().rfind(d, 0) == 0) { G4cout << "   " << c->GetCommandPath() << " * " << c->GetTitle() << G4endl; } }
  }
}
