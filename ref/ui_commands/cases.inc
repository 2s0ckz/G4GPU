// A program's own commands, as a user writes them, and lines for them, good and bad. Compiled twice: by Geant4 11.1.1 (g4_commands.cc, whose output is g4_commands.txt) and
// by the port (tests/test_ui_commands.cu), and the two have to give the same text (docs/RISK.md V1137).
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace ui_cases {
using Lines = std::vector<std::string>;

template <typename... A>
void put(Lines& out, const char* f, A... a) {
  char s[2000];
  std::snprintf(s, sizeof s, f, a...);
  out.push_back(s);
}

/// One command of every kind, with every way to leave a parameter out.
class Messenger : public G4UImessenger {
 public:
  explicit Messenger(Lines& out) : out_(out) {
    dir_ = new G4UIdirectory("/det/");
    dir_->SetGuidance("The detector.");
    update_ = new G4UIcmdWithoutParameter("/det/update", this);
    update_->AvailableForStates(G4State_Idle);
    name_ = new G4UIcmdWithAString("/det/name", this);
    name_->SetParameterName("choice", false);
    mat_ = new G4UIcmdWithAString("/det/material", this);
    mat_->SetGuidance("Material of the box.");
    mat_->SetParameterName("mat", true);
    mat_->SetCandidates("Water Lead Air");
    mat_->SetDefaultValue("Lead");
    mat_->AvailableForStates(G4State_PreInit, G4State_Idle);
    flag_ = new G4UIcmdWithABool("/det/flag", this);
    flag_->SetParameterName("flag", true);
    flag_->SetDefaultValue(true);
    n_ = new G4UIcmdWithAnInteger("/det/layers", this);
    n_->SetParameterName("n", true, true);
    n_->SetRange("n>=1 && n<=500");
    bare_ = new G4UIcmdWithAnInteger("/det/bare", this);
    x_ = new G4UIcmdWithADouble("/det/factor", this);
    x_->SetParameterName("f", true);
    x_->SetDefaultValue(0.1);
    x_->SetRange("f>0. && f<1 || f==7");
    big_ = new G4UIcmdWithALongInt("/det/events", this);
    big_->SetParameterName("n", false);
    big_->SetRange("n>0");
    size_ = new G4UIcmdWithADoubleAndUnit("/det/size", this);
    size_->SetParameterName("Size", false);
    size_->SetRange("Size>0.");
    size_->SetUnitCategory("Length");
    thick_ = new G4UIcmdWithADoubleAndUnit("/det/thick", this);
    thick_->SetParameterName("Thick", true, true);
    thick_->SetRange("Thick>0. && Thick<=3");
    thick_->SetDefaultUnit("cm");
    dir3_ = new G4UIcmdWith3Vector("/det/axis", this);
    dir3_->SetParameterName("x", "y", "z", true, true);
    dir3_->SetRange("x != 0 || y != 0 || z != 0");
    pos_ = new G4UIcmdWith3VectorAndUnit("/det/position", this);
    pos_->SetParameterName("X", "Y", "Z", true);
    pos_->SetDefaultValue(G4ThreeVector(1, 2.5, -3));
    pos_->SetDefaultUnit("mm");
    // A command of several parameters, put together by hand.
    layer_ = new G4UIcommand("/det/layer", this);
    auto* i = new G4UIparameter("i", 'i', false);
    i->SetParameterRange("i>0");
    layer_->SetParameter(i);
    layer_->SetParameter(new G4UIparameter("material", 's', false));
    auto* t = new G4UIparameter("t", 'd', true);
    t->SetDefaultValue(0.5);
    t->SetParameterRange("t >= 0.25");
    layer_->SetParameter(t);
    auto* u = new G4UIparameter("unit", 's', true);
    u->SetDefaultUnit("um");
    layer_->SetParameter(u);
    gamma_ = new G4UIcommand("/det/window", this);
    for (const char* p : {"lo", "hi"}) { gamma_->SetParameter(new G4UIparameter(p, 'd', false)); }
    gamma_->SetParameter(new G4UIparameter("steps", 'i', false));
    gamma_->SetRange("lo < hi && steps > 0 && hi >= steps");
    fails_ = new G4UIcmdWithAnInteger("/det/fails", this);
    fails_->SetParameterName("code", false);
    odd_ = new G4UIcommand("/det/odd", this);
    odd_->SetParameter(new G4UIparameter("a", 'd', false));
    odd_->SetRange("a + 1 > 0");
    long_ = new G4UIcommand("/det/long", this);
    auto* l = new G4UIparameter("l", 'l', false);
    l->SetParameterRange("l > 0");
    long_->SetParameter(l);
  }
  ~Messenger() override {
    for (G4UIcommand* c : {static_cast<G4UIcommand*>(update_), static_cast<G4UIcommand*>(name_), static_cast<G4UIcommand*>(mat_), static_cast<G4UIcommand*>(flag_),
                           static_cast<G4UIcommand*>(n_), static_cast<G4UIcommand*>(bare_), static_cast<G4UIcommand*>(x_), static_cast<G4UIcommand*>(big_),
                           static_cast<G4UIcommand*>(size_), static_cast<G4UIcommand*>(thick_), static_cast<G4UIcommand*>(dir3_), static_cast<G4UIcommand*>(pos_), layer_,
                           gamma_, static_cast<G4UIcommand*>(fails_), odd_, long_, static_cast<G4UIcommand*>(dir_)}) { delete c; }
  }
  void SetNewValue(G4UIcommand* c, G4String v) override {
    std::ostringstream o;
    o.precision(17);
    o << "  <" << v << ">";
    if (c == flag_) { o << " " << flag_->GetNewBoolValue(v); }
    if (c == n_) { o << " " << (layers_ = n_->GetNewIntValue(v)); }
    if (c == x_) { o << " " << x_->GetNewDoubleValue(v); }
    if (c == big_) { o << " " << big_->GetNewLongIntValue(v); }
    if (c == size_) { o << " " << size_->GetNewDoubleValue(v) << " " << size_->GetNewDoubleRawValue(v) << " " << size_->GetNewUnitValue(v); }
    if (c == thick_) { o << " " << (wall_ = thick_->GetNewDoubleValue(v)); }
    if (c == dir3_) { axis_ = dir3_->GetNew3VectorValue(v); o << " " << axis_; }
    if (c == pos_) { o << " " << pos_->GetNew3VectorValue(v) << " " << pos_->GetNew3VectorRawValue(v); }
    if (c == layer_) {
      G4int i = 0;
      G4double t = 0;
      G4String m, u;
      std::istringstream is(v);
      is >> i >> m >> t >> u;
      o << " " << i << " " << m << " " << (u.empty() ? -1. : t * G4UIcommand::ValueOf(u));  // no unit read: the name was of two words
    }
    if (c == fails_ && fails_->GetNewIntValue(v) != 0) {
      G4ExceptionDescription e;
      e << "It did not work.";
      fails_->CommandFailed(fails_->GetNewIntValue(v), e);
    }
    out_.push_back(o.str());
  }
  G4String GetCurrentValue(G4UIcommand* c) override {
    if (c == n_) { return n_->ConvertToString(layers_); }
    if (c == thick_) { return thick_->ConvertToString(wall_, "cm"); }
    if (c == dir3_) { return dir3_->ConvertToString(axis_); }
    return "";
  }
  G4UIcmdWithADoubleAndUnit *size_, *thick_;
  G4UIcmdWith3VectorAndUnit* pos_;

 private:
  Lines& out_;
  G4int layers_ = 12;
  G4double wall_ = 25.;
  G4ThreeVector axis_{0, 0, 1};
  G4UIdirectory* dir_;
  G4UIcmdWithoutParameter* update_;
  G4UIcmdWithAString *name_, *mat_;
  G4UIcmdWithABool* flag_;
  G4UIcmdWithAnInteger *n_, *bare_, *fails_;
  G4UIcmdWithADouble* x_;
  G4UIcmdWithALongInt* big_;
  G4UIcmdWith3Vector* dir3_;
  G4UIcommand *layer_, *gamma_, *odd_, *long_;
};

/// The same by G4GenericMessenger, as example B5 has it.
class Generic {
 public:
  Generic() {
    m_ = new G4GenericMessenger(this, "/gen/", "Generic");
    m_->DeclareProperty("count", count, "How many").SetParameterName("count", true).SetRange("count>=0 && count<10").SetDefaultValue("3");
    m_->DeclareProperty("on", on);
    m_->DeclareProperty("label", label).SetCandidates("one two");
    m_->DeclareProperty("free", label);
    m_->DeclareProperty("axis", axis);
    m_->DeclarePropertyWithUnit("energy", "GeV", energy, "Energy").SetRange("value>0.");
    m_->DeclarePropertyWithUnit("shift", "cm", shift);
    m_->DeclareProperty("angle", angle).SetUnit("deg");
    m_->DeclareProperty("time", time).SetUnitCategory("Time");
    m_->DeclareMethod("two", &Generic::Two).SetStates(G4State_Idle);
    m_->DeclareMethod("go", &Generic::Go);
    m_->DeclareMethod("bool", &Generic::Bool);
    m_->DeclareMethodWithUnit("arm", "deg", &Generic::Arm).SetParameterName("a", false).SetRange("a>=0. && a<180.");
  }
  ~Generic() { delete m_; }
  void Two(G4int i, G4double d) { count = i; energy = d; }
  void Go() { ++count; }
  void Bool(G4bool b) { on = b; }
  void Arm(G4double a) { angle = a; }
  std::string text() const {
    std::ostringstream o;
    o.precision(17);
    o << "  " << count << " " << on << " <" << label << "> " << axis << " " << energy << " " << shift << " " << angle << " " << time;
    return o.str();
  }
  G4int count = 5;
  G4bool on = false;
  G4String label = "none";
  G4ThreeVector axis{1, 2, 3}, shift;
  G4double energy = 1, angle = 0, time = 0;

 private:
  G4GenericMessenger* m_;
};

inline void apply(Lines& out, const char* line) {
  const G4int rc = G4UImanager::GetUIpointer()->ApplyCommand(line);
  put(out, "%d %s", static_cast<int>(rc), line);
}

/// The /control/ commands, with macros that this writes into the folder it runs in.
inline void control(Lines& out) {
  const auto file = [](const char* name, const char* text) {
    std::FILE* f = std::fopen(name, "w");
    std::fputs(text, f);
    std::fclose(f);
  };
  file("ui_a.mac", "/det/name {x}\n/det/layers 5\n");
  file("ui_two.mac", "# {no}\n/det/name {i}-{x} # {no}\n");
  file("ui_bad.mac", "/det/layers 0\n/det/name after\n");
  file("ui_nest.mac", "/control/execute ui_bad.mac\n/det/name after\n");
  file("ui_if_bad.mac", "/control/if 1 < 2 ui_bad.mac\n/det/name after\n/control/doif 1 < 2 /det/layers 0\n/det/name after\n");
  file("ui_loops.mac", "/control/loop ui_two.mac i 1 2\n");
  file("ui_no_file.mac", "/control/execute ui_not_there.mac\n/det/name after\n");
  file("ui_no_alias.mac", "/det/name {nobody}\n/det/name after\n");
  file("ui_exit.mac", "/det/name before\nexit\n/det/name after\n");
  file("ui_long.mac", "/det/window 1 \\\n 2 _\n 1\n\t/det/name\ttab\n/det/name \"a # b\" # c\n");
  std::system("mkdir ui_folder");
  file("ui_folder/ui_there.mac", "/det/name there\n");
  Messenger m(out);
  G4UImanager* const ui = G4UImanager::GetUIpointer();
  for (const char* line : {
           "/control/alias x 3", "/det/name {x}", "/det/layers {x}", "/control/alias x \"two words\"", "/det/name {x}", "/control/alias x two words", "/det/name {x}", "/control/alias x",
           "/control/alias", "/control/alias \"x y\" 1", "/det/name {nobody}", "/det/name {x", "/det/name x}", "/det/name }{x}", "/det/name {}", "/det/name a # {nobody}",
           "/control/alias n x", "/control/alias x7 seven", "/control/alias k 7", "/det/name {x{k}}", "/det/name {{n}}", "/det/{n}", "/control/alias c /det/layers", "{c} 4", "/control/alias e \"\"",
           "/det/name {e}", "/det/name <{e}>", "/control/unalias x", "/det/name {x}", "/control/unalias x", "/control/unalias  k ", "/det/name {k}", "/control/listAlias",
           "/control/alias x 1", "/control/execute ui_a.mac", "/control/execute ui_bad.mac", "/control/execute ui_nest.mac", "/control/execute ui_if_bad.mac", "/control/execute ui_not_there.mac",
           "/control/execute ui_no_file.mac", "/control/execute ui_no_alias.mac", "/control/execute ui_exit.mac", "/control/execute ui_long.mac", "/control/execute",
           "/control/loop ui_a.mac x 1 3", "/control/loop ui_a.mac x 0 1 .25", "/control/loop ui_a.mac x 3 1 -1", "/control/loop ui_a.mac x 3 1", "/control/loop ui_a.mac x 1 1.3 0.1",
           "/control/loop ui_a.mac x 1e7 1.0000003e7", "/control/loop ui_a.mac x 1", "/control/loop ui_a.mac x a 2", "/control/loop ui_bad.mac x 1 3", "/control/loop ui_not_there.mac x 1 3", "/det/name {x}",
           "/control/foreach ui_a.mac x 7 8 nine", "/control/foreach ui_a.mac x \"7 8\"", "/control/foreach ui_a.mac x \"7 8\" 9", "/control/foreach ui_a.mac x \"7 8", "/control/foreach ui_a.mac x", "/control/foreach ui_loops.mac x p q",
           "/control/if 1 < 2 ui_a.mac", "/control/if 2 < 1 ui_a.mac", "/control/if 2 >= 2.0 ui_a.mac", "/control/if 1 => 2 ui_a.mac", "/control/if 1 != 1 ui_a.mac", "/control/if a == b ui_a.mac", "/control/if 1 == 1",
           "/control/if {x} != 1 ui_a.mac", "/control/if 1 == 1 ui_bad.mac",
           "/control/strif a == a ui_a.mac", "/control/strif a == b ui_a.mac", "/control/strif a != b ui_a.mac", "/control/strif a < b ui_a.mac",
           "/control/doif 1 < 2 /det/name yes it is", "/control/doif 1 > 2 /det/name no", "/control/doif 1 < 2 \"/det/name yes\"", "/control/doif 1 <= 1 /det/layers 0", "/control/doif 1 < 2", "/control/strdoif a == a /det/name same",
           "/control/strdoif a != a /det/name other", "/control/strdoif a == a \"/det/name same same\"", "/control/doif 1 < 2 /det/name \"a b\"",
           "/control/ifBatch ui_a.mac", "/control/ifInteractive ui_a.mac", "/control/doifBatch /det/name batch run", "/control/doifInteractive /det/name window", "/control/doifBatch",
           "/control/add s 1 2.5", "/det/name {s}", "/control/subtract s {s} 10", "/det/name {s}", "/control/multiply s {s} 1e6", "/det/name {s}", "/control/divide s 1 3", "/det/name {s}", "/control/divide s 1 0", "/det/name {s}",
           "/control/remainder s 17 5", "/det/name {s}", "/control/remainder s 17.5 5", "/control/add s 1", "/control/add s a 1", "/control/add s 0.1234567 0", "/det/name {s}",
           "/det/thick 1.23456789 mm", "/control/getVal t /det/thick", "/det/name {t}", "/control/getVal t /det/thick 1", "/det/name {t}", "/control/getVal t /det/axis 2", "/det/name {t}", "/control/getVal t /det/axis", "/det/name {t}",
           "/control/getVal t /det/axis 1", "/det/name {t}", "/control/getVal none /det/name", "/det/name {none}", "/control/getVal none /no/such", "/control/getVal none",
           "/det/thick 2 mm", "/control/useDoublePrecision", "/det/thick", "/control/getVal t /det/thick", "/det/name {t}", "/control/divide s 1 3", "/det/name {s}", "/control/useDoublePrecision false", "/det/thick",
           "/control/getVal v /control/verbose", "/det/name {v}", "/control/verbose 1", "/control/getVal v /control/verbose", "/det/name {v}", "/control/verbose 3", "/control/verbose -1", "/control/verbose 0",
           "/control/suppressAbortion 3", "/control/suppressAbortion", "/control/echo a {s} b", "/control/echo {nobody}", "/control/echo", "/control/getEnv UI_CASES_NOBODY_HAS_IT",
           "/control/execute ui_there.mac", "/control/macroPath ui_nowhere::ui_folder", "/control/execute ui_there.mac", "/control/loop ui_there.mac x 1 1", "/control/macroPath", "/control/getVal p /control/macroPath", "/det/name {p}",
           "/control/nothing"}) {
    apply(out, line);
  }
  put(out, "%d %d", static_cast<int>(ui->GetCurrentIntValue("/det/layers")), static_cast<int>(ui->GetLastReturnCode()));
  put(out, "%g %s", ui->GetCurrentDoubleValue("/det/axis", 3), ui->GetCurrentStringValue("/det/thick", 2).c_str());
  put(out, "%s|%s", ui->SolveAlias("{s} is s").c_str(), ui->FindMacroPath("ui_there.mac").c_str());
  G4UIsession* const window = new G4UIsession;
  apply(out, "/control/doifBatch /det/name batch run");
  apply(out, "/control/doifInteractive /det/name window");
  delete window;
  for (const char* f : {"ui_a.mac", "ui_two.mac", "ui_bad.mac", "ui_nest.mac", "ui_if_bad.mac", "ui_loops.mac", "ui_no_file.mac", "ui_no_alias.mac", "ui_exit.mac", "ui_long.mac",
                        "ui_folder/ui_there.mac"}) {
    std::remove(f);
  }
  std::system("rmdir ui_folder");
}

inline Lines run() {
  Lines out;
  auto* state = G4StateManager::GetStateManager();
  {
    Messenger m(out);
    for (const char* line : {
             "/det/update", "/det/name", "/det/name Hall A", "/det/name \"Hall A\" x", "/det/name \"Hall", "/det/name one two # three", "/det/name one two#three", "/det/name a#b",
             "/det/name   spaced    words  ", "/det/name !",
             "/det/material Water", "/det/material", "/det/material !", "/det/material water", "/det/material Lead Air", "/det//material Air", "//det/material Air",
             "/det/flag", "/det/flag 0", "/det/flag true", "/det/flag Yes", "/det/flag f", "/det/flag on", "/det/flag 2",
             "/det/layers", "/det/layers 7", "/det/layers", "/det/layers 0", "/det/layers 501", "/det/layers 500", "/det/layers 5.", "/det/layers +8", "/det/layers -8",
             "/det/layers 5 6", "/det/layers 12345678901", "/det/layers x", "/det/bare", "/det/bare 3", "/det/bare 1e3",
             "/det/factor", "/det/factor .5", "/det/factor 1", "/det/factor 7", "/det/factor 7.0", "/det/factor 1e-3", "/det/factor 1.e-3", "/det/factor -.5", "/det/factor .",
             "/det/factor 1e", "/det/factor 1e+", "/det/factor 0x1", "/det/factor 1,5", "/det/factor nan", "/det/factor 1d-3", "/det/factor 0.3333333333333",
             "/det/events 2000000000", "/det/events 0", "/det/events", "/det/events 1e6",
             "/det/size 3 cm", "/det/size 3", "/det/size 3 kg", "/det/size 0 cm", "/det/size 3 centimeter", "/det/size 1.23456789 um", "/det/size -1 m", "/det/size cm 3",
             "/det/thick 3", "/det/thick 3 cm", "/det/thick 4 cm", "/det/thick 30 mm", "/det/thick 31 mm", "/det/thick 1 um", "/det/thick 1.23456789 mm", "/det/thick",
             "/det/thick 1 MeV", "/det/thick !", "/det/thick ! mm", "/det/thick 2 mm extra",
             "/det/axis 0 1 0", "/det/axis", "/det/axis 1", "/det/axis 0 0 0", "/det/axis ! 5 !", "/det/axis 1 2 x", "/det/axis 1e-3 -2.5 .5",
             "/det/position", "/det/position 1 2 3", "/det/position 1 2 3 cm", "/det/position 1 2", "/det/position 1 2 3 keV", "/det/position 0.1 0.2 0.3 meter", "/det/position 1 cm",
             "/det/layer 1 Lead", "/det/layer 1 Lead 2", "/det/layer 1 Lead 2 mm", "/det/layer 1 Lead .2 mm", "/det/layer 0 Lead", "/det/layer 1", "/det/layer 1 \"Lead glass\" 3 cm",
             "/det/layer 1 \"Lead glass 3 cm", "/det/layer 1 Lead 2 mm # why", "/det/layer 1 Lead 2 kg",
             "/det/window 1 2 1", "/det/window 2 1 1", "/det/window 1 2 3", "/det/window 1 2 0", "/det/window 1 2", "/det/window 1 a 2",
             "/det/fails 0", "/det/fails 7", "/det/fails 0", "/det/odd 1", "/det/long 5",
             "/det/nothing", "/det/", "/det", "det/flag 1", "/detflag 1"}) {
      apply(out, line);
    }
    for (const G4ApplicationState s : {G4State_Init, G4State_Idle, G4State_GeomClosed, G4State_EventProc, G4State_Idle}) {
      state->SetNewState(s);
      put(out, "state %s", state->GetStateString(s).c_str());
      apply(out, "/det/update");
      apply(out, "/det/material Air");
      apply(out, "/det/bare 1");
    }
    out.push_back(m.size_->ConvertToStringWithBestUnit(12.5) + "|" + m.size_->ConvertToStringWithDefaultUnit(12.5) + "|" + m.thick_->ConvertToStringWithDefaultUnit(12.5) + "|");
    out.push_back(m.pos_->ConvertToStringWithBestUnit(G4ThreeVector(1, 20, -300)) + "|" + m.pos_->ConvertToStringWithDefaultUnit(G4ThreeVector(1, 20, -300)) + "|");
    {
      Messenger second(out);  // its commands are not added, for the first ones have the names, and take those away when it goes
      apply(out, "/det/layers");
      apply(out, "/det/layers 77");
      apply(out, "/det/layers");
    }
    apply(out, "/det/layers 5");
  }
  apply(out, "/det/layers 5");
  {
    auto* first = new Messenger(out);
    auto* second = new Messenger(out);
    apply(out, "/det/layers 5");
    delete first;
    apply(out, "/det/layers 6");
    delete second;
  }
  {
    Generic g;
    for (const char* line : {"/gen/count 4", "/gen/count", "/gen/count 10", "/gen/count 1.5", "/gen/on true", "/gen/on 0", "/gen/on Y", "/gen/label one", "/gen/label three",
                             "/gen/free \"two words\"", "/gen/free two words", "/gen/axis 1 2 3.5", "/gen/axis 1 2", "/gen/energy 3", "/gen/energy 3 MeV", "/gen/energy -3 MeV",
                             "/gen/energy 1.23456789 keV", "/gen/energy", "/gen/shift 1 2 3", "/gen/shift 1 2 3 mm", "/gen/angle 90", "/gen/angle 1 rad", "/gen/time 3 us", "/gen/time 3",
                             "/gen/two 6 2.5", "/gen/two 6", "/gen/go", "/gen/go 5", "/gen/bool 1", "/gen/bool false", "/gen/bool true", "/gen/arm 30", "/gen/arm 180", "/gen/arm 3 rad",
                             "/gen/arm 4 rad", "/gen/arm x deg", "/gen/arm", "/gen/count x", "/gen/two x 1", "/gen/bool x"}) {
      apply(out, line);
      out.push_back(g.text());
    }
    state->SetNewState(G4State_GeomClosed);
    apply(out, "/gen/two 6 2.5");
    state->SetNewState(G4State_Idle);
  }
  {
    G4GlobalMagFieldMessenger field;
    for (const char* line : {"/globalField/verbose 1", "/globalField/verbose -1", "/globalField/verbose x", "/globalField/verbose", "/globalField/setValue 0 0 0 tesla", "/globalField/setValue 0 0 0 gauss",
                             "/globalField/setValue 0 0 tesla", "/globalField/setValue 0 0 0 cm", "/globalField/setValue 0 0 0", "/globalField/setValue", "/globalField/other 1"}) {
      apply(out, line);
      put(out, "level %s", std::to_string(field.GetVerboseLevel()).c_str());
    }
    field.SetFieldValue(G4ThreeVector());
    out.push_back(field.GetFieldValue() == G4ThreeVector() ? "no field" : "a field");
  }
  apply(out, "/globalField/verbose 1");
  for (const char* c : {"Length", "Surface", "Volume", "Angle", "Time", "Energy", "Momentum", "Volumic Mass", "Pressure", "Electric field", "Magnetic flux density", "Activity", "Dose"}) {
    out.push_back(G4UIcommand::UnitsList(c));
    std::string values;
    std::istringstream is(out.back());
    for (std::string u; is >> u;) { char s[40]; std::snprintf(s, sizeof s, " %.15g", G4UIcommand::ValueOf(u.c_str())); values += s; }
    out.push_back(values);
  }
  for (const char* c : {"Length", "Energy", "Dose", "Time"}) {
    for (const double v : {0., 1e-30, 3e-7, 0.02, 1., 999., 1234567., 1e30, -5.}) {
      std::ostringstream o;
      o << c << " " << v << " = " << G4BestUnit(v, c) << "|" << G4BestUnit(G4ThreeVector(v, -2 * v, 0), c) << "|";
      out.push_back(o.str());
    }
  }
  control(out);
  return out;
}
}  // namespace ui_cases
