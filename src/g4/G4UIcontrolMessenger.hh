// The /control/ commands of Geant4 11.1.1 (G4UIcontrolMessenger): aliases, loops, conditions, arithmetic (docs/RISK.md V1137).
//
// They are commands like a program's own, with their parameters checked by the same rules, and they are in the tree before any of the program's.
// G4UImanager.hh defines SetNewValue behind the manager.
//
// KEPT FROM 11.1.1: a macro that fails under /control/if, strif, ifBatch, ifInteractive, doif, strdoif, doifBatch and doifInteractive does not stop the macro that called it.
// REFUSED: /control/createHTML.
#pragma once
#include <vector>
#include "g4/G4UIcmdWithABool.hh"
#include "g4/G4UIcmdWithAString.hh"
#include "g4/G4UIcmdWithAnInteger.hh"
#include "g4/G4UIcmdWithoutParameter.hh"
#include "g4/G4UIcommand.hh"

class G4UIcontrolMessenger : public G4UImessenger {
 public:
  G4UIcontrolMessenger() {
    auto* const dir = new G4UIdirectory("/control/");
    dir->SetGuidance("UI control commands.");
    G4UIcommandTree::Own().Claim(dir);
    macro_path = Text("macroPath", "Set macro search path with colon-separated list.", "path");
    execute = Text("execute", "Execute a macro file.", "fileName");
    loop = By("loop", "Execute a macro file more than once.");
    Add(loop, "macroFile", 's');
    Add(loop, "counterName", 's');
    Add(loop, "initialValue", 'd');
    Add(loop, "finalValue", 'd');
    Add(loop, "stepSize", 'd', true)->SetDefaultValue(1.0);
    foreach = By("foreach", "Execute a macro file more than once, for each of the values.");
    Add(foreach, "macroFile", 's');
    Add(foreach, "counterName", 's');
    Add(foreach, "valueList", 's');
    suppress = Whole("suppressAbortion", "Suppress the abortion of the program by G4Exception: 0 no, 1 within an event, 2 always.", "level", "level >= 0 && level <= 2", 0);
    verbose = Whole("verbose", "Show the commands: 0 none, 1 the commands, 2 comments of a macro as well.", "switch", "switch >= 0 && switch <=2", 2);
    digits = new G4UIcmdWithABool("/control/useDoublePrecision", this);
    digits->SetGuidance("Write the current values with all their digits.");
    digits->SetParameterName("useDoublePrecision", true);
    digits->SetDefaultValue(true);
    G4UIcommandTree::Own().Claim(digits);
    history = Text("saveHistory", "Store command history to a file.", "fileName", "G4History.macro");
    no_history = Bare("stopSavingHistory", "Stop saving history file.");
    alias = By("alias", "Set an alias. It is used as {name}; a value with blanks stands in double quotes.");
    Add(alias, "aliasName", 's');
    Add(alias, "aliasValue", 's');
    unalias = Text("unalias", "Remove an alias.", "aliasName");
    list_alias = Bare("listAlias", "List aliases.");
    get_env = Text("getEnv", "Get a shell environment variable and define it as an alias.", nullptr);
    get_val = By("getVal", "Get the current value of the UI command and define it as an alias.");
    Add(get_val, "alias_name", 's');
    Add(get_val, "UI_command", 's');
    Add(get_val, "iIdx", 'i', true)->SetDefaultValue(0);
    echo = Text("echo", "Display the parameter string.", nullptr);
    shell = Text("shell", "Execute a shell command.", nullptr);
    manual = Text("manual", "Display all of sub-directories and commands.", "dirPath", "/");
    html = Text("createHTML", "Not available here.", "dirPath", "/");
    kept = Whole("maximumStoredHistory", "Set maximum number of stored UI commands.", "max", "", 20);
    if_ = Compare("if", "Execute a macro file if the expression is true.", 'd', "> >= < <= == !=", "macroFile");
    doif = Compare("doif", "Execute a UI command if the expression is true.", 'd', "> >= < <= == !=", "UI_command");
    strif = Compare("strif", "Execute a macro file if the expression is true.", 's', "== !=", "macroFile");
    strdoif = Compare("strdoif", "Execute a UI command if the expression is true.", 's', "== !=", "UI_command");
    add = Two("add", "Define a new alias as the sum of two values.", 'd');
    subtract = Two("subtract", "Define a new alias as the subtraction of two values.", 'd');
    multiply = Two("multiply", "Define a new alias as the multiplication of two values.", 'd');
    divide = Two("divide", "Define a new alias as the division of two values.", 'd');
    remainder = Two("remainder", "Define a new alias as the remainder of two values.", 'i');
    // 11.1.1 gives the remainder's range to the divisor of /control/divide, whose own it replaces. It says the same, and a remainder by 0 is not caught there: the
    // program dies of the division. Here it is out of range.
    divide->GetParameter(2)->SetParameterRange("value2 != 0");
    remainder->GetParameter(2)->SetParameterRange("value2 != 0");
    if_batch = Text("ifBatch", "Execute a macro file if program is running in batch mode.", "macroFile");
    if_interactive = Text("ifInteractive", "Execute a macro file if program is running in interactive mode.", "macroFile");
    doif_batch = Text("doifBatch", "Execute a UI command if program is running in batch mode.", "UIcommand");
    doif_interactive = Text("doifInteractive", "Execute a UI command if program is running in interactive mode.", "UIcommand");
  }
  void SetNewValue(G4UIcommand* c, G4String v) override;
  G4String GetCurrentValue(G4UIcommand* c) override;

 private:
  template <typename T>
  T* Claimed(T* c, const char* guidance) {
    c->SetGuidance(guidance);
    G4UIcommandTree::Own().Claim(c);
    return c;
  }
  static G4String Path(const char* name) { return G4String("/control/") + name; }
  G4UIcommand* By(const char* name, const char* guidance) { return Claimed(new G4UIcommand(Path(name), this), guidance); }
  G4UIcommand* Bare(const char* name, const char* guidance) { return Claimed(new G4UIcmdWithoutParameter(Path(name).c_str(), this), guidance); }
  static G4UIparameter* Add(G4UIcommand* c, const char* name, char type, G4bool omittable = false) {
    auto* const p = new G4UIparameter(name, type, omittable);
    c->SetParameter(p);
    return p;
  }
  G4UIcommand* Text(const char* name, const char* guidance, const char* parameter, const char* standard = nullptr) {
    auto* const c = Claimed(new G4UIcmdWithAString(Path(name).c_str(), this), guidance);
    if (parameter != nullptr) { c->SetParameterName(parameter, standard != nullptr); }
    if (standard != nullptr) { c->SetDefaultValue(standard); }
    return c;
  }
  G4UIcommand* Whole(const char* name, const char* guidance, const char* parameter, const char* range, G4int standard) {
    auto* const c = Claimed(new G4UIcmdWithAnInteger(Path(name).c_str(), this), guidance);
    c->SetParameterName(parameter, true);
    if (range[0] != 0) { c->SetRange(range); }
    c->SetDefaultValue(standard);
    return c;
  }
  G4UIcommand* Compare(const char* name, const char* guidance, char type, const char* signs, const char* what) {
    G4UIcommand* const c = By(name, guidance);
    Add(c, "left", type);
    Add(c, "comp", 's')->SetParameterCandidates(signs);
    Add(c, "right", type);
    Add(c, what, 's');
    return c;
  }
  G4UIcommand* Two(const char* name, const char* guidance, char type) {
    G4UIcommand* const c = By(name, guidance);
    Add(c, "new_alias", 's');
    Add(c, "value1", type);
    Add(c, "value2", type);
    return c;
  }

  G4UIcommand *macro_path, *execute, *loop, *foreach, *suppress, *verbose, *history, *no_history, *alias, *unalias, *list_alias, *get_env, *get_val, *echo, *shell, *manual,
      *html, *kept, *if_, *doif, *strif, *strdoif, *add, *subtract, *multiply, *divide, *remainder, *if_batch, *if_interactive, *doif_batch, *doif_interactive;
  G4UIcmdWithABool* digits;
};
