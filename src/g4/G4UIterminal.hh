// G4UIterminal: commands from the terminal, until `exit`. The viewer's window is G4UIExecutive's.
#pragma once
#include <iostream>
#include <sstream>
#include <string>

#include "g4/G4StateManager.hh"
#include "g4/G4UImanager.hh"
#include "g4/G4UIsession.hh"
#include "g4/G4ios.hh"

/// What a program names to choose the look of its prompt. Here all are the same line.
class G4VUIshell {
 public:
  explicit G4VUIshell(const G4String& prompt = "> ") : prompt_(prompt) {}
  virtual ~G4VUIshell() = default;
  void SetPrompt(const G4String& prompt) { prompt_ = prompt; }
  /// As there: %s is the state, %/ the directory of commands, which is always the first here.
  G4String Prompt() const {
    std::string out;
    for (std::size_t i = 0; i < prompt_.size(); ++i) {
      const char next = i + 1 < prompt_.size() ? prompt_[i + 1] : 0;
      if (prompt_[i] == '%' && (next == 's' || next == '/')) {
        auto* const state = G4StateManager::GetStateManager();
        out += next == 's' ? std::string(state->GetStateString(state->GetCurrentState())) : std::string("/");
        ++i;
      } else {
        out += prompt_[i];
      }
    }
    return out;
  }

 private:
  G4String prompt_;
};

class G4UIterminal : public G4UIsession {
 public:
  /// Deletes the shell at its end, as Geant4 does.
  explicit G4UIterminal(G4VUIshell* shell = nullptr, G4bool = true) : shell_(shell != nullptr ? shell : new G4VUIshell("%s> ")) {}
  ~G4UIterminal() override { delete shell_; }
  void SetPrompt(const G4String& prompt) { shell_->SetPrompt(prompt); }

  G4UIsession* SessionStart() override {
    auto* const ui = G4UImanager::GetUIpointer();
    std::string line;
    while (true) {
      std::cout << shell_->Prompt() << std::flush;
      if (!ReadLine(line)) { break; }
      const std::size_t from = line.find_first_not_of(" \t\r"), to = line.find_last_not_of(" \t\r");
      if (from == std::string::npos) { continue; }
      line = line.substr(from, to - from + 1);
      const std::string first = line.substr(0, line.find(' '));
      if (line[0] == '#') { G4cout << line << G4endl; continue; }
      if (line == "exit") { break; }
      if (line == "cont" || line == "continue") { continue; }
      if (first == "ls" || first == "lc" || first == "cd" || first == "pwd" || first == "cwd" || first == "help" || first == "hist" || first == "history" || line[0] == '!' || line[0] == '?') {
        G4cout << "\"" << first << "\" is not in this terminal: commands are written with their whole path. /control/manual lists them." << G4endl;
        continue;
      }
      if (line.size() < 2) { continue; }
      lastRC = ui->ApplyCommand(line);
      SayWhy(line);
    }
    return nullptr;
  }

 private:
  /// A line that ends with _ goes on in the next one. The end of the input is an exit, as in Geant4, but there it also drops a last line without a newline.
  static bool ReadLine(std::string& line) {
    std::string next;
    line.clear();
    do {
      if (!line.empty()) { line.pop_back(); }
      if (!std::getline(std::cin, next)) { return false; }
      if (!next.empty() && next.back() == '\r') { next.pop_back(); }
      line += next;
    } while (!line.empty() && line.back() == '_');
    return true;
  }
  /// G4UIterminal::ExecuteCommand's words. A value out of range has none there either: the parameter has said it.
  void SayWhy(const std::string& line) const {
    const G4int index = lastRC % 100, status = lastRC - index;
    if (status == 0 || status == fParameterOutOfRange) { return; }
    if (status == fCommandNotFound) {
      G4cerr << "command <" << G4UImanager::GetUIpointer()->SolveAlias(line) << "> not found" << G4endl;
    } else if (status == fIllegalApplicationState) {
      G4cerr << "illegal application state -- command refused" << G4endl;
    } else if (status == fParameterOutOfCandidates) {
      G4cerr << "Parameter is out of candidate list (index " << index << ")" << G4endl;
    } else if (status == fParameterUnreadable) {
      G4cerr << "Parameter is wrong type and/or is not omittable (index " << index << ")" << G4endl;
    } else {
      G4cerr << "command refused (" << status << ")" << G4endl;
    }
  }

  G4VUIshell* shell_;
};
