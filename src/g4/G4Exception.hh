// G4Exception, with which a program says that something is wrong, in the words and with the end of Geant4's G4ExceptionHandler: the two fatal severities abort() the
// program, and so do RunMustBeAborted and EventMustBeAborted during a run - Geant4 leaves out the rest of the run or the event there, which cannot be done here, for the
// events of a run are on the card together. Outside a run these two do nothing, as in Geant4. JustWarning goes on.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include "g4/G4StateManager.hh"
#include "g4/G4Types.hh"
#include "g4/G4ios.hh"

using G4ExceptionDescription = std::ostringstream;

enum G4ExceptionSeverity {
  FatalException,
  FatalErrorInArgument,
  RunMustBeAborted,
  EventMustBeAborted,
  JustWarning,
  IgnoreTheIssue
};

/// The last one made is asked, as in Geant4. Notify gives back whether the program ends.
class G4VExceptionHandler {
 public:
  G4VExceptionHandler() { G4StateManager::GetStateManager()->SetExceptionHandler(this); }
  virtual ~G4VExceptionHandler() {
    if (G4StateManager::GetStateManager()->GetExceptionHandler() == this) { G4StateManager::GetStateManager()->SetExceptionHandler(nullptr); }
  }
  G4VExceptionHandler(const G4VExceptionHandler&) = delete;
  G4VExceptionHandler& operator=(const G4VExceptionHandler&) = delete;
  virtual G4bool Notify(const char* origin, const char* code, G4ExceptionSeverity severity, const char* description) = 0;
};

/// What is done without a handler of the program's own, and what one that derives from this class can call.
class G4ExceptionHandler : public G4VExceptionHandler {
 public:
  G4bool Notify(const char* origin, const char* code, G4ExceptionSeverity severity, const char* description) override { return Say(origin, code, severity, description); }
  static G4bool Say(const char* origin, const char* code, G4ExceptionSeverity severity, const char* description) {
    const G4ApplicationState now = G4StateManager::GetStateManager()->GetCurrentState();
    const G4bool in_event = now == G4State_EventProc, in_run = in_event || now == G4State_GeomClosed;
    if ((severity == RunMustBeAborted && !in_run) || (severity == EventMustBeAborted && !in_event)) { return false; }
    const G4bool ends = severity <= EventMustBeAborted;
    const char* const w = ends ? "EEEE" : "WWWW";
    std::ostream& os = ends ? G4cerr : G4cout;
    os << "\n-------- " << w << " ------- G4Exception-START -------- " << w << " -------\n"
       << "*** G4Exception : " << code << "\n      issued by : " << origin << "\n" << description << "\n";
    switch (severity) {
      case FatalException: os << "*** Fatal Exception *** the program ends ***\n"; break;
      case FatalErrorInArgument: os << "*** Fatal Error In Argument *** the program ends ***\n"; break;
      case RunMustBeAborted: os << "*** Run Must Be Aborted *** the program ends: a run cannot be left half way here ***\n"; break;
      case EventMustBeAborted: os << "*** Event Must Be Aborted *** the program ends: no event can be left out here ***\n"; break;
      default: os << "*** This is just a warning message. ***"; break;
    }
    os << "\n-------- " << w << " -------- G4Exception-END --------- " << w << " -------\n" << G4endl;
    return ends;
  }
};

inline void G4Exception(const char* origin, const char* code, G4ExceptionSeverity severity, const char* description) {
  auto* const states = G4StateManager::GetStateManager();
  G4VExceptionHandler* const users = states->GetExceptionHandler();
  if (!(users != nullptr ? users->Notify(origin, code, severity, description) : G4ExceptionHandler::Say(origin, code, severity, description))) { return; }
  if (states->SetNewState(G4State_Abort)) {
    G4cerr << "\n*** G4Exception: Aborting execution ***" << G4endl;
    std::fflush(nullptr);  // abort() writes out nothing that waits in a buffer
    std::abort();
  }
  G4cerr << "\n*** G4Exception: Abortion suppressed ***\n*** No guarantee for further execution ***" << G4endl;
}
inline void G4Exception(const char* origin, const char* code, G4ExceptionSeverity severity, const G4ExceptionDescription& description) {
  G4Exception(origin, code, severity, description.str().c_str());
}
inline void G4Exception(const char* origin, const char* code, G4ExceptionSeverity severity, const G4ExceptionDescription& description, const char* comments) {
  G4Exception(origin, code, severity, (description.str() + comments + "\n").c_str());
}
