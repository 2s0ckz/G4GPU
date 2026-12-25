// A program's own G4Run, compiled against Geant4 11.1.1 (ref/run/g4_run.cc) and here (tests/test_run.cu). It prints who is called when, and what the run knows then.
// Nothing here depends on what a particle does.
namespace runs {
inline void (*out)(const char*) = nullptr;
template <typename... T>
void say(const char* f, T... a) { char b[400]; std::snprintf(b, sizeof b, f, a...); out(b); }

inline const char* where() {
  auto* const m = G4RunManager::GetRunManager();
  static char b[120];
  const G4Event* const e = m->GetCurrentEvent();
  const G4Event* const n = G4EventManager::GetEventManager()->GetConstCurrentEvent();
  std::snprintf(b, sizeof b, "run %d %d, event %d %d", m->GetCurrentRun() ? m->GetCurrentRun()->GetRunID() : -1, m->GetNonConstCurrentRun() == m->GetCurrentRun(), e ? e->GetEventID() : -1,
                n ? n->GetEventID() : -1);
  return b;
}

/// @p counts: does RecordEvent call that of the base class
class Run : public G4Run {
 public:
  explicit Run(bool counts) : counts_(counts) { say("Run()"); }
  ~Run() override { say("~Run() of %d, sum %g; a manager %d", runID, sum, G4RunManager::GetRunManager() != nullptr); }
  void RecordEvent(const G4Event* e) override {
    say("RecordEvent %d, %d before it; state %d; %s", e->GetEventID(), GetNumberOfEvent(), int(G4StateManager::GetStateManager()->GetCurrentState()), where());
    sum += e->GetEventID() + 0.5;
    if (counts_) { G4Run::RecordEvent(e); }
  }
  void Merge(const G4Run* r) override {
    say("Merge");
    sum += static_cast<const Run*>(r)->sum;
    G4Run::Merge(r);
  }
  double sum = 0, added = 0;

 private:
  bool counts_;
};

enum Kind { kOwn, kSilent, kNull };
class Action : public G4UserRunAction {
 public:
  explicit Action(Kind k) : kind_(k) {}
  ~Action() override { say("~Action()"); }
  G4Run* GenerateRun() override {
    say("GenerateRun; state %d; %s; master %d %d", int(G4StateManager::GetStateManager()->GetCurrentState()), where(), isMaster, IsMaster());
    return kind_ == kNull ? nullptr : new Run(kind_ == kOwn);
  }
  void BeginOfRunAction(const G4Run* r) override { tell("Begin", r); }
  void EndOfRunAction(const G4Run* r) override {
    tell("End", r);
    if (const auto* own = dynamic_cast<const Run*>(r)) { say("sum %g added %g", own->sum, own->added); }
  }

 private:
  void tell(const char* what, const G4Run* r) {
    say("%sOfRunAction: id %d, %d of %d events, %d kept; the manager's %d; state %d; %s", what, r->GetRunID(), r->GetNumberOfEvent(), r->GetNumberOfEventToBeProcessed(), int(r->GetEventVector()->size()),
        G4RunManager::GetRunManager()->GetCurrentRun() == r, int(G4StateManager::GetStateManager()->GetCurrentState()), where());
  }
  Kind kind_;
};

/// The way of most examples: the event action adds to the program's run.
class Events : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event* e) override { say("BeginOfEventAction %d; %s", e->GetEventID(), where()); }
  void EndOfEventAction(const G4Event* e) override {
    G4Run* const r = G4RunManager::GetRunManager()->GetNonConstCurrentRun();
    say("EndOfEventAction %d, %d recorded; %s", e->GetEventID(), r->GetNumberOfEvent(), where());
    if (auto* own = dynamic_cast<Run*>(r)) { own->added += 2 * e->GetEventID(); }
  }
};

/// All events are generated before the first is tracked here, and one after the other in Geant4: so it counts and does not print.
class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() : gun_(1) { gun_.SetParticleEnergy(1 * keV); gun_.SetParticlePosition({}); gun_.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("gamma")); }
  void GeneratePrimaries(G4Event* e) override {
    ++calls;
    no_event += G4RunManager::GetRunManager()->GetCurrentEvent() == nullptr && G4EventManager::GetEventManager()->GetConstCurrentEvent() == nullptr;
    of_run += G4RunManager::GetRunManager()->GetCurrentRun()->GetRunID();
    gun_.GeneratePrimaryVertex(e);
  }
  int calls = 0, no_event = 0, of_run = 0;

 private:
  G4ParticleGun gun_;
};

inline void beam(G4RunManager& m, Gun* g, int n) {
  say("BeamOn(%d)", n);
  m.BeamOn(n);
  say("after it: %s; state %d; generator %d calls, %d without an event, ids %d", where(), int(G4StateManager::GetStateManager()->GetCurrentState()), g->calls, g->no_event, g->of_run);
}

/// @p with_events: is there an event action; without one the engine is not asked for single events, unless the run wants them
inline void program(G4RunManager& m, int which) {
  say("type %d, progress %d", int(m.GetRunManagerType()), m.GetPrintProgress());
  m.SetNumberOfThreads(4);
  say("threads %d", m.GetNumberOfThreads());
  m.AbortRun();
  say("%s", where());
  auto* const g = new Gun;
  m.SetUserAction(g);
  auto* const a = which == 4 ? nullptr : new Action(which == 1 ? kSilent : which == 2 || which == 5 ? kNull : kOwn);
  if (a != nullptr) { m.SetUserAction(a); }
  if (which != 3 && which != 5) { m.SetUserAction(new Events); }
  beam(m, g, 4);
  if (const auto* own = dynamic_cast<const Run*>(m.GetCurrentRun())) { say("the run is still there: sum %g", own->sum); }
  beam(m, g, 0);
  beam(m, g, 2);
  if (a != nullptr) { a->SetMaster(false); }
  m.SetRunIDCounter(40);
  beam(m, g, 1);
  if (which == 0) {
    Run x(true);
    auto* const y = new Run(true);  // not deleted: in 11.1.1 the two would delete the event twice
    x.SetRunID(7);
    G4Event e(3);
    x.RecordEvent(&e);
    y->RecordEvent(&e);
    y->RecordEvent(&e);
    y->StoreEvent(new G4Event(9));
    x.Merge(y);
    say("merged: %d events, sum %g, %d kept, the first is %d", x.GetNumberOfEvent(), x.sum, int(x.GetEventVector()->size()), x.GetEventVector()->at(0)->GetEventID());
  }
  say("the manager goes");
}
}  // namespace runs
