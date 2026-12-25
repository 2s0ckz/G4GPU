// G4RunManager: owns the user initialisations, flattens the detector, and runs events.
//
// The call sequence a Geant4 user writes is preserved:
//
//     auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Default);
//     rm->SetUserInitialization(new DetectorConstruction);
//     rm->SetUserInitialization(new QBBC);
//     rm->SetUserInitialization(new ActionInitialization);
//     rm->Initialize();
//     rm->BeamOn(10000);
//
// What differs is where the work happens. Initialize() flattens the detector once and uploads
// it; BeamOn() runs the whole request on the device in batches.
//
// The per-event virtuals ARE called. Energy deposit is already accumulated per event on the
// device - the score buffer is one row per scorer and one column per event in the batch - so
// BeginOfEventAction, an aggregated step per scored volume, and EndOfEventAction cost a host
// virtual call per event and no device work at all. Read the note at the top of g4/G4Step.hh
// for what an aggregated step is and what it is not; the summary is that a stepping action
// which adds up what it is given gets exactly the right answer, and one that does anything
// else does not.
//
// The chain is only installed when a user action asks for it. Without an event or stepping
// action the run costs what it always did.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <vector>
#include "g4/G4EventManager.hh"
#include "g4/G4Flatten.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4StateManager.hh"
#include "g4/G4Step.hh"
#include "g4/G4ScoredMass.hh"
#include "g4/G4ScorerMaps.hh"
#include "g4/G4ScorerRoom.hh"
#include "g4/G4UserActions.hh"
#include "g4/G4VModularPhysicsList.hh"
#include "g4/Randomize.hh"  // the constructor seeds the host engine from seed_ too
#include "host/transport_run.cuh"

/// The step hook the Geant4-shaped API runs on, and how a project chooses its own.
///
/// A StepHook is a device functor called once per real step of every track. It is the only way
/// to see a real step here: G4UserSteppingAction and G4VPrimitiveScorer::Accept are handed a
/// per-event aggregate instead, and G4Step.hh explains why. Write one by deriving from
/// G4VUserDeviceSteppingAction, which is the Geant4-shaped way in; core/step_hook.cuh is the
/// machinery underneath, and its memory note matters more than anything here, because the
/// decision that determines whether a step-level analysis scales is made in the hook.
///
/// The default is StepTap, which copies steps into a capped buffer and stays disabled by its
/// own null pointer until a caller fills it in. It costs the stock kernels one predicated load
/// per step and nothing else.
///
/// A PROJECT CHOOSES ITS OWN BY DEFINING G4STEP_HOOK, and does not edit this file or rebuild
/// g4gpu. That is the arrangement Geant4 has - the library is built once, a project compiles
/// against it - and it is what this macro is for. In one .cu of the project:
///
///     #include "MySteppingAction.hh"                 // your class
///     #define G4STEP_HOOK MySteppingAction           // before G4RunManager.hh
///     #include "g4/G4RunManager.hh"
///     #include "host/transport_run_impl.cuh"         // the kernels, in YOUR translation unit
///     namespace g4gpu::host {
///       template class TransportEngine<double, MySteppingAction>;
///     }
///
/// or equivalently with -DG4STEP_HOOK=MySteppingAction on the command line. The explicit
/// instantiation is the part that cannot be avoided: a hook is device code, so a new hook type
/// is a new kernel, and something has to compile it. What the macro buys is that the something
/// is the project rather than the engine.
///
/// One .cu, one instantiation - see the note at the top of transport_run_impl.cuh for what
/// happens if you do it in two.
#ifndef G4STEP_HOOK
#define G4STEP_HOOK g4gpu::StepTap<G4double>
#endif
using G4StepHook = G4STEP_HOOK;

class G4RunManager {
 public:
  /// Seeds BOTH random streams from seed_, so the state a process starts in is the state
  /// SetRandomSeed(seed_) would put it in - which is what makes "give me that run again"
  /// expressible at all.
  ///
  /// It was not, until it was asked for. CLHEP's engine began on its own default seed and the
  /// device stream on this class's, two unrelated numbers from unrelated code, so no argument
  /// to SetRandomSeed or /random/setSeeds could reproduce a freshly started process: the
  /// showers would replay and the primaries would not.
  ///
  /// Only if the program has not seeded the engine before: 11 of the 25 examples of Geant4 that call
  /// G4Random::setTheSeed do it before they make the run manager. Such a seed was overwritten here
  /// until V1208, and every job of such a program gave the same run.
  G4RunManager() {
    engine_ = new g4gpu::host::TransportEngine<G4double, G4StepHook>();
    // QBBC AS IT SHIPS, since V1126. The engine's own member still starts in stage 1, the comparison partner from the
    // time before the neutron's inelastic reaction and the captures at rest existed: a neutron does not react
    // inelastically there and a stopped pi-, K- or mu- decays. Every program's engine is made here, so this is the
    // default that a user meets; the member itself is in a header that every kernel unit reads.
    engine_->SetHadronicStage(g4gpu::had::HadronicStage::kFinal);
    Instance() = this;
    if (G4Random::getTheEngine()->SeedStamp() <= Seeds().stamp) {  // the program has said nothing since the last manager
      if (Seeds().given) {
        seed_ = Seeds().s1; seed2_ = Seeds().s2; stream_pos_ = Seeds().pos;
      } else {
        G4Random::setTheSeed(static_cast<long>(seed_));
        Seeds().stamp = G4Random::getTheEngine()->SeedStamp();
      }
    }
    TakeSeeds();
  }
  ~G4RunManager() {
    Seeds().s1 = seed_; Seeds().s2 = seed2_; Seeds().pos = stream_pos_;
    run_.reset();  // before the actions, as in Geant4: a program's run may use what its run action owns
    if (Instance() == this) { Instance() = nullptr; }
    engine_->Free();
    delete engine_;
  }

  static G4RunManager*& Instance() {
    static G4RunManager* inst = nullptr;
    return inst;
  }
  /// Geant4 spells the accessor GetRunManager(); examples use it from anywhere.
  static G4RunManager* GetRunManager() { return Instance(); }

  void SetUserInitialization(G4VUserDetectorConstruction* d) {
    NotAfterInitialize("SetUserInitialization(detector construction)");
    detector_.reset(d);
  }
  void SetUserInitialization(G4VUserPhysicsList* p) {
    NotAfterInitialize("SetUserInitialization(physics list)");
    physics_.reset(p);
    if (p != nullptr) {
      processes_ = p->Flags();
      list_cut_mm_ = p->GetDefaultCutValue() / mm;
      if (p->HasCutValue()) { range_cut_mm_ = list_cut_mm_; }
    }
  }
  void SetUserInitialization(G4VUserActionInitialization* a) {
    NotAfterInitialize("SetUserInitialization(action initialization)");
    action_init_.reset(a);
  }

  void SetUserAction(G4VUserPrimaryGeneratorAction* a) { primary_.reset(a); }
  void SetUserAction(G4UserRunAction* a) { run_action_.reset(a); }
  void SetUserAction(G4UserEventAction* a) { event_action_.reset(a); }
  void SetUserAction(G4UserSteppingAction* a) { stepping_action_.reset(a); }
  /// Refused: a track is created and killed inside a device kernel, where a host virtual cannot be reached, and a run without the
  /// hook is not the run that the program describes.
  void SetUserAction(G4UserTrackingAction*) {
    g4gpu::g4::Refuse("a G4UserTrackingAction", "It would never be called: tracks begin and end on the card. A G4VUserDeviceSteppingAction "
                      "sees every step with its track (README, \"Step-level scoring\").");
  }
  void SetUserAction(G4UserStackingAction*) {
    g4gpu::g4::Refuse("a G4UserStackingAction", "It would never be called: the stack is a pair of buffers on the card for each species, and no "
                      "track is classified. Leave it out if it only orders the tracks; one that kills tracks has no equivalent here.");
  }

  const G4VUserDetectorConstruction* GetUserDetectorConstruction() const {
    return detector_.get();
  }
  const G4VUserPrimaryGeneratorAction* GetUserPrimaryGeneratorAction() const {
    return primary_.get();
  }
  const G4UserRunAction* GetUserRunAction() const { return run_action_.get(); }
  const G4UserEventAction* GetUserEventAction() const { return event_action_.get(); }
  const G4UserSteppingAction* GetUserSteppingAction() const { return stepping_action_.get(); }
  /// Null always: they are refused when they are given.
  const G4UserTrackingAction* GetUserTrackingAction() const { return nullptr; }
  const G4UserStackingAction* GetUserStackingAction() const { return nullptr; }
  const G4VUserPhysicsList* GetUserPhysicsList() const { return physics_.get(); }

  /// Production range cut, as /run/setCut does. The next run has it: after Initialize() that makes the tables anew.
  void SetCutValue(G4double range) { range_cut_mm_ = range / mm; }
  G4double GetCutValue() const { return range_cut_mm_ * mm; }
  G4bool IsInitialized() const { return initialised_; }

  /// Why this program must not run, or empty. RunEvents ends the program with it; the builder, which must not lose a model
  /// over a scorer, asks before.
  const std::string& Refusal() const { return refusal_; }

  /// How many events go to the device at once. Larger keeps the GPU fuller; the cost is
  /// memory, since track buffers are multiples of it.
  /// Events per batch. 0 - the default - lets the engine size it from the memory the device
  /// actually has free; see TransportEngine::Upload. Set a positive number to choose it
  /// yourself, which is honoured even if it will not fit, with a warning.
  ///
  /// After Initialize(), this reads back whatever was actually chosen rather than the 0 that
  /// asked for automatic - so a caller can check it, and code that needs one batch to hold a
  /// whole run can compare against a real number.
  /// The share of free device memory the track buffers may take. See
  /// TransportEngine::SetMemoryFraction. Set before Initialize().
  void SetMemoryFraction(G4double f) { engine_->SetMemoryFraction(f); }
  G4double GetMemoryFraction() const { return engine_->GetMemoryFraction(); }

  void SetBatchSize(G4int n) { batch_ = n; }
  G4int GetBatchSize() const { return batch_; }

  /// Which physics processes to run. All on is the validated default; see ProcessFlags. A
  /// physics list set through SetUserInitialization sets these, so call this after it.
  void SetProcesses(const g4gpu::ProcessFlags& f) {
    NotAfterInitialize("SetProcesses");
    processes_ = f;
  }
  const g4gpu::ProcessFlags& GetProcesses() const { return processes_; }

  /// The counter-based key every track's random stream is derived from.
  ///
  /// Two runs with different seeds are independent samples. Two runs with the same seed AND at
  /// the same position in the stream are identical down to the last bit, whatever the batch
  /// size - which means a freshly started process replays, and a second BeamOn within one
  /// process does not. That is Geant4's behaviour and the reason for stream_pos_ below.
  ///
  /// Setting the seed restarts BOTH streams, as /random/setSeeds does and as reseeding
  /// Geant4's one engine does: the host engine that draws the primaries is reseeded, and the
  /// device position goes back to zero. So `SetRandomSeed(s)` twice in one process gives the
  /// same run twice, and `SetRandomSeed(GetRandomSeed())` returns a process to its start.
  ///
  /// Both, because half of it is worse than neither. Reseeding the showers and not the
  /// primaries gives a run that repeats one and not the other, which is neither a repeat nor
  /// an independent sample, and nothing in the output says which.
  void SetRandomSeed(unsigned int s) { SetRandomSeeds(s, 0u); }
  /// `/random/setSeeds s1 s2`. Both numbers count (P64, docs/RISK.md V1122): each is one key word
  /// of the device generator, so runs with different pairs share no shower, whatever the numbers
  /// are - 1 and 2 are as good as any. A second number of 0 is the same as none.
  void SetRandomSeeds(unsigned int s1, unsigned int s2) {
    seed_ = s1;
    seed2_ = s2;
    stream_pos_ = 0;
    G4Random::setBothSeeds(static_cast<long>(s1), s2);
    Seeds().stamp = G4Random::getTheEngine()->SeedStamp();
    Seeds().given = false;
  }
  unsigned int GetRandomSeed() const { TakeSeeds(); return seed_; }
  unsigned int GetSecondRandomSeed() const { TakeSeeds(); return seed2_; }
  /// How far into the seed's stream the next run will start. Advances by one per primary.
  /// Exposed so a test can assert that it moved, which is the observable behind "two runs in
  /// one process are not the same run".
  long long GetRandomStreamPosition() const { TakeSeeds(); return stream_pos_; }

  /// Accepted for source compatibility. There is no per-event seed file to write: a run is
  /// reproducible from its seed and event index alone.
  void SetRandomNumberStore(G4bool) {}
  void SetRandomNumberStorePerEvent(G4bool) {}
  void SetRandomNumberStoreDir(const G4String&) {}
  void SetVerboseLevel(G4int v) { verbose_ = v; }
  G4int GetVerboseLevel() const { return verbose_; }
  void SetPrintProgress(G4int n) { print_progress_ = n; }
  G4int GetPrintProgress() const { return print_progress_; }

  /// Builds the detector and the tables. A second call does nothing unless something has changed, as in Geant4.
  void Initialize();

  // The detector between two runs, as Geant4 has it. What is asked for here happens at the next BeamOn or Initialize(): tables and geometry go to the card anew.
  //
  /// Construct() and ConstructSDandField() are called again. Volumes of before that the new world does not hold are left out of the scene.
  /// With @p destroy_first the stores are emptied before; the objects themselves are not deleted, as Geant4 does it.
  void ReinitializeGeometry(G4bool destroy_first = false, G4bool prop = true);
  /// The geometry as it stands is taken again. For a change that this class cannot see: a cell of a G4VoxelGrid. What it sees by itself, without this call, is a
  /// volume, scorer or detector more or less, and another range cut.
  void GeometryHasBeenModified(G4bool prop = true) { (void)prop; rebuild_ = true; }
  /// @p world is the one from the next run on, as DefineWorldVolume(Construct()) means it; what it does not hold is left out. ConstructSDandField() is not
  /// called, in Geant4 neither: ReinitializeGeometry does that.
  void DefineWorldVolume(G4VPhysicalVolume* world, G4bool topology_changed = true) {
    (void)topology_changed;
    if (world == nullptr) { g4gpu::g4::Refuse("G4RunManager::DefineWorldVolume(nullptr)", "There is no geometry without a world."); }
    if (world != world_) { KeepWhatIsIn(world, G4VPhysicalVolume::Registry().size(), G4LogicalVolume::Registry().size()); }
    world_ = world;
    rebuild_ = true;
  }
  void PhysicsHasBeenModified() { rebuild_ = true; }
  /// As Geant4's serial manager, and G4Threading says the same: one thread calls the program's classes, however many tracks the card has in flight. A program that
  /// shares its events or its arrays among so many threads is right with 1; with the number it asked for it would wait for workers that are not there.
  /// Each run says so once if more than one was asked for.
  void SetNumberOfThreads(G4int n) { asked_threads_ = n; }
  G4int GetNumberOfThreads() const { return 1; }
  /// What draws the scene hears that it is another one.
  void SetSceneListener(std::function<void()> f) { scene_listener_ = std::move(f); }

  /// Runs @p n_events. Geant4 executes @p macro after each of the first @p n_select events. The events of a run are on the card
  /// all at once and there is no "after an event" for a macro, so one is refused.
  void BeamOn(G4int n_events, const char* macro = nullptr, G4int n_select = -1);

  class GeneratorFeed;  // the primaries, a window at a time

  /// Configures the gun and runs n events, splitting between the sources it registered.
  /// Everything that runs events goes through this - see the definition for why.
  g4gpu::host::RunStats RunEvents(G4int n_events, std::vector<double>& sums,
                                  std::vector<double>& sums_sq,
                                  g4gpu::vis::TrajectoryBuffer traj = {},
                                  std::vector<int>* shares = nullptr);

  /// Energy deposit per voxel cell from the last run, accumulated over every sub-run.
  const std::vector<double>& VoxelScores() const { return run_voxel_scores_; }

  /// Null before the first run, as in Geant4; after a run it stays until the next one starts.
  const G4Run* GetCurrentRun() const { return run_.get(); }
  G4Run* GetNonConstCurrentRun() const { return run_.get(); }
  void SetRunIDCounter(G4int i) { run_id_ = i; }
  /// From BeginOfEventAction to RecordEvent; null otherwise, as in Geant4 also in GeneratePrimaries.
  const G4Event* GetCurrentEvent() const { return current_event_; }
  /// Every run here is what Geant4 calls sequential: one G4Run, one set of user actions.
  enum RMType { sequentialRM, masterRM, workerRM };
  RMType GetRunManagerType() const { return sequentialRM; }
  /// Between runs this is ignored with 11.1.1's words. During one it is refused.
  void AbortRun(G4bool soft_abort = false) {
    (void)soft_abort;
    const G4ApplicationState s = G4StateManager::GetStateManager()->GetCurrentState();
    if (s != G4State_GeomClosed && s != G4State_EventProc) { G4cerr << "Run is not in progress. AbortRun() ignored." << G4endl; return; }
    g4gpu::g4::Refuse("G4RunManager::AbortRun during a run", "The events of a run are on the card all at once; the rest of them cannot be left out. Ask for fewer events.");
  }
  const g4gpu::host::RunStats& GetLastRunStats() const { return last_stats_; }
  const g4gpu::g4::FlatScene& GetScene() const { return scene_; }
  g4gpu::host::TransportEngine<G4double, G4StepHook>& GetEngine() { return *engine_; }

  /// The per-step hook. Set it before BeamOn; see G4StepHook above.
  void SetStepHook(const G4StepHook& h) { engine_->SetStepHook(h); }
  G4StepHook& GetStepHook() { return engine_->GetStepHook(); }

  /// The mass of a scored volume, kg, for converting energy deposit to dose.
  ///
  /// Exact and analytic when nothing overlaps the scored volume. When a higher-layer volume
  /// does overlap it, the overlapping region belongs to that volume and its material, so the
  /// mass is integrated over the region this volume actually wins - by Monte Carlo, with the
  /// count reported. See the implementation for why the two cases are separated rather than
  /// always integrating.
  G4double ScoredMass(G4int scorer_index) const;

  /// The name of the physical volume at a point of the world, or nullptr outside. For a primary generator, which runs when the scene is made.
  const G4String* VolumeNameAt(const G4ThreeVector& p) const {
    g4gpu::geom::Geometry<G4double> g{};
    g.volumes = scene_.volumes.data();
    g.n_volumes = static_cast<int>(scene_.volumes.size());
    g.world = scene_.world;
    g.store = scene_.pool.store();
    g.voxels = scene_.pool.voxel_store();
    if (g.n_volumes == 0) { g4gpu::g4::Refuse("a volume asked for before /run/initialize", "The geometry is not there yet."); }
    const int i = g4gpu::geom::locate(g, g4gpu::Vec3<G4double>{p.x(), p.y(), p.z()});
    return i == g4gpu::geom::kOutsideWorld ? nullptr : &scene_.names[static_cast<std::size_t>(i)];
  }

 private:
  /// Cached scored masses, one per scorer, filled on first request after Initialize().
  ///
  /// This is a cache because the uncached version was being called from a GUI panel that
  /// redraws every frame, and computing it can involve a 200,000-sample Monte Carlo over the
  /// geometry when a scored volume is overlapped by a higher layer. So every frame ran the
  /// integration and printed its note, which is what filled the terminal with what looked
  /// like a repeating error. The mass depends only on the geometry, and the geometry changes
  /// only in Initialize().
  mutable std::vector<G4double> mass_cache_;

 public:

  /// The gun the primary generator configured, so the messenger and the GUI can read it.
  void SetGun(G4ParticleGun* g) { gun_ = g; }
  G4ParticleGun* GetGun() const { return gun_; }

 private:
  /// Turns the device's per-event scores into the Geant4 event/step action chain.
  class ActionSink : public g4gpu::host::EventSink {
   public:
    ActionSink(G4UserEventAction* ea, G4UserSteppingAction* sa,
               const std::vector<G4VTouchable>& slot_pv, const std::vector<G4Material*>& slot_mat,
               const std::vector<std::vector<int>>& from, const std::vector<G4double>& unit, G4Run* run, const G4Event** current, g4gpu::g4::ScorerMaps* maps)
        : ea_(ea), sa_(sa), slot_pv_(slot_pv), slot_mat_(slot_mat), from_(from), unit_(unit), run_(run), current_(current), maps_(maps) {}

    void Event(int event_id, const double* slots, int n_slots) override { Event(event_id, slots, slots, n_slots); }
    /// @param weighted  the same with the weights of the primaries, which a scorer takes and G4Step::GetTotalEnergyDeposit does not
    void Event(int event_id, const double* slots, const double* weighted, int n_slots) {
      G4StateManager::GetStateManager()->SetNewState(G4State_EventProc);
      G4Event event = G4Event::IdOnly(event_id, maps_);
      *current_ = &event;
      G4EventManager::GetEventManager()->SetCurrentEvent(&event);
      if (ea_ != nullptr) { ea_->BeginOfEventAction(&event); }

      // The per-event filter hook, for scorers that declare one. Before the stepping action,
      // because a scorer that drops an event should drop it for everything downstream too.
      // Only filtered scorers are touched: an unfiltered one's total comes from the device
      // array summed in a fixed order, and that is the number B1 is validated on.
      {
        auto& scorers = G4SDManager::GetSDMpointer()->Scorers();
        for (std::size_t sc = 0; sc < scorers.size(); ++sc) {
          if (!scorers[sc]->IsFiltered()) { continue; }
          G4double v = 0;
          for (const int slot : from_[sc]) { v += weighted[slot]; }
          v *= unit_[sc];
          if (!scorers[sc]->Accept(v, event_id)) { v = 0; }
          scorers[sc]->filtered_total += v;
          scorers[sc]->filtered_total_sq += v * v;
        }
      }

      if (sa_ != nullptr) {
        for (int slot = 0; slot < n_slots && slot < static_cast<int>(slot_pv_.size()); ++slot) {
          if (slot_pv_[slot].GetVolume() == nullptr) { continue; }  // no volume feeds this slot
          step_.SetTotalEnergyDeposit(slots[slot] * MeV);
          step_.GetPreStepPoint()->SetTouchable(slot_pv_[slot]);
          step_.GetPreStepPoint()->SetMaterial(slot_mat_[slot]);
          sa_->UserSteppingAction(&step_);
        }
      }
      if (maps_ != nullptr) { maps_->Hits(slots, weighted); }
      if (ea_ != nullptr) { ea_->EndOfEventAction(&event); }
      G4StateManager::GetStateManager()->SetNewState(G4State_GeomClosed);
      G4EventManager::GetEventManager()->SetCurrentEvent(nullptr);
      if (run_ != nullptr) { run_->RecordEvent(&event); }
      if (maps_ != nullptr) { maps_->Forget(); }
      *current_ = nullptr;
    }

   private:
    G4UserEventAction* ea_;
    G4UserSteppingAction* sa_;
    const std::vector<G4VTouchable>& slot_pv_;
    const std::vector<G4Material*>& slot_mat_;
    const std::vector<std::vector<int>>& from_;
    const std::vector<G4double>& unit_;
    G4Run* run_;
    const G4Event** current_;
    g4gpu::g4::ScorerMaps* maps_;
    G4Step step_;
  };

  /// Makes the events and the scorers of the run out of what the engine returns, where the two are not the same thing already.
  ///
  /// The engine runs each primary as an event of its own, in the order of the events, and gives the energy of each slot. The
  /// squares, the filters of the scorers and the user's actions are about whole events; and a scorer may take its energy from
  /// several slots (PlanSlots).
  ///
  /// It also puts in the weights, and RESTS ON ONE ASSUMPTION: NOTHING CHANGES A WEIGHT WITHIN A RUN. Then every track of a primary has the weight of that primary,
  /// and the energy of its slots times it is what Geant4's scorers add up step by step; the event is squared after that, as there. Whoever brings in splitting,
  /// roulette, forced interactions or cross-section biasing has to move the factor to where the kernels add to a slot, and to give G4Step::GetTotalEnergyDeposit a slot
  /// without it. Until then: Geant4's classes for it do not compile and say why (g4/G4GenericBiasingPhysics.hh and five more), and its commands are unknown.
  ///
  /// The primaries are made a window at a time, so the first event that has not exactly one, and the first primary with a weight, may come late.
  /// From them on `EventEnds` has the ends and the weights, and only those the run has not passed. Up to there the engine's own sums are those of the events, and the book
  /// takes them over.
  struct EventEnds {
    long long first = -1;       ///< the first event that has not exactly one primary; as many primaries lie before it
    std::deque<long long> end;  ///< the number of primaries up to the end of each event, from the first one not yet closed on
    long long first_weight = -1;   ///< the first primary with a weight that is not 1
    long long weight_from = 0;     ///< the primary that weight.front() belongs to
    std::deque<G4double> weight;   ///< of each primary from the first weighted one on, but for those passed
  };
  class EventBook : public g4gpu::host::EventSink {
   public:
    /// @p sums: the engine's own, which hold every event before the one it passes on; `Finish` puts the book's in their place.
    EventBook(EventEnds& ends, bool shared, const std::vector<std::vector<int>>& from, ActionSink* to, std::vector<double>& sums,
              std::vector<double>& sums_sq)
        : ends_(ends), shared_(shared), from_(from), to_(to), run_sums_(sums), run_sums_sq_(sums_sq) {}
    void Event(int primary, const double* slots, int n_slots) override {
      const bool several = ends_.first >= 0 && primary >= ends_.first;
      const bool weighted = ends_.first_weight >= 0 && primary >= ends_.first_weight;
      if (!on_) {
        if (!shared_ && !several && !weighted) {
          if (to_ != nullptr) { to_->Event(primary, slots, n_slots); }
          return;
        }
        Start(primary);
      }
      now_.resize(static_cast<std::size_t>(n_slots));
      while (several && ends_.end.front() <= primary) { Close(); }
      if (weighted && !weighing_) {  // what this event has so far came from primaries of weight 1
        weighing_ = true;
        weighted_ = now_;
      }
      for (std::size_t s = 0; s < now_.size(); ++s) { now_[s] += slots[s]; }
      if (weighing_) {
        const G4double w = Weight(primary);
        for (std::size_t s = 0; s < now_.size(); ++s) { weighted_[s] += slots[s] * w; }
      }
      if (!several) { Close(); }
    }
    void Finish(int n_events) {
      if (!on_ && ends_.first >= 0) { Start(ends_.first); }  // the events without a primary at the run's end
      if (!on_) { return; }
      while (event_ < n_events) { Close(); }
      run_sums_ = sums_;
      run_sums_sq_ = sums_sq_;
    }

   private:
    G4double Weight(long long primary) {
      for (; ends_.weight_from < primary; ++ends_.weight_from) { ends_.weight.pop_front(); }
      return ends_.weight.front();
    }
    void Start(long long event) {
      on_ = true;
      event_ = (ends_.first >= 0) ? std::min(event, ends_.first) : event;
      sums_ = run_sums_;
      sums_sq_ = run_sums_sq_;
      sums_.resize(from_.size(), 0.0);
      sums_sq_.resize(from_.size(), 0.0);
      now_.assign(run_sums_.size(), 0.0);
    }
    void Close() {
      const std::vector<double>& scored = weighing_ ? weighted_ : now_;
      for (std::size_t s = 0; s < from_.size(); ++s) {
        double v = 0;
        for (const int slot : from_[s]) { v += scored[static_cast<std::size_t>(slot)]; }
        sums_[s] += v;
        sums_sq_[s] += v * v;
      }
      if (to_ != nullptr) { to_->Event(static_cast<int>(event_), now_.data(), scored.data(), static_cast<int>(now_.size())); }
      std::fill(now_.begin(), now_.end(), 0.0);
      std::fill(weighted_.begin(), weighted_.end(), 0.0);
      if (ends_.first >= 0 && event_ >= ends_.first) { ends_.end.pop_front(); }
      ++event_;
    }
    EventEnds& ends_;
    const bool shared_;
    const std::vector<std::vector<int>>& from_;
    ActionSink* to_;
    std::vector<double>&run_sums_, &run_sums_sq_;
    std::vector<double> sums_, sums_sq_, now_, weighted_;
    long long event_ = 0;
    bool on_ = false, weighing_ = false;
  };

  /// Refuses a species this transport does not carry, by name, before the engine sees it.
  ///
  /// The engine has the same guard - it is the one that cannot be bypassed - but it only has
  /// the species *number*, because a device record carries no names. Saying "proton" rather
  /// than "species 9" is the difference between a message and a puzzle, and this is the last
  /// place the name exists.
  ///
  /// What this replaces: the seeding kernel chose a track buffer by species with the gamma
  /// buffer as its default, so `/gun/particle proton` transported 6 MeV gammas and printed a
  /// dose for them.
  /// A primary of the bare `GenericIon` definition: refused, by name.
  ///
  /// `particle_def(kGenericIon)` is G4GenericIon's 938.2723 MeV placeholder, the particle the
  /// dE/dx TABLES belong to and not one anything can be. A real nucleus is G4IonTable's
  /// definition of (Z, A) - `/gun/particle ion` then `/gun/ion Z A`, as in Geant4 - and that
  /// one carries its nuclide onto the track (Primary::ion_za, P30). Without it `step_hadron`
  /// would refuse every step as `kIonWithoutNuclide` and deposit the energy where it stood;
  /// refusing here says so once instead of a million times.
  static void RefuseBareGenericIon() {
    std::printf(
        "\nFATAL: \"GenericIon\" is not a primary this transport will fire.\n"
        "  G4GenericIon is a PLACEHOLDER definition - 938.2723 MeV, charge 1 - whose\n"
        "  G4ionIonisation owns the dE/dx and range tables every real nuclide reads at a\n"
        "  scaled energy. It is not a particle: firing one would step a nucleus of unknown\n"
        "  (Z, A). Name the nucleus as Geant4 does:\n"
        "      /gun/particle ion\n"
        "      /gun/ion 6 12          (Z A [Q]; a ground state)\n");
    std::exit(2);
  }

  /// The transport's species for a Geant4 particle definition.
  ///
  /// The definition already carries it - G4ParticleTable builds every definition with its
  /// g4gpu::ParticleType - so this is a lookup rather than a second name table that could
  /// disagree with the first. A null definition means a generator built a vertex without
  /// setting a particle; gamma is the gun's own default and the engine's guard would not
  /// catch it, so it is named here instead.
  static g4gpu::ParticleType SpeciesOf(const G4ParticleDefinition* def) {
    if (def == nullptr) {
      std::printf(
          "\nFATAL: a primary vertex has no particle definition.\n"
          "  Call fParticleGun->SetParticleDefinition(...) before GeneratePrimaryVertex, or\n"
          "  set one on the G4PrimaryParticle you built by hand.\n");
      std::exit(2);
    }
    if (!def->IsTransported()) {
      g4gpu::g4::Refuse(("a primary \"" + def->GetParticleName() + "\"").c_str(), "Nothing here transports it. Name another particle, by SetParticleDefinition, /gun/particle or /gps/particle.");
    }
    return def->GetType();
  }

  /// One volume and one material per scorer slot, for the aggregated step's touchable.
  void MapScorerSlots();
  /// Which slot of the card each scored volume feeds, and which slots make up each scorer.
  void PlanSlots();
  /// For a program that reads the scorers event by event: a slot for each copy of a volume, and the plan of the maps that are made of them.
  void SplitSlots();
  /// Gives the volumes back the detectors that the user attached, before a second PlanSlots.
  void UndoSlots();
  /// Construct() once more, and what is left of the detector of before goes.
  void ConstructAgain();
  /// Geant4 tracks in the world, whatever else the stores hold. Here the store is the scene, so those of its first @p placed and @p logical that are not in
  /// @p world go.
  static void KeepWhatIsIn(const G4VPhysicalVolume* world, std::size_t old_placed, std::size_t old_logical);
  /// All that the scene on the card was made of, as far as it can be changed from outside; see Changed().
  std::vector<std::uint64_t> SetUp() const;
  G4bool Changed() const { return rebuild_ || construct_again_ || set_up_ != SetUp(); }
  /// Looks at what the program asks for, once it is all there, and refuses what a run would do otherwise than Geant4.
  void CheckProgram();
  /// What an event's energy in MeV is to be multiplied by to get the scorer's quantity: 1, or 1/mass in Gy.
  G4double ScoreUnit(G4int scorer_index) const;

  void WillNotRun(const std::string& what, const char* instead) {
    if (!refusal_.empty()) { return; }
    refusal_ = what + "\n  " + instead;
    std::printf("THIS PROGRAM WILL NOT RUN: %s\n", refusal_.c_str());
  }
  void NotAfterInitialize(const char* call) const {
    if (initialised_) { g4gpu::g4::Refuse(call, "After Initialize() it would have no effect: call it before."); }
  }

  std::unique_ptr<G4VUserDetectorConstruction> detector_;
  std::unique_ptr<G4VUserPhysicsList> physics_;
  std::unique_ptr<G4VUserActionInitialization> action_init_;
  std::unique_ptr<G4VUserPrimaryGeneratorAction> primary_;
  std::unique_ptr<G4UserRunAction> run_action_;
  std::unique_ptr<G4UserEventAction> event_action_;
  std::unique_ptr<G4UserSteppingAction> stepping_action_;
  g4gpu::g4::FlatScene scene_;
  /// BEHIND A POINTER, so that sizeof(G4RunManager) does not depend on which step hook the
  /// including translation unit chose.
  ///
  /// Held by value, it did. The engine stores its hook by value, so a project defining
  /// G4STEP_HOOK saw a G4RunManager of one size and every other translation unit - the scene
  /// registry, the viewer, anything including this header without the define - saw another:
  /// measured, 48120 bytes against 48136. One class, two layouts, in one link.
  ///
  /// That is undefined, and the way it would have failed is worth stating because it is not
  /// obvious. Every member here is inline, so the linker keeps ONE copy of each and discards
  /// the rest; `new G4RunManager` sizes its allocation in the translation unit that writes it.
  /// If the surviving copies came from the larger layout while the allocation came from the
  /// smaller, every member after this one - last_stats_, run_, primaries_, slot_pv_ - would be
  /// addressed sixteen bytes too high, past the end. It worked because MSVC keeps the first
  /// COMDAT it sees and the order happened to agree. Nothing guaranteed it.
  ///
  /// A pointer is the same size whatever it points at, so the layout is now identical in every
  /// translation unit and a scene installer calling SetUserInitialization through either copy
  /// reaches the same offset. What is still true, and is the documented rule, is that a
  /// translation unit which CONSTRUCTS a run manager must define the same hook as the one that
  /// instantiated the engine - see the note at the top of transport_run_impl.cuh.
  g4gpu::host::TransportEngine<G4double, G4StepHook>* engine_ = nullptr;
  bool stage_env_warned_ = false;  ///< a value of G4GPU_HADRONIC_STAGE that means nothing is named once
  g4gpu::host::RunStats last_stats_;
  std::unique_ptr<G4Run> run_;
  G4Run* recording_ = nullptr;  ///< the run whose RecordEvent hears of the events; null outside BeamOn, where the viewer calls RunEvents
  const G4Event* current_event_ = nullptr;
  G4int run_id_ = 0;
  G4bool every_event_ = false;  ///< the program's run class wants every event
  G4ParticleGun* gun_ = nullptr;
  /// Per-cell voxel deposit for the whole run. The engine zeroes its own copy per call, so a
  /// run split between sources has to accumulate here or keep only the last sub-run.
  std::vector<double> run_voxel_scores_;
  /// The primaries of the engine's present window, generated per event by the user's GeneratePrimaries
  /// (GeneratorFeed). Reused across runs so a repeated BeamOn does not reallocate for each.
  std::vector<g4gpu::Primary<G4double>> primaries_;
  std::vector<G4VTouchable> slot_pv_;
  std::vector<G4Material*> slot_mat_;
  std::vector<std::vector<int>> from_;  ///< for each scorer the slots whose energy is its own
  G4bool split_ = false;                ///< a scorer has several slots because its volume has several copies
  std::unique_ptr<g4gpu::g4::ScorerMaps> maps_;  ///< null for a program that reads none
  /// The slots that belong to no single scorer: the volumes of such a slot feed all of `set`.
  struct SharedSlot {
    std::vector<G4VPrimitiveScorer*> set;
    G4LogicalVolume* only;  ///< the one volume of the slot when there is a stepping action, else null
    G4MultiFunctionalDetector* det;
  };
  std::vector<SharedSlot> shared_;
  struct Attached { G4LogicalVolume* lv; G4VSensitiveDetector *users, *slots; };
  std::vector<Attached> attached_;  ///< where PlanSlots put a detector of its own in the place of the user's
  std::vector<std::uint64_t> set_up_;
  G4int asked_threads_ = 1;
  G4VPhysicalVolume* world_ = nullptr;
  G4bool rebuild_ = false, construct_again_ = false;
  std::function<void()> scene_listener_;
  std::string refusal_;
  G4double range_cut_mm_ = 0.7;
  G4bool icru90_of_tables_ = false;
  G4double list_cut_mm_ = 0.7;  ///< what the physics list said when it was handed over
  G4int batch_ = 0;  // 0 = size it from device memory
  G4int batch_asked_ = 0, batch_chosen_ = 0;
  G4int verbose_ = 0;
  G4int print_progress_ = -1;
  /// The seed of the host's engine is the card's, whoever gave it: G4Random::setTheSeed is all that most programs call (V1208). Only a LATER seeding counts.
  /// A program that goes back to an engine of before would else start the card's streams again, and replay showers.
  void TakeSeeds() const {
    const CLHEP::HepRandomEngine* const e = G4Random::getTheEngine();
    if (e->SeedStamp() <= Seeds().stamp) { return; }
    const auto s = static_cast<unsigned long long>(static_cast<unsigned long>(e->getSeed()));  // 32 bits here, 64 on Linux
    seed_ = static_cast<unsigned int>(s);
    seed2_ = static_cast<unsigned int>(e->SecondSeed()) ^ static_cast<unsigned int>(s >> 32);
    stream_pos_ = 0;
    Seeds().stamp = e->SeedStamp();
    Seeds().given = true;
  }
  /// For the next manager of the process: the last seeding that was taken, and where the streams of a program's own seed stand.
  struct LastSeeds {
    unsigned long long stamp = 0;
    unsigned int s1 = 0, s2 = 0;
    long long pos = 0;
    bool given = false;
  };
  static LastSeeds& Seeds() {
    static LastSeeds s;
    return s;
  }
  mutable unsigned int seed_ = 0xF00Du;
  mutable unsigned int seed2_ = 0u;
  /// Where the next run starts in the seed's random stream, in primaries.
  ///
  /// Zero at construction, so a process that runs N events gets the same N events every time
  /// it starts - which is what makes a result quotable. Advanced by every run, so the second
  /// run of a process is a different sample of the same physics rather than the first one
  /// again.
  ///
  /// This is the device half of a behaviour whose host half was already there: CLHEP's engine
  /// is constructed once per process with a fixed seed and carries on across runs, so B1's two
  /// random draws per event already made its second run differ. What it did NOT change was the
  /// shower - every track's Philox stream was keyed on (seed, index-within-run), so run two
  /// fired different primaries into identical showers, and a generator that drew nothing
  /// repeated the run exactly. Both halves carry on now.
  mutable long long stream_pos_ = 0;
  g4gpu::ProcessFlags processes_{};
  G4bool initialised_ = false;
};

// Defined here rather than in G4UserActions.hh because they forward to the run manager, which
// that header cannot see: it is included by this one.
inline void G4VUserActionInitialization::SetUserAction(G4VUserPrimaryGeneratorAction* a) const {
  G4RunManager::GetRunManager()->SetUserAction(a);
}
inline void G4VUserActionInitialization::SetUserAction(G4UserRunAction* a) const {
  G4RunManager::GetRunManager()->SetUserAction(a);
}
inline void G4VUserActionInitialization::SetUserAction(G4UserEventAction* a) const {
  G4RunManager::GetRunManager()->SetUserAction(a);
}
inline void G4VUserActionInitialization::SetUserAction(G4UserSteppingAction* a) const {
  G4RunManager::GetRunManager()->SetUserAction(a);
}
inline void G4VUserActionInitialization::SetUserAction(G4UserTrackingAction* a) const {
  G4RunManager::GetRunManager()->SetUserAction(a);
}
inline void G4VUserActionInitialization::SetUserAction(G4UserStackingAction* a) const {
  G4RunManager::GetRunManager()->SetUserAction(a);
}

inline void G4RunManager::Initialize() {
  if (detector_ == nullptr) {
    std::printf("\nFATAL: G4RunManager::Initialize with no detector construction.\n");
    std::exit(2);
  }
  if (initialised_ && !Changed()) { return; }
  G4StateManager::GetStateManager()->SetNewState(G4State_Init);
  const G4bool again = initialised_;
  if (!again) {
    world_ = detector_->Construct();
    detector_->ConstructSDandField();
  } else {
    UndoSlots();
    if (construct_again_) { ConstructAgain(); }
  }
  if (!again && action_init_ != nullptr) {
    // Geant4 calls Build() once per worker and BuildForMaster() once on the master. There is
    // one of each here, so Build() alone - which is the one that registers every action.
    action_init_->Build();
  }
  if (physics_ != nullptr && physics_->HasCutValue() && physics_->GetDefaultCutValue() / mm != list_cut_mm_) {
    range_cut_mm_ = list_cut_mm_ = physics_->GetDefaultCutValue() / mm;  // set on the list after the list was handed over
  }
  refusal_.clear();
  CheckProgram();
  PlanSlots();
  scene_ = g4gpu::g4::flatten(range_cut_mm_);
  mass_cache_.clear();  // the geometry changed, so every scored mass has to be recomputed
  MapScorerSlots();
  SplitSlots();
  std::printf("geometry: %d volumes, %d materials, %d scorer(s)\n",
              static_cast<int>(scene_.volumes.size()), scene_.materials.count, static_cast<int>(from_.size()));
  // The production cut, as a range and as the energies it converted to. Geant4 prints its own
  // cuts table at initialisation for the same reason: the range cut is what the user sets and
  // the energies are what the physics actually uses, and a run whose cut did not take effect
  // looks exactly like one whose cut did until these two numbers are put side by side.
  if (scene_.materials.count > 0) {
    std::printf("cuts: %g mm range ->", range_cut_mm_);
    for (int i = 0; i < scene_.materials.count && i < 4; ++i) {
      std::printf(" [%d] e- %.4g MeV, gamma %.4g MeV", i, scene_.materials.m[i].cut_electron,
                  scene_.materials.m[i].cut_gamma);
    }
    std::printf("%s\n", scene_.materials.count > 4 ? " ..." : "");
  }
  engine_->SetProcesses(processes_);
  if (again) { engine_->Free(); }
  // The number of before was made for the memory of before, unless it was asked for.
  if (!again || batch_ != batch_chosen_) { batch_asked_ = batch_; }
  const long long most = split_ ? g4gpu::g4::MostEvents(slot_pv_.size(), g4gpu::g4::AskMemory()()) : 0;  // may end the program
  engine_->Upload(scene_, batch_asked_);
  if (split_ && engine_->ChosenBatch() > most) {
    std::printf("batch: %lld events and not %d, so that the sums of %zu slots keep to a quarter of the computer's free memory\n", most, engine_->ChosenBatch(), slot_pv_.size());
    engine_->Free();
    engine_->Upload(scene_, static_cast<int>(most));
  }
  // The engine has counted its slots; from here on the list is the user's scorers alone, in the order of their declaration.
  const_cast<std::vector<G4VPrimitiveScorer*>&>(G4SDManager::GetSDMpointer()->Scorers()).resize(from_.size());
  batch_ = batch_chosen_ = engine_->ChosenBatch();
  initialised_ = true;
  G4StateManager::GetStateManager()->SetNewState(G4State_Idle);
  icru90_of_tables_ = G4EmParameters::Instance()->UseICRU90Data();
  rebuild_ = construct_again_ = false;
  set_up_ = SetUp();
  if (again && scene_listener_) { scene_listener_(); }
}

inline void G4RunManager::ReinitializeGeometry(G4bool destroy_first, G4bool prop) {
  (void)prop;
  if (destroy_first) {
    UndoSlots();
    G4VPhysicalVolume::Registry().clear();
    G4LogicalVolume::Registry().clear();
  }
  construct_again_ = true;
}

inline void G4RunManager::KeepWhatIsIn(const G4VPhysicalVolume* world, std::size_t old_placed, std::size_t old_logical) {
  auto& placed = G4VPhysicalVolume::Registry();
  auto& logical = G4LogicalVolume::Registry();
  std::vector<const G4LogicalVolume*> in_world = {world->GetLogicalVolume()};
  const auto holds = [&in_world](const G4LogicalVolume* lv) { return std::find(in_world.begin(), in_world.end(), lv) != in_world.end(); };
  for (G4bool more = true; more;) {
    more = false;
    for (const G4VPhysicalVolume* p : placed) {
      if (p->GetMotherLogical() != nullptr && holds(p->GetMotherLogical()) && !holds(p->GetLogicalVolume())) { in_world.push_back(p->GetLogicalVolume()); more = true; }
    }
  }
  std::vector<G4VPhysicalVolume*> stay;
  for (std::size_t i = 0; i < placed.size(); ++i) {
    if (i >= old_placed || placed[i] == world || (placed[i]->GetMotherLogical() != nullptr && holds(placed[i]->GetMotherLogical()))) { stay.push_back(placed[i]); }
  }
  placed = stay;
  std::vector<G4LogicalVolume*> stay_logical;
  for (std::size_t i = 0; i < logical.size(); ++i) {
    if (i >= old_logical || holds(logical[i])) { stay_logical.push_back(logical[i]); }
  }
  logical = stay_logical;
}

inline void G4RunManager::ConstructAgain() {
  auto& placed = G4VPhysicalVolume::Registry();
  auto& logical = G4LogicalVolume::Registry();
  const std::size_t old_placed = placed.size(), old_logical = logical.size();
  G4VPhysicalVolume* const before = world_;
  world_ = detector_->Construct();

  if (world_ != nullptr && world_ != before && placed.size() >= old_placed && logical.size() >= old_logical) { KeepWhatIsIn(world_, old_placed, old_logical); }
  detector_->ConstructSDandField();

  // A detector of the same name takes the place of the one of before, as G4SDManager has it, unless a volume still has that one.
  auto* const manager = G4SDManager::GetSDMpointer();
  auto& detectors = const_cast<std::vector<G4VSensitiveDetector*>&>(manager->Detectors());
  std::vector<G4VPrimitiveScorer*> attached;
  for (G4LogicalVolume* lv : logical) {
    if (const G4VSensitiveDetector* sd = manager->DetectorFor(lv)) { for (G4VPrimitiveScorer* ps : sd->GetScorers()) { attached.push_back(ps); } }
  }
  for (std::size_t i = 0; i < detectors.size();) {
    G4bool replaced = false;
    for (std::size_t k = i + 1; k < detectors.size(); ++k) { replaced = replaced || (detectors[k] != detectors[i] && detectors[k]->GetFullPathName() == detectors[i]->GetFullPathName()); }
    for (const G4VPrimitiveScorer* ps : detectors[i]->GetScorers()) { replaced = replaced && std::find(attached.begin(), attached.end(), ps) == attached.end(); }
    if (replaced) { detectors.erase(detectors.begin() + static_cast<std::ptrdiff_t>(i)); } else { ++i; }
  }
}

inline void G4RunManager::UndoSlots() {
  auto* const manager = G4SDManager::GetSDMpointer();
  for (const Attached& a : attached_) {
    G4VSensitiveDetector* const now = manager->DetectorFor(a.lv);
    if (now == a.slots) {
      manager->Attach(a.lv, a.users);
    } else if (auto* several = dynamic_cast<G4MultiSensitiveDetector*>(now)) {
      several->Replace(a.slots, a.users);  // the user has given the volume one more since
    }
  }
  attached_.clear();
  auto& detectors = const_cast<std::vector<G4VSensitiveDetector*>&>(manager->Detectors());
  for (const SharedSlot& s : shared_) { detectors.erase(std::remove(detectors.begin(), detectors.end(), s.det), detectors.end()); }
  shared_.clear();
  for (const G4VSensitiveDetector* sd : detectors) { for (G4VPrimitiveScorer* ps : sd->GetScorers()) { ps->device_index = -1; } }
}

inline std::vector<std::uint64_t> G4RunManager::SetUp() const {
  std::vector<std::uint64_t> s;
  const auto put = [&s](const void* p) { s.push_back(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p))); };
  const auto number = [&s](G4double v) { std::uint64_t u; std::memcpy(&u, &v, sizeof u); s.push_back(u); };
  for (const G4VPhysicalVolume* p : G4VPhysicalVolume::Registry()) {
    const G4LogicalVolume* const lv = p->GetLogicalVolume();
    put(p); put(lv); put(lv->GetSolid()); s.push_back(p->IsParameterised() ? 0 : lv->GetSolid()->Version()); put(lv->GetMaterial()); put(p->GetMotherLogical()); put(p->GetAnchor());
    if (p->IsReplicated()) {  // the place and the matrix are those of whichever copy came last
      EAxis axis; G4int n; G4double width, offset; G4bool consuming;
      p->GetReplicationData(axis, n, width, offset, consuming);
      s.push_back(static_cast<std::uint64_t>(axis)); s.push_back(static_cast<std::uint64_t>(n)); number(width); number(offset); put(p->GetParameterisation());
    } else {
      number(p->GetTranslation().x()); number(p->GetTranslation().y()); number(p->GetTranslation().z());
      put(p->GetRotation());
      if (p->GetRotation() != nullptr) { for (int i = 0; i < 9; ++i) { number(p->GetRotation()->data()[i]); } }
    }
    s.push_back(static_cast<std::uint64_t>(static_cast<std::int64_t>(p->ExplicitLayer())));
  }
  const auto* const manager = G4SDManager::GetSDMpointer();
  for (G4LogicalVolume* lv : G4LogicalVolume::Registry()) { put(lv); put(manager->DetectorFor(lv)); }
  for (const G4VSensitiveDetector* sd : manager->Detectors()) {
    put(sd);
    for (const G4VPrimitiveScorer* ps : sd->GetScorers()) { put(ps); }
  }
  put(stepping_action_ != nullptr ? this : nullptr);  // the slots are planned otherwise with one
  number(range_cut_mm_);
  number(physics_ != nullptr && physics_->HasCutValue() ? physics_->GetDefaultCutValue() : -1.);
  return s;
}

inline void G4RunManager::CheckProgram() {
  if (physics_ != nullptr && !physics_->IsWhole()) {
    WillNotRun("a physics list that is not QBBC", "The kernels are QBBC, and all of its hadronic physics would run whatever the list registers. Use "
               "QBBC; for a study without one of the electromagnetic processes there is G4RunManager::SetProcesses.");
  }
  if (physics_ != nullptr && !physics_->HasOneCut()) {
    WillNotRun("a production cut of its own for gamma, e-, e+ or proton", "There is one range cut for the four here: SetDefaultCutValue, or "
               "SetCutValue with one value for each of the four.");
  }

  std::vector<const G4Material*> used;
  const auto use = [&used](const G4Material* m) {
    if (m != nullptr && std::find(used.begin(), used.end(), m) == used.end()) { used.push_back(m); }
  };
  for (G4VPhysicalVolume* pv : G4VPhysicalVolume::Registry()) {
    g4gpu::g4::for_each_copy(pv, [&use](const G4VSolid*, const G4Material* m) { use(m); });
    if (const auto* grid = dynamic_cast<const G4VoxelGrid*>(pv->GetLogicalVolume()->GetSolid())) {
      for (const G4Material* m : grid->CellMaterials()) { use(m); }
    }
  }
  for (const G4Material* m : used) {
    const std::string name = "material \"" + m->GetName() + "\"";
    if (!m->Fault().empty()) {
      WillNotRun(name + ": " + m->Fault(), "Geant4 ends the program there.");
    } else if (!m->NotHere().empty()) {
      WillNotRun(name + ": " + m->NotHere(), m->GetBaseMaterial() != nullptr ? "Geant4 scales the tables of the base material if that is in the geometry too. Make it from the other one instead: new G4Material(name, density, 1), and "
                 "AddMaterial(the other, 1.), which has a density effect of its own." : "The electromagnetic part would be right, with the molar mass of the isotopes. An element with that mass, G4Element(name, "
                 "symbol, Z, A), runs, and has natural nuclei, as in Geant4.");
    } else if (m->HasOwnComposition() && G4NistManager::Instance()->IsNistName(m->GetName())) {
      WillNotRun(name + " has a NIST name and is not from G4NistManager", "Geant4 would take the density effect and the stopping powers by that "
                 "name and the rest from its elements: give it a name of its own.");
    } else if (std::fabs(m->FractionSum() - 1) > 1e-3) {
      std::printf("note: %s: its mass fractions add up to %.6g and are scaled to 1, as Geant4 does it - results may be wrong\n", name.c_str(), m->FractionSum());
    }
  }

}

/// The kernels add the energy of a step into one slot, that of the volume, and G4SDManager gives a volume the slot of its first
/// scorer. So a second scorer of a detector, or a second detector of a volume, had a slot of its own that nothing ever fed, and
/// read zero; and a scorer of two volumes gave the stepping action one step for both, under the name of the first (V1132).
///
/// Here every volume that feeds more than one scorer gets a slot that is nobody's, together with the others that feed the same
/// ones, and each scorer adds up its slots. A volume with one scorer keeps the scorer's slot, and with it every digit.
inline void G4RunManager::PlanSlots() {
  auto* const manager = G4SDManager::GetSDMpointer();
  shared_.clear();

  struct Fed { G4LogicalVolume* lv; std::vector<G4VPrimitiveScorer*> set; };
  std::vector<Fed> fed;
  std::map<const G4VPrimitiveScorer*, int> volumes_of, grids_of;
  for (G4LogicalVolume* lv : G4LogicalVolume::Registry()) {
    G4VSensitiveDetector* const sd = manager->DetectorFor(lv);
    if (sd == nullptr) {
      if (lv->IsSensitive()) { WillNotRun("G4LogicalVolume::SetSensitive on \"" + lv->GetName() + "\"", "It gives the volume no scorer: SetSensitiveDetector does."); }
      continue;
    }
    Fed f{lv, {}};
    for (G4VPrimitiveScorer* ps : sd->GetScorers()) {
      const G4ScoreQuantity q = ps->GetQuantity();
      const char* const none = q == G4ScoreQuantity::kTrackLength ? "G4PSTrackLength" : q == G4ScoreQuantity::kCellFlux ? "G4PSCellFlux"
                               : q == G4ScoreQuantity::kNofStep ? "G4PSNofStep" : q == G4ScoreQuantity::kFlatSurfaceFlux ? "G4PSFlatSurfaceFlux" : nullptr;
      if (none != nullptr) { WillNotRun(std::string(none) + " (\"" + ps->GetName() + "\")", g4gpu::g4::kUseStepTally); }
      const G4VPrimitiveScorer& it = *ps;
      const bool ours = it.IsFiltered() || typeid(it) == typeid(G4PSEnergyDeposit) || typeid(it) == typeid(G4PSDoseDeposit) || typeid(it) == typeid(G4PSEnergyDeposit3D);
      if (q == G4ScoreQuantity::kOwn || (!ours && none == nullptr)) {  // Accept would weigh a quantity that nobody has named
        WillNotRun("a scorer class of the user's own (\"" + ps->GetName() + "\")", "Its ProcessHits and GetIndex would never be called: the steps are on the card. Take G4PSEnergyDeposit or "
                   "G4PSDoseDeposit with the depth of the copy number, or a G4VUserDeviceSteppingAction. One that weighs whole events derives from one of these two, has Accept, and says so with IsFiltered.");
      }
      if (std::find(f.set.begin(), f.set.end(), ps) == f.set.end()) { f.set.push_back(ps); }
    }
    if (f.set.empty()) { continue; }
    for (const G4VPrimitiveScorer* ps : f.set) {
      ++volumes_of[ps];
      if (dynamic_cast<const G4VoxelGrid*>(lv->GetSolid()) != nullptr) { ++grids_of[ps]; }
    }
    fed.push_back(f);
  }
  for (const auto& v : volumes_of) {
    if (v.first->IsPerVoxel() && grids_of[v.first] < v.second) {
      std::printf("note: scorer \"%s\": %d of its %d volumes are no voxel grids and have no cells; their energy is in the total only\n",
                  v.first->GetName().c_str(), v.second - grids_of[v.first], v.second);
    }
  }

  for (const Fed& f : fed) {
    const G4bool many_volumes = f.set.size() == 1 && volumes_of[f.set[0]] > 1;
    if (f.set.size() == 1 && !(many_volumes && stepping_action_ != nullptr)) { continue; }
    G4LogicalVolume* const only = (stepping_action_ != nullptr) ? f.lv : nullptr;
    const SharedSlot* slot = nullptr;
    for (const SharedSlot& s : shared_) {
      if (s.only == only && std::is_permutation(s.set.begin(), s.set.end(), f.set.begin(), f.set.end())) { slot = &s; }
    }
    if (slot == nullptr) {
      const G4bool cells = std::any_of(f.set.begin(), f.set.end(), [](const G4VPrimitiveScorer* ps) { return ps->IsPerVoxel(); });
      auto* det = new G4MultiFunctionalDetector("shared");
      if (cells) { det->RegisterPrimitive(new G4PSEnergyDeposit3D("shared")); } else { det->RegisterPrimitive(new G4PSEnergyDeposit("shared")); }
      shared_.push_back({f.set, only, det});
      slot = &shared_.back();
    }
    attached_.push_back({f.lv, manager->DetectorFor(f.lv), slot->det});
    manager->Attach(f.lv, slot->det);
  }
  // Registered after all of the user's, so that the user's scorers keep the first slots.
  for (const SharedSlot& s : shared_) { manager->AddSlot(s.det); }

  // By how much each slot is to be split for the maps of the scorers that take their energy from it.
  for (const Fed& f : fed) { for (G4VPrimitiveScorer* ps : f.set) { ps->split_depth = -1; ps->split_mass = false; } }
  if (!g4gpu::g4::MapsAreRead()) { return; }
  for (const Fed& f : fed) {
    G4VPrimitiveScorer* const front = manager->DetectorFor(f.lv)->GetScorers().front();
    for (const G4VPrimitiveScorer* ps : f.set) {
      if (!g4gpu::g4::ScorerMaps::WhyNot(ps).empty()) { continue; }
      front->split_depth = std::max(front->split_depth, ps->GetDepth());
      front->split_mass = front->split_mass || ps->GetQuantity() == G4ScoreQuantity::kDoseDeposit;
    }
  }
}

/// Geant4's maps have the copy number as the key, and a slot is the sum over all copies of a volume. So each copy number gets a slot of its own; copies with one number stay together,
/// as they do in the map, unless a dose scorer has to divide them by two masses.
inline void G4RunManager::SplitSlots() {
  split_ = false;
  maps_.reset();
  if (!g4gpu::g4::MapsAreRead()) { return; }
  const auto* const manager = G4SDManager::GetSDMpointer();
  const auto& scorers = manager->Scorers();
  maps_.reset(new g4gpu::g4::ScorerMaps(manager->GetCollectionCapacity()));

  std::vector<std::string> why_not(from_.size());
  for (std::size_t s = 0; s < from_.size(); ++s) { why_not[s] = g4gpu::g4::ScorerMaps::WhyNot(scorers[s]); }
  std::map<std::tuple<int, std::vector<G4int>, G4double>, int> slot_of;
  std::vector<char> taken(slot_pv_.size(), 0);
  for (const g4gpu::g4::FlatScene::ScoredCopy& c : scene_.scored_copies) {
    int& slot = scene_.volumes[static_cast<std::size_t>(c.volume)].score_index;
    const int whole = slot;
    const std::size_t deep = static_cast<std::size_t>(manager->SlotScorer(c.pv->GetLogicalVolume())->split_depth) + 1;
    const std::vector<G4int> key(c.numbers.begin(), c.numbers.begin() + static_cast<std::ptrdiff_t>(std::min(deep, c.numbers.size())));
    const auto known = slot_of.find({whole, key, c.mass});
    const G4bool first = known == slot_of.end();
    if (!first) {
      slot = known->second;
    } else {
      if (taken[static_cast<std::size_t>(whole)]) {
        slot = static_cast<int>(slot_pv_.size());
        slot_pv_.push_back(G4VTouchable());
        slot_mat_.push_back(nullptr);
        for (std::vector<int>& from : from_) { if (std::find(from.begin(), from.end(), whole) != from.end()) { from.push_back(slot); } }
        split_ = true;
      }
      taken[static_cast<std::size_t>(whole)] = 1;
      slot_of[{whole, key, c.mass}] = slot;
      maps_->Slot(slot, key, c.mass);
      slot_mat_[static_cast<std::size_t>(slot)] = const_cast<G4Material*>(c.material);
    }
    // The placement of a replica has the number of its last copy, so its touchable does not say one.
    slot_pv_[static_cast<std::size_t>(slot)] = G4VTouchable(first ? c.pv : slot_pv_[static_cast<std::size_t>(slot)].GetVolume(), !first || c.pv->IsReplicated());

    for (std::size_t s = 0; s < from_.size(); ++s) {
      const G4bool dose = scorers[s]->GetQuantity() == G4ScoreQuantity::kDoseDeposit;
      if (!why_not[s].empty() || std::find(from_[s].begin(), from_[s].end(), slot) == from_[s].end()) { continue; }
      const std::string name = "the map of scorer \"" + scorers[s]->GetName() + "\"";
      if (static_cast<std::size_t>(scorers[s]->GetDepth()) >= c.numbers.size()) {
        why_not[s] = name + ": its depth is " + std::to_string(scorers[s]->GetDepth()) + ", and \"" + c.pv->GetName() + "\" has only " + std::to_string(c.numbers.size() - 1) + " volumes above it";
      } else if (dose && dynamic_cast<const G4VoxelGrid*>(c.pv->GetLogicalVolume()->GetSolid()) != nullptr) {
        why_not[s] = name + ": the dose of a voxel grid, whose cells have their own densities";
      } else if (dose && c.pv->IsParameterised() && scorers[s]->GetDepth() > 0) {
        why_not[s] = name + ": Geant4 divides the dose of a parameterised volume by the volume of the copy that has the MOTHER's number, and that is not copied";
      }
    }
  }
  for (std::size_t s = 0; s < from_.size(); ++s) { maps_->Scorer(scorers[s], from_[s], why_not[s]); }
  if (split_) { std::printf("the program reads the scorers event by event: %d slots on the card, one for each copy number\n", static_cast<int>(slot_pv_.size())); }
}

inline void G4RunManager::MapScorerSlots() {
  const auto& scorers = G4SDManager::GetSDMpointer()->Scorers();
  slot_pv_.assign(scorers.size(), G4VTouchable());
  slot_mat_.assign(scorers.size(), nullptr);
  for (G4VPhysicalVolume* pv : G4VPhysicalVolume::Registry()) {
    G4LogicalVolume* lv = pv->GetLogicalVolume();
    const G4int slot = G4SDManager::GetSDMpointer()->SlotFor(lv);
    if (slot < 0 || slot >= static_cast<G4int>(slot_pv_.size())) { continue; }
    // The first placement stands for the copies of the volume, and the touchable knows whether there are any.
    G4VPhysicalVolume* const first = slot_pv_[slot].GetVolume();
    slot_pv_[slot] = G4VTouchable(first != nullptr ? first : pv, first != nullptr || pv->IsReplicated());
    if (first == nullptr) { slot_mat_[slot] = lv->GetMaterial(); }
  }

  from_.assign(scorers.size() - shared_.size(), {});
  for (std::size_t s = 0; s < from_.size(); ++s) {
    from_[s].push_back(static_cast<int>(s));
    for (const SharedSlot& x : shared_) {
      if (std::find(x.set.begin(), x.set.end(), scorers[s]) != x.set.end()) { from_[s].push_back(x.det->GetScorers().front()->device_index); }
    }
  }
  if (stepping_action_ != nullptr) {
    std::printf("the stepping action is called once an event for each scored volume:");
    for (const G4VTouchable& t : slot_pv_) {
      if (t.GetVolume() != nullptr) { std::printf(" \"%s\"", t.GetVolume()->GetLogicalVolume()->GetName().c_str()); }
    }
    std::printf("\n");
  }
}

inline G4double G4RunManager::ScoreUnit(G4int scorer_index) const {
  const auto& scorers = G4SDManager::GetSDMpointer()->Scorers();
  if (scorers[static_cast<std::size_t>(scorer_index)]->GetQuantity() != G4ScoreQuantity::kDoseDeposit) { return 1; }
  const G4double mass_kg = ScoredMass(scorer_index);
  return (mass_kg > 0) ? MeV / joule / mass_kg : 0;
}

/// THE USER'S GENERATOR AS THE ENGINE'S FEED (host/transport_run.cuh, PrimaryFeed): a window of primaries is made
/// when the engine is ready for it. Geant4 makes an event's primaries just before it tracks the event; making
/// all of them first took 72 bytes of host memory an event, 7 GB for a hundred million.
class G4RunManager::GeneratorFeed final : public g4gpu::host::PrimaryFeed<G4double> {
 public:
  GeneratorFeed(G4RunManager& rm, G4int n_events, EventEnds& ends) : rm_(rm), n_events_(n_events), ends_(ends), window_(rm.primaries_) {
    window_.clear();
    G4ParticleGun::Spectra() = {{}, true};
  }
  ~GeneratorFeed() override { G4ParticleGun::Spectra() = {}; }
  const g4gpu::Primary<G4double>* Take(int first, int n, int* got) override {
    // What lies before `first` has been run. The rest may be asked for again.
    const long long done = std::min<long long>(first - from_, static_cast<long long>(window_.size()));
    window_.erase(window_.begin(), window_.begin() + static_cast<std::ptrdiff_t>(done));
    from_ += done;
    // At least one primary an event. Growing to it by doubling cost 70 ns a primary, of 190 with B1's own code.
    window_.reserve(std::min<std::size_t>(static_cast<std::size_t>(n), window_.size() + static_cast<std::size_t>(n_events_ - next_event_)));
    // One G4Event reused across the run: two million allocations of a vector holding one vertex
    // is a measurable slice of a run and none of it is physics. Reset() clears the vertices.
    for (; next_event_ < n_events_ && window_.size() < static_cast<std::size_t>(n); ++next_event_) {
      event_.Reset(next_event_);
      rm_.primary_->GeneratePrimaries(&event_);
      for (G4int v = 0; v < event_.GetNumberOfPrimaryVertex(); ++v) {
        const G4PrimaryVertex& vtx = *event_.GetPrimaryVertex(v);
        for (G4int p = 0; p < vtx.GetNumberOfParticle(); ++p) {
          const G4PrimaryParticle& pp = *vtx.GetPrimary(p);
          g4gpu::Primary<G4double> rec;
          rec.pos = {vtx.GetPosition().x(), vtx.GetPosition().y(), vtx.GetPosition().z()};
          rec.dir = {pp.GetMomentumDirection().x(), pp.GetMomentumDirection().y(),
                     pp.GetMomentumDirection().z()};
          if (!pp.HasMassOfParticle()) {
            std::printf("mass %.9g MeV, that of the particle %.9g MeV\n", pp.GetMass(), pp.GetParticleDefinition()->GetPDGMass());
            g4gpu::g4::Refuse("a primary with a mass of its own", "The four numbers of Set4Momentum, or SetMass, give another mass than the particle has, and a track here has only that. "
                              "SetMomentum(px, py, pz) takes the particle's.");
          }
          rec.ekin = pp.GetKineticEnergy();
          rec.t0 = vtx.GetT0();
          rec.particle = G4RunManager::SpeciesOf(pp.GetParticleDefinition());
          // P30: the nuclide, for a nucleus G4IonTable::GetIon made (`/gun/ion Z A`); zero for
          // every other definition. `seed_from_primaries` writes it into the track, and from it
          // the transport derives the mass, the charge and the tables - see Primary::ion_za.
          rec.ion_za = pp.GetParticleDefinition()->GetIonZA();
          if (rec.particle == g4gpu::ParticleType::kGenericIon && rec.ion_za == 0) {
            G4RunManager::RefuseBareGenericIon();
          }
          const G4double w = vtx.GetWeight() * pp.GetWeight();
          if (w != 1 && ends_.first_weight < 0) {
            if (!g4gpu::kFullTrackState) { g4gpu::g4::Refuse("a primary with a weight", "This build carries no weight on a track (-DG4GPU_FULL_TRACK_STATE=0), and the cells of a voxel grid need it."); }
            ends_.first_weight = ends_.weight_from = made();
            std::printf("weighted primaries, from number %lld on: the scorers count each with its weight and square the event after that. "
                        "G4Step::GetTotalEnergyDeposit has no weight in it, as in Geant4; the engine's own messages count the tracks.\n", made());
          }
          if (ends_.first_weight >= 0) {
            if (!std::isfinite(w)) { g4gpu::g4::Refuse("a primary whose weight is no number", "Look at the source: a bin without content or a spectrum of 0 gives such a weight."); }
            ends_.weight.push_back(w);
          }
          rec.weight = w;
          window_.push_back(rec);
        }
      }
      if (ends_.first < 0 && made() != static_cast<long long>(next_event_) + 1) {
        ends_.first = next_event_;
        std::printf("events of several primaries, or of none, from event %d on. The scores and the user's actions are those of the "
                    "events; the numbers in the engine's messages and in step records count the primaries.\n", next_event_);
      }
      if (ends_.first >= 0) { ends_.end.push_back(made()); }
    }
    *got = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(n), window_.size()));
    return window_.data();
  }
  /// Primaries made so far; after the run, all of them.
  long long made() const { return from_ + static_cast<long long>(window_.size()); }

 private:
  G4RunManager& rm_;
  G4int n_events_ = 0, next_event_ = 0;
  long long from_ = 0;  ///< the run's index of the first of the window
  EventEnds& ends_;
  std::vector<g4gpu::Primary<G4double>>& window_;
  G4Event event_{0};
};

/// Generates the run's primaries, one event at a time, and transports them.
///
/// **Everything that runs events goes through here**: BeamOn below, the viewer's Run button,
/// and the model builder's. That is not tidiness. Each of the three used to have its own copy
/// of this, and they disagreed: the viewer's never called GeneratePrimaries at all, so a
/// generated project's viewer fired an unconfigured gun - a point source spraying in every
/// direction - for a model with two beams. Consolidating them also turned up two things each
/// copy would have had to get right separately and only one did: the engine zeroes its
/// per-cell voxel array per call, so a split run has to accumulate it; and a scorer with a
/// per-event filter needs the event sink, which two of the three never created.
///
/// Primary generation is per event and on the host, as Geant4 does it. The loop below calls
/// the user's GeneratePrimaries once for each event with a fresh G4Event, and collects the
/// vertices it built. What that costs is a virtual call and a few random draws per event -
/// on the order of a tenth of a run's time - and what it buys is that a primary can be
/// anything the user's code can compute rather than one of the shapes the gun happens to
/// offer. See G4VUserPrimaryGeneratorAction::GeneratePrimaries.
///
/// @param traj   filled with trajectory segments when non-empty; the viewer wants them
/// @param shares if given, receives the per-source event counts, for a caller that reports them
inline g4gpu::host::RunStats G4RunManager::RunEvents(G4int n_events, std::vector<double>& sums,
                                                     std::vector<double>& sums_sq,
                                                     g4gpu::vis::TrajectoryBuffer traj,
                                                     std::vector<int>* shares) {
  g4gpu::host::RunStats stats{};
  if (shares != nullptr) { shares->clear(); }
  run_voxel_scores_.clear();
  sums.clear();
  sums_sq.clear();
  if (primary_ == nullptr || n_events <= 0) { return stats; }
  if (initialised_ && Changed()) { Initialize(); }
  if (!refusal_.empty()) { g4gpu::g4::Refuse("the run is refused", refusal_.c_str()); }
  if (icru90_of_tables_ != G4EmParameters::Instance()->UseICRU90Data()) {
    g4gpu::g4::Refuse("G4EmParameters::SetUseICRU90Data after Initialize()", "The tables are made with the other choice: set it before, or say /run/physicsModified after.");
  }
  if (stepping_action_ != nullptr && G4SDManager::GetSDMpointer()->Scorers().empty()) {
    g4gpu::g4::Refuse("a G4UserSteppingAction and no scored volume", "It is called once an event for each volume with a scorer, so it would never be "
                      "called. Give the volume that it asks for a G4MultiFunctionalDetector with a G4PSEnergyDeposit, as examples/B1 does.");
  }
  const auto loop_t0 = std::chrono::steady_clock::now();

  // Only pay for the per-event chain if something wants it: a user action, or a scorer with a
  // filter. The filtered totals are reset here rather than in the sink, because a scorer
  // object outlives a run and its accumulator has to start each run empty.
  bool any_filtered = false;
  for (G4VPrimitiveScorer* ps : G4SDManager::GetSDMpointer()->Scorers()) {
    ps->filtered_total = 0;
    ps->filtered_total_sq = 0;
    if (ps->IsFiltered()) { any_filtered = true; }
  }
  std::vector<G4double> unit(from_.size(), 1.0);
  for (std::size_t s = 0; any_filtered && s < unit.size(); ++s) { unit[s] = ScoreUnit(static_cast<G4int>(s)); }
  std::unique_ptr<ActionSink> sink;
  if (event_action_ != nullptr || stepping_action_ != nullptr || any_filtered || (recording_ != nullptr && every_event_)) {
    sink.reset(new ActionSink(event_action_.get(), stepping_action_.get(), slot_pv_, slot_mat_, from_, unit, recording_, &current_event_, maps_.get()));
  }

  // ---- the primaries, made as the engine asks for them
  EventEnds ends;
  GeneratorFeed feed(*this, n_events, ends);
  int first_of_all = 0;
  feed.Take(0, 1, &first_of_all);
  if (first_of_all == 0) {
    std::printf(
        "\nFATAL: the primary generator produced no primaries.\n"
        "  GeneratePrimaries is called once per event and must add at least one vertex -\n"
        "  usually fParticleGun->GeneratePrimaryVertex(anEvent). A generator that only\n"
        "  configures the gun and returns leaves nothing to transport.\n");
    std::exit(2);
  }
  if (shares != nullptr) { shares->assign(1, n_events); }

  // Stage 1 is a partner for comparisons and not Geant4's QBBC, so a run in it says so where its answer is read.
  // The variable's first letter decides, as in the engine; any other value is not passed over in silence, because
  // the run would carry the label of physics that it did not have.
  {
    using g4gpu::had::HadronicStage;
    HadronicStage stage = engine_->GetHadronicStage();
    const char* env = std::getenv("G4GPU_HADRONIC_STAGE");
    if (env != nullptr && env[0] == 'f') {
      stage = HadronicStage::kFinal;
    } else if (env != nullptr && env[0] == 's') {
      stage = HadronicStage::kStage1;
    } else if (env != nullptr && env[0] != '\0' && !stage_env_warned_) {
      std::printf("WARNING: G4GPU_HADRONIC_STAGE=\"%s\" is neither final nor stage1; the program's setting (%s) is used\n",
                  env, stage == HadronicStage::kFinal ? "final" : "stage1");
      stage_env_warned_ = true;
    }
    if (stage == HadronicStage::kStage1) {
      std::printf("HADRONIC STAGE 1, NOT GEANT4'S QBBC: neutrons do not react inelastically, and a stopped pi-, K- or mu- "
                  "decays instead of being captured\n");
    }
  }

  // Where every event is one primary of weight 1 and every scorer one slot, the engine's own sums are the answer, as they always were. Whether a later
  // window has others nobody knows yet, so the book is always there; until it has something to do it passes the events on.
  EventBook book(ends, !shared_.empty() || split_, from_, sink.get(), sums, sums_sq);
  g4gpu::host::EventSink* const to = &book;

  TakeSeeds();  // also what BeginOfRunAction has set, or GeneratePrimaries for the first event: the later ones are made while the run goes
  // stream_pos_, and then advanced by what this run consumed. This is the whole of what makes
  // a second BeamOn in one process an independent sample rather than a repeat: the device
  // streams carry on from where the last run left them, exactly as CLHEP's engine does for the
  // primaries on the host. See the note on stream_pos_.
  stats = engine_->BeamOn(n_events, feed, (static_cast<unsigned long long>(seed2_) << 32) | seed_, sums,
                          sums_sq, traj, to, stream_pos_);
  book.Finish(n_events);
  stream_pos_ += feed.made();
  const std::vector<double>& v = engine_->voxel_scores();
  if (!v.empty()) { run_voxel_scores_ = v; }

  // A filtered scorer's total is what Accept() accumulated, not what the device summed. Done
  // here rather than in BeamOn so that every caller sees the same number for the same scorer -
  // the builder reads these sums directly and would otherwise show the unfiltered total while
  // the generated project showed the filtered one.
  const auto& scorers = G4SDManager::GetSDMpointer()->Scorers();
  for (std::size_t i = 0; i < scorers.size() && i < sums.size(); ++i) {
    if (!scorers[i]->IsFiltered()) { continue; }
    // Back to MeV, in which the sums of a run are for every scorer.
    const G4double back = (unit[i] > 0) ? 1 / unit[i] : 0;
    sums[i] = scorers[i]->filtered_total * back;
    sums_sq[i] = scorers[i]->filtered_total_sq * back * back;
  }
  stats.event_loop_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - loop_t0)
          .count();
  return stats;
}



inline void G4RunManager::BeamOn(G4int n_events, const char* macro, G4int n_select) {
  (void)n_select;
  if (macro != nullptr && macro[0] != 0) {
    g4gpu::g4::Refuse("BeamOn with a macro for each event", "The events of a run are on the card all at once: there is no moment after one of them.");
  }
  if (!initialised_) {
    std::printf("\nFATAL: BeamOn before Initialize.\n");
    std::exit(2);
  }
  if (primary_ == nullptr) {
    std::printf("\nFATAL: BeamOn with no primary generator action.\n");
    std::exit(2);
  }
  if (Changed()) { Initialize(); }  // before the actions, which may ask for a mass
  run_.reset();
  if (n_events <= 0) { return; }  // Geant4's "fake run": it makes the tables, and no user action hears of it
  G4StateManager::GetStateManager()->SetNewState(G4State_GeomClosed);
  if (asked_threads_ > 1) { std::printf("%d threads were asked for: the engine uses the card, and one thread calls the program's classes\n", asked_threads_); }
  if (run_action_ != nullptr) { run_.reset(run_action_->GenerateRun()); }
  if (run_ == nullptr) { run_.reset(new G4Run); }
  run_->SetRunID(run_id_);
  run_->SetNumberOfEventToBeProcessed(n_events);
  if (run_action_ != nullptr) { run_action_->BeginOfRunAction(run_.get()); }
  // A plain G4Run only counts. Then the engine need not give the events one by one, where nobody else asks for them.
  const G4Run& run = *run_;
  const G4bool plain = typeid(run) == typeid(G4Run);
  recording_ = run_.get();
  every_event_ = !plain;

  // The run. RunEvents generates the primaries per event, creates the per-event sink, and
  // accumulates the per-cell voxel array; see it for why all of that lives there.
  const auto stats = RunEvents(n_events, run_->score_sum, run_->score_sum_sq);
  recording_ = nullptr;
  last_stats_ = stats;
  // What a RunAction divides by. When this was lost, example B1 returned silently on a count of zero and exited 0 having printed nothing at all.
  if (plain && run_->GetNumberOfEvent() == 0) { for (G4int i = 0; i < n_events; ++i) { run_->RecordEvent(nullptr); } }

  // Hand the totals back to the scorer objects, so a RunAction reads them where a Geant4
  // user expects to. RunEvents has already substituted a filtered scorer's own accumulation
  // into the sums, so this is a copy rather than a choice.
  auto& scorers = G4SDManager::GetSDMpointer()->Scorers();
  for (std::size_t i = 0; i < scorers.size() && i < run_->score_sum.size(); ++i) {
    // In the scorer's own quantity: MeV, and Gy for a G4PSDoseDeposit. Until V1132 the dose scorer gave MeV under the name of Gy,
    // and the projects that the builder wrote divided by the mass themselves. Those would divide twice now, so the line says it.
    const G4double unit = ScoreUnit(static_cast<G4int>(i));
    scorers[i]->total = run_->score_sum[i] * unit;
    scorers[i]->total_sq = run_->score_sum_sq[i] * unit * unit;
    if (scorers[i]->GetQuantity() == G4ScoreQuantity::kDoseDeposit) {
      const G4double mass_kg = ScoredMass(static_cast<G4int>(i));
      if (mass_kg <= 0 && run_->score_sum[i] > 0) {
        g4gpu::g4::Refuse("a G4PSDoseDeposit in a volume whose mass came out as zero", "There is no dose to give. Use a G4PSEnergyDeposit.");
      }
      std::printf("dose scorer \"%s\": %.6g Gy = %.6g MeV in %.6g kg (its total is in Gy since V1132; a project that the builder wrote before\n"
                  "      divides by the mass once more in its RunAction: save it again)\n",
                  scorers[i]->GetName().c_str(), scorers[i]->total, run_->score_sum[i], mass_kg);
    }
    // A 3D scorer also gets its hits map - the per-cell array the kernels filled, accumulated
    // over every sub-run. The whole pool is handed over rather than the slice belonging to
    // this scorer's volume: the cell index is global across voxel volumes, so a caller keys
    // by the index the geometry gives it and does not have to know about offsets. Cells
    // outside this scorer's volumes are zero, having never been written.
    //
    // Unfiltered by Accept(): the map is per cell and the hook is per event, so there is no
    // correspondence to apply. A filtered 3D scorer's total and its cells therefore describe
    // different things, and the header says so.
    if (auto* d3 = dynamic_cast<G4PSEnergyDeposit3D*>(scorers[i])) {
      d3->cells = run_voxel_scores_;
    }
  }

  if (run_action_ != nullptr) { run_action_->EndOfRunAction(run_.get()); }
  ++run_id_;
  G4StateManager::GetStateManager()->SetNewState(G4State_Idle);
}

inline G4double G4RunManager::ScoredMass(G4int scorer_index) const {
  // Answered from the cache when it can be. Not an optimisation: the GUI asks for this once
  // per scorer per frame to label its readout, the overlapped branch of own_mass is a 200,000-sample
  // Monte Carlo, and it prints a note when it runs. Uncached, that note repeated at the frame
  // rate and read like an error.
  const std::size_t si = static_cast<std::size_t>(scorer_index);
  if (scorer_index >= 0 && si < mass_cache_.size() && mass_cache_[si] >= 0) {
    return mass_cache_[si];
  }
  if (scorer_index < 0 || si >= from_.size()) { return 0; }
  G4double mass_kg = 0;
  int cut = 0;
  const std::vector<int>& slots = from_[si];
  for (std::size_t i = 0; i < scene_.volumes.size(); ++i) {
    if (std::find(slots.begin(), slots.end(), scene_.volumes[i].score_index) == slots.end()) { continue; }
    const g4gpu::g4::OwnMass m = g4gpu::g4::own_mass(scene_, static_cast<int>(i));
    mass_kg += m.kg;
    if (m.own_mm3 == m.solid_mm3 || ++cut > 1) { continue; }
    if (m.in == 0) {
      std::printf("volume %d is a voxel grid with cells that are not in the scene: %.6g mm3 of %.6g mm3 count for its scored mass.\n", static_cast<int>(i), m.own_mm3, m.solid_mm3);
      continue;
    }
    std::printf(
        "volume %d is overlapped by a higher layer, so its scored mass is the region it owns,\n"
        "  not its whole shape: %.6g mm3 of %.6g mm3 (%d of %d samples in it), +/- %.2f%%.\n"
        "  This is not a problem - a higher layer winning where two volumes overlap is what\n"
        "  the layer model is for - and the dose below already uses this mass.\n",
        static_cast<int>(i), m.own_mm3, m.solid_mm3, m.own, m.in, (m.own > 0) ? 100.0 * std::sqrt((1.0 - static_cast<G4double>(m.own) / m.in) / m.own) : 0.0);
  }
  if (cut > 1) { std::printf("  So are %d more volumes of the same scorer.\n", cut - 1); }
  if (scorer_index >= 0) {
    if (si >= mass_cache_.size()) { mass_cache_.resize(si + 1, -1.0); }
    mass_cache_[si] = mass_kg;
  }
  return mass_kg;
}
