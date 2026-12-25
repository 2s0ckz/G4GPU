// Physics lists: G4VUserPhysicsList, G4VModularPhysicsList, G4VPhysicsConstructor.
//
// A Geant4 example chooses its physics by handing the run manager a list, and B1 hands it
// QBBC. The list is not decoration here - it decides which processes the device stepper runs,
// through g4gpu::ProcessFlags - but it is coarser than Geant4's: a list here is a set of
// switches, not a registry of process objects with their own models and tables. What the
// switches do is in src/physics/stepper.cuh; which models implement them is a property of
// this codebase, not of the list.
//
// Where a Geant4 list promises physics this transport does not have, the class says so out
// loud at construction. QBBC's hadronic component is the case that matters: B1's run1.mac
// fires 210 MeV protons through it, and a run that silently transported them as something
// else would be the worst possible outcome.
#pragma once
#include <cstdio>
#include <memory>
#include <string>
#include <typeinfo>
#include <vector>
#include "g4/G4Refusal.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Threading.hh"  // as in Geant4's header: a main program asks for the cores without naming it
#include "g4/G4Types.hh"
#include "physics/scene.cuh"

/// A component of a modular list. Geant4's G4VPhysicsConstructor builds processes; here it
/// turns switches on.
class G4VPhysicsConstructor {
 public:
  explicit G4VPhysicsConstructor(const G4String& name = "") : name_(name) {}
  virtual ~G4VPhysicsConstructor() = default;

  const G4String& GetPhysicsName() const { return name_; }
  void SetVerboseLevel(G4int v) { verbose_ = v; }
  G4int GetVerboseLevel() const { return verbose_; }

  /// Geant4's two build methods. FINAL, so that a constructor of the user's own does not compile: the processes are kernels on the
  /// card and no process object is ever asked. Until V1133 an override compiled and was never called. For a study without one
  /// of the processes there is G4RunManager::SetProcesses.
  virtual void ConstructParticle() final {}
  virtual void ConstructProcess() final {}

  /// What this component switches on. ORed into the list's flags.
  virtual void Apply(g4gpu::ProcessFlags& f) const { (void)f; }

 private:
  G4String name_;
  G4int verbose_ = 0;
};

/// The EM standard process set: what B1 actually runs, and what this transport is validated
/// against - see docs/RESULT.md.
class G4EmStandardPhysics : public G4VPhysicsConstructor {
 public:
  explicit G4EmStandardPhysics(G4int ver = 1, const G4String& name = "G4EmStandard")
      : G4VPhysicsConstructor(name) {
    SetVerboseLevel(ver);
  }

  void Apply(g4gpu::ProcessFlags& f) const override {
    f.photoelectric = true;
    f.compton = true;
    f.rayleigh = true;
    f.pair_production = true;
    f.bremsstrahlung = true;
    f.annihilation = true;
    f.multiple_scattering = true;
  }
};

/// The option4 variant has other models in Geant4 (Livermore, Penelope, Goudsmit-Saunderson). They are not here, and a run
/// with the standard ones under this name would be taken for an option4 result.
class G4EmStandardPhysics_option4 : public G4EmStandardPhysics {
 public:
  explicit G4EmStandardPhysics_option4(G4int ver = 1)
      : G4EmStandardPhysics(ver, "G4EmStandard_opt4") {
    g4gpu::g4::Refuse("G4EmStandardPhysics_option4", "Its models are not here yet. G4EmStandardPhysics is what there is, inside QBBC.");
  }
};

class G4VUserPhysicsList {
 public:
  virtual ~G4VUserPhysicsList() = default;

  /// Final for the reason given at G4VPhysicsConstructor.
  virtual void ConstructParticle() final {}
  virtual void ConstructProcess() final {}
  /// Cuts are set in the constructor of the list, or by the run manager; this hook of Geant4's would not be called.
  virtual void SetCuts() final {}

  void SetVerboseLevel(G4int v) { verbose_ = v; }
  G4int GetVerboseLevel() const { return verbose_; }

  /// Whether the list is one whose physics the kernels are. A modular list put together by the user is not: the hadronic
  /// physics runs whatever it registers, so a list with electromagnetic physics alone would get all of QBBC.
  virtual G4bool IsWhole() const { return true; }

  /// Geant4's default production cut, applied to every particle and region.
  void SetDefaultCutValue(G4double c) {
    default_cut_ = c;
    cut_set_ = true;
    for (G4double& of : cut_of_) { of = c; }
  }
  G4double GetDefaultCutValue() const { return default_cut_; }
  G4bool HasCutValue() const { return cut_set_; }

  /// The cut of one particle, as in Geant4: gamma, e-, e+ and proton have one each. The kernels have one range for all four, so
  /// a list whose four are not alike is refused when the run begins. (Until V1133 the last call set all of them.)
  void SetCutValue(G4double c, const G4String& particle) {
    static const char* const kNames[4] = {"gamma", "e-", "e+", "proton"};
    for (int i = 0; i < 4; ++i) {
      if (particle == kNames[i]) {
        cut_of_[i] = c;
        cut_set_ = true;
        if (HasOneCut()) { default_cut_ = c; }
      }
    }
  }
  G4bool HasOneCut() const { return cut_of_[1] == cut_of_[0] && cut_of_[2] == cut_of_[0] && cut_of_[3] == cut_of_[0]; }
  void SetCutsWithDefault() {}
  void DumpCutValuesTable(G4int = 0) {}

  /// The switches this list asks the stepper for.
  virtual g4gpu::ProcessFlags Flags() const = 0;

 private:
  G4double default_cut_ = 0.7 * mm;
  G4double cut_of_[4] = {0.7 * mm, 0.7 * mm, 0.7 * mm, 0.7 * mm};
  G4bool cut_set_ = false;
  G4int verbose_ = 0;
};

class G4VModularPhysicsList : public G4VUserPhysicsList {
 public:
  void RegisterPhysics(G4VPhysicsConstructor* c) {
    if (c == nullptr) { return; }
    if (typeid(*c) != typeid(G4EmStandardPhysics)) {
      std::printf("\nRegisterPhysics(\"%s\"):", c->GetPhysicsName().c_str());
      g4gpu::g4::Refuse("a physics constructor that is not of this port", "Its processes would not run. What runs is QBBC, all of it.");
    }
    parts_.emplace_back(c);
  }
  G4bool IsWhole() const override { return false; }
  G4int GetNumberOfPhysicsConstructor() const { return static_cast<G4int>(parts_.size()); }
  const G4VPhysicsConstructor* GetPhysics(G4int i) const {
    return (i >= 0 && i < static_cast<G4int>(parts_.size())) ? parts_[i].get() : nullptr;
  }

  /// Every registered component's switches, ORed. Nothing is on that no component asked for,
  /// so an empty list transports nothing and says so when the run produces no interactions.
  g4gpu::ProcessFlags Flags() const override {
    g4gpu::ProcessFlags f{};
    f.photoelectric = f.compton = f.rayleigh = f.pair_production = false;
    f.bremsstrahlung = f.annihilation = f.multiple_scattering = false;
    for (const auto& p : parts_) { p->Apply(f); }
    return f;
  }

 private:
  std::vector<std::unique_ptr<G4VPhysicsConstructor>> parts_;
};
