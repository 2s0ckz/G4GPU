// The electromagnetic changes of 11.5.0 that G4GPU has to write (docs/G4_1150_DIFF.md, section 3.4), asked of the
// running Geant4 on a prescribed random sequence. tests/test_em_1150.cu replays every call.
//
//   dump_em ref/oracle        writes em1150_single.csv and its like; built with 11.1.1 it writes em1110_*, so the
//                             same test holds the 11.1.1 form too
//
//   single.csv   G4WentzelOKandVIxSection::SampleSingleScattering: per cell the accepted calls and the mean angle,
//                   and single_calls.csv the first calls one by one
//   muon.csv     G4MuBetheBlochModel: delta-ray cross section, dE/dx and SampleSecondaries around 250 MeV
//   lambda.csv   the lambda tables of muBrems and muPairProd, between their nodes
//   pair.csv     G4MuPairProductionModel::SampleSecondaries in materials of one element
//   scatter.csv  G4WentzelVIModel::SampleScattering after a step taken with the model's own functions
//   ion.csv      the energy an ion loses along a step, fluctuations off, beside the loss before
//                   CorrectionsAlongStep; and He3's charge squared
//   lepton.csv   electronNuclear and muonNuclear: a length drawn at one energy, PostStepDoIt at a lower one
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "CLHEP/Random/RandomEngine.h"
#include "G4Box.hh"
#include "G4CrossSectionDataStore.hh"
#include "G4DynamicParticle.hh"
#include "G4EmParameters.hh"
#include "G4HadronicProcess.hh"
#include "G4IonTable.hh"
#include "G4IonisParamMat.hh"
#include "G4LogicalVolume.hh"
#include "G4Navigator.hh"
#include "G4NistManager.hh"
#include "G4NucleiProperties.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleChangeForLoss.hh"
#include "G4ParticleTable.hh"
#include "G4PhysicalConstants.hh"
#include "G4PhysicsTable.hh"
#include "G4ProcessManager.hh"
#include "G4RunManager.hh"
#include "G4StateManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4TouchableHistory.hh"
#include "G4Track.hh"
#include "G4TransportationManager.hh"
#include "G4VEmModel.hh"
#include "G4VEnergyLossProcess.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "G4WentzelOKandVIxSection.hh"
#include "QBBC.hh"
#include "G4ParticleChangeForMSC.hh"
// The state of a step stands in private members of the models.
#define private public
#define protected public
#include "G4VMscModel.hh"
#include "G4VMultipleScattering.hh"
#include "G4WentzelVIModel.hh"
#undef private
#undef protected

namespace {

class Tape : public CLHEP::HepRandomEngine {
 public:
  void Start(std::uint64_t s) { fState = s; fCount = 0; }
  long Count() const { return fCount; }
  double flat() override {
    ++fCount;
    std::uint64_t x = (fState += 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    const double u = double(x >> 11) * (1.0 / 9007199254740992.0);
    return u > 0.0 ? u : 1.0 / 18014398509481984.0;
  }
  void flatArray(const int n, double* v) override { for (int i = 0; i < n; ++i) { v[i] = flat(); } }
  void setSeed(long, int) override {}
  void setSeeds(const long*, int) override {}
  void saveStatus(const char*) const override {}
  void restoreStatus(const char*) override {}
  void showStatus() const override {}
  std::string name() const override { return "Tape"; }

 private:
  std::uint64_t fState = 0;
  long fCount = 0;
};
Tape* tape = nullptr;

/// Water below z = 0, bone above: two materials the port has with their cuts.
struct World : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* l = new G4LogicalVolume(new G4Box("w", 5 * m, 5 * m, 5 * m), nist->FindOrBuildMaterial("G4_WATER"), "w");
    auto* p = new G4LogicalVolume(new G4Box("b", 5 * m, 5 * m, 2 * m), nist->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU"), "b");
    auto* w = new G4PVPlacement(nullptr, {}, l, "w", nullptr, false, 0);
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 3 * m), p, "b", l, false, 0);
    // Slabs of one element each, for the pairs.
    double z = -2 * m;
    for (const char* name : {"G4_H", "G4_He", "G4_Li", "G4_Be", "G4_C", "G4_Pb", "G4_U"}) {
      auto* s = new G4LogicalVolume(new G4Box(name, 5 * m, 5 * m, 0.1 * m), nist->FindOrBuildMaterial(name), name);
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, z), s, name, l, false, 0);
      z -= 0.3 * m;
    }
    return w;
  }
};
struct Gun : G4VUserPrimaryGeneratorAction { void GeneratePrimaries(G4Event*) override {} };
struct Actions : G4VUserActionInitialization { void Build() const override { SetUserAction(new Gun); } };

std::string dir;
std::FILE* Open(const char* name) {
  const std::string path = dir + "/em" + std::to_string(G4VERSION_NUMBER / 10) + "0_" + name;
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) { std::printf("cannot write %s\n", path.c_str()); std::exit(1); }
  std::fprintf(f, "# Geant4 %d, ref/version_diff/dump_em.cc\n", G4VERSION_NUMBER);
  return f;
}

G4ParticleDefinition* Particle(const std::string& n) {
  if (n == "C12") { return G4IonTable::GetIonTable()->GetIon(6, 12, 0.0); }
  if (n == "O16") { return G4IonTable::GetIonTable()->GetIon(8, 16, 0.0); }
  if (n == "Fe56") { return G4IonTable::GetIonTable()->GetIon(26, 56, 0.0); }
  return G4ParticleTable::GetParticleTable()->FindParticle(n);
}
G4VProcess* Process(const G4ParticleDefinition* p, const std::string& name) {
  auto* l = p->GetProcessManager()->GetProcessList();
  for (int k = 0; k < int(l->size()); ++k) {
    if ((*l)[k]->GetProcessName() == name) { return (*l)[k]; }
  }
  std::printf("no process %s\n", name.c_str());
  std::exit(1);
}

struct Bench {
  G4Track* track = nullptr;
  G4Step* step = nullptr;
  Bench(const G4ParticleDefinition* p, double e, double z) {
    const G4ThreeVector where(0, 0, z), to(0, 0, 1);
    track = new G4Track(new G4DynamicParticle(p, to, e), 0.0, where);
    auto* nav = G4TransportationManager::GetTransportationManager()->GetNavigatorForTracking();
    nav->LocateGlobalPointAndSetup(where, &to, false);
    G4TouchableHandle h(nav->CreateTouchableHistory());
    track->SetTouchableHandle(h);
    track->SetNextTouchableHandle(h);
    track->SetTrackStatus(fAlive);
    track->IncrementCurrentStepNumber();
    step = new G4Step;
    track->SetStep(step);
    step->InitializeStep(track);
    const G4LogicalVolume* l = h->GetVolume()->GetLogicalVolume();
    for (G4StepPoint* s : {step->GetPreStepPoint(), step->GetPostStepPoint()}) {
      s->SetMaterial(l->GetMaterial());
      s->SetMaterialCutsCouple(l->GetMaterialCutsCouple());
      s->SetSafety(1 * m);
      s->SetStepStatus(fPostStepDoItProc);
    }
  }
  ~Bench() { delete step; delete track; }
};

// ------------------------------------------------------------------------------------------------ single scattering
void Single() {
  std::FILE* f = Open("single.csv");
  std::FILE* g = Open("single_calls.csv");
  std::fprintf(f, "cell,particle,energy_MeV,Z,inv_a23,cut_MeV,target_mass_MeV,from,cos_min,cos_max,elec_ratio,n,accepted,sum_1mcos\n");
  std::fprintf(g, "cell,call,draws,x,y,one_minus_cos\n");
  struct Beam { const char* name; std::vector<double> e; };
  const std::vector<Beam> beams = {{"e-", {200, 1000, 10000}}, {"e+", {200, 1000}}, {"mu-", {10, 150, 1000}},
                                   {"proton", {10, 150, 1000, 10000}}, {"C12", {1200, 3480, 12000}}, {"alpha", {400}}};
  auto* nist = G4NistManager::Instance();
  int cell = 0;
  for (const Beam& b : beams) {
    G4ParticleDefinition* p = Particle(b.name);
    for (const double e : b.e) {
      for (const int z : {1, 6, 8, 82}) {
        const G4Material* mat = nist->FindOrBuildMaterial(z == 6 ? "G4_C" : z == 82 ? "G4_Pb" : "G4_WATER");
        // Two callers. G4WentzelVIModel: from the angle its small deflections cover to the largest the nuclear size
        // allows, the element's mean mass. G4eCoulombScatteringModel: from there to 180 degrees, the isotope's mass.
        for (const bool msc : {true, false}) {
          auto* x = new G4WentzelOKandVIxSection(true);
          x->Initialise(p, -1.0);
          x->SetupParticle(p);
          const double cut = 0.3;
          x->SetupKinematic(e, mat);
          const double nuclear = x->SetupTarget(z, cut);
          double mass = z == 1 ? proton_mass_c2 : nist->GetAtomicMassAmu(z) * amu_c2;
          double lo = msc ? 1.0 - 0.05 * (1.0 - nuclear) : nuclear, hi = msc ? nuclear : -1.0;
          if (z == 1 && std::string(b.name) == "proton") { hi = std::max(hi, 0.0); }
          if (!(lo > hi)) { delete x; continue; }
          const double xn = x->ComputeNuclearCrossSection(lo, hi), xe = x->ComputeElectronCrossSection(lo, hi);
          const double ratio = xe / (xn + xe);
          if (!msc) {
            mass = G4NucleiProperties::GetNuclearMass(z == 1 ? 1 : z == 6 ? 12 : z == 8 ? 16 : 208, z);
            x->SetTargetMass(mass);
          }
          const int n = 100000;
          int accepted = 0;
          double sum = 0;
          for (int i = 0; i < n; ++i) {
            tape->Start((std::uint64_t(cell) << 32) + i);
            const G4ThreeVector& v = x->SampleSingleScattering(lo, hi, ratio);
            // 1 - cos from the sine: the cosine of a small angle has lost it.
            const double s2 = v.perp2(), omc = v.z() > 0 ? s2 / (1 + v.z()) : 1 - v.z();
            if (tape->Count() == 4 || (ratio <= 0 && tape->Count() == 3)) { ++accepted; }
            sum += omc;
            if (i < 60) { std::fprintf(g, "%d,%d,%ld,%.17g,%.17g,%.17g\n", cell, i, tape->Count(), v.x(), v.y(), omc); }
          }
          std::fprintf(f, "%d,%s,%.17g,%d,%.17g,%.17g,%.17g,%s,%.17g,%.17g,%.17g,%d,%d,%.17g\n", cell, b.name, e, z,
                       mat->GetIonisation()->GetInvA23(), cut, mass, msc ? "msc" : "coulomb", lo, hi, ratio, n, accepted, sum);
          ++cell;
          delete x;
        }
      }
    }
  }
  std::fclose(f);
  std::fclose(g);
}

// ------------------------------------------------------------------------------------------------ muon delta rays
void Muon() {
  std::FILE* f = Open("muon.csv");
  std::fprintf(f, "kind,particle,material,energy_MeV,cut_MeV,call,draws,value,x,y,z\n");
  for (const char* name : {"mu-", "mu+"}) {
    auto* p = Particle(name);
    auto* proc = dynamic_cast<G4VEnergyLossProcess*>(Process(p, "muIoni"));
    G4VEmModel* model = proc->EmModel(1);
    for (const double z : {-1.0 * m, 3.0 * m}) {
      for (const double e : {1.0, 10.0, 50.0, 100.0, 200.0, 249.0, 250.0, 251.0, 300.0, 1000.0, 1e4, 1e5}) {
        for (const double cut : {0.05, 0.35, 1.0, 5.0}) {
          Bench t(p, e, z);
          const G4MaterialCutsCouple* c = t.track->GetMaterialCutsCouple();
          const char* mat = c->GetMaterial()->GetName().c_str();
          std::fprintf(f, "xs,%s,%s,%.17g,%.17g,0,0,%.17g,0,0,0\n", name, mat, e, cut,
                       model->CrossSectionPerVolume(c->GetMaterial(), p, e, cut, DBL_MAX) * mm);
          std::fprintf(f, "dedx,%s,%s,%.17g,%.17g,0,0,%.17g,0,0,0\n", name, mat, e, cut,
                       model->ComputeDEDXPerVolume(c->GetMaterial(), p, e, cut) / (MeV / mm));
          if (name[2] == '+' || z > 0) { continue; }
          G4ForceCondition force = NotForced;
          proc->StartTracking(t.track);
          proc->PostStepGetPhysicalInteractionLength(*t.track, 0.0, &force);
          auto* change = static_cast<G4ParticleChangeForLoss*>(proc->PostStepDoIt(*t.track, *t.step));
          for (int i = 0; i < change->GetNumberOfSecondaries(); ++i) { delete change->GetSecondary(i); }
          change->Clear();
          for (int i = 0; i < 300; ++i) {
            // The acceptance is 1 but for a per cent, so a call says something only when its second number is near 1.
            // The seeds are searched for such numbers; the replay does the same.
            std::uint64_t seed = (std::uint64_t(i) << 24) + std::uint64_t(e * 16) * 64 + std::uint64_t(cut * 20);
            for (double u = 0; u < 0.98;) { tape->Start(++seed); tape->flat(); u = tape->flat(); }
            tape->Start(seed);
            std::vector<G4DynamicParticle*> out;
            change->InitializeForPostStep(*t.track);
            model->SampleSecondaries(&out, c, t.track->GetDynamicParticle(), cut, DBL_MAX);
            if (out.empty()) { continue; }
            const G4ThreeVector d = out[0]->GetMomentumDirection();
            std::fprintf(f, "delta,%s,%s,%.17g,%.17g,%d,%ld,%.17g,%.17g,%.17g,%.17g\n", name, mat, e, cut, i, tape->Count(),
                         out[0]->GetKineticEnergy(), d.x(), d.y(), d.z());
            for (auto* q : out) { delete q; }
          }
        }
      }
    }
  }
  std::fclose(f);
}

// ------------------------------------------------------------------------------------------------ lambda tables
void Lambda() {
  std::FILE* f = Open("lambda.csv");
  std::fprintf(f, "process,material,energy_MeV,lambda_per_mm\n");
  auto* p = Particle("mu+");
  for (const char* name : {"muBrems", "muPairProd"}) {
    auto* proc = dynamic_cast<G4VEnergyLossProcess*>(Process(p, name));
    for (const double z : {-1.0 * m, 3.0 * m}) {
      Bench t(p, 1000, z);
      const auto* c = t.track->GetMaterialCutsCouple();
      const G4PhysicsVector* v = (*proc->LambdaTable())[c->GetIndex()];
      for (double e = 101; e < 5e7; e *= 1.07) {
        std::fprintf(f, "%s,%s,%.17g,%.17g\n", name, c->GetMaterial()->GetName().c_str(), e, v->Value(e) * mm);
      }
    }
  }
  std::fclose(f);
}

// ------------------------------------------------------------------------------------------------ multiple scattering
void Scatter() {
  std::FILE* f = Open("scatter.csv");
  std::fprintf(f, "particle,material,energy_MeV,eff_MeV,cut_MeV,lat,true_path,z_path,lambda_eff,omc_min,omc_nuc,xtsec,single,call,draws,"
                  "x,y,omc,dx,dy,dz\n");
  struct Beam { const char* name; std::vector<double> e; };
  const std::vector<double> heavy = {0.001, 0.01, 0.1, 1, 5, 30, 150, 1000, 1e4, 1e6};
  for (const Beam& b : {Beam{"mu-", heavy}, Beam{"mu+", heavy}, Beam{"pi-", heavy}, Beam{"kaon+", heavy}, Beam{"anti_proton", heavy},
                        Beam{"proton", heavy}, Beam{"e-", {150, 1000, 1e4}}, Beam{"e+", {150, 1000}}}) {
    auto* p = Particle(b.name);
    auto* msc = dynamic_cast<G4VMultipleScattering*>(Process(p, "msc"));
    G4WentzelVIModel* model = nullptr;
    for (int k = 0; k < 3; ++k) {
      if (auto* w = dynamic_cast<G4WentzelVIModel*>(msc->EmModel(k))) { model = w; }
    }
    if (!model) { std::printf("no G4WentzelVIModel for %s\n", b.name); std::exit(1); }
    for (const double z : {-1.0 * m, 3.0 * m, -3.5 * m}) {
      for (const double e : b.e) {
        for (const double share : {1e30, 0.05}) {
          for (const double face : {1.0, 0.6, 0.02}) {
            Bench t(p, e, z);
            const auto* c = t.track->GetMaterialCutsCouple();
            t.step->GetPreStepPoint()->SetStepStatus(fGeomBoundary);
            t.step->GetPreStepPoint()->SetSafety(0);
            msc->StartTracking(t.track);
            model->SetCurrentCouple(c);
            double geom = std::min(1e30, share * model->GetRange(p, e, c));
            model->ComputeTruePathLengthLimit(*t.track, geom);
            model->ComputeTrueStepLength(face * geom);
            for (int i = 0; i < 12; ++i) {
              // As the sums leave it: the element set up last is part of the state.
              const G4Material* mat = c->GetMaterial();
              model->wokvi->SetupTarget(mat->GetElement(G4int(mat->GetNumberOfElements()) - 1)->GetZasInt(),
                                        (*model->currentCuts)[model->currentMaterialIndex]);
              tape->Start((std::uint64_t(i) << 20) + 17);
              const G4ThreeVector old(0, 0, 1);
              model->fParticleChange->ProposeMomentumDirection(old);
              const G4ThreeVector d = model->SampleScattering(old, 0.0);
              const G4ThreeVector v = *model->fParticleChange->GetProposedMomentumDirection();
              const double omc = v.z() > 0 ? v.perp2() / (1 + v.z()) : 1 - v.z();
              std::fprintf(f, "%s,%s,%.17g,%.17g,%.17g,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,%ld,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                           b.name, c->GetMaterial()->GetName().c_str(), e, model->effKinEnergy,
                           (*model->currentCuts)[model->currentMaterialIndex], model->latDisplasment ? 1 : 0, model->tPathLength,
                           model->zPathLength, std::min(model->lambdaeff, 1e30), 1 - model->cosThetaMin, 1 - model->cosTetMaxNuc,
                           model->xtsec, model->singleScatteringMode ? 1 : 0, i, tape->Count(), v.x(), v.y(), omc, d.x(), d.y(), d.z());
            }
          }
        }
      }
    }
  }
  std::fclose(f);
}

// ------------------------------------------------------------------------------------------------ pairs
void Pair() {
  std::FILE* f = Open("pair.csv");
  std::fprintf(f, "Z,energy_MeV,cut_MeV,call,draws,electron_MeV,positron_MeV,x,y,muon_MeV\n");
  auto* p = Particle("mu+");
  auto* proc = dynamic_cast<G4VEnergyLossProcess*>(Process(p, "muPairProd"));
  for (int k = 0; k < 7; ++k) {
    for (const double e : {1500.0, 1e4, 1e6}) {
      Bench t(p, e, -2 * m - k * 0.3 * m);
      const auto* c = t.track->GetMaterialCutsCouple();
      G4ForceCondition force = NotForced;
      proc->StartTracking(t.track);
      proc->PostStepGetPhysicalInteractionLength(*t.track, 0.0, &force);
      auto* change = static_cast<G4ParticleChangeForLoss*>(proc->PostStepDoIt(*t.track, *t.step));
      for (int i = 0; i < change->GetNumberOfSecondaries(); ++i) { delete change->GetSecondary(i); }
      change->Clear();
      const double cut = 1.0;
      for (int i = 0; i < 100; ++i) {
        tape->Start((std::uint64_t(i) << 20) + 3);
        std::vector<G4DynamicParticle*> out;
        change->InitializeForPostStep(*t.track);
        proc->EmModel(0)->SampleSecondaries(&out, c, t.track->GetDynamicParticle(), cut, DBL_MAX);
        if (out.size() != 2) { continue; }
        std::fprintf(f, "%d,%.17g,%.17g,%d,%ld,%.17g,%.17g,%.17g,%.17g,%.17g\n", c->GetMaterial()->GetElement(0)->GetZasInt(), e, cut,
                     i, tape->Count(), out[0]->GetKineticEnergy(), out[1]->GetKineticEnergy(), out[0]->GetMomentumDirection().x(),
                     out[0]->GetMomentumDirection().y(), change->GetProposedKineticEnergy());
        for (auto* q : out) { delete q; }
      }
      proc->EndTracking();
    }
  }
  std::fclose(f);
}

// ------------------------------------------------------------------------------------------------ ions along a step
void Ion() {
  std::FILE* f = Open("ion.csv");
  std::fprintf(f, "particle,Z,A,material,energy_MeV,charge_squared,step_mm,loss_before_MeV,loss_after_MeV\n");
  auto* gi = Particle("GenericIon");
  auto* base = dynamic_cast<G4VEnergyLossProcess*>(Process(gi, "ionIoni"));
  for (const char* name : {"He3", "C12", "O16", "Fe56"}) {
    G4ParticleDefinition* p = Particle(name);
    auto* proc = dynamic_cast<G4VEnergyLossProcess*>(Process(p, "ionIoni"));
    const double ratio = gi->GetPDGMass() / p->GetPDGMass();
    for (const double z : {-1.0 * m, 3.0 * m}) {
      for (const double per_n : {0.1, 0.3, 0.7, 1.0, 1.5, 1.9, 1.99, 2.01, 2.2, 3.0, 5.0, 10.0, 30.0, 100.0}) {
        const double e = per_n * p->GetAtomicMass();
        for (const double share : {0.03, 0.06, 0.1, 0.2, 0.4, 0.7}) {
          Bench t(p, e, z);
          const auto* c = t.track->GetMaterialCutsCouple();
          G4ForceCondition force = NotForced;
          G4GPILSelection sel = NotCandidateForSelection;
          proc->StartTracking(t.track);
          tape->Start(7);
          proc->PostStepGetPhysicalInteractionLength(*t.track, 0.0, &force);
          double safety = 1 * m;
          proc->AlongStepGetPhysicalInteractionLength(*t.track, 0.0, 1 * m, safety, &sel);
          const double dedx = proc->GetDEDX(e, c), range = proc->GetRange(e, c);
          const double q2 = dedx / (*base->DEDXTable())[c->GetIndex()]->Value(e * ratio);
          // AlongStepDoIt's mean loss, G4VEnergyLossProcess.cc, before CorrectionsAlongStep. A step that loses about `share`.
          const double length = share * e / dedx;
          if (length >= range) { proc->EndTracking(); continue; }
          double loss = length * dedx;
          if (loss > e * 0.02) { loss = e - proc->GetKineticEnergy(range - length, c); }
          t.step->SetStepLength(length);
          t.track->SetStepLength(length);
          auto* change = static_cast<G4ParticleChangeForLoss*>(proc->AlongStepDoIt(*t.track, *t.step));
          std::fprintf(f, "%s,%d,%d,%s,%.17g,%.17g,%.17g,%.17g,%.17g\n", name, p->GetAtomicNumber(), p->GetAtomicMass(),
                       c->GetMaterial()->GetName().c_str(), e, q2, length, loss, change->GetLocalEnergyDeposit());
          change->Clear();
          proc->EndTracking();
        }
      }
    }
  }
  std::fclose(f);
}

// ------------------------------------------------------------------------------------------------ lepto-nuclear
void Lepton() {
  std::FILE* f = Open("lepton.csv");
  std::fprintf(f, "particle,material,pre_MeV,post_MeV,xs_pre_per_mm,xs_post_per_mm,call,draws,target_Z,target_A\n");
  struct Row { const char *particle, *process; double pre, post; };
  for (const Row& r : {Row{"e-", "electronNuclear", 300, 170}, Row{"e+", "positronNuclear", 1000, 700},
                       Row{"e-", "electronNuclear", 130, 90}, Row{"mu-", "muonNuclear", 5000, 3000},
                       Row{"mu+", "muonNuclear", 500, 300}}) {
    auto* p = Particle(r.particle);
    auto* proc = dynamic_cast<G4HadronicProcess*>(Process(p, r.process));
    for (const double z : {-1.0 * m, 3.0 * m}) {
      for (int i = 0; i < 400; ++i) {
        Bench t(p, r.pre, z);
        const G4Material* mat = t.track->GetMaterial();
        proc->StartTracking(t.track);
        G4ForceCondition force = NotForced;
        tape->Start(5);
        proc->PostStepGetPhysicalInteractionLength(*t.track, 0.0, &force);
        G4DynamicParticle before(p, G4ThreeVector(0, 0, 1), r.pre), after(p, G4ThreeVector(0, 0, 1), r.post);
        // Before the DoIt, which reads the partial sums the store is left with.
        t.track->SetKineticEnergy(r.post);
        t.step->GetPostStepPoint()->SetKineticEnergy(r.post);
        tape->Start((std::uint64_t(i) << 20) + 11);
        G4VParticleChange* c = proc->PostStepDoIt(*t.track, *t.step);
        const long draws = tape->Count();
        for (int k = 0; k < c->GetNumberOfSecondaries(); ++k) { delete c->GetSecondary(k); }
        c->Clear();
        const auto* nucleus = proc->GetTargetNucleus();
        const int tz = nucleus->GetZ_asInt(), ta = nucleus->GetA_asInt();
        const double x0 = proc->GetCrossSectionDataStore()->ComputeCrossSection(&before, mat) * mm;
        const double x1 = proc->GetCrossSectionDataStore()->ComputeCrossSection(&after, mat) * mm;
        std::fprintf(f, "%s,%s,%.17g,%.17g,%.17g,%.17g,%d,%ld,%d,%d\n", r.particle, mat->GetName().c_str(), r.pre, r.post, x0,
                     x1, i, draws, tz, ta);
        proc->EndTracking();
      }
    }
  }
  std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("dump_em <directory>\n"); return 1; }
  dir = argv[1];
  tape = new Tape;
  tape->Start(1);
  G4Random::setTheEngine(tape);
  auto* run = new G4RunManager;
  run->SetUserInitialization(new World);
  run->SetUserInitialization(new QBBC(0));
  G4EmParameters::Instance()->SetLossFluctuations(false);
  run->SetUserInitialization(new Actions);
  run->Initialize();
  run->BeamOn(0);
  G4StateManager::GetStateManager()->SetNewState(G4State_Idle);
  Single();
  Muon();
  Lambda();
  Scatter();
  Pair();
  Ion();
  Lepton();
  std::printf("DUMP done %d\n", G4VERSION_NUMBER);
  std::fflush(stdout);
  std::_Exit(0);
}
