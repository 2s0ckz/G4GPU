// P58 (docs/RISK.md V1080): one hadronic interaction at a time, Geant4's side.
//
// WHAT IT IS FOR. P59 found lead's hadron dose above QBBC's in 27 of 30 rows (V359). A dose is a sum
// over everything; this program takes the transport away. For one projectile, energy and element it
// makes N interactions with QBBC's OWN process - its cross-section store's SampleZandA on the
// natural element, its energy-range manager's model, ApplyYourself, CheckResult, the K0 mixing and
// FillResult's mass-shell step, in PostStepDoIt's order - and writes, per species, the multiplicity
// and the kinetic energy AS THE TRANSPORT RECEIVES THEM. tests/tool_reaction_tape.cu does the same
// through the port's `had::run_inelastic` / `run_at_rest` / `fill_result`, so the comparison covers
// the wiring as well as the models: P58's two causes were both in the wiring, and the model-level
// campaigns (bertini_apply, bic_apply, ftfp_tape) could not see either.
//
// Usage: reaction <case file> <out.csv> <seed>       (one process, one thread; run several)
//   case file, one a line: id kind pdg T_MeV(total) Z N
//     kind I in flight, R at rest (AtRestDoIt), X cross sections only (T, Z and N ignored: a grid
//     of energies over every element of the scene)
//   out.csv:  id,kind,pdg,T,Z,N,none,key,n,n2,ke,ke2     per event sums and sums of squares
//     key: the PDG code; 2212/2112 for a nucleon; 100ZZZAAA0 for A = 2..4; 1 heavier fragments;
//     2 the heavier fragments' A (n) and Z (ke); 3 their excitation (m_dyn - m_ground, before
//     FillResult; n = fragments with one > 1 keV); 0 n_sec and the local energy deposit; 4 the
//     kinetic energy of charged secondaries with n = 1 a call.
//   out.csv.hist: id,group,bin,count,ke    groups n(4) p(3) gamma(5) pi+-(1) light nuclei(6) heavy(7)
//   out.csv.res:  id,Z,A,count             the heavier fragments
#include "G4CascadeInterface.hh"
#include "G4Box.hh"
#include "G4CrossSectionDataStore.hh"
#include "G4DynamicParticle.hh"
#include "G4GenericIon.hh"
#include "G4HadFinalState.hh"
#include "G4HadProjectile.hh"
#include "G4HadronicInteraction.hh"
#include "G4HadronicProcess.hh"
#include "G4HadronicProcessStore.hh"
#include "G4IonTable.hh"
#include "G4KaonZeroLong.hh"
#include "G4KaonZeroShort.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4NucleiProperties.hh"
#include "G4Nucleus.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleTable.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4StepPoint.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

const int kElements[] = {1,  6,  7,  8,  12, 13, 14, 15, 16, 20, 26, 29, 47,
                         50, 64, 74, 79, 82, 83, 92};

/// One box per element, so that every element has a couple and the processes are built for it.
class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    G4NistManager* nist = G4NistManager::Instance();
    auto* wl = new G4LogicalVolume(new G4Box("W", 2 * m, 2 * m, 2 * m),
                                   nist->FindOrBuildMaterial("G4_Galactic"), "W");
    auto* wp = new G4PVPlacement(nullptr, G4ThreeVector(), wl, "W", nullptr, false, 0);
    int i = 0;
    for (int z : kElements) {
      G4Material* mat = nist->FindSimpleMaterial(z);
      if (mat == nullptr) { mat = nist->FindOrBuildSimpleMaterial(z); }
      auto* l = new G4LogicalVolume(new G4Box("B", 1 * cm, 1 * cm, 1 * cm), mat, "B");
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, (-50 + 5 * i++) * cm), l, "B", wl, false, 0);
    }
    return wp;
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  void GeneratePrimaries(G4Event*) override {}
};
class Init : public G4VUserActionInitialization {
 public:
  void Build() const override { SetUserAction(new Gun); }
};

struct Acc {
  double n = 0, n2 = 0, ke = 0, ke2 = 0;
  void add(double k, double e) { n += k; n2 += k * k; ke += e; ke2 += e * e; }
};

int species_key(const G4ParticleDefinition* d) {
  const int a = d->GetBaryonNumber();
  const int pdg = d->GetPDGEncoding();
  if (pdg == 2212 || pdg == 2112) { return pdg; }
  if (d->GetParticleType() != "nucleus") { return pdg; }
  const int z = int(std::lround(d->GetPDGCharge() / eplus));
  if (a >= 2 && a <= 4) { return 1000000000 + z * 10000 + a * 10; }
  return 1;
}

int group_of(int key) {
  if (key == 211 || key == -211) { return 1; }
  if (key == 2212) { return 3; }
  if (key == 2112) { return 4; }
  if (key == 22) { return 5; }
  if (key == 1) { return 7; }
  if (key > 1000000000) { return 6; }
  return 0;
}

/// Ten bins a decade from 1 keV.
int bin_of(double ke) {
  if (!(ke > 1e-3)) { return 0; }
  const int b = 1 + int(std::floor(std::log10(ke / 1e-3) * 10.0));
  return (b > 80) ? 80 : b;
}

G4HadronicProcess* at_rest_process(G4ParticleDefinition* p) {
  G4ProcessVector* pv = p->GetProcessManager()->GetAtRestProcessVector();
  for (G4int i = 0; i < (G4int)pv->size(); ++i) {
    auto* h = dynamic_cast<G4HadronicProcess*>((*pv)[i]);
    if (h != nullptr) { return h; }
  }
  return nullptr;
}

struct Case { int id; char kind; int pdg; double t; int z; long long n; };

G4ParticleDefinition* find_particle(int pdg) {
  if (pdg > 1000000000) {
    const int z = (pdg / 10000) % 1000, a = (pdg / 10) % 1000;
    return G4ParticleTable::GetParticleTable()->GetIonTable()->GetIon(z, a, 0.0);
  }
  return G4ParticleTable::GetParticleTable()->FindParticle(pdg);
}

G4HadronicProcess* find_process(G4ParticleDefinition* p, G4HadronicProcessType sub) {
  const G4ParticleDefinition* q = p;
  if (p->GetParticleType() == "nucleus" && p->GetBaryonNumber() > 4) {
    q = G4GenericIon::GenericIon();
  }
  return G4HadronicProcessStore::Instance()->FindProcess(q, sub);
}

void run_xs(FILE* fx, const Case& c) {
  G4ParticleDefinition* p = find_particle(c.pdg);
  const struct { G4HadronicProcessType t; const char* n; } subs[] = {
      {fHadronInelastic, "inelastic"}, {fHadronElastic, "elastic"}, {fCapture, "capture"}};
  for (const auto& s : subs) {
    G4HadronicProcess* proc = find_process(p, s.t);
    if (proc == nullptr) { continue; }
    for (int z : kElements) {
      G4Material* mat = G4NistManager::Instance()->FindSimpleMaterial(z);
      for (int k = -40; k <= 50; ++k) {  // 0.1 keV to 100 GeV, ten a decade
        const double e = std::pow(10.0, 0.1 * k) * MeV;
        G4DynamicParticle dp(p, G4ThreeVector(0, 0, 1), e);
        const double xs = proc->GetCrossSectionDataStore()->ComputeCrossSection(&dp, mat);
        std::fprintf(fx, "%d,%s,%d,%.17g,%.17g\n", c.pdg, s.n, z, e / MeV, xs * mm);
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::printf("usage: reaction <case file> <out.csv> <seed>\n");
    return 1;
  }
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Detector);
  auto* pl = new QBBC;
  pl->SetVerboseLevel(0);
  rm->SetUserInitialization(pl);
  rm->SetUserInitialization(new Init);
  rm->Initialize();
  rm->BeamOn(0);
  CLHEP::HepRandom::setTheSeed(std::atol(argv[3]));

  std::vector<Case> cases;
  {
    std::ifstream in(argv[1]);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') { continue; }
      std::istringstream is(line);
      Case c;
      if (is >> c.id >> c.kind >> c.pdg >> c.t >> c.z >> c.n) { cases.push_back(c); }
    }
  }
  const std::string base = argv[2];
  FILE* f = std::fopen(base.c_str(), "w");
  FILE* fh = std::fopen((base + ".hist").c_str(), "w");
  FILE* fr = std::fopen((base + ".res").c_str(), "w");
  FILE* fx = nullptr;
  std::fprintf(f, "id,kind,pdg,T,Z,N,none,key,n,n2,ke,ke2\n");
  std::fprintf(fh, "id,group,bin,count,ke\n");
  std::fprintf(fr, "id,Z,A,count\n");

  for (const Case& c : cases) {
    if (c.kind == 'X') {
      if (fx == nullptr) {
        fx = std::fopen((base + ".xs").c_str(), "w");
        std::fprintf(fx, "pdg,process,Z,E,xs_per_mm\n");
      }
      run_xs(fx, c);
      continue;
    }
    G4ParticleDefinition* p = find_particle(c.pdg);
    // Kinds P and C: a bare G4CascadeInterface with the PreCompound or the cascade's own
    // de-excitation, on the one isotope Z*1000+A. They tell the cascade from its de-excitation
    // and a stopped projectile from a slow one, which no QBBC process lets one vary alone.
    const bool bare = (c.kind == 'P' || c.kind == 'C');
    static G4CascadeInterface* bare_model[2] = {nullptr, nullptr};
    if (bare && bare_model[c.kind == 'P'] == nullptr) {
      bare_model[c.kind == 'P'] = new G4CascadeInterface;
      if (c.kind == 'P') { bare_model[1]->usePreCompoundDeexcitation(); }
    }
    G4Material* mat = G4NistManager::Instance()->FindSimpleMaterial(bare ? c.z / 1000 : c.z);
    G4HadronicProcess* proc =
        bare ? nullptr
             : ((c.kind == 'R') ? at_rest_process(p) : find_process(p, fHadronInelastic));
    if (p == nullptr || mat == nullptr || (proc == nullptr && !bare)) {
      std::printf("case %d: no particle, material or process\n", c.id);
      continue;
    }
    std::map<int, Acc> acc;
    std::map<int, std::pair<long long, double>> hist;
    std::map<int, long long> res;
    long long none = 0, rejected = 0;
    G4Track track(new G4DynamicParticle(p, G4ThreeVector(0, 0, 1), c.t * MeV), 0.0,
                  G4ThreeVector());
    auto* step = new G4Step;
    step->SetTrack(&track);
    track.SetStep(step);
    step->GetPreStepPoint()->SetMaterial(mat);
    step->GetPostStepPoint()->SetMaterial(mat);
    if (c.kind == 'R') { track.SetTrackStatus(fStopButAlive); }

    for (long long ev = 0; ev < c.n; ++ev) {
      std::map<int, std::pair<double, double>> per;
      double edep = 0, charged = 0, nsec = 0, excit = 0, nexc = 0, rA = 0, rZ = 0;
      auto book = [&](const G4ParticleDefinition* d, double ke, double ex) {
        const int key = species_key(d);
        auto& q = per[key];
        q.first += 1;
        q.second += ke;
        nsec += 1;
        if (d->GetPDGCharge() != 0.0) { charged += ke; }
        const int g = group_of(key);
        auto& h = hist[g * 100 + bin_of(ke)];
        h.first += 1;
        h.second += ke;
        if (key == 1) {
          const int a = d->GetBaryonNumber(), z = int(std::lround(d->GetPDGCharge() / eplus));
          rA += a;
          rZ += z;
          ++res[z * 1000 + a];
          excit += ex;
          if (ex > 1e-3) { nexc += 1; }
        }
      };
      if (c.kind == 'R') {
        G4VParticleChange* ch = proc->AtRestDoIt(track, *step);
        edep = ch->GetLocalEnergyDeposit();
        for (G4int i = 0; i < ch->GetNumberOfSecondaries(); ++i) {
          G4Track* s = ch->GetSecondary(i);
          const G4ParticleDefinition* d = s->GetDefinition();
          const double ground =
              (species_key(d) == 1)
                  ? G4NucleiProperties::GetNuclearMass(d->GetBaryonNumber(),
                        int(std::lround(d->GetPDGCharge() / eplus))) : 0.0;
          book(d, s->GetKineticEnergy(), s->GetDynamicParticle()->GetMass() - ground);
          delete s;
        }
        ch->Clear();
      } else {
        // PostStepDoIt without the integral rejection, which would only thin the sample.
        const G4DynamicParticle* dp = track.GetDynamicParticle();
        G4Nucleus nucleus;
        const G4Element* elm = (*mat->GetElementVector())[0];
        if (bare) {
          nucleus.SetParameters(c.z % 1000, c.z / 1000);
        } else {
          G4CrossSectionDataStore* ds = proc->GetCrossSectionDataStore();
          ds->ComputeCrossSection(dp, mat);
          elm = ds->SampleZandA(dp, mat, nucleus);
        }
        G4HadProjectile pro(track);
        // G4EnergyRangeManager::GetHadronicInteraction over the process's own model list
        // (G4EnergyRangeManager.cc:71-135): the energy per nucleon, one draw in an overlap.
        double e = pro.GetKineticEnergy();
        const int ab = std::abs(p->GetBaryonNumber());
        if (ab > 1) { e /= ab; }
        std::vector<G4HadronicInteraction*> in;
        if (bare) {
          in.push_back(bare_model[c.kind == 'P']);
        } else {
          for (G4HadronicInteraction* m : proc->GetHadronicInteractionList()) {
            if (m->GetMinEnergy(mat, elm) <= e && m->GetMaxEnergy(mat, elm) >= e) {
              in.push_back(m);
            }
          }
        }
        G4HadronicInteraction* model = in.empty() ? nullptr : in.back();
        if (in.size() == 2) {
          const double lo1 = in[0]->GetMinEnergy(mat, elm), hi1 = in[0]->GetMaxEnergy(mat, elm);
          const double lo2 = in[1]->GetMinEnergy(mat, elm), hi2 = in[1]->GetMaxEnergy(mat, elm);
          // The upper model with probability linear across the overlap.
          G4HadronicInteraction* up = (lo1 < lo2) ? in[1] : in[0];
          G4HadronicInteraction* dn = (lo1 < lo2) ? in[0] : in[1];
          const double lo = std::max(lo1, lo2), hi = std::min(hi1, hi2);
          model = (G4UniformRand() * (hi - lo) < e - lo) ? up : dn;
        }
        if (model == nullptr) { ++none; continue; }
        // CheckResult (G4HadronicProcess.cc:609-690) by hand: it asks the process for the model it
        // chose, which is private. The levels are the model's own.
        G4HadFinalState* r = nullptr;
        int tries = 0;
        do {
          r = model->ApplyYourself(pro, nucleus);
          double fin = 0;
            double m0 = G4NucleiProperties::GetNuclearMass(nucleus.GetA_asInt(),
                                                           nucleus.GetZ_asInt());
            const int ns = (int)r->GetNumberOfSecondaries();
            if (r->GetStatusChange() != stopAndKill) {
              fin = r->GetLocalEnergyDeposit() + p->GetPDGMass() + r->GetEnergyChange();
              if (ns == 0) { m0 = 0; }
            }
            for (int i = 0; i < ns; ++i) { fin += r->GetSecondary(i)->GetParticle()->GetTotalEnergy(); }
            const double de = m0 + pro.GetTotalEnergy() - fin;
            const auto lv = model->GetFatalEnergyCheckLevels();
            if (std::abs(de) > lv.second && std::abs(de) > lv.first * pro.GetKineticEnergy()) {
              r->Clear();
              r = nullptr;
              ++rejected;
            }
        } while (r == nullptr && ++tries < 100);
        if (r == nullptr) { ++none; continue; }
        const int ns = (int)r->GetNumberOfSecondaries();
        edep = r->GetLocalEnergyDeposit();
        if (r->GetStatusChange() == isAlive && ns == 0) { ++none; r->Clear(); continue; }
        if (r->GetStatusChange() == isAlive) { book(p, r->GetEnergyChange(), 0.0); }
        for (int i = 0; i < ns; ++i) {
          G4DynamicParticle* d = r->GetSecondary(i)->GetParticle();
          const G4ParticleDefinition* def = d->GetDefinition();
          if (def->GetPDGEncoding() == 311 || def->GetPDGEncoding() == -311) {
            def = (G4UniformRand() > 0.5)
                      ? static_cast<const G4ParticleDefinition*>(G4KaonZeroShort::Definition())
                      : static_cast<const G4ParticleDefinition*>(G4KaonZeroLong::Definition());
          }
          const double ground =
              (species_key(def) == 1)
                  ? G4NucleiProperties::GetNuclearMass(def->GetBaryonNumber(),
                        int(std::lround(def->GetPDGCharge() / eplus))) : 0.0;
          // FillResult's mass-shell step, against the DEFINITION's mass - for an isomer the ground
          // state's plus its level.
          const double dm = d->GetMass() - def->GetPDGMass();
          double ke = d->GetKineticEnergy();
          if (std::abs(dm) > 1.0 * keV) { ke = std::max(ke + dm, 0.001 * eV); }
          book(def, ke, d->GetMass() - ground);
        }
        // The model's final state owns the dynamic particles until a track takes them.
        for (int i = 0; i < ns; ++i) { delete r->GetSecondary(i)->GetParticle(); }
        r->Clear();
      }
      for (const auto& kv : per) { acc[kv.first].add(kv.second.first, kv.second.second); }
      acc[0].add(nsec, edep);
      acc[2].add(rA, rZ);
      acc[3].add(nexc, excit);
      acc[4].add(1, charged);
    }
    const long long done = c.n - none;
    for (const auto& kv : acc) {
      std::fprintf(f, "%d,%c,%d,%.10g,%d,%lld,%lld,%d,%.17g,%.17g,%.17g,%.17g\n", c.id, c.kind,
                   c.pdg, c.t, c.z, done, none, kv.first, kv.second.n, kv.second.n2, kv.second.ke,
                   kv.second.ke2);
    }
    for (const auto& kv : hist) {
      std::fprintf(fh, "%d,%d,%d,%lld,%.10g\n", c.id, kv.first / 100, kv.first % 100,
                   kv.second.first, kv.second.second);
    }
    for (const auto& kv : res) {
      std::fprintf(fr, "%d,%d,%d,%lld\n", c.id, kv.first / 1000, kv.first % 1000, kv.second);
    }
    std::fflush(f);
    std::fflush(fh);
    std::fflush(fr);
    std::printf("case %d %c pdg %d T %g Z %d: %lld done, %lld without a final state, %lld "
                "resampled, <n> %.3f\n", c.id, c.kind, c.pdg, c.t, c.z, done, none, rejected,
                done ? acc[0].n / done : 0.0);
    std::fflush(stdout);
    track.SetStep(nullptr);
    delete step;
  }
  std::fclose(f);
  std::fclose(fh);
  std::fclose(fr);
  if (fx != nullptr) { std::fclose(fx); }
  // The run manager's teardown is Geant4's and prints; nothing here is read after it.
  std::fflush(stdout);
  std::_Exit(0);
}
