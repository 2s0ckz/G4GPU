// No. 28 of docs/G4_FINDINGS.md: a phantom with cells below 1.41 mm. G4PhantomParameterisation::GetReplicaNo asks whether a point is on a wall by comparing a number of cells with
// kCarTolerance times half a cell. On a wall that number is kCarTolerance / (2 h); it is below kCarTolerance * h only when 2 h h > 1 mm2. In smaller cells a track in the negative
// direction is put into the cell that it has just left, and does not move.
//   small_cells <mm: size of the cells> <as|right> <events> <seed> [walls|skip] [mixed]
// as: Geant4's; right: the same test with a length on both sides. walls (when nothing is named): SetSkipEqualMaterials(false); skip: as it comes. mixed: blocks of 5 cells of water
// and of bone in turn. e- of 20 MeV on a cube of water of 60 mm. "as" with cells of 1 mm does not always come to an end: stop it then.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include "G4Box.hh"
#include "G4Event.hh"
#include "G4GeometryTolerance.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVParameterised.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhantomParameterisation.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VExceptionHandler.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "QBBC.hh"
#include "Randomize.hh"
static double size = 1;
static bool right = false, skip = false, mixed = false;
static std::map<std::string, long> raised;
static long steps = 0, zero = 0, aborted = 0, endless = 0;
static double event = 0, sum = 0, sum2 = 0;
struct Quiet : G4VExceptionHandler {
  G4bool Notify(const char*, const char* code, G4ExceptionSeverity severity, const char* text) override {
    ++raised[code];
    if (severity == FatalException || severity == FatalErrorInArgument) { std::printf("%s: %s\n", code, text); return true; }
    return severity == EventMustBeAborted || severity == RunMustBeAborted;
  }
};
struct Cells : G4PhantomParameterisation {
  double wall[3], half;
  int n[3];
  int cell(int axis, double x, double dir) const {
    const double tolerance = G4GeometryTolerance::GetInstance()->GetSurfaceTolerance(), f = (x + wall[axis] + tolerance) / (2 * half);
    int i = static_cast<int>(f);
    if ((f - i) * 2 * half < 2 * tolerance && (dir < 0 ? i > 0 : i == n[axis])) { --i; }
    return std::min(std::max(i, 0), n[axis] - 1);
  }
  G4int GetReplicaNo(const G4ThreeVector& p, const G4ThreeVector& d) override {
    if (!right) { return G4PhantomParameterisation::GetReplicaNo(p, d); }
    return cell(0, p.x(), d.x()) + n[0] * (cell(1, p.y(), d.y()) + n[1] * cell(2, p.z(), d.z()));
  }
};
struct Detector : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* const water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto* const wl = new G4LogicalVolume(new G4Box("World", 200, 200, 200), G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic"), "World");
    auto* const world = new G4PVPlacement(nullptr, {}, wl, "World", nullptr, false, 0);
    const int n = static_cast<int>(std::lround(60 / size));
    const double half = size / 2, wall = n * half;
    auto* const in = new G4LogicalVolume(new G4Box("In", wall, wall, wall), water, "In");
    auto* const at = new G4PVPlacement(nullptr, {0, 0, wall}, in, "In", wl, false, 0);
    auto* const cell = new G4LogicalVolume(new G4Box("Cell", half, half, half), water, "Cell");
    auto* const p = new Cells;
    p->half = half;
    for (int i = 0; i < 3; ++i) { p->wall[i] = wall; p->n[i] = n; }
    p->SetVoxelDimensions(half, half, half);
    p->SetNoVoxels(n, n, n);
    std::vector<G4Material*> all{water};
    if (mixed) { all.push_back(G4NistManager::Instance()->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU")); }
    p->SetMaterials(all);
    auto* const index = new std::size_t[static_cast<std::size_t>(n) * n * n]();
    if (mixed) { for (int i = 0; i < n * n * n; ++i) { index[i] = (i % n / 5 + i / n % n / 5 + i / n / n / 5) % 2; } }
    p->SetMaterialIndices(index);
    p->BuildContainerSolid(at);
    p->CheckVoxelsFillContainer(wall, wall, wall);
    auto* const v = new G4PVParameterised("Phantom", cell, in, kXAxis, n * n * n, p);
    v->SetRegularStructureId(1);
    if (!skip) { p->SetSkipEqualMaterials(false); }
    return world;
  }
};
struct Gun : G4VUserPrimaryGeneratorAction {
  G4ParticleGun g{1};
  void GeneratePrimaries(G4Event* e) override {
    g.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("e-"));
    g.SetParticleEnergy(20 * MeV);
    g.SetParticlePosition({20 * G4UniformRand() - 10, 20 * G4UniformRand() - 10, -10});
    g.SetParticleMomentumDirection({0, 0, 1});
    g.GeneratePrimaryVertex(e);
  }
};
struct Step : G4UserSteppingAction {
  void UserSteppingAction(const G4Step* s) override { ++steps; if (s->GetStepLength() <= 0) { ++zero; } event += s->GetTotalEnergyDeposit();
    if (s->GetTrack()->GetCurrentStepNumber() >= 20000) { ++endless; s->GetTrack()->SetTrackStatus(fStopAndKill); } }
};
struct Event : G4UserEventAction {
  void EndOfEventAction(const G4Event* e) override { if (e->IsAborted()) { ++aborted; } sum += event; sum2 += event * event; event = 0; }
};
struct Actions : G4VUserActionInitialization { void Build() const override { SetUserAction(new Gun); SetUserAction(new Step); SetUserAction(new Event); } };
int main(int argc, char** argv) {
  if (argc < 5) { std::puts("small_cells <mm> <as|right> <events> <seed> [walls|skip] [mixed]"); return 2; }
  size = std::atof(argv[1]); right = std::string(argv[2]) == "right"; skip = argc > 5 && std::string(argv[5]) == "skip"; mixed = argc > 6;
  G4Random::setTheSeed(std::atol(argv[4]));
  auto* const run = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);
  run->SetUserInitialization(new Detector);
  run->SetUserInitialization(new QBBC(0));
  run->SetUserInitialization(new Actions);
  run->Initialize();
  new Quiet;
  const auto t = std::chrono::steady_clock::now();
  const int n = std::atoi(argv[3]);
  run->BeamOn(n);
  std::printf("SMALL %s cells of %g mm, %s%s, %d e-: %.1f steps an event, %.1f of length 0, %.3f +- %.3f MeV in the water, %ld events aborted, %ld tracks stopped after 20,000 steps, %.1f s;", G4Version.c_str(), size, right ? "right" : "as it is",
              skip ? (mixed ? ", mixed, skipping" : ", skipping") : mixed ? ", mixed" : "", n, double(steps) / n, double(zero) / n, sum / n, std::sqrt((sum2 / n - sum * sum / n / n) / n), aborted, endless, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
  for (const auto& r : raised) { std::printf(" %s x %ld", r.first.c_str(), r.second); }
  std::printf("\n");
  delete run;
  return 0;
}
