// No. 27 of docs/G4_FINDINGS.md: the depth at which a proton stops in water depends on the length of its steps, by up to 1.4 mm at 230 MeV.
//   proton_range track [points per decade] [linLossLimit]
//   proton_range track proton_range.mac
//     Seconds. Two rows a beam: the path by G4VEnergyLossProcess::AlongStepDoIt's rule from Geant4's own tables, and the depth at which one proton stops that Geant4 tracks with
//     nothing but its mean energy loss (no delta rays, fluctuations, scattering or reactions). Both less the integral of dE/dx, for steps of at most 5, 3, 2, 1, 0.2 and 0.02 mm.
//     The last two columns have the rule with the inverse of the range table solved exactly, and that for the steps below linLossLimit too.
//   proton_range beam <box|cells> <mm> <MeV> <events> <seed> [points per decade]
//     Minutes. QBBC with everything on: the depths at which the dose falls to 90% and to 80% behind the peak. box: steps of at most <mm>, 0 for no limit. cells: a
//     G4PhantomParameterisation of cells of <mm>, SetSkipEqualMaterials(false). Of 1.42 mm at least: finer ones meet no. 28.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "G4Box.hh"
#include "G4EmParameters.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4LossTableManager.hh"
#include "G4NistManager.hh"
#include "G4PVParameterised.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4PhantomParameterisation.hh"
#include "G4Proton.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4StepLimiterPhysics.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UImanager.hh"
#include "G4UserLimits.hh"
#include "G4UserSteppingAction.hh"
#include "G4UserTrackingAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "QBBC.hh"
#include "Randomize.hh"

constexpr double kDepth = 420, kBin = 0.2;
static bool cells = false;
static double energy = 1, longest = 0, end_of_proton = 0;
static double dose[static_cast<int>(kDepth / kBin + 0.5)];
static G4LogicalVolume* water_volume = nullptr;
static G4UserLimits* limits = nullptr;

struct Detector : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* const water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto* const wl = new G4LogicalVolume(new G4Box("World", 200, 200, 600), G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic"), "World");
    auto* const world = new G4PVPlacement(nullptr, {}, wl, "World", nullptr, false, 0);
    water_volume = new G4LogicalVolume(new G4Box("Water", 60, 60, kDepth / 2), water, "Water");
    auto* const placed = new G4PVPlacement(nullptr, {0, 0, kDepth / 2}, water_volume, "Water", wl, false, 0);
    limits = new G4UserLimits(!cells && longest > 0 ? longest : DBL_MAX);
    water_volume->SetUserLimits(limits);
    if (cells) {
      const std::size_t nx = std::lround(120 / longest), nz = std::lround(kDepth / longest);
      auto* const cell = new G4LogicalVolume(new G4Box("Cell", longest / 2, longest / 2, longest / 2), water, "Cell");
      auto* const p = new G4PhantomParameterisation;
      p->SetVoxelDimensions(longest / 2, longest / 2, longest / 2);
      p->SetNoVoxels(nx, nx, nz);
      std::vector<G4Material*> materials{water};
      p->SetMaterials(materials);
      p->SetMaterialIndices(new std::size_t[nx * nx * nz]());
      p->BuildContainerSolid(placed);
      p->CheckVoxelsFillContainer(60, 60, kDepth / 2);
      auto* const phantom = new G4PVParameterised("Phantom", cell, water_volume, kXAxis, static_cast<int>(nx * nx * nz), p);
      phantom->SetRegularStructureId(1);
      p->SetSkipEqualMaterials(false);
    }
    return world;
  }
};

struct Gun : G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
  void GeneratePrimaries(G4Event* e) override {
    gun.SetParticleDefinition(G4Proton::Proton());
    gun.SetParticleEnergy(energy);
    gun.SetParticlePosition({0.3, 0.3, 0});
    gun.SetParticleMomentumDirection({0, 0, 1});
    gun.GeneratePrimaryVertex(e);
  }
};
struct Ends : G4UserTrackingAction {
  void PostUserTrackingAction(const G4Track* t) override { if (t->GetParentID() == 0) { end_of_proton = t->GetPosition().z(); } }
};
struct Dose : G4UserSteppingAction {
  // A step's deposit goes to a point at random on the step, as a dose in bins finer than the steps needs.
  void UserSteppingAction(const G4Step* s) override {
    const double a = s->GetPreStepPoint()->GetPosition().z(), b = s->GetPostStepPoint()->GetPosition().z(), z = a + (b - a) * G4UniformRand();
    if (z > 0 && z < kDepth) { dose[static_cast<int>(z / kBin)] += s->GetTotalEnergyDeposit(); }
  }
};
struct Actions : G4VUserActionInitialization {
  void Build() const override { SetUserAction(new Gun); SetUserAction(new Ends); SetUserAction(new Dose); }
};

static const G4MaterialCutsCouple* couple = nullptr;
static double range_of(double e) { return G4LossTableManager::Instance()->GetRange(G4Proton::Proton(), e, couple); }
static double loss_rate(double e) { return G4LossTableManager::Instance()->GetDEDX(G4Proton::Proton(), e, couple); }
static double energy_of(double r) { return G4LossTableManager::Instance()->GetEnergy(G4Proton::Proton(), r, couple); }

/// The path of a proton of @p e by steps of at most @p step_limit, and the range table from 2 MeV on.
static double path_by_the_rule(double e, double step_limit, bool exact_inverse, double linear_below) {
  double path = 0;
  while (e > 2) {
    if (path > 1000) { return HUGE_VAL; }  // 7 points, a linLossLimit of 1e-6 and steps of 0.02 mm: a step from there loses nothing, for ever
    const double r = range_of(e);
    const double step = std::min(step_limit, 0.2 * r + 0.1 * (1 - 0.2) * (2 - 0.1 / r));  // the step function of protons, 0.2 and 0.1 mm
    double loss = step * loss_rate(e);
    if (loss > linear_below * e) {  // linLossLimit
      double after = energy_of(r - step);
      if (exact_inverse) { for (int i = 0; i < 20; ++i) { after += (r - step - range_of(after)) * loss_rate(after); } }
      loss = e - after;
    }
    e -= loss;
    path += step;
  }
  return path + range_of(e);
}

static void track(G4RunManager* run) {
  auto* const ui = G4UImanager::GetUIpointer();
  for (const char* off : {"msc", "CoulombScat", "hadElastic", "protonInelastic"}) { ui->ApplyCommand(std::string("/process/inactivate ") + off); }
  double mean = 0, most = 0, where = 0;
  int n = 0;
  for (double e = 20; e < 250; e *= 1.003, ++n) {
    const double gain = 1000 * (energy_of(range_of(e)) - e);
    mean += gain;
    if (std::fabs(gain) > std::fabs(most)) { most = gain; where = e; }
  }
  std::printf("RANGE %s, %d points per decade, linLossLimit %g\nE(R(E)) - E from 20 to 250 MeV: %+.3f keV in the mean, %+.3f keV at most, at %.0f MeV\n", G4Version.c_str(), G4EmParameters::Instance()->NumberOfBinsPerDecade(), G4EmParameters::Instance()->LinearLossLimit(), mean / n, most, where);
  std::printf("%-34s | %8s %8s %8s %8s %8s %8s %8s | %s\n", "mm more than the integral of dE/dx", "no limit", "5 mm", "3 mm", "2 mm", "1 mm", "0.2 mm", "0.02 mm", "2 mm, exact inverse; that for every step");
  const double linear = G4EmParameters::Instance()->LinearLossLimit();
  for (double beam : {70., 100., 120., 150., 180., 200., 230.}) {
    double e = beam, integral = 0;
    while (e > 2) { const double h = 0.002, k = loss_rate(e) * h; e -= loss_rate(e - 0.5 * k) * h; integral += h; }
    integral += range_of(e);
    std::printf("%3.0f MeV, %7.3f mm, by the rule    |", beam, integral);
    for (double l : {1e9, 5., 3., 2., 1., 0.2, 0.02}) { std::printf(" %+8.3f", path_by_the_rule(beam, l, false, linear) - integral); }
    std::printf(" | %+8.3f %+8.3f\n%-34s |", path_by_the_rule(beam, 2, true, linear) - integral, path_by_the_rule(beam, 2, true, 0) - integral, "           one proton, tracked");
    energy = beam;
    for (double l : {1e9, 5., 3., 2., 1., 0.2, 0.02}) {
      limits->SetMaxAllowedStep(l);
      run->BeamOn(1);
      std::printf(" %+8.3f", end_of_proton - integral);
    }
    std::printf(" |\n");
  }
}

static void beam(G4RunManager* run, int events) {
  run->BeamOn(events);
  // A mean over 1% of the depth takes the noise of the bins out, the same way for every row.
  const int n = static_cast<int>(kDepth / kBin + 0.5), half = std::max(1, static_cast<int>(0.005 * (std::max_element(dose, dose + n) - dose)));
  std::vector<double> smooth(n);
  for (int i = half; i < n - half; ++i) { for (int k = -half; k <= half; ++k) { smooth[i] += dose[i + k] / (2 * half + 1); } }
  const int top = static_cast<int>(std::max_element(smooth.begin(), smooth.end()) - smooth.begin());
  double at[2] = {};
  for (int w = 0; w < 2; ++w) {
    const double level = (w == 0 ? 0.9 : 0.8) * smooth[top];
    int i = top;
    while (i < n - 2 && smooth[i + 1] >= level) { ++i; }
    at[w] = (i + 0.5 + (smooth[i] - level) / (smooth[i] - smooth[i + 1])) * kBin;
  }
  std::printf("RANGE %s, %s of %g mm, %g MeV, %d points per decade, %d events: 90%% at %.2f mm, 80%% at %.2f mm\n", G4Version.c_str(), cells ? "cells" : "box, steps", longest, energy,
              G4EmParameters::Instance()->NumberOfBinsPerDecade(), events, at[0], at[1]);
}

int main(int argc, char** argv) {
  const std::string what = argc > 1 ? argv[1] : "";
  const bool tracks = what == "track";
  if (!tracks && (what != "beam" || argc < 7)) { std::puts("proton_range track [points per decade] [linLossLimit]\nproton_range track <file.mac>\nproton_range beam <box|cells> <mm> <MeV> <events> <seed> [points per decade]"); return 2; }
  if (!tracks) {
    cells = std::string(argv[2]) == "cells";
    longest = std::atof(argv[3]);
    energy = std::atof(argv[4]);
    G4Random::setTheSeed(std::atol(argv[6]));
  }
  auto* const run = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);
  run->SetUserInitialization(new Detector);
  auto* const physics = new QBBC(0);
  physics->RegisterPhysics(new G4StepLimiterPhysics);
  if (tracks) { physics->SetDefaultCutValue(10 * m); }  // no delta rays
  run->SetUserInitialization(physics);
  run->SetUserInitialization(new Actions);
  const bool macro = tracks && argc > 2 && std::string(argv[2]).find(".mac") != std::string::npos;  // its commands and nothing else
  const int points = !macro && argc > (tracks ? 2 : 7) ? std::atoi(argv[tracks ? 2 : 7]) : 0;
  if (points > 0) { G4EmParameters::Instance()->SetNumberOfBinsPerDecade(points); }
  if (tracks) { G4EmParameters::Instance()->SetLossFluctuations(false); }
  if (macro) { G4UImanager::GetUIpointer()->ApplyCommand(std::string("/control/execute ") + argv[2]); G4cout << G4endl; }
  if (tracks && argc > 3) { G4EmParameters::Instance()->SetLinearLossLimit(std::atof(argv[3])); }
  run->Initialize();
  if (tracks) {
    run->BeamOn(1);
    couple = water_volume->GetMaterialCutsCouple();
    track(run);
  } else {
    beam(run, std::atoi(argv[5]));
  }
  delete run;
  return 0;
}
