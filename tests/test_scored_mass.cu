// The mass that a scored volume has for itself, G4RunManager::ScoredMass, by which a G4PSDoseDeposit divides (docs/RISK.md V1217). Host only.
//
// What it should be is known without sampling: a solid less its daughters, which G4LogicalVolume::GetMass gives as Geant4 does, and a grid's cells added up.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "g4/G4MultiFunctionalDetector.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PSDoseDeposit.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4PVReplica.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4VoxelGrid.hh"
#include "g4/QBBC.hh"

namespace g4gpu::host {
template <typename R, typename H>
void TransportEngine<R, H>::Upload(const g4::FlatScene& s, int, int) {
  batch_ = 1000;
  // This program does not include G4THitsMap.hh: its scorer has one slot, whatever the number of copies (V1216).
  for (const auto& v : s.volumes) {
    if (v.score_index > 0 || !s.scored_copies.empty()) { std::printf("FAILED: a program that reads no maps has slots for its copies\n"); std::exit(1); }
  }
}
template <typename R, typename H>
RunStats TransportEngine<R, H>::BeamOn(int, PrimaryFeed<R>&, unsigned long long, std::vector<double>&, std::vector<double>&, vis::TrajectoryBuffer, EventSink*, long long) { return {}; }
template <typename R, typename H>
void TransportEngine<R, H>::Free() {}
template class TransportEngine<double, G4StepHook>;
}  // namespace g4gpu::host

namespace {
int g_fails = 0;
G4Material* mat(const char* name) { return G4NistManager::Instance()->FindOrBuildMaterial(name); }
G4LogicalVolume* volume(G4VSolid* s, const char* m) { return new G4LogicalVolume(s, mat(m), s->GetName()); }

struct Scene : G4VUserDetectorConstruction {
  std::function<G4LogicalVolume*(G4LogicalVolume*)> fill;  // into the world, and gives back what is scored
  G4LogicalVolume *scored = nullptr, *w = nullptr;
  G4VPhysicalVolume* Construct() override {
    w = volume(new G4Box("W", 1 * m, 1 * m, 1 * m), "G4_AIR");
    auto* const pv = new G4PVPlacement(nullptr, G4ThreeVector(), w, "W", nullptr, false, 0);
    scored = fill(w);
    return pv;
  }
  void ConstructSDandField() override {
    auto* const d = new G4MultiFunctionalDetector("d");
    d->RegisterPrimitive(new G4PSDoseDeposit("dose"));
    SetSensitiveDetector(scored, d);
  }
};

Scene* g_scene = new Scene;

/// @param within  relative; 0 where nothing is to be sampled, so that the last digit counts
void check(G4RunManager& rm, const char* what, std::function<G4LogicalVolume*(G4LogicalVolume*)> fill, const std::function<double(const G4LogicalVolume*)>& expected_kg, double within) {
  g_scene->fill = std::move(fill);
  rm.ReinitializeGeometry(true);
  rm.Initialize();
  const auto t0 = std::chrono::steady_clock::now();
  const double kg = rm.ScoredMass(0);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const double want = expected_kg(g_scene->scored);
  const bool ok = within > 0 ? std::fabs(kg / want - 1) <= within : kg == want;
  std::printf("%s %-58s %.10g kg, should be %.10g (%+.3f%%), %.0f ms\n", ok ? "    " : "FAIL", what, kg, want, 100 * (kg / want - 1), ms);
  g_fails += !ok;
}
double net(const G4LogicalVolume* lv) { return lv->GetMass(true, false) / kg; }
/// As the engine has it: the density in g/cm3 and the volume in mm3.
double whole(const G4LogicalVolume* lv, int copies) {
  double sum = 0;
  for (int i = 0; i < copies; ++i) { sum += lv->GetSolid()->GetCubicVolume() / mm3 * 1e-3 * (lv->GetMaterial()->GetDensity() / (g / cm3)) * 1e-3; }
  return sum;
}
/// A grid of 4 x 3 x 2 cells of 10 mm: air, water and bone in turn.
G4VoxelGrid* grid() {
  auto* const v = new G4VoxelGrid("grid", 20, 15, 10, 4, 3, 2);
  v->SetCellMaterials({mat("G4_AIR"), mat("G4_WATER"), mat("G4_BONE_COMPACT_ICRU")});
  for (int i = 0; i < 24; ++i) { v->Cells()[static_cast<std::size_t>(i)] = static_cast<short>(i % 3); }
  v->ClassCells() = v->Cells();
  v->ClassColours() = {1u, 2u, 3u};
  return v;
}
double rho(const char* m) { return mat(m)->GetDensity() / (kg / cm3); }
}  // namespace

int main() {
  G4RunManager rm;
  {
    g_scene->fill = [](G4LogicalVolume* w) { auto* const b = volume(new G4Box("b", 1, 1, 1), "G4_WATER"); new G4PVPlacement(nullptr, G4ThreeVector(), b, "b", w, false, 0); return b; };
    rm.SetUserInitialization(g_scene);
    rm.SetUserInitialization(new QBBC(0));
    rm.Initialize();
  }
  const auto place = [](G4LogicalVolume* lv, G4LogicalVolume* in, G4ThreeVector at, G4RotationMatrix* r = nullptr, int copy = 0) { new G4PVPlacement(r, at, lv, lv->GetName(), in, false, copy); };

  // Eight daughters in the corners of their mother: far from her middle, and 6.4% of her.
  check(rm, "a box with a lead box in each corner", [&](G4LogicalVolume* w) {
    auto* const b = volume(new G4Box("b", 100, 100, 100), "G4_WATER");
    auto* const c = volume(new G4Box("c", 20, 20, 20), "G4_Pb");
    place(b, w, {});
    for (int i = 0; i < 8; ++i) { place(c, b, G4ThreeVector(i & 1 ? 80 : -80, i & 2 ? 80 : -80, i & 4 ? 80 : -80), nullptr, i); }
    return b;
  }, net, 0.003);
  check(rm, "a long box, turned, with a turned rod at its end", [&](G4LogicalVolume* w) {
    auto* const b = volume(new G4Box("b", 30, 40, 200), "G4_WATER");
    auto* const c = volume(new G4Tubs("c", 0, 25, 38, 0, 360 * deg), "G4_Al");
    auto* const r = new G4RotationMatrix;
    r->rotateX(30 * deg);
    r->rotateZ(50 * deg);
    auto* const q = new G4RotationMatrix;
    q->rotateX(90 * deg);
    place(b, w, {10, 20, 30}, r);
    place(c, b, {0, 0, 170}, q);
    return b;
  }, net, 0.006);
  // Neighbours that touch take nothing, and nothing is sampled for boxes: every digit is that of the product.
  check(rm, "cells side by side: 1000 replicas", [&](G4LogicalVolume* w) {
    auto* const all = volume(new G4Box("all", 50, 50, 500), "G4_WATER");
    auto* const cell = volume(new G4Box("cell", 50, 50, 0.5), "G4_WATER");
    place(all, w, {});
    new G4PVReplica("cell", cell, all, kZAxis, 1000, 1);
    return cell;
  }, [](const G4LogicalVolume* lv) { return whole(lv, 1000); }, 0);
  check(rm, "sectors of a tube: 12 replicas", [&](G4LogicalVolume* w) {
    auto* const all = volume(new G4Tubs("all", 20, 60, 50, 0, 360 * deg), "G4_WATER");
    auto* const cell = volume(new G4Tubs("cell", 20, 60, 50, -15 * deg, 30 * deg), "G4_WATER");
    place(all, w, {});
    new G4PVReplica("cell", cell, all, kPhi, 12, 30 * deg);
    return cell;
  }, [](const G4LogicalVolume* lv) { return whole(lv, 12); }, 0);
  // B1's scored volume, whose neighbour is far away.
  check(rm, "example B1's Shape2", [&](G4LogicalVolume* w) {
    auto* const a = volume(new G4Cons("Shape1", 0, 20, 0, 40, 30, 0, 360 * deg), "G4_A-150_TISSUE");
    auto* const b = volume(new G4Trd("Shape2", 60, 60, 50, 80, 30), "G4_BONE_COMPACT_ICRU");
    place(a, w, {0, 20, -70});
    place(b, w, {0, -10, 70});
    return b;
  }, [](const G4LogicalVolume* lv) { return whole(lv, 1); }, 0);

  // The cells of a grid have densities of their own.
  const double third = 8., air = rho("G4_AIR"), water = rho("G4_WATER"), bone = rho("G4_BONE_COMPACT_ICRU");  // 8 cells of 1 cm3 of each
  check(rm, "a grid of air, water and bone", [&](G4LogicalVolume* w) {
    auto* const v = volume(grid(), "G4_WATER");
    place(v, w, {});
    return v;
  }, [&](const G4LogicalVolume*) { return third * (air + water + bone); }, 1e-12);
  check(rm, "the same, where the bone is not in the scene", [&](G4LogicalVolume* w) {
    auto* const v = grid();
    v->ClassAbsent() = {0, 0, 1};
    auto* const lv = volume(v, "G4_WATER");
    place(lv, w, {});
    return lv;
  }, [&](const G4LogicalVolume*) { return third * (air + water); }, 1e-12);
  // Its box reaches into the grid's corner and the ball does not: it takes no sample, so the cells are added up.
  check(rm, "the same, with a ball near its corner", [&](G4LogicalVolume* w) {
    auto* const v = grid();
    v->ClassAbsent() = {0, 0, 1};
    auto* const lv = volume(v, "G4_WATER");
    place(lv, w, {});
    new G4PVPlacement(nullptr, G4ThreeVector(27, 22, 17), volume(new G4Orb("b", 10), "G4_Pb"), "b", 5);
    return lv;
  }, [&](const G4LogicalVolume*) { return third * (air + water); }, 1e-12);
  check(rm, "a grid with a box over its cells from x = 0 on", [&](G4LogicalVolume* w) {
    auto* const v = volume(grid(), "G4_WATER");
    auto* const b = volume(new G4Box("b", 10, 15, 10), "G4_Pb");
    place(v, w, {});
    new G4PVPlacement(nullptr, G4ThreeVector(10, 0, 0), b, "b", 5);
    return v;
  }, [&](const G4LogicalVolume*) {  // what is left: the first two of each row of four
    double sum = 0;
    for (int i = 0; i < 24; ++i) { if (i % 4 < 2) { sum += i % 3 == 0 ? air : i % 3 == 1 ? water : bone; } }
    return sum;
  }, 0.02);
  // A box over the grid but for the bone, which has a layer above the box's.
  check(rm, "a box that the bone of a grid goes through", [&](G4LogicalVolume* w) {
    auto* const g = grid();
    g->ClassLayers() = {1, 1, 9};
    auto* const b = volume(new G4Box("b", 25, 20, 15), "G4_WATER");
    new G4PVPlacement(nullptr, G4ThreeVector(), b, "b", 5);
    place(volume(g, "G4_WATER"), w, {});
    return b;
  }, [&](const G4LogicalVolume*) { return (50 * 40 * 30 * 1e-3 - third) * water; }, 0.005);

  std::printf(g_fails == 0 ? "test_scored_mass: OK\n" : "test_scored_mass: %d FAILED\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
