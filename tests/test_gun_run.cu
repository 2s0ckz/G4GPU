// Every setting of the gun as it arrives on the card: where a primary starts, where it goes, with what energy, when, and in which event.
//
// A gun with a spectrum shot 0 MeV in every version up to f7a4888, G4ParticleGun(n) shot one particle whatever n was, and the time of a vertex never
// left the host (docs/RISK.md V1130, V1131). No test saw it: test_gun_position asks the gun on the host for places and directions and never for an energy, and
// every test and example that runs the engine shoots one particle of one energy.
//
// And an event of several primaries counted as several events, for the squares, for the user's actions and for a scorer's filter.
//
// So here a run is made of each setting, given by its macro command where it has one, and the primaries are read back from the card. The world is
// empty but for the two boxes, one in the other: a photon's first step ends on the inner box and its second on the world's edge, so the two ends and the first
// step's length say where it began and where to. That must be what the gun gave the event, to 1e-9; and what the gun gave must have the distribution that
// the setting's own words promise, by numbers worked out here and not by the sampler, within five standard deviations.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "builder/build_scene.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UImanager.hh"
#include "g4/G4UserActions.hh"

using namespace g4gpu;

namespace {

int g_fails = 0;
void check(bool ok, const char* setting, const char* what) {
  if (!ok) { ++g_fails; }
  if (!ok) { std::printf("  FAIL: %s: %s\n", setting, what); }
}

constexpr int kN = 4000;
constexpr double kInner = 300, kWorld = 500;  // half-widths, mm

class Boxes : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* empty = G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic");
    auto* world_l = new G4LogicalVolume(new G4Box("World", kWorld, kWorld, kWorld), empty, "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), world_l, "World", nullptr, false, 0);
    inner_ = new G4LogicalVolume(new G4Box("Inner", kInner, kInner, kInner), empty, "Inner");
    new G4PVPlacement(nullptr, G4ThreeVector(), inner_, "Inner", world_l, false, 0);
    return world;
  }
 private:
  G4LogicalVolume* inner_ = nullptr;
};

/// Counts only the events above 5 MeV, and is told the events by their numbers.
class Above5 : public G4PSEnergyDeposit {
 public:
  explicit Above5(const G4String& name) : G4PSEnergyDeposit(name) {}
  G4bool IsFiltered() const override { return true; }
  G4bool Accept(G4double& value, G4int event_id) override {
    asked.push_back(event_id);
    return value > 5 * MeV;
  }
  std::vector<int> asked;
};

/// A slab of water that is scored, for the events.
class Water : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto* world_l = new G4LogicalVolume(new G4Box("World", 300, 300, 300), G4NistManager::Instance()->FindOrBuildMaterial("G4_AIR"), "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), world_l, "World", nullptr, false, 0);
    slab_ = new G4LogicalVolume(new G4Box("Slab", 200, 200, 100), water, "Slab");
    new G4PVPlacement(nullptr, G4ThreeVector(), slab_, "Slab", world_l, false, 0);
    return world;
  }
  void ConstructSDandField() override {
    auto* det = new G4MultiFunctionalDetector("SlabSD");
    det->RegisterPrimitive(filter_ != nullptr ? static_cast<G4VPrimitiveScorer*>(filter_) : new G4PSEnergyDeposit("edep"));
    SetSensitiveDetector(slab_, det);
  }
  Above5* filter_ = nullptr;

 private:
  G4LogicalVolume* slab_ = nullptr;
};

struct Shot {
  Vec3<double> pos{0, 0, 0}, dir{0, 0, 0};
  double e = 0, length = 0;
};

/// Runs whatever `make` puts into an event, and keeps what it was.
class Generator : public G4VUserPrimaryGeneratorAction {
 public:
  std::function<void(G4Event*)> make;
  std::vector<Shot> given;
  std::vector<int> event_of;
  void GeneratePrimaries(G4Event* ev) override {
    make(ev);
    for (int v = 0; v < ev->GetNumberOfPrimaryVertex(); ++v) {
      const G4PrimaryVertex& x = *ev->GetPrimaryVertex(v);
      for (int p = 0; p < x.GetNumberOfParticle(); ++p) {
        const G4PrimaryParticle& q = *x.GetPrimary(p);
        const G4ThreeVector a = x.GetPosition(), d = q.GetMomentumDirection();
        given.push_back({{a.x(), a.y(), a.z()}, {d.x(), d.y(), d.z()}, q.GetKineticEnergy(), 0});
        event_of.push_back(ev->GetEventID());
      }
    }
  }
};

/// What the user's actions are told: the events in their order, and one score of each.
struct Told {
  std::vector<int> id;
  std::vector<double> score;
};
class Events : public G4UserEventAction {
 public:
  explicit Events(Told* t) : t_(t) {}
  void EndOfEventAction(const G4Event* e) override { t_->id.push_back(e->GetEventID()); }

 private:
  Told* t_;
};
class Steps : public G4UserSteppingAction {
 public:
  explicit Steps(Told* t) : t_(t) {}
  void UserSteppingAction(const G4Step* s) override { t_->score.push_back(s->GetTotalEnergyDeposit()); }

 private:
  Told* t_;
};

struct Rig {
  G4RunManager* rm = nullptr;
  Generator* gen = nullptr;
  Told told;
  StepRecord<double>* d_rec = nullptr;
  int* d_ctl = nullptr;
  int capacity = 1 << 16;
  std::vector<double> sums, sums_sq;

  /// One run. The primaries as the card had them, in the order in which they were made.
  std::vector<Shot> run(const char* name, int n) {
    G4GPU_CUDA_CHECK(cudaMemset(d_ctl, 0, sizeof(int) * 2));
    StepTap<double> tap;
    tap.records = d_rec;
    tap.count = d_ctl;
    tap.overflow = d_ctl + 1;
    tap.capacity = capacity;
    rm->SetStepHook(tap);
    gen->given.clear();
    gen->event_of.clear();
    told = {};
    rm->RunEvents(n, sums, sums_sq);
    int ctl[2] = {0, 0};
    G4GPU_CUDA_CHECK(cudaMemcpy(ctl, d_ctl, sizeof ctl, cudaMemcpyDeviceToHost));
    check(ctl[1] == 0, name, "steps were lost by the tap");
    std::vector<StepRecord<double>> rec(static_cast<std::size_t>(std::min(ctl[0], capacity)));
    if (!rec.empty()) { G4GPU_CUDA_CHECK(cudaMemcpy(rec.data(), d_rec, sizeof(rec[0]) * rec.size(), cudaMemcpyDeviceToHost)); }
    std::vector<Shot> s(gen->given.size());
    std::vector<int> first(s.size(), 0), second(s.size(), 0);
    std::vector<Vec3<double>> a(s.size()), b(s.size());
    for (const auto& r : rec) {
      const std::size_t i = static_cast<std::size_t>(r.event);
      if (i >= s.size()) { check(false, name, "a step of no event"); continue; }
      if (r.volume_post == geom::kOutsideWorld) {
        b[i] = {r.x, r.y, r.z};
        ++second[i];
      } else {
        a[i] = {r.x, r.y, r.z};
        s[i].e = r.ekin_pre;
        s[i].length = r.length;
        ++first[i];
      }
    }
    int odd = 0, other = 0;
    double worst = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
      if (first[i] != 1 || second[i] != 1) { ++odd; continue; }
      const Vec3<double> d = b[i] - a[i];
      s[i].dir = (1 / std::sqrt(dot(d, d))) * d;
      s[i].pos = a[i] - s[i].length * s[i].dir;
      const Shot& g = gen->given[i];
      const Vec3<double> dp = s[i].pos - g.pos, dd = s[i].dir - g.dir;
      // The direction comes from two points at least 200 mm apart, each good to 1e-9 mm or so.
      const double off = std::max({std::sqrt(dot(dp, dp)) / kWorld, std::sqrt(dot(dd, dd)), std::fabs(s[i].e - g.e) / std::max(g.e, 1e-3)});
      worst = std::max(worst, off);
      other += off < 1e-9 ? 0 : 1;
    }
    std::printf("%-46s %d events, %zu primaries; card against gun: %d other, at most %.1e apart\n", name, n, s.size(), other, worst);
    check(odd == 0, name, "a photon in empty space made not two steps");
    check(other == 0, name, "a primary on the card is not the one the gun made");
    return s;
  }
};

/// The mean of f over the shots against the value the setting promises, in standard deviations of the sample's mean.
void mean(const char* name, const char* what, const std::vector<Shot>& s, double expected, const std::function<double(const Shot&)>& f) {
  double m = 0, q = 0;
  for (const Shot& x : s) { m += f(x); q += f(x) * f(x); }
  m /= static_cast<double>(s.size());
  q /= static_cast<double>(s.size());
  const double sd = std::sqrt(std::max(q - m * m, 0.0) / static_cast<double>(s.size()));
  const bool ok = std::fabs(m - expected) < 5 * sd + 1e-9;
  std::printf("    %-42s %.5g, expected %.5g, %.1f sd\n", what, m, expected, sd > 0 ? (m - expected) / sd : 0.0);
  check(ok, name, what);
}
void all(const char* name, const char* what, const std::vector<Shot>& s, const std::function<bool(const Shot&)>& f) {
  check(!s.empty() && std::all_of(s.begin(), s.end(), f), name, what);
}

/// What a generator puts into one G4Event is one event: for the squares, for the user's actions and for a scorer's Accept.
///
/// The showers do not know of events: the nth primary since the seed has the nth stream. So the same primaries in events of one
/// say what each deposits, and the events of three, or of two, none and one, must have the sums of theirs.
void events() {
  constexpr int kEvents = 2000;
  struct Way { const char* name; std::function<int(int)> primaries; };  // of the event with this number
  // The last one: the engine takes 600 primaries at a time, and the first windows know nothing of what comes.
  const Way ways[] = {{"one a vertex", [](int) { return 1; }}, {"three a vertex", [](int) { return 3; }},
                      {"vertices: two, none, one", [](int e) { return e % 3 == 0 ? 2 : e % 3 == 1 ? 0 : 1; }},
                      {"the same from event 1500", [](int e) { return e < 1500 || e % 3 == 2 ? 1 : e % 3 == 0 ? 2 : 0; }}};
  std::vector<double> single;  // the energy of each primary's shower, MeV
  for (const G4bool filtered : {false, true}) {
    for (const Way& w : ways) {
      const bool late = w.primaries(0) == 1 && w.primaries(1500) != 1;
      _putenv_s("G4GPU_BATCH", late ? "600" : "");
      _putenv_s("G4GPU_REFILL", late ? "0" : "");
      G4PVPlacement::Registry().clear();
      G4LogicalVolume::Registry().clear();
      G4Material::Registry().clear();
      G4Element::Registry().clear();
      G4SDManager::GetSDMpointer()->Reset();
      Rig r;
      r.rm = new G4RunManager;
      auto* water = new Water;
      if (filtered) { water->filter_ = new Above5("above 5 MeV"); }
      Above5* const filter = water->filter_;
      r.rm->SetUserInitialization(water);
      r.rm->SetUserAction(new Events(&r.told));
      r.rm->SetUserAction(new Steps(&r.told));
      r.gen = new Generator;
      r.rm->SetUserAction(r.gen);
      G4ParticleGun gun(3);
      auto* gamma = G4ParticleTable::GetParticleTable()->FindParticle("gamma");
      gun.SetParticleDefinition(gamma);
      gun.SetParticleEnergy(6 * MeV);
      gun.SetParticlePosition(G4ThreeVector(0, 0, -200));
      gun.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
      const bool by_gun = w.primaries(0) == 3;
      r.gen->make = [&](G4Event* e) {
        if (by_gun) { gun.GeneratePrimaryVertex(e); return; }
        for (int v = 0; v < w.primaries(e->GetEventID()); ++v) {
          auto* x = new G4PrimaryVertex(G4ThreeVector(0, 0, -200), 0);
          x->SetPrimary(G4PrimaryParticle(gamma, G4ThreeVector(0, 0, 1), 6 * MeV));
          e->AddPrimaryVertex(x);
        }
      };
      r.rm->Initialize();
      r.rm->SetRandomSeed(4711);
      const bool reference = !filtered && !late && w.primaries(0) == 1;
      const int n = reference ? 3 * kEvents : kEvents;
      r.rm->BeamOn(n);
      const G4VPrimitiveScorer* const scorer = G4SDManager::GetSDMpointer()->Scorers().at(0);
      if (reference) { single = r.told.score; }

      double sum = 0, sq = 0;
      bool ids = r.told.id.size() == static_cast<std::size_t>(n), scores = r.told.score.size() == r.told.id.size();
      std::size_t next = 0;
      for (int e = 0; e < n; ++e) {
        double of = 0;
        for (int p = 0; p < w.primaries(e); ++p) { of += single[next++]; }
        ids = ids && r.told.id[static_cast<std::size_t>(e)] == e;
        scores = scores && std::fabs(r.told.score[static_cast<std::size_t>(e)] - of) < 1e-9;
        if (filtered && of <= 5) { of = 0; }
        sum += of;
        sq += of * of;
      }
      std::printf("events of primaries, %-26s%s %d events: %.10g MeV and %.10g, by the single showers %.10g and %.10g\n", w.name,
                  filtered ? " above 5 MeV," : ",", n, scorer->total, scorer->total_sq, sum, sq);
      check(sum > 0, w.name, "nothing was scored");
      check(ids, w.name, "EndOfEventAction was not called once an event, in their order");
      check(scores, w.name, "the stepping action's energy of an event is not that of its primaries");
      check(std::fabs(scorer->total / sum - 1) < 1e-11 && std::fabs(scorer->total_sq / sq - 1) < 1e-11, w.name, "the sum or the squares are not those of the events");
      check(!filtered || filter->asked == r.told.id, w.name, "Accept was not asked once an event");
      delete r.rm;
    }
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IOLBF, 4096);
  Rig r;
  r.rm = new G4RunManager;
  r.rm->SetUserInitialization(new Boxes);
  r.gen = new Generator;
  r.rm->SetUserAction(r.gen);
  G4Random::setTheSeed(20261224);
  auto* gun = new G4ParticleGun(1);
  r.rm->SetGun(gun);
  gun->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("gamma"));
  r.gen->make = [&](G4Event* e) { gun->GeneratePrimaryVertex(e); };
  r.rm->Initialize();
  G4GPU_CUDA_CHECK(cudaMalloc(&r.d_rec, sizeof(StepRecord<double>) * static_cast<std::size_t>(r.capacity)));
  G4GPU_CUDA_CHECK(cudaMalloc(&r.d_ctl, sizeof(int) * 2));

  const auto ui = [](const std::string& c) {
    if (G4UImanager::GetUIpointer()->ApplyCommand(c) != 0) { check(false, c.c_str(), "the command is refused"); }
  };
  // One direction for all, off every axis, with the two unit vectors across it.
  const Vec3<double> axis = (1 / std::sqrt(14.0)) * Vec3<double>{1, 2, 3}, at{10, -20, 30};
  const auto along = [&](const Shot& s) { return dot(s.pos - at, axis); };
  const auto start = [&] {
    ui("/gun/particle gamma");
    ui("/gun/energy 6 MeV");
    ui("/gun/position 10 -20 30 mm");
    ui("/gun/direction 1 2 3");
  };
  const auto across2 = [&](const Shot& s) { const Vec3<double> d = s.pos - at; return dot(d, d) - along(s) * along(s); };

  {
    start();
    const char* n = "a point, a direction, an energy";
    const auto s = r.run(n, 100);
    all(n, "every primary is the one that the commands name", s, [&](const Shot& x) {
      const Vec3<double> a = x.pos - at, d = x.dir - axis;
      return dot(a, a) < 1e-16 && dot(d, d) < 1e-18 && std::fabs(x.e - 6) < 1e-12;
    });
  }
  {
    start();
    ui("/gun/beamRectangular 80 40 mm");
    const char* n = "/gun/beamRectangular 80 40 mm";
    const auto s = r.run(n, kN);
    mean(n, "distance from the axis squared, mm2", s, (80. * 80 + 40. * 40) / 3, across2);
    all(n, "on the plane across the direction, in the rectangle", s, [&](const Shot& x) {
      return std::fabs(along(x)) < 1e-7 && across2(x) <= 80. * 80 + 40. * 40 + 1e-6 && std::fabs(dot(x.dir, axis) - 1) < 1e-12; });
  }
  {
    start();
    ui("/gun/beamElliptical 80 40 mm");
    const char* n = "/gun/beamElliptical 80 40 mm";
    const auto s = r.run(n, kN);
    mean(n, "distance from the axis squared, mm2", s, (80. * 80 + 40. * 40) / 4, across2);
    all(n, "on the plane across the direction, in the ellipse", s, [&](const Shot& x) {
      return std::fabs(along(x)) < 1e-7 && across2(x) <= 80. * 80 + 1e-6 && std::fabs(dot(x.dir, axis) - 1) < 1e-12; });
  }
  {
    start();
    ui("/gun/angularSpread 30 deg");
    const char* n = "/gun/angularSpread 30 deg";
    const double c = std::cos(30 * 3.14159265358979323846 / 180);
    const auto s = r.run(n, kN);
    mean(n, "cosine to the direction", s, (1 + c) / 2, [&](const Shot& x) { return dot(x.dir, axis); });
    mean(n, "its square", s, (1 + c + c * c) / 3, [&](const Shot& x) { return dot(x.dir, axis) * dot(x.dir, axis); });
    all(n, "inside the cone, from the point", s, [&](const Shot& x) { const auto a = x.pos - at; return dot(x.dir, axis) > c - 1e-12 && dot(a, a) < 1e-14; });
  }
  {
    start();
    ui("/gun/isotropic");
    const char* n = "/gun/isotropic";
    const auto s = r.run(n, kN);
    mean(n, "cosine to x", s, 0, [](const Shot& x) { return x.dir.x; });
    mean(n, "cosine to y", s, 0, [](const Shot& x) { return x.dir.y; });
    mean(n, "cosine to z", s, 0, [](const Shot& x) { return x.dir.z; });
    mean(n, "cosine to z squared", s, 1. / 3, [](const Shot& x) { return x.dir.z * x.dir.z; });
  }
  const auto shell = [&](const char* n, const std::vector<Shot>& s) {
    // Outside the inner box's reach nothing: the sphere lies in it. Every place on it alike, and inside every line alike: the share of lines that
    // pass within half the radius of the centre is a quarter, as for a uniform isotropic flux; from uniform solid angle it would be 13%.
    mean(n, "z of the place, mm", s, 30, [](const Shot& x) { return x.pos.z; });
    mean(n, "its distance from the centre's plane, squared", s, 200. * 200 / 3, [&](const Shot& x) { return (x.pos.z - 30) * (x.pos.z - 30); });
    mean(n, "share of lines within half the radius", s, 0.25, [&](const Shot& x) {
      const Vec3<double> d = x.pos - at;
      return dot(d, d) - dot(d, x.dir) * dot(d, x.dir) < 100. * 100 ? 1. : 0.; });
    all(n, "on the sphere, and inward", s, [&](const Shot& x) { const auto d = x.pos - at; return std::fabs(std::sqrt(dot(d, d)) - 200) < 1e-6 && dot(d, x.dir) < 0; });
  };
  {
    start();
    ui("/gun/isotropicShell 200 mm");
    shell("/gun/isotropicShell 200 mm", r.run("/gun/isotropicShell 200 mm", kN));
  }
  {
    start();
    ui("/gun/volumeBox 90 60 30 mm");
    const char* n = "/gun/volumeBox 90 60 30 mm";
    const auto s = r.run(n, kN);
    mean(n, "x from the centre, squared", s, 2700, [](const Shot& x) { return (x.pos.x - 10) * (x.pos.x - 10); });
    mean(n, "y from the centre, squared", s, 1200, [](const Shot& x) { return (x.pos.y + 20) * (x.pos.y + 20); });
    mean(n, "z from the centre, squared", s, 300, [](const Shot& x) { return (x.pos.z - 30) * (x.pos.z - 30); });
    all(n, "in the box, along the direction", s, [&](const Shot& x) {
      return std::fabs(x.pos.x - 10) < 90 && std::fabs(x.pos.y + 20) < 60 && std::fabs(x.pos.z - 30) < 30 && std::fabs(dot(x.dir, axis) - 1) < 1e-12; });
  }
  const char* path = "test_gun_run_spectrum.csv";
  if (FILE* f = std::fopen(path, "w")) {
    std::fputs("MeV,intensity\n1,0\n2,1\n4,3\n10,6\n", f);
    std::fclose(f);
  }
  const auto spectrum = [&](const char* n, const std::vector<Shot>& s) {
    mean(n, "share of 1 to 2 MeV", s, 0.1, [](const Shot& x) { return x.e >= 1 && x.e < 2 ? 1. : 0.; });
    mean(n, "share of 2 to 4 MeV", s, 0.3, [](const Shot& x) { return x.e >= 2 && x.e < 4 ? 1. : 0.; });
    mean(n, "share of 4 to 10 MeV", s, 0.6, [](const Shot& x) { return x.e >= 4 && x.e <= 10 ? 1. : 0.; });
  };
  {
    start();
    ui(std::string("/gun/spectrum ") + path);
    spectrum("/gun/spectrum", r.run("/gun/spectrum", kN));
  }

  {
    start();
    ui("/gun/isotropicShell 200 mm");
    ui(std::string("/gun/spectrum ") + path);
    ui("/gun/number 3");
    const char* n = "/gun/number 3, a shell with a spectrum";
    const auto s = r.run(n, kN);
    check(s.size() == 3u * kN, n, "not three primaries an event");
    if (s.size() == 3u * kN) {
      bool one_place = true, own = true;
      for (std::size_t i = 0; i < s.size(); i += 3) {
        const Vec3<double> d = s[i].pos - s[i + 2].pos;
        one_place = one_place && dot(d, d) < 1e-12;
        own = own && s[i].e != s[i + 1].e && dot(s[i].dir, s[i + 1].dir) < 1 - 1e-12;
      }
      check(one_place, n, "the particles of a vertex start at different places");
      check(own, n, "the particles of a vertex have one energy or one direction");
      std::vector<Shot> third;
      for (std::size_t i = 2; i < s.size(); i += 3) { third.push_back(s[i]); }
      shell(n, third);  // the place is drawn once a vertex, the others' directions belong to it
      spectrum(n, third);
    }
    ui("/gun/number 1");
  }
  {
    // A neutron is killed when its clock passes 10 us (G4NeutronTrackingCut), and the world is crossed in 0.1 us. So the vertex's time decides.
    auto* neutron = G4ParticleTable::GetParticleTable()->FindParticle("neutron");
    for (const double t0 : {0., 20000.}) {
      r.gen->make = [&](G4Event* e) {
        auto* x = new G4PrimaryVertex(G4ThreeVector(0, 0, 0), t0);
        x->SetPrimary(G4PrimaryParticle(neutron, G4ThreeVector(0, 0, 1), 1));
        e->AddPrimaryVertex(x);
      };
      std::vector<double> a, b;
      const auto st = r.rm->RunEvents(100, a, b);
      std::printf("%-46s %lld of 100 neutrons killed by the time cut of 10 us\n", t0 == 0 ? "a vertex at 0 ns" : "a vertex at 20,000 ns", st.neutron_killed_n);
      check(st.neutron_killed_n == (t0 == 0 ? 0 : 100), "a vertex's time", "the cut did not see it");
    }
  }
  {
    // The builder's sources, through its own generator: two at a time, one event in four from the first.
    builder::Model m;
    m.sources.clear();
    builder::Source a, b;
    a.kind = builder::SourceKind::kBeam;
    a.profile = builder::BeamProfile::kElliptical;
    a.half_x = a.half_y = 50;
    a.pos[2] = -100;
    a.energy_MeV = 20;
    a.weight = 1;
    b.kind = builder::SourceKind::kIsotropicShell;
    b.pos[0] = at.x, b.pos[1] = at.y, b.pos[2] = at.z;
    b.radius = 200;
    b.spectrum_file = path;
    b.weight = 3;
    m.sources = {a, b};
    builder::ModelPrimary primary(&m);
    r.gen->make = [&](G4Event* e) { primary.GeneratePrimaries(e); };
    const char* n = "the builder's: a beam of weight 1, a shell of 3";
    const auto s = r.run(n, 2 * kN);
    std::vector<Shot> of_a, of_b;
    for (const Shot& x : s) { (std::fabs(x.e - 20) < 1e-9 ? of_a : of_b).push_back(x); }
    mean(n, "share of the first", s, 0.25, [](const Shot& x) { return std::fabs(x.e - 20) < 1e-9 ? 1. : 0.; });
    mean(n, "distance from the beam's axis squared, mm2", of_a, 50. * 50 / 2, [](const Shot& x) { return x.pos.x * x.pos.x + x.pos.y * x.pos.y; });
    shell(n, of_b);
    spectrum(n, of_b);
    r.rm->SetGun(gun);
  }
  std::remove(path);
  G4GPU_CUDA_CHECK(cudaFree(r.d_rec));
  G4GPU_CUDA_CHECK(cudaFree(r.d_ctl));
  events();
  std::printf("test_gun_run: %s\n", g_fails == 0 ? "OK" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
