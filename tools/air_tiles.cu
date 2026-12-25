// The port's side of ref/settings/air_tiles.cc: the same beam and tiles by `step_lepton` on the host, one thread, no card (P52, docs/RISK.md V1078).
//
//   air_tiles <events> <seed>       V1078: 1000000 events with each of the seeds 201 to 204
//
// Built like a host test, by cl alone: copy it to tests/, `bash tools/host_tests.sh air_tiles` makes out/host_tests/air_tiles.exe.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>
#include "core/rng.cuh"
#include "data/materials.cuh"
#include "host/element_selectors_upload.cuh"
#include "host/pe_upload.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/lepton_lambda.cuh"
#include "physics/scene.cuh"
#include "physics/stepper.cuh"
#include "../ref/settings/air_tiles.hh"
using namespace g4gpu;
using real_t = double;
struct Emitter {
  EmitterBooks books{};
  Vec3<real_t> pos{};
  int volume = 0, event = 0;
  unsigned int child_count = 0u;
  std::vector<TrackState<real_t>>* out = nullptr;
  __host__ __device__ int push(ParticleType t, const Vec3<real_t>& d, real_t e, int, unsigned short = 0) {
    ++child_count;
#ifndef __CUDA_ARCH__
    if (t != ParticleType::kElectron && t != ParticleType::kPositron) { return 0; }  // photons are not followed, there as here
    TrackState<real_t> p{};
    p.species = t; p.dir = d; p.pos = pos; p.ekin = e; p.volume = volume;
    p.begin(pos, d, e, volume, 1u, ProcessId::fIonisation, 0, 1);
    out->push_back(p);
#endif
    return 0;
  }
  __host__ __device__ int push_nucleus(int, int, const Vec3<real_t>&, real_t, int) { return 0; }
};
int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: air_tiles <events> [seed]\n"); return 2; }
  const int events = std::atoi(argv[1]);
  const auto key = run_key_of(argc > 2 ? std::atoll(argv[2]) : 1);
  auto table = std::make_unique<data::MaterialTable<real_t>>();
  data::build_b1_materials<real_t>(table->m);
  table->count = data::kNumMaterials;
  const data::Material<real_t>* mats = table->m;
  const int n_mats = table->count;
  auto sb = std::make_unique<data::SBTableSet<real_t>>();
  auto bt = std::make_unique<data::BremsTable<real_t>>();
  auto rt = std::make_unique<em::RangeTable<real_t>>();
  auto elements = std::make_unique<em::EmElementSelectors<real_t>>();
  auto urban = std::make_unique<em::UrbanTable<real_t>>();
  auto wv = std::make_unique<em::WentzelLeptonTable<real_t>>();
  auto lt = std::make_unique<em::LeptonLambdaTables<real_t>>();
  int zs[data::kMaxMaterials * data::kMaxElements], nz = 0;
  for (int j = 0; j < n_mats; ++j) { for (int i = 0; i < mats[j].n_elements; ++i) { zs[nz++] = static_cast<int>(mats[j].z[i] + 0.5); } }
  if (!data::load_sb_tables<real_t>(host::default_sb_dir(), zs, nz, *sb) || !host::make_element_selectors<real_t>(mats, n_mats, *elements)
      || !em::build_lepton_lambda_tables<real_t>(mats, n_mats, *sb, *lt)) { std::printf("FAIL: no Geant4 data\n"); return 1; }
  data::build_brems_tables<real_t>(mats, *sb, *bt, n_mats);
  em::build_range_table<real_t>(mats, *rt, sb.get(), n_mats);
  em::build_urban_table<real_t>(mats, n_mats, *urban);
  em::build_wentzel_lepton_table<real_t>(mats, n_mats, *wv);
  geom::Volume<real_t> vol[air::kTiles + 1];
  vol[0] = {{geom::SolidType::kBox, {air::kWorld, air::kWorld, air::kWorld}}, geom::make_translation<real_t>({0, 0, 0}), 0, data::kAir, 0};
  for (int i = 0; i < air::kTiles; ++i) {
    vol[i + 1] = {{geom::SolidType::kBox, {air::kHalf, air::kHalf, air::kThick}}, geom::make_translation<real_t>({air::x_of(i), 0, air::kZ}), 1, data::kWater, 0};
  }
  Scene<real_t> scene{};
  scene.geometry = geom::Geometry<real_t>{vol, air::kTiles + 1, 0};
  scene.materials = mats; scene.elements = elements.get(); scene.range_table = rt.get(); scene.brems = bt.get(); scene.sb = sb.get();
  scene.msc = urban.get(); scene.wv_lepton = wv.get(); scene.lepton_lambda = lt.get();
  air::Tally T;
  std::vector<TrackState<real_t>> stack;
  for (int ev = 0; ev < events; ++ev) {
    TrackState<real_t> p{};
    p.species = ParticleType::kElectron; p.dir = {0, 0, 1}; p.pos = {0.3, -0.2, 0}; p.ekin = air::kEnergy; p.volume = 0;
    p.begin(p.pos, p.dir, p.ekin, 0, 0u, ProcessId::fNotDefined, 0, 1);
    stack.assign(1, p);
    unsigned int track = 0;
    while (!stack.empty()) {
      p = stack.back();
      stack.pop_back();
      const bool primary = track == 0, positron = p.species == ParticleType::kPositron;
      const unsigned int id = track++;
      for (unsigned int n = 0;; ++n) {
        auto rng = Philox<real_t>::of(key, ev, id * 2654435761u + 17u, n, RngPurpose::kLepton);
        Emitter em;
        em.out = &stack;
        StepReport<real_t> r;
        real_t edep = 0;
        const int from = p.volume;
        const bool alive = step_lepton(scene, p, positron, rng, em, edep, r);
        T.step(from, p.volume == geom::kOutsideWorld ? -1 : p.volume, edep, p.ekin, p.pos.x, p.pos.y, primary);
        if (!alive || !(p.ekin > 0)) { break; }
      }
    }
    T.end();
  }
  T.print("G4GPU");
}
