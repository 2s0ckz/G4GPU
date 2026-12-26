// The seat table on the device: `seats::Table` (host/seat_loop.hh) over one TrackBuffer. The decisions are the
// loop's, tested on the host; this file only carries them out. docs/RISK.md V1000-V1004.
//
// MEMORY. One device range, the one the two-copy loop splits into its two buffers: the staging buffer, the
// captain's, the lists, and all the rest seats. Nothing here grows with the number of events.
//
// ONE COPY BACK A BEAT. `finish_steps` launches the next scan behind the steps, so the scan's counts and the
// steps' cursors come back together; `census` answers from that unless something moved since.
//
// FILED REACTIONS ARE KEPT ON THE HOST, one vector a kind, bounded by the queues' room. Every step launch
// leaves the device's queues empty again, so its whole length is room for the next. An entry is 400
// bytes and costs its trip under a microsecond, where running it costs the card 20 and more.
#pragma once
#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <functional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "host/event_scores.cuh"
#include "host/flat_drain.cuh"  // lose_one
#include "host/seat_closing.cuh"
#include "host/seat_kernels.cuh"
#include "host/seat_loop.hh"
#include "host/seat_state.cuh"
#include "host/transport_run.cuh"
#include "host/transport_run_impl.cuh"

namespace g4gpu::host {

using seats::ll;

/// What the engine lends a table for a run: its tables, its books, its memory. All owned by the engine.
template <typename real_t, typename StepHook>
struct SeatEngine {
  // Braces on every member: a `TrajectoryBuffer` has no initialisers of its own, and `Serve` draws nothing
  // and so never sets one. The step kernels then wrote segments through whatever the stack held.
  Scene<real_t> scene{};
  StepHook hook{};
  had::HadronicWiring<real_t> wiring{};
  EmitterBooks books{};         ///< `carried_away` is a row of `stride` entries, one an event slot
  double* score = nullptr;      ///< n_scorers rows of `stride`
  int stride = 0, n_scorers = 0;  ///< books.non_ionizing_rows > 0: as many rows more, for that part of each
  double* voxel_score = nullptr;
  int* status_warn = nullptr;
  SecondaryArena sec{};
  vis::TrajectoryBuffer traj{};
  const had::NeutronGeneralXs<real_t>* neutron_xs = nullptr;
  double* killed_energy = nullptr;
  int* killed_n = nullptr;
  const had::InteractionPool<real_t>* pool = nullptr;
  int pool_slots = 0;
  int flat_lanes[2] = {0, 0};  ///< reactions that run side by side on the flat path: Binary, light-ion; 0: they run on the pool's slots
  std::vector<int> nucleons;   ///< by material: no nucleus in it has more
  /// Runs `n` hadronic reactions, their products appended to the buffer. The engine's own drain, which knows
  /// which of its pools and which path (flat or a thread a reaction) serves each model. The scene is the table's: another one knows neither the run's
  /// seed nor whose event is in a slot, and the reactions drew without both (docs/RISK.md V1196).
  std::function<void(const Scene<real_t>&, const had::PendingInteraction<real_t>*, int, TrackBuffer<real_t>,
                     const had::HadronicWiring<real_t>&, const EmitterBooks&)>
      hadronic;
  /// Asked after a launch of photo- or lepto-nuclear reactions: did the driver have to raise the stack for it (V1181)?
  /// `hadronic` asks for itself.
  std::function<void()> stack_holds;
  char* arena = nullptr;
  std::size_t arena_bytes = 0;
  int threads = 128;

  /// The name of a part that is needed and was not lent, or null. Asked before the first launch: a pointer
  /// forgotten here is an illegal access at best, and at worst a deposit that nobody misses.
  const char* missing() const {
    if (arena == nullptr || arena_bytes == 0) { return "the arena"; }
    if (score == nullptr || n_scorers < 1 || stride < 1) { return "the score rows"; }
    if (scene.geometry.volumes == nullptr || scene.geometry.n_volumes < 1) { return "the volumes"; }
    if (wiring.emx_queue.items == nullptr || wiring.emx_queue.capacity < 1) {
      return "the photo- and lepto-nuclear queue";
    }
    if (wiring.queue.items == nullptr || wiring.queue.capacity < 1) { return "the reaction queue"; }
    if (neutron_xs == nullptr) { return "the neutron's cross sections"; }
    if (killed_energy == nullptr || killed_n == nullptr) { return "the books of the killed neutrons"; }
    if (status_warn == nullptr) { return "the counter of unknown track statuses"; }
    if (traj.max_event > 0 && (traj.count == nullptr || traj.dropped == nullptr || traj.x0 == nullptr)) {
      return "the trajectory store it asks to draw into";
    }
    if (threads < 1) { return "the threads a block"; }
    return nullptr;
  }
  /// What was lent and must not be, or null.
  const char* refused() const {
    if (seats::event_table_of(books, 0) != nullptr) {
      return "the scores go to a table by event that the engine lent (EmitterBooks::by_event). The seat scheduler keeps its own, which it "
             "takes off the card between launches (seats::Config::event_table). Use that, the two-copy loop or the score rows";
    }
    return nullptr;
  }
};

/// `G4GPU_LOOP_PROFILE=1`: the time of each part of a beat by CUDA events, as the two-copy loop's own profile
/// has it, so that the two can be laid side by side. The events are read after the beat's one synchronising copy.
/// `G4GPU_LOOP_PROFILE_CSV=<path>` writes a row a beat. A profiled run's wall clock is not a rate.
struct SeatProfile {
  enum Part : int { kLayOut = 0, kSeated, kWide, kSteps, kScan, kPack, kParts };
  bool on = false;
  std::FILE* csv = nullptr;
  std::vector<cudaEvent_t> ev;
  int used = 0;
  int part[64] = {};
  double ms[kParts] = {}, wall = 0;
  long long calls[kParts] = {}, items[kParts] = {}, beats = 0, seats_seen = 0;
  long long bin_beats[4] = {}, bin_steps[4] = {};
  double bin_wall[4] = {}, bin_step_ms[4] = {};
  long long ready = 0, steps = 0;  // this beat's
  std::chrono::steady_clock::time_point t0;

  void init() {
    const char* v = std::getenv("G4GPU_LOOP_PROFILE");
    on = v != nullptr && v[0] != '\0' && v[0] != '0';
    if (!on) { return; }
    ev.resize(128);
    for (cudaEvent_t& e : ev) { G4GPU_CUDA_CHECK(cudaEventCreate(&e)); }
    if (const char* path = std::getenv("G4GPU_LOOP_PROFILE_CSV")) { csv = std::fopen(path, "w"); }
    if (csv != nullptr) { std::fprintf(csv, "beat,seats,ready,steps,layout,seated,wide,step,scan,wall\n"); }
    t0 = std::chrono::steady_clock::now();
  }
  ~SeatProfile() {
    for (cudaEvent_t e : ev) { cudaEventDestroy(e); }
    if (csv != nullptr) { std::fclose(csv); }
  }
  void begin() {
    if (on && used < 64) { G4GPU_CUDA_CHECK(cudaEventRecord(ev[static_cast<std::size_t>(2 * used)], 0)); }
  }
  void end(Part p, long long n) {
    if (!on || used >= 64) { return; }
    G4GPU_CUDA_CHECK(cudaEventRecord(ev[static_cast<std::size_t>(2 * used + 1)], 0));
    part[used++] = p;
    ++calls[p];
    items[p] += n;
  }
  /// After the beat's read-back.
  void close(long long seats) {
    if (!on) { return; }
    double of[kParts] = {};
    for (int i = 0; i < used; ++i) {
      float m = 0;
      G4GPU_CUDA_CHECK(cudaEventSynchronize(ev[static_cast<std::size_t>(2 * i + 1)]));
      G4GPU_CUDA_CHECK(cudaEventElapsedTime(&m, ev[static_cast<std::size_t>(2 * i)],
                                            ev[static_cast<std::size_t>(2 * i + 1)]));
      of[part[i]] += m;
      ms[part[i]] += m;
    }
    used = 0;
    const auto now = std::chrono::steady_clock::now();
    const double w = std::chrono::duration<double, std::milli>(now - t0).count();
    t0 = now;
    wall += w;
    ++beats;
    seats_seen += seats;
    const int b = (steps < 1000) ? 0 : (steps < 100000) ? 1 : (steps < 500000) ? 2 : 3;
    ++bin_beats[b];
    bin_steps[b] += steps;
    bin_wall[b] += w;
    bin_step_ms[b] += of[kSteps];
    if (csv != nullptr) {
      std::fprintf(csv, "%lld,%lld,%lld,%lld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", beats, seats, ready, steps,
                   of[kLayOut], of[kSeated], of[kWide], of[kSteps], of[kScan], w);
    }
    ready = steps = 0;
  }
  void report() const {
    if (!on || beats == 0) { return; }
    static const char* const kName[kParts] = {"lay out", "seat and admit", "wide steps", "steps", "scan", "pack"};
    double gpu = 0;
    for (double m : ms) { gpu += m; }
    std::printf("\n== seat loop profile (G4GPU_LOOP_PROFILE) ==\n  %lld beats, wall %.1f ms: %.1f ms of GPU "
                "in the timed parts, %.1f ms outside them; %.0f seats passed over a beat\n",
                beats, wall, gpu, wall - gpu, static_cast<double>(seats_seen) / beats);
    for (int p = 0; p < kParts; ++p) {
      if (calls[p] == 0) { continue; }
      std::printf("  %-16s %8lld spans %10.1f ms %14lld items %10.2f ns an item\n", kName[p], calls[p], ms[p],
                  items[p], items[p] > 0 ? 1e6 * ms[p] / static_cast<double>(items[p]) : 0.0);
    }
    static const char* const kBin[4] = {"under 1,000", "to 100,000", "to 500,000", "more"};
    for (int b = 0; b < 4; ++b) {
      std::printf("  steps a beat %-12s %6lld beats %14lld steps %10.1f ms wall %10.1f ms of steps\n", kBin[b],
                  bin_beats[b], bin_steps[b], bin_wall[b], bin_step_ms[b]);
    }
  }
};

inline int seat_env(const char* name, int otherwise) {
  const char* v = std::getenv(name);
  return (v != nullptr && v[0] != '\0') ? std::atoi(v) : otherwise;
}

/// The children a step of each species makes at most in 77 million steps of Geant4's own showers (docs/RISK.md
/// V1002). A GUESS AT THE WIDTH AND NOTHING ELSE: a step that makes more is given back and taken again.
inline void seat_grants(seats::Tuning* t) {
  for (int& g : t->grant) { g = 3; }
  t->grant[kSpeciesElectron] = 1;
  t->grant[kSpeciesGamma] = t->grant[kSpeciesPositron] = 2;
  for (int sp : {kSpeciesNeutron, kSpeciesProton, kSpeciesDeuteron, kSpeciesTriton, kSpeciesHe3,
                 kSpeciesAlpha, kSpeciesGenericIon, kSpeciesAntiProton}) {
    t->grant[sp] = 1;
  }
  t->grant[kSpeciesPionPlus] = t->grant[kSpeciesPionMinus] = 2;
  const int forced = seat_env("G4GPU_SEATS_GRANT", 0);  // for the test that the redo is right
  if (forced > 0) {
    for (int& g : t->grant) { g = forced; }
  }
}

template <typename real_t, typename StepHook>
class SeatTable final : public seats::Table {
 public:
  using Pending = had::PendingInteraction<real_t>;
  static constexpr int kTransfer = 32768;  ///< tracks one copy to or from the host carries

  /// `fraction` scales the seats alone: a run at 0.01 must give the same doses (Config::seat_fraction).
  /// `live_events` > 0 keeps a live count for that many event slots.
  /// `c` for the names of its volumes and for those that are the host's.
  SeatTable(const SeatEngine<real_t, StepHook>& e, const seats::Tuning& tune, double fraction,
            int live_events, const seats::Config* c = nullptr)
      : e_(e), tune_(tune), keyed_(seat_env("G4GPU_SORT_KEYS", 1)) {
    if (const char* what = e_.missing()) {
      std::printf("\nFATAL: the seat table was not given %s.\n", what);
      seats::leave(3);
    }
    if (const char* what = e_.refused()) {
      std::printf("\nFATAL: %s.\n", what);
      seats::leave(3);
    }
    G4GPU_CUDA_CHECK(cudaGetDevice(&device_));
    prof_.init();
    auto t = std::chrono::steady_clock::now();
    const auto mark = [&](const char* what) {
      const auto now = std::chrono::steady_clock::now();
      if (prof_.on) {
        std::printf("  seat table, %s: %.1f ms\n", what, std::chrono::duration<double, std::milli>(now - t).count());
      }
      t = now;
    };
    // Where 150 ms of every run's start go: whatever was asked of the card before, its first word of the arena, or
    // the clearing itself. The waits are only there when somebody reads the marks.
    if (prof_.on) {
      G4GPU_CUDA_CHECK(cudaStreamSynchronize(0));
      mark("what the card still had to do");
      G4GPU_CUDA_CHECK(cudaMemset(e_.arena, 0, 256));
      G4GPU_CUDA_CHECK(cudaStreamSynchronize(0));
      mark("the arena's first bytes");
    }
    carve(fraction, live_events, c != nullptr ? c->event_table : 0);
    neutrinos_before_ = neutrinos();
    emx_done(emx_before_);
    mark("the arena carved and emptied");
    if (prof_.on) { G4GPU_CUDA_CHECK(cudaStreamSynchronize(0)); }
    mark("the card has caught up");
    streams();
    mark("an event");
    thresholds();
    mark("thresholds");
    G4GPU_CUDA_CHECK(cudaMalloc(&d_block_, sizeof(SeatBlock)));
    G4GPU_CUDA_CHECK(cudaMalloc(&d_captain_, sizeof(CaptainBlock)));
    G4GPU_CUDA_CHECK(cudaMalloc(&d_layout_, sizeof(SeatLayout)));
    G4GPU_CUDA_CHECK(cudaMalloc(&d_wide_, sizeof(seats::WideItem) * seats::kWideList));
    G4GPU_CUDA_CHECK(cudaMemset(d_block_, 0, sizeof(SeatBlock)));
    G4GPU_CUDA_CHECK(cudaMemset(d_captain_, 0, sizeof(CaptainBlock)));
    mark("its counters");
    staging_.view.count = &d_block_->staged;
    staging_.view.overflow = &d_block_->staging_overflow;
    captain_staging_.view.count = &d_captain_->staged;
    captain_staging_.view.overflow = &d_captain_->staging_overflow;
    for (DeviceTracks<real_t>* t : {&table_, &staging_, &captain_staging_}) { t->view.nonfinite = &d_block_->nonfinite; }
    e_.wiring.emx_queue.cursor = &d_block_->emx_cursor;
    e_.wiring.queue.cursor = &d_block_->queue_cursor;
    if constexpr (kStockHook) {
      if (e_.hook.deposits != nullptr) {
        hit_places_ = e_.hook.deposit_capacity;
        e_.hook.deposit_count = &d_block_->hits;
        e_.hook.deposit_lost = &d_block_->hits_lost;
        h_hits_.resize(4096);
      }
    }
    captain_wiring_ = e_.wiring;
    captain_wiring_.emx_queue.items = d_captain_items_;
    captain_wiring_.emx_queue.cursor = &d_captain_->emx_cursor;
    captain_wiring_.emx_queue.capacity = 1;
    captain_wiring_.queue.items = d_captain_items_ + 1;
    captain_wiring_.queue.cursor = &d_captain_->queue_cursor;
    captain_wiring_.queue.capacity = 1;
    // From the geometry the kernels use, so that a reaction's deposit cannot meet other numbers than a step's.
    std::vector<geom::Volume<real_t>> volumes(static_cast<std::size_t>(e_.scene.geometry.n_volumes));
    G4GPU_CUDA_CHECK(cudaMemcpy(volumes.data(), e_.scene.geometry.volumes,
                                sizeof(geom::Volume<real_t>) * volumes.size(), cudaMemcpyDeviceToHost));
    for (const auto& v : volumes) { score_of_.push_back(v.score_index); }
    if (c != nullptr) { name_volumes(*c, static_cast<int>(volumes.size())); }
    mark("the rest");
  }
  ~SeatTable() override {
#ifdef G4GPU_TREE_GEOMETRY
    sums_.free();
#endif
    cudaFree(d_block_);
    cudaFree(d_round_);
    cudaFree(d_back_);
    cudaFree(d_captain_);
    cudaFree(d_layout_);
    cudaFree(d_wide_);
    if (d_host_ != nullptr) { cudaFree(d_host_); }
    if (d_host_list_ != nullptr) { cudaFree(d_host_list_); }
    if (d_spread_ != nullptr) { cudaFree(d_spread_); }
    if (d_live_ != nullptr && made_at_ == 0) { cudaFree(d_live_); }  // else it is a piece of the arena
    if (d_number_ != nullptr) { cudaFree(d_number_); }
    for (cudaStream_t s : stream_) {
      if (s != nullptr) { cudaStreamDestroy(s); }
    }
    for (cudaEvent_t s : done_) {
      if (s != nullptr) { cudaEventDestroy(s); }
    }
    cudaEventDestroy(fork_);
  }
  SeatTable(const SeatTable&) = delete;
  SeatTable& operator=(const SeatTable&) = delete;

  // ---------------------------------------------------------------- what the loop asks

  void begin_thread() override { G4GPU_CUDA_CHECK(cudaSetDevice(device_)); }
  ll seats() const override { return n_seats_; }
  ll reserve() const override { return n_reserve_; }

  void census(seats::Census* c) override {
    if (!fresh_) {
      scan();
      tally(0);
      while (take_host_tracks()) {
        scan();
        tally(0);
      }
    }
    c->clear();
    c->free = h_.n_free + (n_seats_ - top_) + low_;
    c->used = n_seats_ - c->free;
    prof_.ready = c->used;
    c->n_wide = std::min(h_.n_wide, seats::kWideList);
    c->wide_total = h_.n_wide;
    for (int i = 0; i < c->n_wide; ++i) { c->wide[i] = h_wide_[static_cast<std::size_t>(i)]; }
    for (int b = 0; b < kSeatBuckets; ++b) {
      c->ready[b / kSortKeys][b % kSortEnergyBins] += h_.counts[b];
    }
    // The sums' parts leave the card before a beat that may need more room than is left. Nothing steps now.
    if (spill_ > 0) {
      const ll room = sums_.room();
      if (room < spill_ && room < adds_per_step() * (c->total_ready() + c->n_wide + 1)) { make_room(); }
    }
  }

  seats::StepRoom room() const override {
    seats::StepRoom r;
    ll em = 0, hadronic = 0;
    for (int k = 0; k < seats::kNumWork; ++k) {
      (is_em_extra(k) ? em : hadronic) += static_cast<ll>(filed_[k].size());
    }
    r.free[seats::kRoomEmExtra] = e_.wiring.emx_queue.capacity - em;
    r.free[seats::kRoomReactions] = e_.wiring.queue.capacity - hadronic;
    r.free[seats::kRoomHostTracks] = 1;  // one the host has no room for waits in its seat
    r.free[seats::kRoomHits] = hit_places_ - h_.hits - kHitsKept;
    r.uses[seats::kRoomEmExtra] = em_extra_species_;
    r.uses[seats::kRoomReactions] = hadron_species_;
    r.uses[seats::kRoomHits] = (hit_places_ > 0) ? (1u << kNumTrackSpecies) - 1u : 0u;
    if (spill_ > 0) {
      r.free[seats::kRoomAdds] = sums_.room() / adds_per_step() - 1;  // the captain's own
      r.uses[seats::kRoomAdds] = (1u << kNumTrackSpecies) - 1u;
    }
    std::memcpy(r.from_band, from_band_, sizeof from_band_);
    return r;
  }

  /// `placing` seats go to new tracks and wide steps in this beat, before the plan's launches.
  void lay_out(const seats::StepPlan& p, ll placing) override {
    placed_ = 0;
    fresh_ = false;
    std::fill(n_of_, n_of_ + kNumTrackSpecies, 0);
    count_steps(p);
    sabotage();
    if (!open_flow(p.n, placing)) {
      fresh_tracks_ = placing;
      ll seats = placing;
      for (int sp = 0; sp < kNumTrackSpecies; ++sp) { seats += static_cast<ll>(n_of_[sp]) * tune_.grant[sp]; }
      reach(seats);
    }
    if (p.n > 0) { list_steps(); }
  }
  void count_steps(const seats::StepPlan& p) {
    int at = 0;
    for (int sp = 0; sp < kNumTrackSpecies; ++sp) {
      base_[sp] = at;
      ll left[kSortEnergyBins];
      std::copy(p.take[sp], p.take[sp] + kSortEnergyBins, left);
      for (int k = 0; k < kSortKeys; ++k) {
        const int b = sp * kSortKeys + k;
        const ll n = std::min<ll>(h_.counts[b], left[k % kSortEnergyBins]);
        left[k % kSortEnergyBins] -= n;
        h_layout_.cursor[b] = at;
        at += static_cast<int>(n);
        h_layout_.end[b] = at;
      }
      n_of_[sp] = at - base_[sp];
    }
  }
  void list_steps() {
    h_layout_.flow = {static_cast<int>(flow_.start + flow_.placing), 0};
    G4GPU_CUDA_CHECK(cudaMemcpy(d_layout_, &h_layout_, sizeof h_layout_, cudaMemcpyHostToDevice));
    prof_.begin();
    seat_layout<real_t><<<blocks(top_ - low_), kBlock>>>(table_.view, static_cast<int>(low_), static_cast<int>(top_),
                                                 e_.scene.geometry.volumes, keyed_, d_layout_, d_list_, host_);
    G4GPU_CUDA_CHECK(cudaGetLastError());
    prof_.end(SeatProfile::kLayOut, top_ - low_);
  }

  void line_to_table(const int* reserve_seats, int n) override {
    if (n <= 0) { return; }
    seated_ += n;
    upload(d_captain_list_, reserve_seats, n);
    seat_move<real_t><<<blocks(n), kBlock>>>(table_.view, d_captain_list_, 0, true, table_.view, grant(n), n, 0);
    lose_placed(25, n);
    G4GPU_CUDA_CHECK(cudaStreamSynchronize(0));  // the list is used again within the beat
  }

  void seat_staged(ll n) override {
    if (n <= 0) { return; }
    seated_ += n;
    staged_ -= n;
    prof_.begin();
    seat_move<real_t><<<blocks(n), kBlock>>>(staging_.view, nullptr, static_cast<int>(staged_), false,
                                            table_.view, grant(n), static_cast<int>(n), 0);
    prof_.end(SeatProfile::kSeated, n);
    lose_placed(27, n);
    set_staged();
  }

  void name_event(seats::EventSlot e, std::uint64_t number) override {
    if ((number >> 32) != 0) {  // cut to 32 bits, it would draw another event's numbers
      broken_text_ = "event number " + std::to_string(number) + " is above 2^32, which is what a random stream can name";
      broken_ = broken_text_.c_str();
    }
    h_number_[static_cast<std::size_t>(e)] = static_cast<std::uint32_t>(number);
    numbers_new_ = true;
  }
  void admit(const seats::EventSlot* event, const seats::Track* t, ll n) override {
    // Whole and once an admission: 4 bytes a slot, and the launches already on their way have no track of a new event.
    if (numbers_new_) { upload(d_number_, h_number_.data(), static_cast<int>(h_number_.size())); }
    numbers_new_ = false;
    seated_ += n;
    books.submitted += static_cast<std::uint64_t>(n);
    for (ll at = 0; at < n; at += kTransfer) {
      const int m = static_cast<int>(std::min<ll>(kTransfer, n - at));
      h_states_.resize(static_cast<std::size_t>(m));
      for (int i = 0; i < m; ++i) { to_state(event[at + i], t[at + i], &h_states_[static_cast<std::size_t>(i)]); }
      upload(d_states_, h_states_.data(), m);
      seat_import<real_t><<<blocks(m), kBlock>>>(d_states_, e_.scene.geometry, table_.view, grant(m), 0, m, 0);
      G4GPU_CUDA_CHECK(cudaGetLastError());
      if (n > kTransfer) { G4GPU_CUDA_CHECK(cudaStreamSynchronize(0)); }
    }
    live_fresh_ = false;
  }

  /// The key of the window's generators: the seed, and the part of the stream's position a track key cannot hold; and the
  /// position of its first event.
  void run_key(const RunKey& k, std::uint32_t event_base) {
    e_.scene.run_key = k;
    e_.scene.event_base = event_base;
  }
  /// The standalone engine's admission: the window's primaries are on the device already.
  void seed(const Primary<real_t>* prim, int first, ll n, unsigned int key_base) {
    seated_ += n;
    books.submitted += static_cast<std::uint64_t>(n);
    prof_.begin();
    seat_seed<real_t><<<blocks(n), kBlock>>>(table_.view, grant(n), e_.scene.geometry, prim, first,
                                            static_cast<int>(n), key_base);
    G4GPU_CUDA_CHECK(cudaGetLastError());
    lose_placed(26, n);
    prof_.end(SeatProfile::kSeated, n);
    live_fresh_ = false;
  }

  /// The redo: each step with its own number of seats. `books` is off, since the first attempt has booked what
  /// is not a track, and so is the trajectory.
  void step_wide(const seats::WideItem* w, int n) override {
#ifdef G4GPU_SEATS_SABOTAGE
    const std::uint64_t before = lose_host_ == 30 ? neutrinos() : 0;
    take_wide(w, n);
    if (lose_host_ == 30) { planted(static_cast<ll>(neutrinos() - before)); }
  }
#else
    take_wide(w, n);
  }
#endif
  void take_wide(const seats::WideItem* w, int n) {
    int at = 0, seat = 0;
    h_wide_list_.assign(static_cast<std::size_t>(2 * n + kNumTrackSpecies + 1), 0);
    int* list = h_wide_list_.data();
    int* offset = list + n;
    struct Run { int sp, first, n, offset; };
    std::vector<Run> runs;
    const int first_seat = static_cast<int>(placed_);
    for (int sp = 0; sp < kNumTrackSpecies; ++sp) {
      const int a = at;
      const int off = a + static_cast<int>(runs.size());
      for (int i = 0; i < n; ++i) {
        if (w[i].species != sp) { continue; }
        list[at] = w[i].seat;
        offset[off + at - a] = first_seat + seat;
        seat += w[i].need;
        ++at;
      }
      if (at > a) {
        offset[off + at - a] = first_seat + seat;
        runs.push_back({sp, a, at - a, off});
      }
    }
    placed_ += seat;
    upload(d_wide_list_, list, static_cast<int>(h_wide_list_.size()));
    const had::HadronicWiring<real_t> quiet = quieted(e_.wiring);
    prof_.begin();
    for (const Run& r : runs) {
      SeatGrants g = seat_source();
      g.first = 0;
      g.offset = d_wide_list_ + n + r.offset;
      launch(r.sp, d_wide_list_ + r.first, r.n, g, quiet, redo_books(), vis::TrajectoryBuffer{}, 0);
    }
    prof_.end(SeatProfile::kWide, n);
    launched_ += n;
  }  // counted in `books.steps` by their first attempt

  void step(const seats::StepPlan& p) override {
    int launching = 0;
    for (int n : n_of_) { launching += (n > 0) ? 1 : 0; }
    const bool forked = launching > 1;
    prof_.begin();
    if (forked) { G4GPU_CUDA_CHECK(cudaEventRecord(fork_, 0)); }
    if (e_.sec.cursor != nullptr) { G4GPU_CUDA_CHECK(cudaMemsetAsync(e_.sec.cursor, 0, sizeof(int))); }
    for (int sp = 0; sp < kNumTrackSpecies; ++sp) {
      const int n = n_of_[sp];
      if (n <= 0) { continue; }
      SeatGrants g;
      if (flow_.on) {
        g.top = -1;  // SeatGrants::flowing
        g.per = std::min(flow_children_, kFlowChildren);
        g.live = d_live_;
        g.made_at = made_at_;
        g.books = &d_block_->books;
      } else {
        g = grant(static_cast<ll>(n) * tune_.grant[sp]);
        g.per = tune_.grant[sp];
      }
      const cudaStream_t s = forked ? stream_of(sp) : 0;
      if (forked) { G4GPU_CUDA_CHECK(cudaStreamWaitEvent(s, fork_, 0)); }
      launch(sp, d_list_ + base_[sp], n, g, e_.wiring, e_.books, e_.traj, s);
      if (forked) {
        G4GPU_CUDA_CHECK(cudaEventRecord(done_[sp], s));
        G4GPU_CUDA_CHECK(cudaStreamWaitEvent(0, done_[sp], 0));
      }
    }
    prof_.end(SeatProfile::kSteps, p.n);
    prof_.steps = p.n;
    books.steps += static_cast<std::uint64_t>(p.n);
    launched_ += p.n;
  }
  void report_profile() const {
    prof_.report();
    if (prof_.on) { std::printf("  launches that wrote at the head: %lld, packed %lld times\n", flows_, packs_); }
    if (prof_.on && closing_.events > 0) {
      std::printf("  %lld events ended in %lld beats, %.4f calls to the driver for each\n", closing_.events, closing_.beats,
                  static_cast<double>(closing_.calls) / static_cast<double>(closing_.events));
    }
  }

  void finish_steps() override {
    if (flow_.on) {
      scan_flow();
    } else {
      if (placed_ > h_.n_free) { top_ = std::min(n_seats_, top_ + placed_ - h_.n_free); }
      placed_ = 0;
      scan();
    }
    settle_sums();
    prof_.close(top_ - low_);
    tally(static_cast<ll>(h_.emx_cursor) + h_.queue_cursor);
    if (h_.books.fault > 0) { broken_ = "a step filed a reaction and was short of seats"; }
    if (h_.unknown > 0) { broken_ = "a track of a species no kernel steps is in the table"; }
    if (h_.staging_overflow > 0) { broken_ = "the staging buffer overflowed"; }
    if (h_.hits_lost > 0) { broken_ = "the hit buffer overflowed"; }
    if (h_.nonfinite.count > 0) { broken_ = nonfinite_text(); }
    fetch(e_.wiring.emx_queue.items, h_.emx_cursor, e_.wiring.emx_queue.capacity);
    fetch(e_.wiring.queue.items, h_.queue_cursor, e_.wiring.queue.capacity);
    lose_filed();
    if (h_.emx_cursor > 0 || h_.queue_cursor > 0) {
      G4GPU_CUDA_CHECK(cudaMemsetAsync(&d_block_->emx_cursor, 0, 2 * sizeof(int)));
    }
    take_host_tracks();
    balance();
    pack();
  }
  const char* broken() const override { return broken_; }
  /// The first track with a NaN or an infinity in it, if any (docs/RISK.md V1121). Such a track must not go on, end, react
  /// or come back to the caller as if it were one: the run stops, whoever scores.
  const NonFiniteTrack& nonfinite() const { return h_.nonfinite; }
  const char* nonfinite_text() {
    const NonFiniteTrack& t = h_.nonfinite;
    const auto slot = static_cast<std::size_t>(t.event);
    char s[320];
    std::snprintf(s, sizeof s,
                  "%d track%s with a number that is not finite, the first a %s of %g MeV at step %u (key %08x, made by process %d) of "
                  "event %u",
                  t.count, t.count == 1 ? "" : "s", particle_name(static_cast<ParticleType>(t.species)), t.ekin, t.step,
                  t.rng_key, t.creator_process, slot < h_number_.size() ? h_number_[slot] : static_cast<unsigned>(t.event));
    nonfinite_text_ = s;
    return nonfinite_text_.c_str();
  }
  /// The same asked of the card itself, when an event or a window closes: no scan follows a reaction that left nothing.
  bool finite() {
    G4GPU_CUDA_CHECK(cudaMemcpy(&h_.nonfinite, &d_block_->nonfinite, sizeof h_.nonfinite, cudaMemcpyDeviceToHost));
    if (h_.nonfinite.count > 0) { broken_ = nonfinite_text(); }
    return h_.nonfinite.count == 0;
  }

  /// The ledger said "0 neutrinos booked" of every run. They are born and go out at once, so its sum closes either way.
  void close_books() override {
    begin_thread();
    const std::uint64_t n = neutrinos() - neutrinos_before_;
    books.born += n - books.carried;
    books.carried = n;
    // Photo- and leptonuclear reactions: what their kernels count as done and not what was given to them, so that one left out keeps
    // the ledger open (V1184). The hadrons' drain compares its own.
    unsigned long long done[2] = {};
    emx_done(done);
    for (int k = 0; k < 2; ++k) {
      const seats::Work w = k == 0 ? seats::Work::kPhotoNuclear : seats::Work::kLeptoNuclear;
      std::uint64_t& given = books.queue[static_cast<int>(w)].by_device;
      if (e_.wiring.emx_stats == nullptr || done[k] - emx_before_[k] == given) { continue; }
      std::printf("\nof %llu %s reactions given to the card %llu were done; the particles of the others are missing\n",
                  static_cast<unsigned long long>(given), k == 0 ? "photonuclear" : "leptonuclear", done[k] - emx_before_[k]);
      given = done[k] - emx_before_[k];
    }
  }

  /// Before and after a window of `n` events with G4GPU_SEATS_SIZES: the primary and every particle an event had after it.
  /// A projectile that goes on after a reaction counts once more; a neutrino is not counted.
  void sizes_clear() {
    if (made_at_ != 0) { G4GPU_CUDA_CHECK(cudaMemset(d_live_, 0, 2 * sizeof(int) * static_cast<std::size_t>(made_at_))); }
  }
  void sizes_report(int n, unsigned int first) {
    if (made_at_ == 0) { return; }
    std::vector<int> made(static_cast<std::size_t>(n));
    G4GPU_CUDA_CHECK(cudaMemcpy(made.data(), d_live_ + made_at_, sizeof(int) * made.size(), cudaMemcpyDeviceToHost));
    const auto top = std::max_element(made.begin(), made.end());
    double sum = 0;
    for (int m : made) { sum += m + 1.0; }
    std::printf("event sizes: %d events, %.6g particles in the mean, the largest %d (event %llu)\n", n, sum / n, *top + 1,
                static_cast<unsigned long long>(first) + static_cast<unsigned long long>(top - made.begin()));
  }

  // ---------------------------------------------------------------- products and reactions

  ll staged() const override { return staged_; }
  ll staging_room() const override { return staging_.view.capacity - staged_; }
  void import_tracks(seats::EventSlot e, const seats::Track* t, int n) override {
    for (int at = 0; at < n; at += kTransfer) {
      const int m = std::min(kTransfer, n - at);
      h_states_.resize(static_cast<std::size_t>(m));
      for (int i = 0; i < m; ++i) { to_state(e, t[at + i], &h_states_[static_cast<std::size_t>(i)]); }
      upload(d_states_, h_states_.data(), m);
      SeatGrants g;
      g.live = d_live_;
      seat_import<real_t><<<blocks(m), kBlock>>>(d_states_, e_.scene.geometry, staging_.view, g,
                                                static_cast<int>(staged_), m, 0);
      G4GPU_CUDA_CHECK(cudaGetLastError());
      if (n > kTransfer) { G4GPU_CUDA_CHECK(cudaStreamSynchronize(0)); }
      staged_ += m;
    }
    set_staged();
    live_fresh_ = false;
  }

  ll filed(seats::Work w) const override {
    if (w == seats::Work::kHostTrack) { return static_cast<ll>(host_tracks_.size()); }
    return static_cast<ll>(filed_[static_cast<int>(w)].size());
  }
  /// The kinds whose kernels ask for their places (had::RoomClaim), a bit each. The others get `max_device_products` each before they start.
  static constexpr unsigned kAsksForRoom = (1u << seats::kNumReactions) - 1u;  // all: one commit serves the slots, one the lanes, one the photo- and leptonuclear drain
  static bool asks(seats::Work w) { return (kAsksForRoom >> static_cast<int>(w)) & 1u; }
  /// As many as run side by side, if the staging buffer is expected to hold the products of so many like the next one.
  ll react_width(seats::Work w) const override {
    const int lanes = w == seats::Work::kBinary ? e_.flat_lanes[0] : w == seats::Work::kLightIon ? e_.flat_lanes[1] : 0;
    const std::vector<Pending>& q = filed_[static_cast<int>(w)];
    if (lanes <= 0) { return e_.pool_slots; }
    const double each = !asks(w) ? tune_.max_device_products : q.empty() ? 1 : places_for(q.back()) * yield(w);
    return std::clamp<ll>(static_cast<ll>(static_cast<double>(staging_.view.capacity - tune_.max_device_products) / each), 1, lanes);
  }
  /// Products expected of one reaction at the most: every nucleon of the target and of the projectile alone, a pion for each 100 MeV, 16 photons and
  /// electrons (P61). NOT a limit, for a cascade of photons has none. It only says how many are worth starting; who finds no place comes again.
  ll places_for(const Pending& p) const {
    if (guess_ > 0) { return guess_; }
    int target = 0;
    if (p.material >= 0 && p.material < static_cast<int>(e_.nucleons.size())) {
      target = e_.nucleons[static_cast<std::size_t>(p.material)];
    } else {
      for (int a : e_.nucleons) { target = std::max(target, a); }
    }
    const double mass = p.species == ParticleType::kGenericIon ? 940.0 * ion_a_of(p.track.ion_za)
                                                              : static_cast<double>(particle_def<real_t>(p.species).mass);
    return static_cast<ll>(target + std::ceil(mass / 930.0) + static_cast<double>(p.track.ekin) / 100.0) + 16;
  }
  /// Of the places above, the part to hold for a reaction of this kind: half as much again as those made so far in the run took, all of them before the first. A proton of
  /// 1 GeV in lead makes 9 products where 235 are possible, and a round of the flat path costs the card as much with 1,000 reactions as with 16,384: held
  /// in full, the rounds were too narrow by an order of magnitude (docs/RISK.md V1017). Too little held costs a reaction made twice, and nothing else.
  double yield(seats::Work w) const {
    const Yield& y = yield_[static_cast<int>(w)];
    return guess_ > 0 || y.held <= 0 ? 1.0 : std::clamp(1.5 * y.made / y.held, 1e-3, 1.0);
  }
  double fullest_round() const override { return fullest_; }


  ll react(seats::Work w, ll n, bool low_first, double* seconds) override {
    std::vector<Pending>& q = filed_[static_cast<int>(w)];
    n = std::min(n, static_cast<ll>(q.size()));
    if (staging_room() < tune_.max_device_products) { return 0; }
    if (!asks(w)) { n = std::min(n, staging_room() / tune_.max_device_products); }
    if (hit_places_ > 0) { n = std::min<ll>(n, hit_places_ - h_.hits); }
    if (spill_ > 0) {  // before the launch, never within it: the parts are read while it writes them
      if (sums_.room() < adds_per_step() * n) { make_room(); }
      n = std::min(n, sums_.room() / adds_per_step());
    }
    if (n <= 0) { return 0; }
    order(&q, low_first);
    double expected = 0;
    const double part = yield(w);
    if (asks(w)) {
      ll fits = 0;
      for (; fits < n; ++fits) {
        const double more = part * static_cast<double>(places_for(q[q.size() - 1 - static_cast<std::size_t>(fits)]));
        if (fits > 0 && expected + more > static_cast<double>(staging_room())) { break; }
        expected += more;
      }
      n = fits;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const ll before = staged_;
    const std::size_t first = q.size() - static_cast<std::size_t>(n);
    const had::HadronicWiring<real_t>& wiring = asks(w) ? with_room(static_cast<int>(n)) : e_.wiring;
    if (!run_reactions(w, q.data() + first, static_cast<int>(n), wiring, staging_.view)) { return 0; }
    // Who found no place stays filed, as it was: only what is made is counted off below.
    back_.clear();
    if (asks(w) && !take_back(static_cast<int>(n))) { return 0; }
    const ll asked = n;
    n -= static_cast<ll>(back_.size());
    books.queue[static_cast<int>(w)].redone += back_.size();
    int counts[2] = {};  // staged, staging_overflow
    G4GPU_CUDA_CHECK(cudaMemcpy(counts, &d_block_->staged, sizeof counts, cudaMemcpyDeviceToHost));
    settle_sums();
    if (counts[1] > 0) { broken_ = "the staging buffer overflowed"; }
    staged_ = counts[0];
    if (hit_places_ > 0) {
      G4GPU_CUDA_CHECK(cudaMemcpy(&h_.hits, &d_block_->hits, sizeof(int), cudaMemcpyDeviceToHost));
    }
    const int made = static_cast<int>(staged_ - before);
    if (d_live_ != nullptr) {
      if (made > 0) {
        seat_count<real_t><<<blocks(made), kBlock>>>(staging_.view, static_cast<int>(before), made, 1, d_live_);
        if (made_at_ != 0) {
          seat_count<real_t><<<blocks(made), kBlock>>>(staging_.view, static_cast<int>(before), made, 1,
                                                       d_live_ + made_at_);
        }
        // The card has counted, so the host's copy is old. In a beat that steps nothing it was still taken for new: the projectile gone,
        // its products not seen, the event empty and closed while they flew (docs/RISK.md V1187, P61).
        live_fresh_ = false;
      }
    }
    // Out of the queue goes what was made, in the order that was there.
    std::size_t keep = first, next = 0;
    for (ll i = 0; i < asked; ++i) {
      const std::size_t at = first + static_cast<std::size_t>(i);
      if (next < back_.size() && back_[next] == static_cast<int>(i)) {
        if (keep != at) { q[keep] = q[at]; }
        ++keep, ++next;
      } else {
        uncount(q[at].track.event, 1);
      }
    }
    if (expected > 0 && asked >= 16) { fullest_ = std::max(fullest_, static_cast<double>(made) / expected); }
    if (asks(w) && n > 0) {  // who came back has made nothing: its share of the places is not counted
      yield_[static_cast<int>(w)].made += static_cast<double>(made);
      yield_[static_cast<int>(w)].held += expected / part * static_cast<double>(n) / static_cast<double>(asked);
    }
    seats::Ledger::Queue& b = books.queue[static_cast<int>(w)];
    b.by_device += static_cast<std::uint64_t>(n);
    b.products += static_cast<std::uint64_t>(made);
    // A projectile that goes on is among them, as a track ended and one born.
    books.born += static_cast<std::uint64_t>(made);
    books.ended += static_cast<std::uint64_t>(n);
    q.resize(keep);
    *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return n;
  }

  int export_requests(seats::Work w, int n, bool low_first, seats::Request* out) override {
    if (w == seats::Work::kHostTrack) {
      n = static_cast<int>(std::min<std::size_t>(host_tracks_.size(), static_cast<std::size_t>(std::max(n, 0))));
      for (int i = 0; i < n; ++i) {
        out[i] = host_tracks_.back();
        uncount(out[i].event, 1);
        host_tracks_.pop_back();
      }
      handed_[static_cast<int>(w)] += n;
      if (h_.n_host > 0) { fresh_ = false; }  // there was no room for these before
      return n;
    }
    std::vector<Pending>& q = filed_[static_cast<int>(w)];
    order(&q, low_first);
    int k = 0;
    for (; k < n && !q.empty(); ++k) {
      to_request(q.back(), w, &out[k]);
      uncount(q.back().track.event, 1);
      q.pop_back();
    }
    handed_[static_cast<int>(w)] += k;
    return k;
  }
  void refile(const seats::Request& r) override {
    filed_[static_cast<int>(r.work)].push_back(from_request(r));
    --handed_[static_cast<int>(r.work)];
    uncount(r.event, -1);
  }

  // ---------------------------------------------------------------- the captain

  seats::Elected elect(const seats::WideItem* wide) override {
    seats::Elected e;
    int seat = (wide != nullptr) ? wide->seat : -1;
    CaptainBlock c{};
    if (wide == nullptr) {
      c.best = ~0ull;
      c.seat = INT32_MAX;
      G4GPU_CUDA_CHECK(cudaMemcpy(d_captain_, &c, sizeof c, cudaMemcpyHostToDevice));
      seat_lowest<real_t><<<blocks(top_), kBlock>>>(table_.view, static_cast<int>(top_), host_, d_captain_);
      seat_lowest_seat<real_t><<<blocks(top_), kBlock>>>(table_.view, static_cast<int>(top_), host_, d_captain_);
      G4GPU_CUDA_CHECK(cudaMemcpy(&c, d_captain_, sizeof c, cudaMemcpyDeviceToHost));
      if (c.seat == INT32_MAX) { return e; }
      seat = c.seat;
    }
    mark(seat, true, &c);
    e.seat = seat;
    e.species = c.species;
    e.band = (c.bucket % kSortKeys) % kSortEnergyBins;
    if (wide == nullptr) { --h_.counts[c.bucket]; }
    return e;
  }
  void release_root(int seat) override {
    CaptainBlock c{};
    mark(seat, false, &c);
  }

  seats::CaptainStep captain_step(int seat, const int* grants, int n) override {
    seats::CaptainStep r;
    int word = 0;
    G4GPU_CUDA_CHECK(cudaMemcpy(&word, table_.view.species + seat, sizeof(int), cudaMemcpyDeviceToHost));
    if (word < 0) {
      unbalanced("a track of the captain's is not in its seat");
      return r;
    }
    const int sp = species_index(static_cast<ParticleType>(word & kSeatSpeciesMask));
    captain_host_ = false;
    if (host_.on && captain_leaves(seat)) {
      r.species = sp;
      r.filed = true;
      r.work = seats::Work::kHostTrack;
      if (seat < n_seats_) { --seated_; }
      ++books.queue[static_cast<int>(r.work)].filed;
      captain_holds_[static_cast<int>(r.work)] = 1;
      return r;
    }
    // It has been tried before, here or as an ordinary wide step: its first attempt did the booking.
    const bool redo = ((word >> kSeatNeedShift) & kSeatNeedMask) != 0;
    h_captain_list_.assign(1, seat);
    h_captain_list_.insert(h_captain_list_.end(), grants, grants + n);
    upload(d_captain_list_, h_captain_list_.data(), n + 1);
    CaptainBlock c{};
    G4GPU_CUDA_CHECK(cudaMemcpy(d_captain_, &c, sizeof c, cudaMemcpyHostToDevice));
    SeatGrants g;
    g.free = d_captain_list_ + 1;
    g.n_free = g.per = n;
    g.live = d_live_;
    g.made_at = made_at_;
    g.books = &d_captain_->books;
    launch(sp, d_captain_list_, 1, g, redo ? quieted(captain_wiring_) : captain_wiring_,
           redo ? redo_books() : e_.books, redo ? vis::TrajectoryBuffer{} : e_.traj, 0);
    seat_captain_report<real_t><<<1, 32>>>(table_.view, seat, d_captain_list_ + 1, n, d_captain_);
    G4GPU_CUDA_CHECK(cudaGetLastError());
    G4GPU_CUDA_CHECK(cudaMemcpy(&c, d_captain_, sizeof c, cudaMemcpyDeviceToHost));
    books.steps += redo ? 0 : 1;
    live_fresh_ = false;
    r.species = sp;
    r.need = c.need;
    // The same equalities as `tally`, for the one step: what its kernel says against what its seats show.
    const StepCounts b = counts_between(StepBooks{}, c.books);
    if (b.read != 1 || b.ended + b.alive + b.filed + b.back != 1 || b.back != (c.need > n ? 1 : 0)
        || (b.back == 0 && b.alive != c.alive) || b.born != c.born || b.filed != c.emx_cursor + c.queue_cursor
        || c.books.fault != 0) {
      unbalanced("the captain's step and its seats do not agree");
    }
    if (c.need > n) { return r; }
    r.born = c.born;
    r.alive = c.alive != 0;
    books.born += static_cast<std::uint64_t>(b.born);
    books.ended += static_cast<std::uint64_t>(b.ended);
    if (c.alive == 0 && seat < n_seats_) { --seated_; }
#ifdef G4GPU_SEATS_SABOTAGE
    if (r.alive && lose_host_ == 23) { empty_seat(seat); }
    if (r.born > 0 && lose_host_ == 24) { empty_seat(grants[0]); }
#endif
    if (c.emx_cursor + c.queue_cursor > 0) {
      G4GPU_CUDA_CHECK(cudaMemcpy(&captain_item_, d_captain_items_ + (c.emx_cursor > 0 ? 0 : 1),
                                  sizeof captain_item_, cudaMemcpyDeviceToHost));
      r.filed = true;
      r.work = work_of(captain_item_);
      ++books.queue[static_cast<int>(r.work)].filed;
      captain_holds_[static_cast<int>(r.work)] = 1;
    }
    return r;
  }
  int captain_react() override {
    const seats::Work w = work_of(captain_item_);
    // The copy back that ended its step waited for every launch of the beat, so the sums may be looked at here.
    if (spill_ > 0) {
      settle_sums();
      if (sums_.room() < adds_per_step()) { make_room(); }
    }
    CaptainBlock c{};
    G4GPU_CUDA_CHECK(cudaMemcpy(d_captain_, &c, sizeof c, cudaMemcpyHostToDevice));
    if (!run_reactions(w, &captain_item_, 1, captain_wiring_, captain_staging_.view)) {
      return 0;
    }
    G4GPU_CUDA_CHECK(cudaMemcpy(&c, d_captain_, sizeof c, cudaMemcpyDeviceToHost));
    settle_sums();
    if (c.staging_overflow > 0) { broken_ = "a reaction has more products than the captain's buffer"; }
    uncount(captain_item_.track.event, 1 - c.staged);
    seats::Ledger::Queue& b = books.queue[static_cast<int>(w)];
    ++b.by_device;
    captain_holds_[static_cast<int>(w)] = 0;
    b.products += static_cast<std::uint64_t>(c.staged);
    books.born += static_cast<std::uint64_t>(c.staged);
    ++books.ended;
    return c.staged;
  }
  void captain_request(seats::Request* out) override {
    if (captain_host_) {
      *out = captain_track_;
      captain_gives(seats::Work::kHostTrack);
      uncount(out->event, 1);
      return;
    }
    to_request(captain_item_, work_of(captain_item_), out);
    captain_gives(work_of(captain_item_));
    uncount(captain_item_.track.event, 1);
  }
  void captain_seat(seats::EventSlot e, const seats::Track* t, const int* seats, int n) override {
    for (int at = 0; at < n; at += kTransfer) {
      const int m = std::min(kTransfer, n - at);
      upload(d_captain_list_, seats + at, m);
      SeatGrants g;
      g.free = d_captain_list_;
      g.n_free = m;
      if (t == nullptr) {
        seat_move<real_t><<<blocks(m), kBlock>>>(captain_staging_.view, nullptr, at, false, table_.view, g, m,
                                                kSeatCaptain);
      } else {
        g.live = d_live_;
        h_states_.resize(static_cast<std::size_t>(m));
        for (int i = 0; i < m; ++i) { to_state(e, t[at + i], &h_states_[static_cast<std::size_t>(i)]); }
        upload(d_states_, h_states_.data(), m);
        seat_import<real_t><<<blocks(m), kBlock>>>(d_states_, e_.scene.geometry, table_.view, g, 0, m,
                                                  kSeatCaptain);
      }
      G4GPU_CUDA_CHECK(cudaGetLastError());
      G4GPU_CUDA_CHECK(cudaStreamSynchronize(0));
    }
    live_fresh_ = false;
  }

  // ---------------------------------------------------------------- events

  bool event_empty(seats::EventSlot e) override {
    if (!live_fresh_) {
      G4GPU_CUDA_CHECK(cudaMemcpy(h_live_.data(), d_live_, sizeof(int) * h_live_.size(), cudaMemcpyDeviceToHost));
      live_fresh_ = true;
    }
    return alive(e) == 0;
  }
  int pull(seats::EventSlot e, seats::Track* out, int max) override {
    max = std::min(max, static_cast<int>(kTransfer));
    if (event_empty(e) || alive(e) > max) { return 0; }
    const int n = alive(e);
    int found = 0;
    G4GPU_CUDA_CHECK(cudaMemset(d_captain_list_, 0, sizeof(int)));
    seat_of_event<real_t><<<blocks(top_), kBlock>>>(table_.view, static_cast<int>(top_), e, n, d_captain_list_,
                                                   d_captain_list_ + 1);
    G4GPU_CUDA_CHECK(cudaMemcpy(&found, d_captain_list_, sizeof(int), cudaMemcpyDeviceToHost));
    if (found != n) { return 0; }  // some are wide, staged, filed or the captain's
    take_states(n, true);
    std::sort(h_states_.begin(), h_states_.end(), [](const TrackState<real_t>& a, const TrackState<real_t>& b) {
      return a.ekin != b.ekin ? a.ekin < b.ekin : a.rng_key < b.rng_key;
    });
    for (int i = 0; i < n; ++i) { from_state(h_states_[static_cast<std::size_t>(i)], &out[i]); }
    fresh_ = live_fresh_ = false;
    seated_ -= n;
    return n;
  }

  ll hits_waiting() const override { return h_.hits - hits_taken_ + static_cast<ll>(own_hits_.size()); }
  int take_hits(seats::Hit* out, int max) override {
    if (!own_hits_.empty()) {
      const int n = static_cast<int>(std::min<std::size_t>(own_hits_.size(), static_cast<std::size_t>(std::max(max, 0))));
      std::copy(own_hits_.end() - n, own_hits_.end(), out);
      own_hits_.resize(own_hits_.size() - static_cast<std::size_t>(n));
      return n;
    }
    const int n = static_cast<int>(
        std::min<ll>({static_cast<ll>(max), h_.hits - hits_taken_, static_cast<ll>(h_hits_.size())}));
    if (n <= 0) { return 0; }
    if constexpr (kStockHook) {
      G4GPU_CUDA_CHECK(cudaMemcpy(h_hits_.data(), e_.hook.deposits + hits_taken_,
                                  sizeof(DepositRecord<real_t>) * n, cudaMemcpyDeviceToHost));
    }
    for (int i = 0; i < n; ++i) {
      const DepositRecord<real_t>& d = h_hits_[static_cast<std::size_t>(i)];
      seats::Hit& h = out[i];
      h = seats::Hit{};
      h.event = d.event;
      h.volume = d.volume;
      h.volume_path = path_of(d.volume);
      h.pdg = pdg_code(static_cast<ParticleType>(d.species));
      h.edep = d.edep;
      h.non_ionizing = d.non_ionizing;
      for (int a = 0; a < 3; ++a) {
        h.pos_pre[a] = d.pre[a];
        h.pos_post[a] = d.post[a];
      }
      h.length = d.length;
      h.ekin_pre = d.ekin_pre;
      h.global_time = d.global_time;
      h.weight = d.weight;
      h.track_user = d.mark;
    }
    hits_taken_ += n;
    if (hits_taken_ == h_.hits) {
      G4GPU_CUDA_CHECK(cudaMemset(&d_block_->hits, 0, sizeof(int)));
      h_.hits = 0;
      hits_taken_ = 0;
    }
    return n;
  }
  void deposit(const seats::Request& at, double edep, double non_ionizing) override {
    const int v = at.projectile.volume;
    const int sc = (v >= 0 && v < static_cast<int>(score_of_.size())) ? score_of_[static_cast<std::size_t>(v)] : -1;
    if (sc < 0 || edep == 0) { return; }
    add_deposit(sc, at.event, edep);
    if (e_.books.non_ionizing_rows > 0 && non_ionizing != 0) {
      add_deposit(sc + e_.books.non_ionizing_rows, at.event, non_ionizing);
    }
    if (hit_places_ > 0) { own_hits_.push_back(hit_at(at, edep, non_ionizing)); }
  }
  int n_scores() const override { return e_.n_scorers + e_.books.non_ionizing_rows; }
  void scores(seats::EventSlot e, double* out) override {
    flush_deposits();
    G4GPU_CUDA_CHECK(sums_.read(e, out, n_scores()));
    if (!finite()) { return; }
    for (int i = 0; i < n_scores(); ++i) { sum_is_finite(static_cast<std::uint64_t>(i), e, out[i]); }
  }
  bool by_row() const override { return spill_ > 0; }
  void score_rows(seats::EventSlot e, std::vector<seats::RowSum>* out) override {
    flush_deposits();
    if (finite()) { rows_of(e, out); } else { out->clear(); }
  }
  void rows_of(seats::EventSlot e, std::vector<seats::RowSum>* out) {
    out->clear();
    G4GPU_CUDA_CHECK(sums_.read(e, &h_rows_));
    out->reserve(h_rows_.size());
    for (const RowSum& r : h_rows_) {
      sum_is_finite(r.row, e, r.mev);
      out->push_back({r.row, r.mev});
    }
  }
  double carried_away(seats::EventSlot e) override {
    double v = 0;
    if (e_.books.carried_away != nullptr) {
      G4GPU_CUDA_CHECK(cudaMemcpy(&v, e_.books.carried_away + e, sizeof v, cudaMemcpyDeviceToHost));
    }
    return v;
  }
  void clear_event(seats::EventSlot e) override {
    G4GPU_CUDA_CHECK(sums_.clear(e));
    if (e_.books.carried_away != nullptr) {
      G4GPU_CUDA_CHECK(cudaMemset(e_.books.carried_away + e, 0, sizeof(double)));
    }
  }

  void end_events(const seats::EventSlot* e, int n, double* out) override {
    static_assert(sizeof(seats::EventSlot) == sizeof(int));
    flush_deposits();
    closing_.take(e, n, sums_.array(), sums_.stride(), e_.books.carried_away, out);
    if (!finite()) { return; }
    const std::size_t w = static_cast<std::size_t>(n_scores()) + 1;
    for (int i = 0; i < n; ++i) {
      for (std::size_t r = 0; r + 1 < w; ++r) { sum_is_finite(r, e[i], out[static_cast<std::size_t>(i) * w + r]); }
    }
  }
  void end_events_by_row(const seats::EventSlot* e, int n, std::vector<seats::RowSum>* out, double* carried) override {
    flush_deposits();
    if (!finite()) { return; }
    G4GPU_CUDA_CHECK(sums_.ended(e, n));  // one pass over the table for all of them
    for (int i = 0; i < n; ++i) {
      rows_of(e[i], &out[i]);
      G4GPU_CUDA_CHECK(sums_.clear(e[i]));
    }
    closing_.take(e, n, nullptr, 0, e_.books.carried_away, carried);  // carved for no rows
  }

  bool accepts(const seats::Track& t, const char** why) override {
    const ParticleType p = particle_type_of_pdg(t.pdg);
    if (p == ParticleType::kNumTypes || species_index(p) < 0) {
      *why = "the engine has no stepping kernel for this particle";
      return false;
    }
    if (!(t.ekin >= 0) || !std::isfinite(t.ekin)) {
      *why = "the kinetic energy is not a number";
      return false;
    }
    if (is_heavy_charged(p) && e_.scene.hadron_range == nullptr) {
      *why = "the scene was made without hadron range tables";
      return false;
    }
    return true;
  }
  int long_tracks(std::uint32_t steps, seats::LongTrack* out, int max) override {
    int n = 0;
    G4GPU_CUDA_CHECK(cudaMemset(d_captain_list_, 0, sizeof(int)));
    const int all = static_cast<int>(n_seats_ + n_reserve_);
    seat_long<real_t><<<blocks(all), kBlock>>>(table_.view, all, steps, max, d_captain_list_, d_captain_list_ + 1);
    G4GPU_CUDA_CHECK(cudaMemcpy(&n, d_captain_list_, sizeof(int), cudaMemcpyDeviceToHost));
    n = std::min({n, max, static_cast<int>(kTransfer)});
    if (n <= 0) { return 0; }
    h_captain_list_.resize(static_cast<std::size_t>(n));
    G4GPU_CUDA_CHECK(cudaMemcpy(h_captain_list_.data(), d_captain_list_ + 1, sizeof(int) * h_captain_list_.size(), cudaMemcpyDeviceToHost));
    take_states(n, false);
    for (int i = 0; i < n; ++i) {
      from_state(h_states_[static_cast<std::size_t>(i)], &out[i].track);
      out[i].event = h_states_[static_cast<std::size_t>(i)].event;
      out[i].event_id = static_cast<std::size_t>(out[i].event) < h_number_.size() ? h_number_[static_cast<std::size_t>(out[i].event)]
                                                                                   : static_cast<std::uint64_t>(out[i].event);
      out[i].seat = h_captain_list_[static_cast<std::size_t>(i)];
    }
    return n;
  }
  void end_tracks(const seats::LongTrack* t, int n) override {
    h_captain_list_.clear();
    for (int i = 0; i < n; ++i) {
      h_captain_list_.push_back(t[i].seat);
      if (t[i].seat < n_seats_) { --seated_; }
    }
    upload(d_captain_list_, h_captain_list_.data(), n);
    take_states(n, true, d_captain_list_);
    fresh_ = live_fresh_ = false;
  }

  /// Nothing anywhere in the table: a window of the standalone engine has ended.
  bool empty() {
    if (!fresh_ || vacated_ > 0) {
      scan();
      tally(0);
    }
    if (h_.n_free != top_ - low_ || staged_ > 0 || !host_tracks_.empty()) { return false; }
    for (const auto& q : filed_) {
      if (!q.empty()) { return false; }
    }
    return true;
  }
  void flush_deposits() {
    if (deposits_.empty()) { return; }
    G4GPU_CUDA_CHECK(sums_.add(deposits_.data(), static_cast<int>(deposits_.size()), d_states_));
    deposits_.clear();
  }

 private:
  /// The hits are the stock hook's; a user's own hook keeps its own books.
  static constexpr bool kStockHook = std::is_same<StepHook, StepTap<real_t>>::value;
  static constexpr int kBlock = 256;
  static constexpr int kHitsKept = 4096;  ///< places no step launch counts on: the reactions' and the captain's
  static constexpr std::size_t kDeposits = 65536;
  static int blocks(ll n) { return static_cast<int>((n + kBlock - 1) / kBlock); }
  static bool is_em_extra(int k) {
    return k == static_cast<int>(seats::Work::kPhotoNuclear) || k == static_cast<int>(seats::Work::kLeptoNuclear);
  }

  // ---------------------------------------------------------------- memory

  template <typename T>
  static T* take(TrackSlab* s, std::size_t n) {
    return static_cast<T*>(s->take(sizeof(T) * n));
  }
  /// A seat costs what a slot of the pool costs, by the same function, and its place in the free list.
  static std::size_t bytes_for(ll seats) {
    return track_arena_half_bytes<real_t>(seats) + TrackSlab::align_up(sizeof(int) * static_cast<std::size_t>(seats));
  }
  /// What a step or a reaction can add to the sums at most: its deposit, and the non-ionizing part of it.
  ll adds_per_step() const { return e_.books.non_ionizing_rows > 0 ? 2 : 1; }
  /// Only while no launch is on its way that adds to the sums.
  void make_room() { G4GPU_CUDA_CHECK(sums_.make_room()); }
  void settle_sums() {
    int lost = 0;
    G4GPU_CUDA_CHECK(sums_.after_launches(&lost));
    if (lost > 0) { broken_ = "a deposit found no room in the table of sums by event"; }
  }
  void sum_is_finite(std::uint64_t row, seats::EventSlot e, double mev) {
    if (std::isfinite(mev)) { return; }
    broken_text_ = "the energy deposit of scorer " + std::to_string(row % static_cast<std::uint64_t>(std::max(1, e_.n_scorers)))
                   + " in event " + std::to_string(h_number_[static_cast<std::size_t>(e)]) + " is not a finite number (docs/RISK.md V1121)";
    broken_ = broken_text_.c_str();
  }
  /// The table of sums by event: a piece of the arena, so that nothing is asked of the card after it was shared out. The spill list has room
  /// for two full launches, so that the parts need not leave the card in every beat.
  void carve_sums(std::uint64_t places, ll cap, TrackSlab* slab) {
    sums_.use_array(e_.score, n_scores(), e_.stride);
    if (places == 0) { return; }
#ifdef G4GPU_TREE_GEOMETRY
    spill_ = std::max<ll>(2 * adds_per_step() * cap, 2 * adds_per_step());
    void* const memory = take<char>(slab, EventScores::table_bytes(places, static_cast<int>(spill_)));
    if (slab->overflowed) { too_small(); }
    G4GPU_CUDA_CHECK(sums_.use_table(places, static_cast<int>(spill_), memory));
    sums_.wire(&e_.books);
#else
    (void)cap;
    (void)slab;
    std::printf("\nFATAL: seats::Config::event_table asks for sums by event and row, which an engine without the tree geometry does not have.\n");
    seats::leave(3);
#endif
  }
  void carve(double fraction, int live_events, std::uint64_t event_table) {
    TrackSlab slab;
    slab.base = e_.arena;
    slab.capacity = e_.arena_bytes;
    // What is not a seat, in proportion to the arena: a card of 4 GB has a staging buffer of 262,144.
    const ll slots = static_cast<ll>(e_.arena_bytes / bytes_for(1024) * 1024);
    const ll staging = guess_ > 0 ? 2 * tune_.max_device_products : std::clamp<ll>(slots / 48, 8 * tune_.max_device_products, 262144);
    alloc(&staging_, staging, &slab);
    alloc(&captain_staging_, 2 * tune_.max_device_products, &slab);
    // QUEUES OF OUR OWN, with a place for every step of a full launch that may file: a full queue turns a
    // reaction into a refusal in the kernels, so the plan never lets more such steps go than there are places.
    // The engine's 131,072 places for photonuclear reactions held every launch of photons above 2 MeV to that
    // number, of which about one in a thousand files anything.
    // Photons get twice as many, enough for a full working set on a large card: with fewer, half a million of
    // 2,400,000 ready photons stood aside each beat, and the seats they stood in kept the table wide.
    const auto queue = [&](auto* q, ll places) {
      q->items = take<Pending>(&slab, static_cast<std::size_t>(places));
      q->capacity = static_cast<int>(places);
    };
    queue(&e_.wiring.emx_queue, std::clamp<ll>(slots / 8, 4096, 1 << 21));
    queue(&e_.wiring.queue, std::clamp<ll>(slots / 16, 4096, 1 << 20));
    d_captain_items_ = take<Pending>(&slab, 2);
    d_states_ = take<TrackState<real_t>>(&slab, kTransfer);
    if (live_events > 0) { closing_.carve(&slab, event_table > 0 ? 0 : n_scores()); }
    d_wide_list_ = take<int>(&slab, 2 * seats::kWideList + kNumTrackSpecies + 1);
    // `G4GPU_SEATS_SIZES=1`: how many particles each event of a window made. Out of the arena, so that nothing is asked of
    // the card after it was shared out; the event slots of a service have their count already and no use for this one.
    if (live_events == 0 && seat_env("G4GPU_SEATS_SIZES", 0) != 0) {
      made_at_ = e_.stride;
      d_live_ = take<int>(&slab, 2 * static_cast<std::size_t>(e_.stride));
      h_owed_.assign(static_cast<std::size_t>(e_.stride), 0);
    }
    const ll cap = std::min<ll>(tune_.launch_cap, slots);
    d_list_ = take<int>(&slab, static_cast<std::size_t>(cap));
    carve_sums(event_table, cap, &slab);
    // The reserve: 270 times the longest line of a captain any recorded shower had (docs/RISK.md V1002).
    ll reserve = std::clamp<ll>(slots / 64, 2048, 131072);
    if (slab.overflowed) { too_small(); }
    const std::size_t rest = slab.capacity - slab.used - sizeof(int) * (reserve + kTransfer + 2);
    ll lo = 0, hi = 1ll << 24;  // a seat's number has to fit 24 bits
    while (hi - lo > 1) {
      const ll mid = (lo + hi) / 2;
      if (slab.capacity > slab.used && bytes_for(mid + reserve) + 4096 <= rest) { lo = mid; } else { hi = mid; }
    }
    n_seats_ = static_cast<ll>(static_cast<double>(lo) * fraction);
    n_reserve_ = reserve;
    if (n_seats_ < 1024) { too_small(); }
    // For the test that the captain is right: he is needed only where ordinary launches cannot be granted, and
    // no beam we have brings a table of 1,024 seats there.
    if (const int forced = seat_env("G4GPU_SEATS", 0)) { n_seats_ = std::clamp<ll>(forced, 8, n_seats_); }
    d_captain_list_ = take<int>(&slab, static_cast<std::size_t>(reserve + kTransfer + 1));
    d_free_ = take<int>(&slab, static_cast<std::size_t>(n_seats_));
    alloc(&table_, n_seats_ + n_reserve_, &slab);
    if (slab.overflowed) { too_small(); }
    G4GPU_CUDA_CHECK(cudaMemset(table_.view.species, 0xff,
                                sizeof(int) * static_cast<std::size_t>(n_seats_ + n_reserve_)));
    if (live_events > 0) {
      G4GPU_CUDA_CHECK(cudaMalloc(&d_live_, sizeof(int) * static_cast<std::size_t>(live_events)));
      G4GPU_CUDA_CHECK(cudaMemset(d_live_, 0, sizeof(int) * static_cast<std::size_t>(live_events)));
      h_live_.assign(static_cast<std::size_t>(live_events), 0);
      h_number_.assign(static_cast<std::size_t>(live_events), 0u);
      G4GPU_CUDA_CHECK(cudaMalloc(&d_number_, sizeof(std::uint32_t) * h_number_.size()));
      G4GPU_CUDA_CHECK(cudaMemset(d_number_, 0, sizeof(std::uint32_t) * h_number_.size()));
      e_.scene.event_number = d_number_;
      h_owed_.assign(static_cast<std::size_t>(live_events), 0);
    }
    if (seat_env("G4GPU_SEATS_SPREAD", 0) != 0) {
      G4GPU_CUDA_CHECK(cudaMalloc(&d_spread_, sizeof(int) * static_cast<std::size_t>(n_seats_)));
      top_ = n_seats_;
    }
    std::printf("seats: %lld and %lld in reserve, %.2f GB; staging %lld\n", n_seats_, n_reserve_,
                static_cast<double>(slab.used) / 1073741824.0, staging);
  }
  void alloc(DeviceTracks<real_t>* t, ll n, TrackSlab* slab) {
    if (allocate_track_buffer(t->view, static_cast<int>(n), nullptr, slab) != cudaSuccess) { too_small(); }
  }
  [[noreturn]] void too_small() {
    std::printf("\nFATAL: %.1f MB of device memory do not hold the seat table's fixed parts. It needs 60 MB.\n",
                static_cast<double>(e_.arena_bytes) / 1048576.0);
    seats::leave(3);
  }
  void streams() {
    G4GPU_CUDA_CHECK(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming));
  }
  /// Made at its first use: most runs need three of the twenty.
  cudaStream_t stream_of(int sp) {
    if (stream_[sp] == nullptr) {
      G4GPU_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_[sp], cudaStreamNonBlocking));
      G4GPU_CUDA_CHECK(cudaEventCreateWithFlags(&done_[sp], cudaEventDisableTiming));
    }
    return stream_[sp];
  }
  /// From which energy a photon or a lepton can file a reaction: one band below the lowest threshold of the
  /// scene's materials, because the general process's linear table reaches one node under it (V207).
  void thresholds() {
    em_extra_species_ = (1u << kSpeciesGamma) | (1u << kSpeciesElectron) | (1u << kSpeciesPositron)
                        | (1u << kSpeciesMuonMinus) | (1u << kSpeciesMuonPlus);
    hadron_species_ = ((1u << kNumTrackSpecies) - 1u)
                      & ~((1u << kSpeciesGamma) | (1u << kSpeciesElectron) | (1u << kSpeciesPositron));
    const auto& x = e_.wiring.emextra;
    if (x.threshold == nullptr || x.n_materials <= 0) { return; }
    std::vector<real_t> t(static_cast<std::size_t>(had::kNumEmExtraThresholds * x.n_materials));
    G4GPU_CUDA_CHECK(cudaMemcpy(t.data(), x.threshold, sizeof(real_t) * t.size(), cudaMemcpyDeviceToHost));
    const auto band = [&](int kind) {
      const real_t* row = t.data() + static_cast<std::size_t>(kind) * x.n_materials;
      const real_t e = *std::min_element(row, row + x.n_materials);
      return (e > real_t(0)) ? std::clamp(std::ilogb(e) + 9, 0, kSortEnergyBins - 1) : 0;
    };
    int(&from)[seats::kStepSpecies] = from_band_[seats::kRoomEmExtra];
    from[kSpeciesGamma] = band(had::kGammaNuclearThreshold);
    from[kSpeciesElectron] = from[kSpeciesPositron] = band(had::kElectroNuclearThreshold);
  }

  template <typename T>
  void upload(T* d, const T* h, int n) {
    if (n > 0) {
      G4GPU_CUDA_CHECK(cudaMemcpy(d, h, sizeof(T) * static_cast<std::size_t>(n), cudaMemcpyHostToDevice));
    }
  }

  // ---------------------------------------------------------------- launches

  SeatGrants seat_source() const {
    SeatGrants g;
    g.free = (d_spread_ != nullptr) ? d_spread_ : d_free_;
    // At the head when the launch writes there, so that a beat's tracks lie together, the new ones first.
    g.n_free = flow_.on ? 0 : h_.n_free;
    g.top = static_cast<int>(flow_.on ? flow_.start : top_);
    g.live = d_live_;
    g.made_at = made_at_;
    g.books = &d_block_->books;
    return g;
  }
  /// The next `n` free seats.
  SeatGrants grant(ll n) {
    SeatGrants g = seat_source();
    g.first = static_cast<int>(placed_);
    placed_ += n;
    return g;
  }

  /// The wiring of a step taken a second time: the counters have it already.
  static had::HadronicWiring<real_t> quieted(had::HadronicWiring<real_t> w) {
    w.emx_stats = nullptr;
    w.books = {};
    return w;
  }

  /// For a step done again: its first attempt booked what the emitter books. What it scores it scores now.
  EmitterBooks redo_books() const {
#ifdef G4GPU_SEATS_SABOTAGE
    if (lose_host_ == 30) { return e_.books; }  // a neutrino of such a step is booked twice: tests/test_seat_scores.cu
#endif
    EmitterBooks b;
    b.refuse_strange = e_.books.refuse_strange;
    b.non_ionizing_rows = e_.books.non_ionizing_rows;
    sums_.wire(&b);  // else what it scores goes to rows that nobody reads
    return b;
  }

  // THE FLOW. While there is room above the seats in use, a launch does not step its tracks in place: survivors and
  // children go together to the head of the used part, and the seats it read are freed (SeatGrants::flowing). So
  // the tracks of a shower lie side by side in the order they were made, the passes over the table cover what
  // lives and no holes, and at the end of the table the head starts again at its bottom. Where neither end has
  // room, a launch steps in place, as a crowded table has to. Nobody holds a seat's number from one beat to
  // the next but the captain: his root is marked and in no launch, his line sits in the reserve, and neither moves.
  struct Flow {
    bool on = false;
    ll start = 0, end = 0, placing = 0, steps = 0;
    bool all = false;  ///< it steps every track there is, so what lay before it is empty afterwards
  };
  Flow flow_;
  bool open_flow(ll n, ll placing) {
    flow_ = Flow{};
    if (!flowing_ || d_spread_ != nullptr) { return false; }
    // ROOM FOR WHAT A STEP LEAVES, survivor and children, as the last beat's own places say, and a fifth more; a track
    // just let in has no last beat and gets three. A step that finds no place is one of 256 a beat to be taken
    // again, so too little is slow and never wrong. Asked for twice the births instead, the flow stopped at a
    // population of a third of the table, and a table that stops flowing is scattered in one beat.
    const ll fresh = std::min(n, fresh_tracks_);
    const ll need = placing + static_cast<ll>(1.2 * places_a_step_ * static_cast<double>(n - fresh)) + 3 * fresh + 1024;
    flow_.end = n_seats_;
    if (top_ + need <= n_seats_) {
      flow_.start = top_;
      // Where the launch after this one would fit on neither side it starts as far up as it can, and the
      // next goes to the bottom: a large population goes to and fro as between two copies.
      if (top_ + 2 * need > n_seats_ && top_ < need && n_seats_ - need >= need) { flow_.start = n_seats_ - need; }
    } else if (need <= low_) {
      flow_.end = low_;
    } else {
      if (n >= tune_.thin) { ++scattered_; }
      return false;
    }
    flow_.on = true;
    flow_.placing = placing;
    flow_.steps = n;
    flow_.all = n == top_ - low_ - h_.n_free;
    ++flows_;
    return true;
  }
  FlowSpan span() const {
    FlowSpan s;
    s.start = static_cast<int>(flow_.start);
    s.end = static_cast<int>(flow_.end);
    s.low = static_cast<int>(low_);
    s.top = static_cast<int>(top_);
    s.all = flow_.all;
#ifdef G4GPU_SEATS_SABOTAGE
    s.forget = lose_host_ == 29;
#endif
    return s;
  }
  void close_flow(const FlowHead& head) {
    const SeatSpan used = used_after(span(), head);
#ifdef G4GPU_SEATS_SABOTAGE
    if (lose_host_ == 29) {
      FlowSpan whole = span();
      whole.forget = false;
      planted(used.from - used_after(whole, head).from);
    }
#endif
    low_ = used.from;
    top_ = used.to;
    flow_.on = false;
    const ll places = std::min<ll>(head.next, flow_.end) - flow_.start - flow_.placing;
    if (flow_.steps > 0) {
      places_a_step_ = std::clamp(static_cast<double>(places) / static_cast<double>(flow_.steps), 0.5, 1.0 + kFlowChildren);
    }
    fresh_tracks_ = flow_.placing;
  }
  /// The scan behind a flowing launch does not wait for the head: it reads it on the card, with blocks for the most
  /// places the launch can have taken. A large launch would have ten million of those, so there the head is
  /// fetched, which costs one trip of a beat that takes milliseconds.
  void scan_flow() {
    placed_ = 0;
    FlowHead head{static_cast<int>(flow_.start + flow_.placing), 0};
    if (flow_.steps == 0 || flow_.steps > 65536) {
      if (flow_.steps > 0) { G4GPU_CUDA_CHECK(cudaMemcpy(&head, &d_layout_->flow, sizeof head, cudaMemcpyDeviceToHost)); }
      close_flow(head);
      scan();
      return;
    }
    const ll most = std::min(flow_.end, flow_.start + flow_.placing + flow_.steps * (1 + kFlowChildren));
    const ll old = (flow_.start < top_) ? top_ : most - low_;
    scan(false, std::max(most - flow_.start, old));
  }
  /// Makes room for grants of `n` seats: those below the used part are in no list until a scan has seen them. NOT
  /// BETWEEN THE LAUNCHES OF A STEP, whose granted seats still look free.
  void reach(ll n) {
    if (low_ == 0 || placed_ + n <= h_.n_free + n_seats_ - top_) { return; }
    if (placed_ > h_.n_free) { top_ = std::min(n_seats_, top_ + placed_ - h_.n_free); }
    placed_ = 0;
    low_ = 0;
    scan(true);
  }

  void launch(int sp, const int* list, int n, const SeatGrants& g, const had::HadronicWiring<real_t>& w,
              const EmitterBooks& b, const vis::TrajectoryBuffer& traj, cudaStream_t s) {
    TrackBuffer<real_t> out = table_.view;
    out.grants = g;
    if (g.flowing()) {
      out.capacity = static_cast<int>(flow_.end);
      out.count = &d_layout_->flow.next;
      out.overflow = &d_layout_->flow.left;
    }
    const int per = e_.threads, nb = (n + per - 1) / per;
    live_fresh_ = false;
#define G4GPU_SEAT_ARGS                                                                                  \
  e_.scene, table_.view, list, out, n, e_.stride, e_.score, e_.voxel_score, n
#define G4GPU_SEAT_HADRON(TYPE)                                                                          \
  run_step_hadron<real_t, TYPE><<<nb, per, 0, s>>>(G4GPU_SEAT_ARGS, w, traj, e_.status_warn, e_.sec, b,   \
                                                  e_.hook)
#define G4GPU_SEAT_NEUTRAL(TYPE)                                                                         \
  run_step_neutral<real_t, TYPE><<<nb, per, 0, s>>>(G4GPU_SEAT_ARGS, e_.neutron_xs, w, e_.killed_energy,  \
                                                   e_.killed_n, traj, e_.status_warn, e_.sec, b, e_.hook)
    switch (sp) {
      case kSpeciesGamma:
        run_step_gamma<real_t><<<nb, per, 0, s>>>(G4GPU_SEAT_ARGS, w, traj, e_.status_warn, e_.sec, b, e_.hook);
        break;
      case kSpeciesElectron:
        run_step_lepton<real_t, false><<<nb, per, 0, s>>>(G4GPU_SEAT_ARGS, w, traj, e_.status_warn, e_.sec, b,
                                                         e_.hook);
        break;
      case kSpeciesPositron:
        run_step_lepton<real_t, true><<<nb, per, 0, s>>>(G4GPU_SEAT_ARGS, w, traj, e_.status_warn, e_.sec, b,
                                                        e_.hook);
        break;
      case kSpeciesProton:     G4GPU_SEAT_HADRON(ParticleType::kProton); break;
      case kSpeciesAlpha:      G4GPU_SEAT_HADRON(ParticleType::kAlpha); break;
      case kSpeciesMuonMinus:  G4GPU_SEAT_HADRON(ParticleType::kMuonMinus); break;
      case kSpeciesMuonPlus:   G4GPU_SEAT_HADRON(ParticleType::kMuonPlus); break;
      case kSpeciesPionPlus:   G4GPU_SEAT_HADRON(ParticleType::kPionPlus); break;
      case kSpeciesPionMinus:  G4GPU_SEAT_HADRON(ParticleType::kPionMinus); break;
      case kSpeciesKaonPlus:   G4GPU_SEAT_HADRON(ParticleType::kKaonPlus); break;
      case kSpeciesKaonMinus:  G4GPU_SEAT_HADRON(ParticleType::kKaonMinus); break;
      case kSpeciesAntiProton: G4GPU_SEAT_HADRON(ParticleType::kAntiProton); break;
      case kSpeciesDeuteron:   G4GPU_SEAT_HADRON(ParticleType::kDeuteron); break;
      case kSpeciesTriton:     G4GPU_SEAT_HADRON(ParticleType::kTriton); break;
      case kSpeciesHe3:        G4GPU_SEAT_HADRON(ParticleType::kHe3); break;
      case kSpeciesGenericIon: G4GPU_SEAT_HADRON(ParticleType::kGenericIon); break;
      case kSpeciesNeutron:    G4GPU_SEAT_NEUTRAL(ParticleType::kNeutron); break;
      case kSpeciesPiZero:     G4GPU_SEAT_NEUTRAL(ParticleType::kPiZero); break;
      case kSpeciesStrangeCharged:
        run_step_strange<real_t, true><<<nb, per, 0, s>>>(G4GPU_SEAT_ARGS, w, traj, e_.status_warn, e_.sec, b,
                                                         e_.hook);
        break;
      case kSpeciesStrangeNeutral:
        run_step_strange<real_t, false><<<nb, per, 0, s>>>(G4GPU_SEAT_ARGS, w, traj, e_.status_warn, e_.sec, b,
                                                          e_.hook);
        break;
      default: broken_ = "a species without a stepping kernel was laid out"; break;
    }
#undef G4GPU_SEAT_HADRON
#undef G4GPU_SEAT_NEUTRAL
#undef G4GPU_SEAT_ARGS
    G4GPU_CUDA_CHECK(cudaGetLastError());
  }

  /// Runs `n` filed reactions of one kind, their products appended to `out`. The queue is empty between
  /// launches, so its own memory carries them there.
  /// The wiring for a round whose reactions ask for their places.
  const had::HadronicWiring<real_t>& with_room(int n) {
    const RoundBlock b{static_cast<int>(staged_), 0, 0};
    if (d_round_ == nullptr) { G4GPU_CUDA_CHECK(cudaMalloc(&d_round_, sizeof(RoundBlock))); }
    if (n > back_room_) {
      cudaFree(d_back_);
      back_room_ = std::max(n, 4096);
      G4GPU_CUDA_CHECK(cudaMalloc(&d_back_, sizeof(int) * static_cast<std::size_t>(back_room_)));
    }
    G4GPU_CUDA_CHECK(cudaMemcpy(d_round_, &b, sizeof b, cudaMemcpyHostToDevice));
    round_wiring_ = e_.wiring;
    round_wiring_.room = {&d_round_->claimed, staging_.view.capacity, &d_round_->made, &d_round_->n_back, d_back_};
    return round_wiring_;
  }
  /// `back_`: the items of the round that were not made, ascending. The kernels say of each reaction that it was made or that it was not, so
  /// one that is neither is lost, and one that is both was made twice.
  bool take_back(int n) {
    RoundBlock b{};
    G4GPU_CUDA_CHECK(cudaMemcpy(&b, d_round_, sizeof b, cudaMemcpyDeviceToHost));
    back_.assign(static_cast<std::size_t>(std::clamp(b.n_back, 0, n)), 0);
    if (!back_.empty()) { G4GPU_CUDA_CHECK(cudaMemcpy(back_.data(), d_back_, sizeof(int) * back_.size(), cudaMemcpyDeviceToHost)); }
    std::sort(back_.begin(), back_.end());
#ifdef G4GPU_SEATS_SABOTAGE
    if (lose_host_ == 31 && !back_.empty()) { back_.pop_back(), lose_host_ = 0, planted(1); }
#endif
    const bool twice = std::adjacent_find(back_.begin(), back_.end()) != back_.end();
    if (twice || b.made + static_cast<int>(back_.size()) != n || (!back_.empty() && (back_.front() < 0 || back_.back() >= n))) {
      std::printf("\na round of %d reactions: %d made, %d of them without a place\n", n, b.made, static_cast<int>(back_.size()));
      unbalanced("reactions made and sent back are not those of the round");
      return false;
    }
    if (b.made == 0) {
      broken_ = "no reaction of a round found a place, and there was room for the largest";
      return false;
    }
    return true;
  }
  bool run_reactions(seats::Work w, const Pending* items, int n, const had::HadronicWiring<real_t>& wiring,
                     const TrackBuffer<real_t>& out) {
    if (!is_em_extra(static_cast<int>(w))) {
      if (!e_.hadronic) {
        broken_ = "a hadronic reaction was filed and the engine lent no way to run it";
        return false;
      }
      if (d_live_ != nullptr && e_.scene.event_number == nullptr) {  // in a window of BeamOn a slot is the event's own place
        broken_ = "a reaction was to be run without the list that says whose event is in a slot (docs/RISK.md V1196)";
        return false;
      }
      upload(wiring.queue.items, items, n);
      e_.hadronic(e_.scene, wiring.queue.items, n, out, wiring, e_.books);
      G4GPU_CUDA_CHECK(cudaGetLastError());
      return true;
    }
    if (e_.pool == nullptr) {
      broken_ = "a photo- or lepto-nuclear reaction was filed and there is no pool to run it in";
      return false;
    }
    Pending* d = wiring.emx_queue.items;
    int* emx_cursor = wiring.emx_queue.cursor;
    upload(d, items, n);
    const int run = n - lose_one("photo");
    G4GPU_CUDA_CHECK(cudaMemcpy(emx_cursor, &run, sizeof(int), cudaMemcpyHostToDevice));
    const int per = std::min(32, std::max(1, e_.pool_slots)), nb = std::max(1, e_.pool_slots / per);
    if (w == seats::Work::kPhotoNuclear) {
      run_emextra_drain<real_t, had::InteractionBucket::kPhotoNuclear><<<nb, per>>>(
          e_.scene, d, emx_cursor, n, out, e_.stride, e_.score, e_.voxel_score, wiring, e_.pool, e_.traj,
          e_.status_warn, e_.sec, e_.books, e_.hook);
    } else {
      run_emextra_drain<real_t, had::InteractionBucket::kLeptoNuclear><<<nb, per>>>(
          e_.scene, d, emx_cursor, n, out, e_.stride, e_.score, e_.voxel_score, wiring, e_.pool, e_.traj,
          e_.status_warn, e_.sec, e_.books, e_.hook);
    }
    G4GPU_CUDA_CHECK(cudaGetLastError());
    if (e_.stack_holds) { e_.stack_holds(); }
    G4GPU_CUDA_CHECK(cudaMemset(emx_cursor, 0, sizeof(int)));
    return true;
  }

  /// THE WAY BACK FROM A SCATTERED TABLE. A launch in place leaves its children in holes all over, and then no end of the
  /// table has room for a flow until nearly all of them are gone: 30 beats of 4 to 1 million steps at 16 ns a
  /// step where 10 were possible (e+ of 100 MeV in water). When what is there would fit twice, the tracks
  /// above seat `used` go into the holes below it, once.
  void pack() {
    if (rest_ > 0) { --rest_; }
    const ll used = top_ - low_ - h_.n_free;
    if (!fresh_ || vacated_ > 0) { return; }  // host tracks have just left: the scan's numbers are not these seats' any more
    if (scattered_ == 0 || !flowing_ || d_spread_ != nullptr || rest_ > 0 || 5 * used > 2 * n_seats_
        || top_ - low_ < 2 * used) {
      return;
    }
    scattered_ = 0;
    rest_ = 8;
    if (used == 0) { return; }
    SeatPack p{};
    SeatPack* const d = reinterpret_cast<SeatPack*>(d_captain_list_);
    G4GPU_CUDA_CHECK(cudaMemcpy(d, &p, sizeof p, cudaMemcpyHostToDevice));
    int* const from = d_free_ + n_seats_ / 2;  // neither list can be longer than half the table
    prof_.begin();
    seat_pack_list<real_t><<<blocks(top_), kBlock>>>(table_.view, static_cast<int>(used), static_cast<int>(top_), d, d_free_,
                                                     from);
    G4GPU_CUDA_CHECK(cudaGetLastError());
    G4GPU_CUDA_CHECK(cudaMemcpy(&p, d, sizeof p, cudaMemcpyDeviceToHost));
    if (p.n_to != p.n_from) { unbalanced("the seats in use are not as many as the scan has counted"); }
    if (p.root == 0 && p.n_to == p.n_from && p.n_to > 0) {
      seat_pack<real_t><<<blocks(p.n_to), kBlock>>>(table_.view, d_free_, from, p.n_to);
      G4GPU_CUDA_CHECK(cudaGetLastError());
      low_ = 0;
      top_ = used;
      ++packs_;
#ifdef G4GPU_SEATS_SABOTAGE
      if (lose_host_ == 28) { empty_seat(0); }
#endif
    }
    prof_.end(SeatProfile::kPack, p.n_to);
    fresh_ = false;  // the free list is overwritten and every seat number of the scan is void
  }
  /// What the step kernels say they did (core/track_buffer.cuh, StepBooks).
  struct StepCounts {
    ll read = 0, ended = 0, alive = 0, filed = 0, back = 0, born = 0;
  };
  static StepCounts counts_between(const StepBooks& a, const StepBooks& b) {
    const unsigned long long re = b.read_ended - a.read_ended, af = b.alive_filed - a.alive_filed,
                             bb = b.back_born - a.back_born;
    const auto low = [](unsigned long long v) { return static_cast<ll>(v & 0xffffffffull); };
    const auto high = [](unsigned long long v) { return static_cast<ll>(v >> 32); };
    return {low(re), high(re), low(af), high(af), low(bb), high(bb)};
  }
  /// THE LEDGER, HELD AGAINST THE TABLE AT EVERY SCAN. Two parties count the same tracks: the step kernels where a
  /// track ends, goes on, files, is given back or has a child, and the scan, which only sees seats. `ended` was once
  /// what is missing, and then no loss could show: the ledger closed over 2,700,000 steps never taken.
  /// `filed`: entries the last launch left in the reaction queues.
  void tally(ll filed) {
#ifdef G4GPU_SEATS_SABOTAGE
    planted(static_cast<ll>(h_.books.lost - seen_.lost));
#endif
    const StepCounts d = counts_between(seen_, h_.books);
    seen_ = h_.books;
    const ll used = top_ - low_ - h_.n_free, due = seated_ + d.born - d.ended - d.filed;
    const char* wrong = nullptr;
    if (d.read != launched_) {
      wrong = "a launch did not read every track it was given";
    } else if (d.read != d.ended + d.alive + d.filed + d.back) {
      wrong = "a step has no end that is known";
    } else if (d.filed != filed) {
      wrong = "steps that filed a reaction and entries in the queues";
    } else if (d.born != new_) {
      wrong = "children made and children found";
    } else if (used != due) {
      wrong = "tracks that should be in the table and seats in use";
    }
    if (wrong != nullptr && broken_ == nullptr) {
      std::printf("\nthe ledger at a scan: %lld launched, %lld read = %lld ended + %lld alive + %lld filed + %lld given back; %lld "
                  "queue entries; %lld children made, %lld found; %lld seats in use where %lld are due\n",
                  launched_, d.read, d.ended, d.alive, d.filed, d.back, filed, d.born, new_, used, due);
      unbalanced(wrong);
    }
    books.born += static_cast<std::uint64_t>(d.born);
    books.ended += static_cast<std::uint64_t>(d.ended);
    seated_ = used;
    new_ = launched_ = 0;
  }
  /// Every reaction and host track that was filed has been answered here, been handed out, or still waits.
  void balance() {
    for (int k = 0; k < seats::kNumWork; ++k) {
      const ll wait = (k == static_cast<int>(seats::Work::kHostTrack)) ? static_cast<ll>(host_tracks_.size())
                                                                       : static_cast<ll>(filed_[k].size());
      const seats::Ledger::Queue& q = books.queue[k];
      const ll due = static_cast<ll>(q.filed - q.by_device);
      if (due != handed_[k] + captain_holds_[k] + wait && broken_ == nullptr) {
        std::printf("\nthe ledger of queue %d: %lld filed and not answered here; %lld handed out, %d the captain's, %lld waiting\n",
                    k, due, handed_[k], captain_holds_[k], wait);
        unbalanced("what was filed and what became of it");
      }
    }
  }
  void captain_gives(seats::Work w) {
    handed_[static_cast<int>(w)] += captain_holds_[static_cast<int>(w)];
    captain_holds_[static_cast<int>(w)] = 0;
  }
  void unbalanced(const char* what) {
    if (broken_ != nullptr) { return; }
    broken_text_ = std::string("the ledger does not close: ") + what;
    broken_ = broken_text_.c_str();
  }

  // Losses made on purpose, one for each place where a track could go missing: tests/test_seat_ledger.cu. In a
  // build without G4GPU_SEATS_SABOTAGE there is nothing here.
#ifdef G4GPU_SEATS_SABOTAGE
  int lose_ = seat_env("G4GPU_SEATS_LOSE", 0), lose_at_ = seat_env("G4GPU_SEATS_LOSE_AT", 3), lose_host_ = 0;
  const int asked_to_lose_ = lose_;
  /// Says that the loss happened, and how often. "Nobody noticed" and "nothing was lost" look the same otherwise: loss 30 was
  /// taken back at the third scan, before any kaon had decayed, and its test ended with "all passed" (docs/RISK.md V1016).
  void planted(ll n) {
    if (n > 0) { std::printf("\nplanted: loss %d, %lld\n", asked_to_lose_, n); }
  }
  void empty_seat(int seat) {
    lose_host_ = 0;
    planted(1);
    G4GPU_CUDA_CHECK(cudaMemset(table_.view.species + seat, 0xff, sizeof(int)));
  }
  void sabotage() {
    if (lose_ == 0 || --lose_at_ > 0) { return; }
    if (lose_ >= 20) {
      lose_host_ = lose_;
    } else {
      G4GPU_CUDA_CHECK(cudaMemcpy(&d_block_->books.lose, &lose_, sizeof(int), cudaMemcpyHostToDevice));
    }
    lose_ = 0;
  }
  void lose_placed(int what, ll n) {
    if (lose_host_ != what) { return; }
    const SeatGrants g = seat_source();
    const ll k = placed_ - n;
    int seat = g.top + static_cast<int>(k - g.n_free);
    if (k < g.n_free) { G4GPU_CUDA_CHECK(cudaMemcpy(&seat, g.free + k, sizeof(int), cudaMemcpyDeviceToHost)); }
    empty_seat(seat);
  }
  void lose_filed() {
    if (lose_host_ != 22) { return; }
    for (auto& q : filed_) {
      if (!q.empty()) {
        q.pop_back();
        lose_host_ = 0;
        planted(1);
        return;
      }
    }
  }
#else
  void sabotage() {}
  void lose_placed(int, ll) {}
  void lose_filed() {}
#endif
  /// `behind_flow` seats at most, if it is the scan behind a flowing launch whose end is not known here yet.
  void scan(bool from_zero = false, ll behind_flow = 0) {
    const ll n = (behind_flow > 0) ? behind_flow : top_ - low_;
    vacated_ = 0;
    // The scan's own part, from n_free to the end. Not by offsetof: in this class template MSVC refused a true
    // assertion made with it.
    char* const from = reinterpret_cast<char*>(&d_block_->n_free);
    G4GPU_CUDA_CHECK(cudaMemsetAsync(from, 0, static_cast<size_t>(reinterpret_cast<char*>(d_block_ + 1) - from)));
    prof_.begin();
    seat_scan<real_t><<<blocks(std::max<ll>(n, 1)), kBlock>>>(table_.view, static_cast<int>(low_),
                                                               static_cast<int>(top_),
                                                               e_.scene.geometry.volumes, keyed_, d_block_,
                                                               d_free_, d_wide_, host_, d_host_list_, kTransfer,
                                                               behind_flow > 0 ? d_layout_ : nullptr, span());
    G4GPU_CUDA_CHECK(cudaGetLastError());
    prof_.end(SeatProfile::kScan, n);
    G4GPU_CUDA_CHECK(cudaMemcpy(&h_, d_block_, sizeof h_, cudaMemcpyDeviceToHost));
    if (behind_flow > 0) { close_flow(h_.flow); }
    new_ += h_.n_new;
    if (d_spread_ == nullptr) {
      // Free seats above the last taken one need no list. The list is in blocks' order and not in seats', so
      // it cannot be cut: the scan is made again, once, when a quarter of it would go.
      const bool keep = from_zero || !flowing_;
      const ll range = top_ - low_;
      const ll need = (h_.n_free == range) ? 0 : h_.last_used + 1, first = (need > 0) ? top_ - h_.below_first : 0;
      if (need == 0) {
        top_ = low_ = 0;
        h_.n_free = 0;
      } else if (need - (keep ? low_ : first) < range - range / 4) {
        top_ = need;
        low_ = keep ? low_ : first;
        scan(from_zero);
        return;
      }
    }
    if (h_.n_wide > 0) {
      h_wide_.resize(seats::kWideList);
      G4GPU_CUDA_CHECK(cudaMemcpy(h_wide_.data(), d_wide_, sizeof(seats::WideItem) * seats::kWideList,
                                  cudaMemcpyDeviceToHost));
    }
    if (d_spread_ != nullptr) {
      if (h_.n_free > 0) {
        seat_spread<real_t><<<blocks(h_.n_free), kBlock>>>(d_free_, h_.n_free, 2654435761u, d_spread_);
        G4GPU_CUDA_CHECK(cudaGetLastError());
      }
    }
    fresh_ = true;
  }

  // ---------------------------------------------------------------- filed reactions

  void fetch(const Pending* items, int n, int capacity) {
    if (n <= 0) { return; }
    if (n > capacity) {
      broken_ = "a reaction queue overflowed";
      return;
    }
    h_items_.resize(static_cast<std::size_t>(n));
    G4GPU_CUDA_CHECK(cudaMemcpy(h_items_.data(), items, sizeof(Pending) * h_items_.size(), cudaMemcpyDeviceToHost));
    for (const Pending& p : h_items_) {
      const int k = static_cast<int>(work_of(p));
      filed_[k].push_back(p);
      ++books.queue[k].filed;
    }
  }
  static void order(std::vector<Pending>* q, bool low_first) {
    if (!low_first) { return; }
    std::sort(q->begin(), q->end(), [](const Pending& a, const Pending& b) {
      return a.track.ekin != b.track.ekin ? a.track.ekin > b.track.ekin : a.track.rng_key > b.track.rng_key;
    });
  }
  static seats::Work work_of(const Pending& p) {
    switch (p.bucket) {
      case had::InteractionBucket::kFtfp:         return seats::Work::kFtfp;
      case had::InteractionBucket::kBertini:      return seats::Work::kBertini;
      case had::InteractionBucket::kBinary:       return seats::Work::kBinary;
      case had::InteractionBucket::kLightIon:     return seats::Work::kLightIon;
      case had::InteractionBucket::kAtRest:       return seats::Work::kAtRest;
      case had::InteractionBucket::kPhotoNuclear: return seats::Work::kPhotoNuclear;
      default:                                    return seats::Work::kLeptoNuclear;
    }
  }

  // ---------------------------------------------------------------- tracks of the host

  void name_volumes(const seats::Config& c, int n) {
    if ((c.volume_paths != nullptr || c.host_volumes != nullptr) && c.n_volumes != n) {
      std::printf("\nFATAL: the caller names %d volumes and the scene has %d.\n", c.n_volumes, n);
      seats::leave(3);
    }
    if (c.volume_paths != nullptr) { path_.assign(c.volume_paths, c.volume_paths + n); }
    for (int v = 0; v < static_cast<int>(path_.size()); ++v) {
      if (path_[static_cast<std::size_t>(v)] != 0) { volume_of_[path_[static_cast<std::size_t>(v)]] = v; }
    }
    if (c.host_volumes != nullptr && std::count(c.host_volumes, c.host_volumes + n, 0) != n) {
      host_volumes_.assign(c.host_volumes, c.host_volumes + n);
      G4GPU_CUDA_CHECK(cudaMalloc(&d_host_, host_volumes_.size()));
      G4GPU_CUDA_CHECK(cudaMemcpy(d_host_, host_volumes_.data(), host_volumes_.size(), cudaMemcpyHostToDevice));
      host_.volume = d_host_;
    }
    for (int i = 0; i < c.n_host_above; ++i) {
      const ParticleType p = particle_type_of_pdg(c.host_above[i].pdg);
      if (p == ParticleType::kNumTypes || p == ParticleType::kGenericIon || host_.n_above == HostRule<real_t>::kMost) {
        std::printf("\nFATAL: no energy limit can be kept for particle %d.\n", c.host_above[i].pdg);
        seats::leave(3);
      }
      host_.species[host_.n_above] = static_cast<int>(p);
      host_.ekin[host_.n_above++] = real_t(c.host_above[i].ekin);
    }
    host_.on = c.volume_paths != nullptr || host_.volume != nullptr || host_.n_above > 0;
    if (host_.on) { G4GPU_CUDA_CHECK(cudaMalloc(&d_host_list_, sizeof(int) * kTransfer)); }
  }
  std::uint64_t path_of(int volume) const {
    return (volume >= 0 && volume < static_cast<int>(path_.size())) ? path_[static_cast<std::size_t>(volume)] : 0;
  }
  int volume_of(std::uint64_t path) const {
    const auto it = volume_of_.find(path);
    return it != volume_of_.end() ? it->second : -1;
  }
  /// belongs_to_host once more, for the book: the scan's list says which tracks, not why.
  seats::HostReason reason(const TrackState<real_t>& t) const {
    if ((t.flags & kToGeant4) != 0) { return seats::HostReason::kNavigator; }
    if (t.volume >= 0 && t.volume < static_cast<int>(host_volumes_.size())
        && host_volumes_[static_cast<std::size_t>(t.volume)] != 0) {
      return seats::HostReason::kVolume;
    }
    for (int k = 0; k < host_.n_above; ++k) {
      if (host_.species[k] == static_cast<int>(t.species) && t.ekin > host_.ekin[k]) { return seats::HostReason::kEnergy; }
    }
    return seats::HostReason::kNone;
  }
  void host_request(const TrackState<real_t>& t, seats::Request* r) {
    *r = seats::Request{};
    r->work = seats::Work::kHostTrack;
    r->event = t.event;
    from_state(t, &r->projectile);
    r->projectile.to_host = reason(t);
    ++books.to_host[static_cast<int>(r->projectile.to_host)];
  }
  /// Takes the tracks the last scan found to belong to the host out of their seats. True: the scan is old. While half the table is
  /// free it is not: the scan counted these tracks for no launch, and their seats may count as used until the next one, which
  /// comes with the beat's end. A beat with such tracks would else scan, and wait for the card, twice.
  bool take_host_tracks() {
    const int n = static_cast<int>(std::min<ll>({static_cast<ll>(h_.n_host), static_cast<ll>(kTransfer),
                                                 kHostTracks - static_cast<ll>(host_tracks_.size())}));
    if (n <= 0) { return false; }
    const bool all = n == h_.n_host;
    h_.n_host = 0;
#ifdef G4GPU_SEATS_SABOTAGE
    take_states(n, lose_host_ != 21, d_host_list_, true);
    if (lose_host_ == 20) { h_states_.pop_back(); }
    if (lose_host_ == 20 || lose_host_ == 21) { planted(1); }
#else
    take_states(n, true, d_host_list_, true);
#endif
    for (const TrackState<real_t>& t : h_states_) {
      host_tracks_.emplace_back();
      host_request(t, &host_tracks_.back());
    }
    books.queue[static_cast<int>(seats::Work::kHostTrack)].filed += static_cast<std::uint64_t>(n);
    seated_ -= n;
    if (all && 2 * (h_.n_free + (n_seats_ - top_) + low_) >= n_seats_) {
      vacated_ += n;
      return false;
    }
    fresh_ = false;
    return true;
  }
  /// The captain's track may belong to it too. It goes to the host as a filed reaction does.
  bool captain_leaves(int seat) {
    G4GPU_CUDA_CHECK(cudaMemcpy(d_captain_list_, &seat, sizeof(int), cudaMemcpyHostToDevice));
    take_states(1, false, d_captain_list_, true);
    if (reason(h_states_[0]) == seats::HostReason::kNone) { return false; }
    take_states(1, true, d_captain_list_, true);
    host_request(h_states_[0], &captain_track_);
    live_fresh_ = false;
    return captain_host_ = true;
  }

  // ---------------------------------------------------------------- the two forms of a track

  /// A request's projectile is AT the interaction, its step counted and its clocks advanced; the engine's own
  /// entry is one step number behind, because its kernel finishes the step.
  void to_request(const Pending& q, seats::Work w, seats::Request* r) {
    TrackState<real_t> t = q.track;
    t.species = q.species;
    const real_t mass = (q.species == ParticleType::kGenericIon)
                            ? em::ion_particle_def<real_t>(ion_z_of(t.ion_za), ion_a_of(t.ion_za)).mass
                            : particle_def<real_t>(q.species).mass;
    ++t.step;
    t.advance(q.true_length, q.ekin_pre, mass);
    t.flags &= ~kFirstStepInVolume;
    *r = seats::Request{};
    r->work = w;
    r->event = t.event;
    from_state(t, &r->projectile);
    r->projectile.child = q.child_count;
    r->process = static_cast<int>(q.kind);
    r->material = q.material;
    r->sigma_at_step_start = q.xs_at_step_start;
    r->ekin_pre = q.ekin_pre;
    // The step's own continuous loss: the kernel that will not run would have scored it, and shown it to the hook.
    if (q.score_slot >= 0 && q.edep != real_t(0)) {
      add_deposit(q.score_slot, t.event, static_cast<double>(q.edep));
      if (e_.books.non_ionizing_rows > 0 && q.non_ionizing != real_t(0)) {
        add_deposit(q.score_slot + e_.books.non_ionizing_rows, t.event, static_cast<double>(q.non_ionizing));
      }
      if (hit_places_ > 0) {
        seats::Hit h = hit_at(*r, static_cast<double>(q.edep), static_cast<double>(q.non_ionizing));
        h.pos_pre[0] = q.pos_pre.x;  h.pos_pre[1] = q.pos_pre.y;  h.pos_pre[2] = q.pos_pre.z;
        h.length = q.true_length;
        h.volume = q.volume_pre;
        h.volume_path = path_of(q.volume_pre);
        own_hits_.push_back(h);
      }
    }
  }
  void add_deposit(int scorer, int event, double mev) {
    deposits_.push_back({scorer, event, mev});
    if (deposits_.size() >= kDeposits) { flush_deposits(); }
  }
  /// A deposit where the reaction is, for a caller that scores for itself.
  seats::Hit hit_at(const seats::Request& at, double edep, double non_ionizing) const {
    seats::Hit h;
    h.event = at.event;
    h.volume = at.projectile.volume;
    h.volume_path = at.projectile.volume_path;
    h.pdg = at.projectile.pdg;
    h.edep = edep;
    h.non_ionizing = non_ionizing;
    std::copy(at.projectile.pos, at.projectile.pos + 3, h.pos_pre);
    std::copy(at.projectile.pos, at.projectile.pos + 3, h.pos_post);
    h.ekin_pre = at.ekin_pre;
    h.global_time = at.projectile.global_time;
    h.weight = at.projectile.weight;
    h.track_user = at.projectile.user;
    return h;
  }
  Pending from_request(const seats::Request& r) {
    Pending q;
    to_state(r.event, r.projectile, &q.track);
    --q.track.step;
    q.species = q.track.species;
    q.kind = static_cast<had::InteractionKind>(r.process);
    q.bucket = bucket_of(r.work);
    q.model = model_of(r.work);
    q.ekin_pre = r.ekin_pre;
    q.pos_pre = q.track.pos;
    q.dir_pre = q.track.dir;
    q.volume_pre = q.track.volume;
    q.material = r.material;
    q.score_slot = (q.track.volume >= 0) ? score_of_[static_cast<std::size_t>(q.track.volume)] : -1;
    q.child_count = r.projectile.child;
    q.xs_at_step_start = r.sigma_at_step_start;
    return q;
  }
  static had::InteractionBucket bucket_of(seats::Work w) {
    switch (w) {
      case seats::Work::kFtfp:         return had::InteractionBucket::kFtfp;
      case seats::Work::kBertini:      return had::InteractionBucket::kBertini;
      case seats::Work::kBinary:       return had::InteractionBucket::kBinary;
      case seats::Work::kLightIon:     return had::InteractionBucket::kLightIon;
      case seats::Work::kAtRest:       return had::InteractionBucket::kAtRest;
      case seats::Work::kPhotoNuclear: return had::InteractionBucket::kPhotoNuclear;
      default:                         return had::InteractionBucket::kLeptoNuclear;
    }
  }
  static had::InelasticModel model_of(seats::Work w) {
    switch (w) {
      case seats::Work::kFtfp:     return had::InelasticModel::kFtfp;
      case seats::Work::kBertini:  return had::InelasticModel::kBertini;
      case seats::Work::kBinary:   return had::InelasticModel::kBinary;
      case seats::Work::kLightIon: return had::InelasticModel::kLightIon;
      default:                     return had::InelasticModel::kNone;
    }
  }

  void to_state(seats::EventSlot event, const seats::Track& h, TrackState<real_t>* t) const {
    *t = TrackState<real_t>{};
    t->species = particle_type_of_pdg(h.pdg);
    t->ion_za = (t->species == ParticleType::kGenericIon)
                    ? ion_za_of((h.pdg / 10000) % 1000, (h.pdg / 10) % 1000)
                    : static_cast<unsigned short>(0);
    t->pos = Vec3<real_t>{real_t(h.pos[0]), real_t(h.pos[1]), real_t(h.pos[2])};
    t->dir = Vec3<real_t>{real_t(h.dir[0]), real_t(h.dir[1]), real_t(h.dir[2])};
    t->ekin = real_t(h.ekin);
    // On a face the place alone does not say which side: the caller's name for the volume does.
    t->volume = (h.volume < 0 && h.volume_path != 0) ? volume_of(h.volume_path) : h.volume;
    t->event = event;
    if (h.key != 0) {
      t->rng_key = static_cast<unsigned int>(h.key);
      // For a newborn `step` is its PARENT's, the number its key was made from; its own steps start at 0.
      t->step = h.has_state ? h.step : 0u;
    } else {
      t->rng_key = (h.parent_key != 0)
                       ? child_rng_key(static_cast<unsigned int>(h.parent_key), h.step, h.child)
                       : seats::primary_key(kDefaultRunSeed, h.serial);  // the seed is in scene.run_key
      t->step = 0u;
    }
    t->begin(t->pos, t->dir, t->ekin, t->volume, static_cast<unsigned int>(h.parent_key),
             static_cast<ProcessId>(h.creator_process), real_t(h.global_time), real_t(h.weight));
    step_state_in(h, t);
    const unsigned int kept = h.flags & (kBelowThreshold | kGoodForTracking | kBornInEngine);
    t->flags = kHostMark | kept | (h.has_state ? (h.flags & kFirstStepInVolume) : kFirstStepInVolume);  // any new track's first step (V1075)
    if (kFullTrackState) {
      t->local_time = real_t(h.local_time);
      t->proper_time = real_t(h.proper_time);
      t->track_length = real_t(h.track_length);
      t->user_data = static_cast<unsigned int>(h.user);
      if (h.has_vertex) {
        t->vertex_pos = Vec3<real_t>{real_t(h.vertex_pos[0]), real_t(h.vertex_pos[1]), real_t(h.vertex_pos[2])};
        t->vertex_dir = Vec3<real_t>{real_t(h.vertex_dir[0]), real_t(h.vertex_dir[1]), real_t(h.vertex_dir[2])};
        t->vertex_ekin = real_t(h.vertex_ekin);
      }
    }
  }
  void from_state(const TrackState<real_t>& t, seats::Track* h) const {
    *h = seats::Track{};
    h->pdg = (t.species == ParticleType::kGenericIon)
                 ? 1000000000 + 10000 * ion_z_of(t.ion_za) + 10 * ion_a_of(t.ion_za)
                 : pdg_code(t.species);
    h->z = (t.species == ParticleType::kGenericIon) ? ion_z_of(t.ion_za) : 0;
    h->a = (t.species == ParticleType::kGenericIon) ? ion_a_of(t.ion_za) : 0;
    h->pos[0] = t.pos.x;  h->pos[1] = t.pos.y;  h->pos[2] = t.pos.z;
    h->dir[0] = t.dir.x;  h->dir[1] = t.dir.y;  h->dir[2] = t.dir.z;
    h->ekin = t.ekin;
    h->volume = t.volume;
    h->volume_path = path_of(t.volume);
    h->key = t.rng_key;
    h->parent_key = t.parent_key;
    h->step = t.step;
    h->has_state = true;
    step_state_out(t, h);
    h->flags = t.flags;
    h->global_time = t.global_time;
    h->local_time = t.local_time;
    h->proper_time = t.proper_time;
    h->track_length = t.track_length;
    h->weight = t.weight;
    h->has_vertex = true;
    h->vertex_pos[0] = t.vertex_pos.x;  h->vertex_pos[1] = t.vertex_pos.y;  h->vertex_pos[2] = t.vertex_pos.z;
    h->vertex_dir[0] = t.vertex_dir.x;  h->vertex_dir[1] = t.vertex_dir.y;  h->vertex_dir[2] = t.vertex_dir.z;
    h->vertex_ekin = t.vertex_ekin;
    h->creator_process = static_cast<int>(t.creator_process);
    h->user = t.user_data;
  }

  // ---------------------------------------------------------------- small things

  void set_staged() {
    const int n = static_cast<int>(staged_);
    G4GPU_CUDA_CHECK(cudaMemcpy(&d_block_->staged, &n, sizeof(int), cudaMemcpyHostToDevice));
  }
  void mark(int seat, bool on, CaptainBlock* c) {
    seat_mark<real_t><<<1, 32>>>(table_.view, e_.scene.geometry.volumes, keyed_, seat, on, d_captain_);
    G4GPU_CUDA_CHECK(cudaGetLastError());
    G4GPU_CUDA_CHECK(cudaMemcpy(c, d_captain_, sizeof *c, cudaMemcpyDeviceToHost));
  }
  /// Loads the tracks of the seats listed after the first word of `d_captain_list_`, or in `list`. `counted`: their event
  /// goes on counting them, until they are handed over.
  void take_states(int n, bool vacate, const int* list = nullptr, bool counted = false) {
    seat_export<real_t><<<blocks(n), kBlock>>>(table_.view, list != nullptr ? list : d_captain_list_ + 1, n, vacate,
                                              counted ? nullptr : d_live_, d_states_);
    G4GPU_CUDA_CHECK(cudaGetLastError());
    h_states_.resize(static_cast<std::size_t>(n));
    G4GPU_CUDA_CHECK(cudaMemcpy(h_states_.data(), d_states_, sizeof(TrackState<real_t>) * h_states_.size(),
                                cudaMemcpyDeviceToHost));
  }
  int made_at_ = 0;  ///< SeatGrants::made_at
  unsigned long long emx_before_[2] = {};
  void emx_done(unsigned long long* n) const {
    if (e_.wiring.emx_stats == nullptr) { return; }
    G4GPU_CUDA_CHECK(cudaMemcpy(&n[0], e_.wiring.emx_stats + had::kEmxPhotoDrained, sizeof n[0], cudaMemcpyDeviceToHost));
    G4GPU_CUDA_CHECK(cudaMemcpy(&n[1], e_.wiring.emx_stats + had::kEmxLeptoDrained, sizeof n[1], cudaMemcpyDeviceToHost));
  }
  std::uint64_t neutrinos_before_ = 0;  ///< the engine's count goes on over all its runs without an emptying of its own
  std::uint64_t neutrinos() const {
    if (e_.books.carried_by_type == nullptr) { return 0; }
    int by_type[static_cast<int>(ParticleType::kNumTypes)] = {};
    G4GPU_CUDA_CHECK(cudaMemcpy(by_type, e_.books.carried_by_type, sizeof by_type, cudaMemcpyDeviceToHost));
    std::uint64_t n = 0;
    for (int k : by_type) { n += static_cast<std::uint64_t>(k); }
    return n;
  }
  /// `by` tracks fewer of the event, known on the host only: with threads that take tracks this comes in every beat. It stays here
  /// and is never carried to the card, which would cost a read and a write of all counts each time; the count is the sum of the
  /// two. Both go on over the events that use the slot one after another, and around 2^32 together, so the sum stays right.
  void uncount(int event, int by) {
    if (d_live_ != nullptr) { h_owed_[static_cast<std::size_t>(event)] -= static_cast<unsigned>(by); }
  }
  /// As of the last read of the card's counts.
  int alive(seats::EventSlot e) const {
    return static_cast<int>(static_cast<unsigned>(h_live_[static_cast<std::size_t>(e)]) + h_owed_[static_cast<std::size_t>(e)]);
  }

  SeatEngine<real_t, StepHook> e_;
  seats::Tuning tune_;
  int keyed_, device_ = 0;
  const char* broken_ = nullptr;

  DeviceTracks<real_t> table_, staging_, captain_staging_;
  ll n_seats_ = 0, n_reserve_ = 0, top_ = 0, placed_ = 0, staged_ = 0;
  ll low_ = 0;               ///< no seat below it is taken, and the scan does not see those
  bool flowing_ = seat_env("G4GPU_SEATS_FLOW", 1) != 0;
  ll flows_ = 0;
  StepBooks seen_;            ///< the kernels' counts at the last tally
  ll launched_ = 0;           ///< steps launched since then
  ll handed_[seats::kNumWork] = {};           ///< given to the service and not put back
  int captain_holds_[seats::kNumWork] = {};
  std::string broken_text_;
  double places_a_step_ = 3;  ///< of the last flowing launch, for the room the next asks for
  ll fresh_tracks_ = 0;       ///< let in by the last beat, not stepped yet
  int scattered_ = 0, rest_ = 0;  ///< launches in place since the last pack, beats until the next may be
  ll packs_ = 0;
  /// G4GPU_SEATS_GRANT narrows this too: the test that a step given back is right needs steps to be short here.
  int flow_children_ = seat_env("G4GPU_SEATS_GRANT", 0) > 0 ? seat_env("G4GPU_SEATS_GRANT", 0) : kFlowChildren;
  ll seated_ = 0, new_ = 0;  ///< for the ledger: tracks that should be in the ordinary seats, and born ones
  RoundBlock* d_round_ = nullptr;
  int* d_back_ = nullptr;
  int back_room_ = 0;
  std::vector<int> back_;
  had::HadronicWiring<real_t> round_wiring_{};
  double fullest_ = 0;
  struct Yield { double made = 0, held = 0; };
  Yield yield_[seats::kNumWork];  ///< products of the run's reactions of a kind, and the most that places_for thought possible
  int guess_ = seat_env("G4GPU_SEATS_ROOM_GUESS", 0);  ///< for the test: places expected of every reaction, and a small buffer: many find none
  SeatBlock* d_block_ = nullptr;
  CaptainBlock* d_captain_ = nullptr;
  SeatLayout* d_layout_ = nullptr;
  seats::WideItem* d_wide_ = nullptr;
  Pending* d_captain_items_ = nullptr;
  TrackState<real_t>* d_states_ = nullptr;
  int *d_list_ = nullptr, *d_free_ = nullptr, *d_spread_ = nullptr, *d_wide_list_ = nullptr,
      *d_captain_list_ = nullptr, *d_live_ = nullptr;
  std::vector<unsigned> h_owed_;
  int vacated_ = 0;  ///< seats that host tracks have left since the scan: free, and not on its list
  bool fresh_ = false, live_fresh_ = false;
  SeatBlock h_{};
  SeatLayout h_layout_{};
  int base_[kNumTrackSpecies] = {}, n_of_[kNumTrackSpecies] = {};
  std::vector<seats::WideItem> h_wide_;
  std::vector<int> h_wide_list_, h_captain_list_, h_live_, score_of_;
  std::vector<std::uint32_t> h_number_;  ///< whose event is in each slot, Scene::event_number on the card
  std::uint32_t* d_number_ = nullptr;
  EventClosing closing_;
  std::string nonfinite_text_;
  bool numbers_new_ = false;
  std::vector<TrackState<real_t>> h_states_;
  std::vector<Pending> filed_[seats::kNumWork], h_items_;
  SeatProfile prof_;
  std::vector<RowDeposit> deposits_;
  EventScores sums_;               ///< the engine's score rows, or a table by event and row of our own
  ll spill_ = 0;                   ///< over 0: it is the table, which finds a place for so many deposits for certain
  std::vector<RowSum> h_rows_;
  std::vector<seats::Hit> own_hits_;  ///< what the device did not score: of a step that filed, of a host's answer
  std::vector<DepositRecord<real_t>> h_hits_;
  ll hits_taken_ = 0, hit_places_ = 0;
  Pending captain_item_{};
  std::vector<std::uint64_t> path_;                 ///< the caller's name of each volume
  std::unordered_map<std::uint64_t, int> volume_of_;
  HostRule<real_t> host_;
  std::vector<unsigned char> host_volumes_;
  unsigned char* d_host_ = nullptr;
  int* d_host_list_ = nullptr;
  static constexpr ll kHostTracks = 65536;  ///< more than these wait in their seats
  std::vector<seats::Request> host_tracks_;
  bool captain_host_ = false;
  seats::Request captain_track_{};
  had::HadronicWiring<real_t> captain_wiring_;
  std::uint32_t em_extra_species_ = 0, hadron_species_ = 0;
  int from_band_[seats::kNumRooms][seats::kStepSpecies] = {};

  cudaStream_t stream_[kNumTrackSpecies] = {};
  cudaEvent_t done_[kNumTrackSpecies] = {}, fork_ = nullptr;
};

}  // namespace g4gpu::host
