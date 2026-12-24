// The kernels of the seat scheduler that carry no physics: scan the table, lay out a launch, move tracks into
// seats, serve the captain. The steps themselves are the engine's own kernels, launched with a
// SeatGrants in their `out` (core/track_buffer.cuh).
#pragma once
#include "core/track_buffer.cuh"
#include "geometry/navigator.cuh"
#include "host/seat_rules.hh"
#include "host/track_place.cuh"
#include "physics/hadronic/interaction_queue.cuh"

namespace g4gpu::host {

inline constexpr int kSeatBuckets = kNumTrackSpecies * kSortKeys;
static_assert(kNumTrackSpecies == seats::kStepSpecies && kSortEnergyBins == seats::kEnergyBands,
              "host/seat_rules.hh names the engine's species and energy bands");

/// Which tracks are Geant4's to step. Off in a standalone run.
template <typename real_t>
struct HostRule {
  static constexpr int kMost = 8;
  bool on = false;
  const unsigned char* volume = nullptr;  ///< a byte for each volume, or null
  int n_above = 0;
  int species[kMost] = {};                ///< ParticleType
  real_t ekin[kMost] = {};
};
/// The one place that says a track leaves the card for Geant4, and why (seats::HostReason, 0 for none). The scan asks it of
/// every seat of every beat: after each step, and of each newborn before its first. The step kernels know nothing of it.
template <typename real_t>
__device__ inline int belongs_to_host(const TrackBuffer<real_t>& t, const HostRule<real_t>& h, int i) {
  if (!h.on) { return 0; }
  if ((t.flags[i] & kToGeant4) != 0) { return static_cast<int>(seats::HostReason::kNavigator); }
  const int v = (h.volume != nullptr) ? t.volume[i] : -1;
  if (v >= 0 && h.volume[v] != 0) { return static_cast<int>(seats::HostReason::kVolume); }
  const int type = t.species[i] & kSeatSpeciesMask;
  for (int k = 0; k < h.n_above; ++k) {
    if (h.species[k] == type && t.ekin[i] > h.ekin[k]) { return static_cast<int>(seats::HostReason::kEnergy); }
  }
  return 0;
}

/// Of a flowing launch: the next place at the head, and the tracks that are still where they were, of steps given back
/// or for want of a place.
struct FlowHead {
  int next, left;
};

/// What a flowing launch was given: places [start, end) of a table whose used part was [low, top). `all`: it stepped every
/// track there was, so that only those given back can still be where they were.
struct FlowSpan {
  int start = 0, end = 0, low = 0, top = 0;
  bool all = false;
#ifdef G4GPU_SEATS_SABOTAGE
  bool forget = false;  ///< the tracks that stayed behind
#endif
};
struct SeatSpan {
  int from, to;
};
/// The used part afterwards. The host and the scan both ask, so that the host need not wait for the head first.
__host__ __device__ inline SeatSpan used_after(const FlowSpan& f, const FlowHead& h) {
  const int next = (h.next < f.end) ? h.next : f.end;
#ifdef G4GPU_SEATS_SABOTAGE
  if (f.all && f.forget) { return {f.start, next}; }
#endif
  if (f.all && h.left == 0) { return {f.start, next}; }
  if (f.start < f.top) { return {0, f.top}; }  // it wrote below what is still in use
  return {f.low, next};
}

/// Everything one beat reads back, in one copy. The cursors are bumped by the step kernels, the rest is the
/// scan's.
struct SeatBlock {
  int emx_cursor, queue_cursor, staged, staging_overflow, hits, hits_lost, unknown;
  StepBooks books;
  FlowHead flow;
  NonFiniteTrack nonfinite;  ///< the first of a run; from here on every scan starts anew
  int n_free, last_used, below_first, n_wide, n_new, n_host;
  int counts[kSeatBuckets];
};

/// What the captain's launch left behind.
struct CaptainBlock {
  int emx_cursor, queue_cursor, staged, staging_overflow;
  int need, born, alive, species;
  unsigned long long best;  ///< the lowest energy's bits: positive doubles order as their bits do
  int seat, bucket;
  StepBooks books;
};

/// Adds the warp's taking lanes to a counter each bucket has, and returns each lane's own place. ONE ATOMIC FOR
/// EACH BUCKET A WARP HOLDS: every beat passes over every ready track, all of them go to a handful of counters, and
/// an atomic for each made the pass cost more than the steps. Every lane of the warp must call it.
__device__ inline int warp_places(bool take, int bucket, int* counter) {
  const int lane = threadIdx.x & 31;
  int place = 0;
  for (unsigned int left = __ballot_sync(0xffffffffu, take); left != 0u;) {
    const int lead = __ffs(left) - 1;
    const int b = __shfl_sync(0xffffffffu, bucket, lead);
    const unsigned int same = __ballot_sync(0xffffffffu, take && bucket == b);
    int at = 0;
    if (lane == lead) { at = atomicAdd(&counter[b], __popc(same)); }
    at = __shfl_sync(0xffffffffu, at, lead);
    if ((same >> lane) & 1u) { place = at + __popc(same & ((1u << lane) - 1u)); }
    left &= ~same;
  }
  return place;
}

/// Writes the seats a launch steps, in launch order: a bucket's places are [cursor, end) and the tracks that
/// come after `end` stay for the next beat. `flow` goes up with it and the launch bumps it.
struct SeatLayout {
  FlowHead flow;
  int cursor[kSeatBuckets];
  int end[kSeatBuckets];
};

/// Scans seats [from, top), or, behind a flowing launch (`span`), the used part it left: lists the free ones, counts the ready ones by launch order key, lists the wide ones.
/// A track that belongs to the host is not ready: it is listed for the trip there.
/// THE FREE LIST KEEPS THE LOW SEATS FIRST, near enough (blocks start in order): seats are filled from
/// the bottom, so `last_used` comes down with the population and the scan stays short.
template <typename real_t>
__global__ void seat_scan(TrackBuffer<real_t> t, int from, int top, const geom::Volume<real_t>* volumes, int keyed,
                          SeatBlock* out, int* free, seats::WideItem* wide,
                          HostRule<real_t> host, int* host_list, int host_max, const SeatLayout* flowed,
                          FlowSpan span) {
  if (flowed != nullptr) {
    const SeatSpan s = used_after(span, flowed->flow);
    from = s.from;
    top = s.to;
    if (blockIdx.x == 0 && threadIdx.x == 0) { out->flow = flowed->flow; }
  }
  const int lane32 = threadIdx.x & 31;
  const int i = from + blockIdx.x * blockDim.x + threadIdx.x;
  const bool in = i < top;
  const int s = in ? t.species[i] : 0;
  const bool is_free = in && s == kFreeSeat;
  const unsigned int m = __ballot_sync(0xffffffffu, is_free);
  if (m != 0u) {
    const int lead = __ffs(m) - 1;
    const int lane = threadIdx.x & 31;
    int at = 0;
    if (lane == lead) { at = atomicAdd(&out->n_free, __popc(m)); }
    at = __shfl_sync(0xffffffffu, at, lead);
    if (is_free) { free[at + __popc(m & ((1u << lane) - 1u))] = i; }
  }
  const unsigned int u = __ballot_sync(0xffffffffu, in && !is_free);
  if (u != 0u && lane32 == 0) {
    atomicMax(&out->last_used, i + 31 - __clz(u));
    atomicMax(&out->below_first, top - (i + __ffs(u) - 1));  // zero is what the block is cleared to
  }
  const unsigned int b = __ballot_sync(0xffffffffu, in && !is_free && (s & kSeatNew) != 0);
  if (b != 0u) {
    if ((threadIdx.x & 31) == 0) { atomicAdd(&out->n_new, __popc(b)); }
    if (in && !is_free && (s & kSeatNew) != 0) { t.species[i] = s & ~kSeatNew; }
  }
  const bool ordinary = in && !is_free && (s & kSeatCaptain) == 0;
  const int sp = ordinary ? species_index(static_cast<ParticleType>(s & kSeatSpeciesMask)) : 0;
  if (sp < 0) { atomicAdd(&out->unknown, 1); }
  const bool known = ordinary && sp >= 0;
  const int key = known ? sort_subkey(t, volumes, i, keyed) : 0;
  const int need = known ? (s >> kSeatNeedShift) & kSeatNeedMask : 0;
  if (need > 0) {
    const int at = atomicAdd(&out->n_wide, 1);
    if (at < seats::kWideList) {
      wide[at].seat = i;
      wide[at].species = sp;
      wide[at].band = key % kSortEnergyBins;
      wide[at].need = need;
    }
  }
  const bool away = known && need == 0 && belongs_to_host(t, host, i) != 0;
  if (away) {
    const int at = atomicAdd(&out->n_host, 1);
    if (at < host_max) { host_list[at] = i; }
  }
  warp_places(known && need == 0 && !away, sp * kSortKeys + key, out->counts);  // every lane comes here
}

template <typename real_t>
__global__ void seat_layout(TrackBuffer<real_t> t, int from, int top, const geom::Volume<real_t>* volumes, int keyed,
                            SeatLayout* l, int* list, HostRule<real_t> host) {
  const int i = from + blockIdx.x * blockDim.x + threadIdx.x;
  const int s = (i < top) ? t.species[i] : kFreeSeat;
  const bool ordinary = s >= 0 && (s >> kSeatNeedShift) == 0;  // not free, wide or the captain's
  const int sp =
      (ordinary && belongs_to_host(t, host, i) == 0) ? species_index(static_cast<ParticleType>(s)) : -1;
  const int b = (sp >= 0) ? sp * kSortKeys + sort_subkey(t, volumes, i, keyed) : 0;
  const int at = warp_places(sp >= 0, b, l->cursor);
  if (sp >= 0 && at < l->end[b]) { list[at] = i; }
}

/// Packing a scattered table: `used` tracks somewhere in [0, top) are to lie in [0, used). Lists the free seats below and
/// the taken ones above, which are equally many. A captain's root stays where the loop knows it, and calls it off.
struct SeatPack {
  int n_to, n_from, root;
};
template <typename real_t>
__global__ void seat_pack_list(TrackBuffer<real_t> t, int used, int top, SeatPack* p, int* to, int* from) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int s = (i < top) ? t.species[i] : kFreeSeat;
  const bool hole = i < used && s == kFreeSeat, above = i >= used && s != kFreeSeat;
  const int at = warp_places(hole || above, hole ? 0 : 1, &p->n_to);  // n_to and n_from, one after the other
  if (hole) { to[at] = i; }
  if (above) {
    from[at] = i;
    if ((s & kSeatCaptain) != 0) { p->root = 1; }
  }
}
template <typename real_t>
__global__ void seat_pack(TrackBuffer<real_t> t, const int* to, const int* from, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  const int a = from[i], b = to[i], word = t.species[a];
  TrackState<real_t> s;
  t.load(a, s);
  t.put(b, s);
  t.species[b] = word;  // what the step it owes has asked for goes along
  t.species[a] = kFreeSeat;
}

/// Test only (G4GPU_SEATS_SPREAD): the free list in a scattered order, so that tracks end up all over the
/// table, which is the worst a long run can come to.
template <typename real_t>
__global__ void seat_spread(const int* free, int n, unsigned int step, int* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  out[i] = free[static_cast<int>((static_cast<unsigned long long>(i) * step) % n)];
}

template <typename real_t>
__global__ void seat_seed(TrackBuffer<real_t> t, SeatGrants g, geom::Geometry<real_t> geometry,
                          const Primary<real_t>* prim, int first, int n, unsigned int key_base) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  seed_primary(t, g.seat(g.first + i), geometry, prim[first + i], key_base, first + i);
  if (g.live != nullptr) { atomicAdd(&g.live[first + i], 1); }
}

/// Moves tracks between buffers, or inside one: from [from, from + n), or from the places `list` names, to
/// the granted places. `vacate` frees where they were. Their event counts them already. What a step tried and
/// given back had asked for goes along: it says that the step is booked. An empty seat brings nothing: copied, it would be
/// counted as a track and the ledger would close over the one that is missing.
template <typename real_t>
__global__ void seat_move(TrackBuffer<real_t> src, const int* list, int from, bool vacate,
                          TrackBuffer<real_t> dst, SeatGrants g, int n, int mark) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  const int a = (list != nullptr) ? list[i] : from + i;
  if (src.species[a] < 0) { return; }
  const int b = g.seat(g.first + i);
  TrackState<real_t> t;
  src.load(a, t);
  dst.put(b, t);
  dst.species[b] |= mark | (src.species[a] & (kSeatNeedMask << kSeatNeedShift));
  if (vacate) { src.species[a] = kFreeSeat; }
}

/// Tracks from the host into places of `dst`: [at, at + n) without grants. Counted here. A track that does not
/// say which volume it is in is looked up.
template <typename real_t>
__global__ void seat_import(const TrackState<real_t>* src, geom::Geometry<real_t> geometry,
                            TrackBuffer<real_t> dst, SeatGrants g, int at, int n, int mark) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  TrackState<real_t> t = src[i];
  if (t.volume < 0) {
    t.volume = geom::locate(geometry, t.pos);
    if (kFullTrackState && t.vertex_volume < 0) { t.vertex_volume = t.volume; }
  }
  const int b = g.on() ? g.seat(g.first + i) : at + i;
  dst.check_alive(t);  // a host's reaction or step can make a NaN as well as ours
  dst.put(b, t);
  dst.species[b] |= mark;
  if (g.live != nullptr) { atomicAdd(&g.live[t.event], 1); }
}

/// The live count of what a reaction launch staged and of the entries it consumed.
template <typename real_t>
__global__ void seat_count(TrackBuffer<real_t> t, int from, int n, int by, int* live) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { atomicAdd(&live[t.event[from + i]], by); }
}

// ---------------------------------------------------------------- the captain

template <typename real_t>
__global__ void seat_lowest(TrackBuffer<real_t> t, int top, HostRule<real_t> host, CaptainBlock* c) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= top) { return; }
  const int s = t.species[i];
  if (s < 0 || (s >> kSeatNeedShift) != 0 || belongs_to_host(t, host, i) != 0) { return; }
  atomicMin(&c->best, static_cast<unsigned long long>(__double_as_longlong(static_cast<double>(t.ekin[i]))));
}
template <typename real_t>
__global__ void seat_lowest_seat(TrackBuffer<real_t> t, int top, HostRule<real_t> host, CaptainBlock* c) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= top) { return; }
  const int s = t.species[i];
  if (s < 0 || (s >> kSeatNeedShift) != 0 || belongs_to_host(t, host, i) != 0) { return; }
  const double e = static_cast<double>(t.ekin[i]);
  if (static_cast<unsigned long long>(__double_as_longlong(e)) == c->best) { atomicMin(&c->seat, i); }
}
/// Marks the elected track, or takes the mark off, and says what it is.
template <typename real_t>
__global__ void seat_mark(TrackBuffer<real_t> t, const geom::Volume<real_t>* volumes, int keyed, int seat,
                          bool on, CaptainBlock* c) {
  if (blockIdx.x != 0 || threadIdx.x != 0) { return; }
  const int s = t.species[seat] & ~kSeatCaptain;
  t.species[seat] = on ? (s | kSeatCaptain) : s;
  const int sp = species_index(static_cast<ParticleType>(s & kSeatSpeciesMask));
  c->species = sp;
  c->bucket = sp * kSortKeys + sort_subkey(t, volumes, seat, keyed);
}
/// After the captain's step: what became of it, and its mark on it and its children. A published step has
/// written its seat's word anew, without the mark.
template <typename real_t>
__global__ void seat_captain_report(TrackBuffer<real_t> t, int seat, const int* grants, int n,
                                    CaptainBlock* c) {
  if (blockIdx.x != 0 || threadIdx.x != 0) { return; }
  const int s = t.species[seat];
  c->need = (s >= 0) ? (s >> kSeatNeedShift) & kSeatNeedMask : 0;
  c->alive = (s >= 0) ? 1 : 0;
  if (s >= 0) { t.species[seat] = s | kSeatCaptain; }
  int born = 0;
  while (born < n && t.species[grants[born]] >= 0) {
    t.species[grants[born]] = (t.species[grants[born]] & kSeatSpeciesMask) | kSeatCaptain;
    ++born;
  }
  c->born = born;
}

// ---------------------------------------------------------------- whole events, long tracks

/// Lists the seats of one event that are waiting to step.
template <typename real_t>
__global__ void seat_of_event(TrackBuffer<real_t> t, int top, int event, int max, int* n, int* list) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= top) { return; }
  const int s = t.species[i];
  if (s < 0 || (s >> kSeatNeedShift) != 0 || t.event[i] != event) { return; }
  const int at = atomicAdd(n, 1);
  if (at < max) { list[at] = i; }
}
template <typename real_t>
__global__ void seat_long(TrackBuffer<real_t> t, int top, unsigned int steps, int max, int* n, int* list) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= top || t.species[i] < 0 || t.step[i] < steps) { return; }
  const int at = atomicAdd(n, 1);
  if (at < max) { list[at] = i; }
}
template <typename real_t>
__global__ void seat_export(TrackBuffer<real_t> t, const int* list, int n, bool vacate, int* live,
                            TrackState<real_t>* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  t.load(list[i], out[i]);
  if (vacate) {
    t.species[list[i]] = kFreeSeat;
    if (live != nullptr) { atomicAdd(&live[out[i].event], -1); }
  }
}

/// A deposit the host adds to an event's sum, for a step whose reaction went to the host. By row and event and not by its place in
/// `score`, so that a table by event (P63) can take it like any other deposit.
struct SeatDeposit {
  int row, event;
  double mev;
};
template <typename real_t>
__global__ void seat_deposit(const SeatDeposit* d, int n, int stride, double* score) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { atomicAdd(&score[static_cast<size_t>(d[i].row) * stride + d[i].event], d[i].mev); }
}

}  // namespace g4gpu::host
