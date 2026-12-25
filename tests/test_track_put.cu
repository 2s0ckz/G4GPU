// EVERY WORD THAT A STEP CHANGES MUST BE WRITTEN BY `TrackBuffer::put_moved`. A survivor that keeps its
// seat under the seat scheduler is written back by that function alone; the two-copy loop writes the whole track. So a word
// that stands only in `put_birth` keeps its old value there, in one scheduler and without a message.
//
// All fields of a TrackState get a new value, `put_moved` writes them over an older track, and every field that kept its old
// value is named. The ones that may are `kFixedAtBirth`. A new field of TrackState stops this file from compiling, wherever it
// lies: the line in `Fields` binds one name to each field and must have as many.
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "core/track_buffer.cuh"

using namespace g4gpu;

namespace {

int g_fails = 0;
void Check(bool ok, const char* what, const char* name = "") {
  if (!ok) {
    std::printf("  FAIL: %s%s\n", what, name);
    ++g_fails;
  }
}

using Track = TrackState<double>;
struct Field {
  const char* name;
  std::size_t at, bytes;
};
/// The fields of TrackState in their order. A COMPILER THAT SAYS "more elements than binding names": TrackState has a new field. Name
/// it here, and if a step can change it, write it in TrackBuffer::put_moved.
#define TRACK_FIELDS                                                                                                        \
  species, ion_za, pos, dir, ekin, volume, event, rng_key, step, msc_tlimit, msc_tlimitmin, ngp_left, ngp_prev_step, rad_word0, rad_word1, \
      parent_key, global_time, local_time, proper_time, track_length, vertex_pos, vertex_dir, vertex_ekin, vertex_volume,     \
      creator_process, weight, polarization, status, flags, user_data
#define TEXT_OF(...) #__VA_ARGS__
#define TEXT(...) TEXT_OF(__VA_ARGS__)

template <typename... F>
std::vector<Field> Named(const char* names, const Track& t, const F&... field) {
  static std::vector<std::string> name;  // Field points into it
  std::istringstream in(names);
  for (std::string n; std::getline(in >> std::ws, n, ',');) { name.push_back(n); }
  std::vector<Field> all;
  const char* const base = reinterpret_cast<const char*>(&t);
  (all.push_back({name.at(all.size()).c_str(), static_cast<std::size_t>(reinterpret_cast<const char*>(&field) - base), sizeof(F)}), ...);
  return all;
}
std::vector<Field> Fields() {
  static Track t;
  auto& [TRACK_FIELDS] = t;
  return Named(TEXT(TRACK_FIELDS), t, TRACK_FIELDS);
}
/// What no step may change, and `put_birth` writes.
const char* const kFixedAtBirth[] = {"ion_za",     "event",       "rng_key",       "parent_key",     "vertex_pos",
                                     "vertex_dir", "vertex_ekin", "vertex_volume", "creator_process"};

bool MayStay(const char* name) {
  for (const char* f : kFixedAtBirth) {
    if (std::strcmp(f, name) == 0) { return true; }
  }
  return false;
}

/// Every byte `b`, and the species: the seat's word keeps eight bits of it, and it decides which fields are stored.
Track Filled(int b, ParticleType species) {
  Track t;
  std::memset(static_cast<void*>(&t), b, sizeof t);
  t.species = species;
  return t;
}
/// Bytes of the field that differ between the two tracks: all of them, when it was written.
bool Changed(const Field& f, const Track& a, const Track& b) {
  const char* x = reinterpret_cast<const char*>(&a) + f.at;
  const char* y = reinterpret_cast<const char*>(&b) + f.at;
  return std::memcmp(x, y, f.bytes) != 0;
}

}  // namespace

int main() {
  std::printf("== a survivor written back into its own seat ==\n");
  const std::vector<Field> fields = Fields();

  // The buffer's arrays in host memory, carved as the engine carves the card's.
  constexpr int kSlots = 3;
  std::vector<double> memory(track_buffer_bytes<double>(kSlots) / sizeof(double) + 64);
  TrackSlab slab;
  slab.base = reinterpret_cast<char*>(memory.data());
  slab.capacity = memory.size() * sizeof(double);
  TrackBuffer<double> buffer{};
  Check(allocate_track_buffer<double>(buffer, kSlots, nullptr, &slab) == cudaSuccess && !slab.overflowed, "the buffer is carved");

  int moved = 0, stayed = 0;
  for (int k = 0; k < static_cast<int>(ParticleType::kNumTypes); ++k) {
    const ParticleType species = static_cast<ParticleType>(k);
    const Track before = Filled(0x11, species), after = Filled(0x22, species);
    buffer.put(1, before);
    Track there = Filled(0x33, species);
    buffer.load(1, there);
    buffer.put_moved(1, after);
    Track now = Filled(0x33, species);
    buffer.load(1, now);
    // A species that carries no state between its steps gets the values of a new track from `load`, whatever is stored.
    const bool carries = carries_step_state(species);
    for (const Field& f : fields) {
      if (std::strcmp(f.name, "species") == 0) { continue; }  // the same on both sides, or another field would not be stored
      const bool neutral = !carries && (std::strcmp(f.name, "ngp_left") == 0 || std::strcmp(f.name, "ngp_prev_step") == 0)
                           || (!carries_radiative_state(species) && (std::strcmp(f.name, "rad_word0") == 0 || std::strcmp(f.name, "rad_word1") == 0));
      if (neutral) { continue; }
      Check(!Changed(f, there, before), "put and load lose the field ", f.name);
      if (!Changed(f, now, before)) {
        ++stayed;
        Check(MayStay(f.name), "put_moved does not write a field that is not fixed at birth: ", f.name);
      } else {
        ++moved;
        Check(!Changed(f, now, after), "put_moved writes another value than the track's: ", f.name);
      }
    }
    if (g_fails > 0) { break; }  // the next species would say the same
  }
  // The species itself, alone: a step may not change it, but the word is the seat's and is written with every survivor.
  buffer.put(1, Filled(0x11, ParticleType::kProton));
  buffer.put_moved(1, Filled(0x11, ParticleType::kNeutron));
  Track last = Filled(0x11, ParticleType::kGamma);
  buffer.load(1, last);
  Check(last.species == ParticleType::kNeutron, "put_moved writes the species");
  Check(moved > 0 && stayed > 0, "something was compared");

  std::printf("  %d fields of %d species: %d written, %d fixed at birth\ntest_track_put: %s\n",
              static_cast<int>(fields.size()), static_cast<int>(ParticleType::kNumTypes), moved, stayed,
              g_fails == 0 ? "all passed" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
