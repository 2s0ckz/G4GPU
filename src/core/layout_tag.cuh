// UNITS OF DIFFERENT AGE DO NOT LINK. The arguments of the kernels and the tables behind them are plain structs that the host
// code fills and forty separately compiled units read. One member more in one of them, and an old object reads the
// wrong bytes without a word. So every unit needs a symbol whose NAME carries the sizes it was compiled with, and
// the unit with the engine's host code (transport_run.cu; a hook project's own) defines the one with its own. A mixed link stops at
//   unresolved external symbol ... UnitsWithOtherLayouts<40,...>::defined_by_transport_run
// against <48,...>. It sees sizes, the version of Geant4 followed and nothing finer: two members that changed places do not show.
#pragma once
#include <cstddef>
#include <type_traits>

#include "core/g4_physics.hh"
#include "core/track_buffer.cuh"
#include "physics/scene.cuh"

namespace g4gpu {

struct SeatGrants;  // of the seat table; a tree without it has 0 there
struct StepBooks;
template <typename T, typename = void>
struct SizeIfDefined : std::integral_constant<std::size_t, 0> {};
template <typename T>
struct SizeIfDefined<T, std::enable_if_t<(sizeof(T) > 0)>> : std::integral_constant<std::size_t, sizeof(T)> {};

template <std::size_t kEmitterBooks, std::size_t kTrackBuffer, std::size_t kSeatGrants, std::size_t kStepBooks,
          std::size_t kTrackState, std::size_t kScene, std::size_t kMaterial, std::size_t kTables, int kGeant4>
struct UnitsWithOtherLayouts {
  static const char defined_by_transport_run;
};

/// What the scene points to and more than one unit reads.
template <typename real_t>
constexpr std::size_t scene_table_bytes() {
  using S = Scene<real_t>;
  return sizeof(*std::declval<S>().range_table) + sizeof(*std::declval<S>().msc) + sizeof(*std::declval<S>().wv_lepton)
         + sizeof(*std::declval<S>().hadron_range) + sizeof(*std::declval<S>().lepton_lambda)
         + sizeof(*std::declval<S>().hadron_lambda) + sizeof(*std::declval<S>().elements);
}
using LayoutTag = UnitsWithOtherLayouts<sizeof(EmitterBooks), sizeof(TrackBuffer<double>), SizeIfDefined<SeatGrants>::value,
                                        SizeIfDefined<StepBooks>::value, sizeof(TrackState<double>), sizeof(Scene<double>),
                                        sizeof(data::Material<double>), scene_table_bytes<double>(), G4GPU_G4_PHYSICS>;

#ifdef G4GPU_DEFINES_LAYOUT
template <std::size_t a, std::size_t b, std::size_t c, std::size_t d, std::size_t e, std::size_t f, std::size_t g, std::size_t h,
          int v>
const char UnitsWithOtherLayouts<a, b, c, d, e, f, g, h, v>::defined_by_transport_run = 1;
template struct UnitsWithOtherLayouts<sizeof(EmitterBooks), sizeof(TrackBuffer<double>), SizeIfDefined<SeatGrants>::value,
                                      SizeIfDefined<StepBooks>::value, sizeof(TrackState<double>), sizeof(Scene<double>),
                                      sizeof(data::Material<double>), scene_table_bytes<double>(), G4GPU_G4_PHYSICS>;
#endif

/// The reference, kept by the compiler although nobody reads it.
template <typename Tag>
struct NeedsLayout {
  static const char* const volatile here;
};
template <typename Tag>
const char* const volatile NeedsLayout<Tag>::here = &Tag::defined_by_transport_run;
template struct NeedsLayout<LayoutTag>;

}  // namespace g4gpu
