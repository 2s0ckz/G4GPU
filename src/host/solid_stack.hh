// THE STACK OF THE STEPPING KERNELS FOR SOLIDS IN SOLIDS (docs/RISK.md V1262). The distance to a boolean calls itself for the operands, so ptxas cannot add the
// frames up and the driver raises nothing: a thread writes beyond its stack and the run ends with an illegal memory access. With the fixed 16,384 bytes that
// happened to a neutron at the second boolean in a chain and to a photon or an electron at the third. So the scene's own depth says what is reserved.
//
// Read by the engine's host half alone (transport_run_engine.cuh). In transport_run.cuh or in a header of the geometry it would make every kernel stale.
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

#include "geometry/solid_limits.hh"

namespace g4gpu::host {

/// The deepest nest of booleans in a scene's pool, where operands stand before what is made of them.
template <typename real_t>
int boolean_levels(const std::vector<geom::Solid<real_t>>& pool) {
  std::vector<int> n(pool.size(), 0);
  int most = 0;
  for (std::size_t i = 0; i < pool.size(); ++i) {
    if (geom::is_boolean(pool[i].type)) { most = std::max(most, n[i] = 1 + std::max(n[pool[i].a], n[pool[i].b])); }
  }
  return most;
}

/// One boolean keeps the 16,384 bytes that every scene has, two take 20,480 and four 28,672. What the finished kernels need, read off their frames, is at most
/// 14,512 for one, 17,920 for two, 21,656 for three and 26,216 for four. tools/solid_stack.pl reads it again and fails when a kernel needs more than this rule gives.
inline constexpr std::size_t kStackForSolids = 12288, kStackPerBoolean = 4096;
inline std::size_t solid_stack_bytes(int levels) {
  return levels > 0 ? kStackForSolids + kStackPerBoolean * static_cast<std::size_t>(levels) : 0;
}

/// What the scene on the card needs: Upload sets it before the limit, 0 without a boolean.
inline std::size_t& stack_for_scene() {
  static std::size_t bytes = 0;
  return bytes;
}
/// The stepping kernels' stack: what every scene has, or more where the solids need it.
inline std::size_t with_solids(std::size_t bytes) { return std::max(bytes, stack_for_scene()); }

}  // namespace g4gpu::host
