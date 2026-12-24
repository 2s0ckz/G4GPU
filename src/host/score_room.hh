// How many events' sums the card holds for a program that sends its own events (seats::Service). The rows of the engine's own runs are
// sized for a whole batch, 1.7 million events on a Titan V: with 40 volumes scored that was 540 MB of which ten threads used
// 3 kB, and with 1,000 volumes 13 GB, more than the card has (docs/RISK.md V1010).
#pragma once
#include <algorithm>
#include <cstddef>

namespace g4gpu::host {

/// Set before Upload by a program that calls Serve alone: the sums of so many events and no more are kept, and BeamOn refuses. 0: a batch's.
/// Here and not a member of the engine, because its header is read by every stepping unit and this is not theirs.
inline int& score_events() {
  static int n = 0;
  return n;
}

/// The bytes of one open event: a sum for each scored volume and what neutrinos carried away. Twice the sums with the non-ionizing part.
inline std::size_t score_bytes(int volumes, bool non_ionizing) {
  return sizeof(double) * (static_cast<std::size_t>(volumes) * (non_ionizing ? 2 : 1) + 1);
}

/// Of the `want` events, those whose sums fit in a tenth of the free memory: at least one, for that one's sums the run cannot do without.
/// Fewer open events cost time and move no digit. 10,000 events: 0.2 MB with 1 volume, 3 MB with 40, 80 MB with 1,000.
inline int events_with_room(int want, int volumes, bool non_ionizing, std::size_t free_bytes) {
  const std::size_t fit = free_bytes / 10 / score_bytes(volumes, non_ionizing);
  return static_cast<int>(std::clamp<std::size_t>(fit, 1, static_cast<std::size_t>(std::max(1, want))));
}

}  // namespace g4gpu::host
