// One host image into many places on the card.
#pragma once

#include <algorithm>
#include <cstddef>

#include <cuda_runtime.h>

namespace g4gpu {

/// Writes @p image, @p bytes long, into each of the @p n places that follow one another at @p to. The image goes over the bus once; the card then
/// doubles the filled part until all are full. Sent once a place, the 1.3 GB of a hadron beam's interaction slots took half a second at every build of
/// them (docs/RISK.md V1026).
/// Waits for the end: a copy within the card returns before it is done, and the launches that read these places are on streams of their own, which wait
/// for nothing on this one.
inline cudaError_t copy_to_all(void* to, const void* image, std::size_t bytes, int n) {
  if (n < 1) { return cudaSuccess; }
  const std::size_t all = static_cast<std::size_t>(n);
  cudaError_t e = cudaMemcpy(to, image, bytes, cudaMemcpyHostToDevice);
  for (std::size_t have = 1; e == cudaSuccess && have < all;) {
    const std::size_t more = std::min(have, all - have);
    e = cudaMemcpy(static_cast<char*>(to) + have * bytes, to, more * bytes, cudaMemcpyDeviceToDevice);
    have += more;
  }
  return e == cudaSuccess ? cudaStreamSynchronize(nullptr) : e;
}

}  // namespace g4gpu
