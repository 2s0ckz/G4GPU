// nvcc leaves members of a zero-initialised struct unwritten.
struct Inner { bool a = false, b = false, c = false; int n = 0; };
struct Outer { bool u = false, v = false; Inner inner; };  // u and v at 0 and 1, two bytes of padding, inner.a at 4

__global__ void zero(Outer* p, int i) { p[i] = Outer{}; }  // must store 0 to bytes 0, 1, 4, 5, 6 and 8 to 11

#include <cstdio>
#include <cstring>
int main() {
  Outer* d = nullptr;
  Outer h;
  cudaMalloc(&d, sizeof h);
  cudaMemset(d, 0xff, sizeof h);
  zero<<<1, 1>>>(d, 0);
  if (cudaMemcpy(&h, d, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess) { std::printf("no card\n"); return 2; }
  unsigned char b[sizeof h];
  std::memcpy(b, &h, sizeof h);
  std::printf("u %d v %d inner.a %d inner.b %d inner.c %d inner.n %d, all of them must be 0\n", b[0], b[1], b[4], b[5], b[6], h.inner.n);
  return b[0] | b[1] | b[4] | b[5] | b[6] | h.inner.n ? 1 : 0;
}
