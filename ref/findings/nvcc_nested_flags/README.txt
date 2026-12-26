nvcc 12.9.86 leaves members of a zero-initialised struct unwritten (Windows x64, compiler.36037853_0)

lost_zeros.cu      the program: a kernel stores Outer{}, the host reads the bytes back. Exit code 0: all zero, 1: not.
lost_zeros_O2.ptx  nvcc -std=c++17 -O2 -arch=sm_70 -ptx -o lost_zeros_O2.ptx lost_zeros.cu
                   Stores to bytes 0-3, 6 and 8-11. Bytes 4 and 5 (inner.a, inner.b) are missing.
lost_zeros_cicc_O0.ptx
                   nvcc -std=c++17 -O2 -arch=sm_70 -Xcicc -O0 -ptx -o lost_zeros_cicc_O0.ptx lost_zeros.cu
                   Stores to all of them. The error comes with -Xcicc -O1.
version.txt        nvcc --version

When: only members of 1 or 2 bytes stand in front of a nested struct, back to the last wider member or the start, padding follows them, and the nested struct starts with members of 1 byte.
As many bytes as the padding has are lost at its start. The same on the stack and in global memory, for Outer o;, Outer o{}; and *p = Outer{};, with base classes, enums of 1 byte and arrays.
Not: when the nested struct starts with an int, a float or a short, or a member of 4 bytes or more stands between.

The compiler sections of NVIDIA's release notes of CUDA 13.0 Update 3 and 13.1 Update 2 (read 2026-12-26) do not name it. Not sent to NVIDIA.
