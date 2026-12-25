#!/bin/bash
# host_tests.sh [-j jobs] [-nvcc] [test_name...]: builds and runs the host tests of build_all.bat's TESTS line, or the ones named, with
# MSVC alone - no cicc, no ptxas, no card, no compile lock. Run it after every change of physics, before the change is handed on
# (docs/RISK.md V1066: three tests still held the port to a number that had been corrected, and nobody had run them).
#
# The tests run in this tree: oracles that are missing here or newer in the main checkout are copied from it first (400 MB), so a
# recorder's new table has to be there as well before others can use it (cp ref/oracle/x.csv <main>/ref/oracle/).
#
# No card is shown to a test: device 0 may be the one that somebody works at (P64, 2026-12-25).
#
# test_surface is a test of build_extras.bat, with the engine and a card; its part without them (-host) runs here too, on tests/no_engine.cuh in the place of the
# engine's library. Only the extras of a gate ran it before, and there it stopped one (ba90).
#
# What it cannot see: errors in the device half of a function (`#ifdef __CUDA_ARCH__`) - see -nvcc -, anything of TESTS_GPU, and the two of
# TESTS that launch a kernel, test_decay and test_rng_layout: build_one_test.bat builds those, under the compile lock.
#
# -nvcc runs nothing. A test of the TESTS lines is compiled by tools\build_tests.ps1 itself, with the build's own flags (PTX, no ptxas): with
# this script's own sm_70 it passed two that the build's compute_52 refused (gate ba88, V946). One of TESTS_GPU goes there too, with the build's
# flags for the same cards and PTX in the place of ptxas's code (-Mode front). The tests of build_extras.bat that have recipes of their own go to PTX for
# sm_70 alone, which is not the build's command. nvcc instantiates what cl leaves alone:
# two tests that passed here did not compile in build_all
# (docs/RISK.md V1125). Card tests can be named as well. Under 12 GB of free memory it waits too; two at a time are enough.
#
# Output: one line per test that does not pass, then the count; every log in out/host_tests. Exit 0 if all pass.
# Under a TIMING lock it waits before each test. Under 12 GB of free memory it waits before each compile.
cd "$(dirname "$0")/.." || exit 2
export HT_TREE=$PWD HT_OUT=$PWD/out/host_tests HT_ROOT=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
J=4; export HT_NVCC=
while :; do case "$1" in -j) J=$2; shift 2;; -nvcc) HT_NVCC=1; shift;; *) break;; esac; done
export HT_RES=$HT_OUT/result${HT_NVCC:+_nvcc}.txt  # the two kinds may run side by side
mkdir -p "$HT_OUT"
[ "$HT_ROOT" -ef "$HT_TREE" ] || (cd "$HT_ROOT/ref/oracle" && for f in *; do [ "$f" = run.bat ] || cp -ru "$f" "$HT_TREE/ref/oracle/"; done)
: > "$HT_RES"
cat > "$HT_OUT/shim.h" <<'H'
#include <cmath>
#include "cuda_runtime.h"
#ifndef __noinline__
#define __noinline__
#endif
#ifndef __global__
#define __global__
#endif
#define __launch_bounds__(...)
template <typename T, typename V> inline T atomicAdd(T* p, V v) { const T o = *p; *p = T(*p + v); return o; }
// The books of the seats' kernels (track_buffer.cuh) stand in a header that most tests read; no host test calls them. A warp of one lane.
inline unsigned int __ballot_sync(unsigned int, bool p) { return p ? 1u : 0u; }
inline bool __any_sync(unsigned int, bool p) { return p; }
inline int __popc(unsigned int x) { int n = 0; for (; x != 0; x &= x - 1) { ++n; } return n; }
static const uint3 threadIdx{0, 0, 0};
// core/stop.cuh has it for nvcc alone; host/pe_upload.cuh names it, and a test that reads the engine's header reads that.
#include <cstdlib>
namespace g4gpu { template <typename... Why> [[noreturn]] inline void exit_after_cuda_error(int code, Why...) { std::exit(code); } }
H
one() {
  local t=$1 w o rc; w=$(cygpath -w "$HT_TREE"); o=$(cygpath -w "$HT_OUT")
  while grep -qs TIMING "$HT_ROOT"/out/gpu.lock "$HT_ROOT"/out/ptxas.lock; do sleep 10; done
  while [ "$(powershell -NoProfile -c '[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)' | tr -d '\r')" -lt 12 ]; do sleep 10; done
  local k=; [[ " $HT_PLAIN " == *" $t "* ]] && k=Plain; [[ " $HT_CARD " == *" $t "* ]] && k=Gpu
  if [ -n "$HT_NVCC" ] && [ -n "$k" ]; then
    { echo "@echo off"; echo "set VSCMD_SKIP_SENDTELEMETRY=1"; echo "call \"$w\\setupenv.bat\" >nul"; echo "cd /d \"$w\""
      echo "powershell -NoProfile -ExecutionPolicy Bypass -File tools\\build_tests.ps1 -Root \"$w\" -$k $t -Arch \"%G4GPU_ARCH%\" -Mode front -Jobs 1"; } | sed 's/$/\r/' > "$HT_OUT/$t.nvcc.bat"
    cmd //c "$o\\$t.nvcc.bat" > "$HT_OUT/$t.nvcc.log" 2>&1; rc=$?
    echo "$t $rc" >> "$HT_RES"
    [ $rc = 0 ] || echo "$t does not compile in tools/build_tests.ps1: $(grep -m1 -a error "$HT_OUT/$t.nvcc.log" | cut -c1-200)"; return
  fi
  if [ -n "$HT_NVCC" ]; then
    # A project with an action of its own (test_custom_hook, test_voxel_scoring) includes the kernels that build_hook_engine.bat generates from its header.
    local h hook= inc=
    if grep -q '"hook_kernels.cuh"' "$HT_TREE/tests/$t.cu"; then
      for h in "$HT_TREE"/tests/include/*.hh; do grep -q "\"$(basename "$h")\"" "$HT_TREE/tests/$t.cu" && hook=$(basename "$h" .hh); done
      mkdir -p "$HT_OUT/hook_$t"; inc="-I \"$w\\tests\\include\" -I \"$o\\hook_$t\" "
      powershell -NoProfile -ExecutionPolicy Bypass -File tools/gen_hook_units.ps1 -ImplHeader "$w\\src\\host\\transport_run_impl.cuh" \
        -HookHeader "$w\\tests\\include\\$hook.hh" -HookType "$hook" -OutDir "$o\\hook_$t" > "$HT_OUT/$t.gen.log" 2>&1
    fi
    { echo "@echo off"; echo "set VSCMD_SKIP_SENDTELEMETRY=1"; echo "call \"$w\\setupenv.bat\" >nul"; echo "cd /d \"$o\""
      echo "nvcc -std=c++17 -O2 -arch=sm_70 -ptx -I \"$w\\src\" -I \"$w\\src\\g4\" $inc-o $t.ptx \"$w\\tests\\$t.cu\""; } | sed 's/$/\r/' > "$HT_OUT/$t.nvcc.bat"
    cmd //c "$o\\$t.nvcc.bat" > "$HT_OUT/$t.nvcc.log" 2>&1; rc=$?; rm -f "$HT_OUT/$t.ptx"
    echo "$t $rc" >> "$HT_RES"
    [ $rc = 0 ] || echo "$t does not compile with nvcc: $(grep -m1 -a error "$HT_OUT/$t.nvcc.log" | cut -c1-200)"; return
  fi
  # As in tools\build_tests.ps1, src alone: with src\g4 beside it a test that named "G4Event.hh" passed here and would have stopped the build. The others have src\g4 there too.
  local g4=; [ -n "$k" ] || g4="/I\"$w\\src\\g4\" "
  local part=; [ $t = test_surface ] && { part=-host; g4="$g4/FI\"$w\\tests\\no_engine.cuh\" "; }
  { echo "@echo off"; echo "set VSCMD_SKIP_SENDTELEMETRY=1"; echo "call \"$w\\setupenv.bat\" >nul"
    echo "cl /nologo /std:c++17 /O2 /EHsc /bigobj /TP /FI\"$o\\shim.h\" /I\"$w\\src\" $g4/I\"%CUDA_PATH%\\include\" /Fo\"$o\\$t.obj\" /Fe\"$o\\$t.exe\" \"$w\\tests\\$t.cu\" /link /LIBPATH:\"%CUDA_PATH%\\lib\\x64\" cudart_static.lib"; } | sed 's/$/\r/' > "$HT_OUT/$t.bat"
  rm -f "$HT_OUT/$t.exe"; cmd //c "$o\\$t.bat" > "$HT_OUT/$t.build.log" 2>&1
  if [ ! -e "$HT_OUT/$t.exe" ]; then echo "$t BUILD" >> "$HT_RES"; echo "$t does not build: $(grep -m1 -a error "$HT_OUT/$t.build.log" | cut -c1-200)"; return; fi
  rm -f "$HT_OUT/$t.obj"
  CUDA_VISIBLE_DEVICES=-1 "$HT_OUT/$t.exe" $part > "$HT_OUT/$t.log" 2>&1; rc=$?
  echo "$t $rc" >> "$HT_RES"
  [ $rc = 0 ] || echo "$t exit $rc: $(grep -m1 -a FAIL "$HT_OUT/$t.log" | cut -c1-200)"
}
export -f one
export HT_CARD=$(tr -d '\r' < build_all.bat | sed -n 's/^set TESTS_GPU=//p')
export HT_PLAIN=$(tr -d '\r' < build_all.bat | sed -n 's/^set TESTS=\(test_.*\)/\1/p' | tr '\n' ' ')$(tr -d '\r' < build_extras.bat | sed -n 's/^set TESTS=\(test_.*\)/\1/p' | tr '\n' ' ')
L=$*; [ -n "$L" ] || L="$(tr -d '\r' < build_all.bat | sed -n 's/^set TESTS=\(test_.*\)/\1/p' | tr ' ' '\n' | grep '^test_' | grep -vx "$([ -n "$HT_NVCC" ] || echo 'test_decay\|test_rng_layout')") test_surface"
printf '%s\n' $L | xargs -P "$J" -I{} bash -c 'one {}'
n=$(printf '%s\n' $L | wc -l); p=$(grep -c ' 0$' "$HT_RES")
echo "$p of $n tests $([ -n "$HT_NVCC" ] && echo compile with nvcc || echo pass) ($(git log -1 --format=%h)$(git diff --quiet HEAD -- src tests || echo ' with changes'))"
[ "$p" = "$n" ]
