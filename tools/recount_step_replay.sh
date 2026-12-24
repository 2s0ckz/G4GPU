#!/bin/bash
# recount_step_replay.sh [kernel ...]: the numbers of `kReference` in tests/test_step_replay.cu, counted again. To be run when the physics of a stepping
# kernel has changed and its unit is built, BEFORE build_all's test stage: a replay that fails ends the stage there (docs/RISK.md V1129).
#
# The numbers are the host against itself: this file's host side built twice, once as build_all does and once with /arch:AVX2 /fp:fast, over the
# same tracks and tables. The card only writes those (its kernels' results are compared afterwards, and are NOT part of the count). Without a name it does all
# twenty; `neutron` is the neutral kernel. One minute of cl and nvcc and half a minute each of the card and the host for one kernel; the files take 2 GB in out/recount.
#
# G4GPU_RECOUNT_LIB  the engine to link, out/transport_run.lib of this tree if it is not set
# The card's run takes out/gpu.lock of the main checkout and gives it back; it waits as long as somebody else has it. CUDA_VISIBLE_DEVICES is the caller's; 1 if it is not set.
cd "$(dirname "$0")/.." || exit 2
MAIN=$(git worktree list --porcelain | sed -n '1s/^worktree //p'); LOCK=$MAIN/out/gpu.lock
D=out/recount; mkdir -p $D
LIB=$(cygpath -w "${G4GPU_RECOUNT_LIB:-out/transport_run.lib}"); [ -f "$LIB" ] || { echo "no engine: $LIB"; exit 2; }
W=$(cygpath -w "$PWD")
cat > $D/build.bat <<BAT
@echo off
set VSCMD_SKIP_SENDTELEMETRY=1
call "$W\\setupenv.bat" >nul
cd /d "$W"
nvcc -std=c++17 -O2 %G4GPU_ARCH% -I src -I src\\g4 -o out\\recount\\card.exe tests\\test_step_replay.cu "$LIB" -Xlinker /IMPLIB:out/recount/card.lib || exit /b 1
set H=/nologo /std:c++17 /O2 /EHsc /bigobj /TP /I src /I src\\g4 /I "%CUDA_PATH%\\include"
set L=/link /LIBPATH:"%CUDA_PATH%\\lib\\x64" cudart_static.lib
cl %H% /Foout\\recount\\host.obj /Feout\\recount\\host.exe tests\\test_step_replay.cu %L% || exit /b 1
cl %H% /arch:AVX2 /fp:fast /Foout\\recount\\fast.obj /Feout\\recount\\fast.exe tests\\test_step_replay.cu %L% || exit /b 1
BAT
sed -i "s/\r*$/\r/" $D/build.bat; rm -f $D/*.exe $D/snap $D/card $D/fast
cmd //c "$(cygpath -w $D/build.bat)" > $D/build.log 2>&1 || { echo "the build failed:"; grep -i error $D/build.log | head; exit 2; }
until ( set -C; echo "recount of the step replay $(date)" > "$LOCK" ) 2>/dev/null; do sleep 1; done
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1} ./$D/card.exe $D/snap $D/card "$@" > $D/card.log 2>&1; rc=$?
grep -q "^recount" "$LOCK" && rm -f "$LOCK"
[ $rc = 0 ] || { echo "the card's run ended with $rc:"; tail -3 $D/card.log; exit 2; }
./$D/fast.exe $D/snap -to $D/fast > $D/to.log 2>&1 || { echo "the host's other build failed:"; tail -3 $D/to.log; exit 2; }
./$D/host.exe $D/snap -from $D/fast > $D/count.log 2>&1
./$D/host.exe $D/snap -from $D/card > $D/judge.log 2>&1; judged=$?
echo "the host against itself, {digits, branch} for kReference; the row's \`true\` goes with it:"
perl -ne 'print "  $1 {$2, $3}\n" if /^\s+(?:ok|FAIL)\s+(\S+) +same bits.*other by digits +(\d+).*by what happened +(\d+)/' $D/count.log
[ "$(grep -c "same bits" $D/count.log)" -gt 0 ] || { echo "nothing was counted:"; tail -3 $D/count.log; exit 2; }
echo "the card against the host, with the limits that are in the source now (exit code $judged):"
grep -E "same bits|RECOUNT|test_step_replay" $D/judge.log
rm -f $D/snap $D/card $D/fast
