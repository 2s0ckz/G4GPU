#!/bin/bash
# An engine unit from the sources that lie here, with the machine code of an object made before, IF ptxas would be given the same work. Else nothing is made and it says why.
#   tools/reuse_unit.sh <folder of the old objects> <output folder> <transport_run_x ...>      G4GPU_ARCH as for build_engine_unit.bat, which it stands in for
#
# WHY. ptxas takes 5 to 60 minutes and up to 18 GB a unit, and most changes touch the kernels of a few units while every unit includes the changed header. The step of 2026-12-25
# changed 11 headers that 30 units read, and the PTX of nearly all was what it had been. This takes 0.5 to 3 minutes a unit and under 3 GB.
# WHAT IS COMPARED, with the OLD OBJECT ITSELF and not with notes beside it: its PTX, which nvcc puts beside the machine code (code=[sm_70,compute_70]), with the one made now
# (tools/ptx_same.pl); the options that ptxas was given then and those it would be given now (tools/unit_form.bat); the card and the toolkit that the machine code names; and of the
# recipe G4GPU_ARCH, the form and the nvcc. The machine code names its toolkit by the release alone, 12.9 and not 12.9.86: the path of nvcc in the recipe stands for the rest.
# THE HOST HALF IS COMPILED ANEW, always: it holds inline functions of every header, and the linker takes any one of their copies. It registers the unit's variables by names that
# carry nvcc's id of the compile, so this compile is given the id of the old one.
# A RELEASE NEVER USES IT: the gate compiles everything. <unit>.reused beside the object says where its machine code comes from.
OLD=$(cd "$1" && pwd) || exit 1
O=$2; shift 2; cd "$(dirname "$0")/.." || exit 1
mkdir -p "$O"; O=$(cd "$O" && pwd) || exit 1
export VSCMD_SKIP_SENDTELEMETRY=1 MSYS2_ARG_CONV_EXCL='*'; W=$(cygpath -w "$PWD"); bad=0
: "${G4GPU_ARCH:?as build_engine_unit.bat needs it}"
[[ $G4GPU_ARCH != *sm_*sm_* ]] || { echo "reuse_unit: for one card only"; exit 1; }
words() { tr -d '\r' | tr -s ' \n' ' ' | sed 's/^ //; s/ $//'; }
no() { echo "OTHER   $u: $1"; bad=1; }
for u in "$@"; do
  t0=$SECONDS
  [ -s "$OLD/$u.obj" ] && [ -s "$OLD/$u.recipe" ] || { no "no old object with its recipe"; continue; }
  # A folder of its own each time: nothing of an earlier try can be taken for this one's.
  T=$(mktemp -d "${TMPDIR:-/tmp}/reuse_${u}_XXXXXX") || exit 1
  TW=$(cygpath -w "$T"); cp "$OLD/$u.obj" "$T/old.obj"
  cat > "$T/dry.bat" <<BAT
@echo off
cd /d "$W"
call .\\setupenv.bat >nul 2>&1
call tools\\unit_form.bat $u
set TEMP=$TW
set TMP=$TW
set F=-std=c++17 -O2 %G4GPU_ARCH% %G4GPU_FORM_FLAGS% -I "$W\\src" -I "$W\\src\\g4"
> "$TW\\form" echo %G4GPU_FORM% %G4GPU_FORM_CHECK%
for /f "delims=" %%N in ('where nvcc') do if not defined NV set NV=%%N
> "$TW\\recipe" echo %G4GPU_RECIPE% ^| nvcc=%NV%
nvcc --version > "$TW\\nvcc"
pushd "$TW"
cuobjdump --extract-elf all old.obj > elf 2>&1
cuobjdump --extract-ptx all old.obj > options 2>&1
for %%F in (old*.cubin) do cuobjdump --dump-elf %%F 2>nul | findstr /b /c:"64bit elf" > head
popd
nvcc %F% -M -o "$TW\\new.d" src\\host\\$u.cu || exit /b 1
nvcc %F% -Xptxas -v --dryrun -c -o "$TW\\new.obj" src\\host\\$u.cu > "$TW\\dry.txt" 2>&1
BAT
  sed -i 's/$/\r/' "$T/dry.bat"
  cmd /c "$TW\\dry.bat" > "$T/dry.log" 2>&1 < /dev/null || { echo "FAILED  $u: $T/dry.log"; bad=1; continue; }
  [ "$(ls "$T"/old.*.cubin 2>/dev/null | wc -l) $(ls "$T"/old.*.ptx 2>/dev/null | wc -l)" = "1 1" ] || { no "the old object holds not one machine code and one PTX"; continue; }
  [ "$(words < "$OLD/$u.recipe")" = "$(words < "$T/recipe")" ] || { no "it was made as \"$(words < "$OLD/$u.recipe")\" and would be made as \"$(words < "$T/recipe")\""; continue; }
  old=$(sed -n 's/.*\.ptx //p' "$T/options" | words)
  now=$(sed -n 's/^#\$ ptxas \(.*\) "[^"]*\.ptx".*/\1/p' "$T/dry.txt" | sed 's/ -m64 / /; s/"//g' | words)
  [ -n "$old" ] && [ "$old" = "$now" ] || { no "ptxas was given \"$old\" and would be given \"$now\""; continue; }
  kit=$(sed -n 's/.*release \([0-9]*\)\.\([0-9]*\),.*/\1\2/p' "$T/nvcc"); sm=$(grep -oE 'sm_[0-9]+' <<< "$now" | head -1)
  grep -q "sm=${sm#sm_}, toolkit=$kit," "$T/head" || { no "its machine code says \"$(words < "$T/head")\", and this is toolkit $kit for $sm"; continue; }
  # In the name of a variable of the file, or of anything in its namespace without a name. A unit with neither registers nothing by it: any id will do.
  id=$(perl -ne "if (/_INTERNAL(_[0-9a-f]+_\\d+_${u}_cu_[0-9a-f]{8}_\\d+)5g4gpu/ || /_GLOBAL__N_(_[0-9a-f]+_\\d+_${u}_cu_[0-9a-f]{8})/) { print \$1; exit }" "$T"/old.*.ptx)
  tr -d '\r' < "$T/dry.txt" | ID="$id" TT="$T" TREE="$W" TW="$TW" perl -ne '
    BEGIN { $front = "\@echo off\r\nsetlocal\r\ncd /d \"$ENV{TREE}\"\r\ncall .\\setupenv.bat >nul 2>&1\r\nset TEMP=$ENV{TW}\r\nset TMP=$ENV{TW}\r\n"; $back = $front; }
    next unless s/^#\$ //; chomp; next if /^erase |^-- Filter/;
    if (/^([A-Z_]+)=\s*(.*)$/) { my $l = "set $1=$2\r\n"; if ($1 =~ /^(PATH|CICC_PATH|NVVMIR_LIBRARY_DIR|TOP)$/) { $front .= $l; $back .= $l } next }
    if (/^""%CICC_PATH%\\cicc" (.*)"$/) { $front .= "\"%CICC_PATH%\\cicc\" $1 || exit /b 1\r\n"; next }
    if (/^cudafe\+\+ /) {
      if ($ENV{ID}) { s/--gen_module_id_file // or die "no id"; /--module_id_file_name "([^"]+)"/ or die "no id file"; open my $h, ">:raw", $1 or die $1; print $h $ENV{ID}; close $h }
      $front .= "$_ || exit /b 1\r\n"; next }
    if (/^ptxas .*"([^"]+\.ptx)"\s+-o "([^"]+\.cubin)"/) { die "two ptxas steps" if $n++; open my $h, ">", "$ENV{TT}/names" or die; print $h "$1\n$2\n"; next }
    if (/^fatbinary / || /^cl\.exe .* -c /) { $back .= "$_ || exit /b 1\r\n"; next }
    if (/^cl\.exe /) { $front .= "$_ || exit /b 1\r\n"; next }
    die "a step it does not know: ", substr($_, 0, 100);
    END { open my $h, ">:raw", "$ENV{TT}/front.bat" or die; print $h $front; close $h; open $h, ">:raw", "$ENV{TT}/back.bat" or die; print $h $back }' || { echo "FAILED  $u: nvcc's steps, $T/dry.txt"; bad=1; continue; }
  cmd /c "$TW\\front.bat" > "$T/front.log" 2>&1 < /dev/null || { echo "FAILED  $u: $T/front.log"; bad=1; continue; }
  { read -r ptx; read -r cubin; } < "$T/names"
  said=$(perl tools/ptx_same.pl "$T"/old.*.ptx "$(cygpath "$ptx")") || { no "its PTX is another: $(tail -1 <<< "$said")"; continue; }
  cp "$T"/old.*.cubin "$(cygpath "$cubin")"
  cmd /c "$TW\\back.bat" > "$T/back.log" 2>&1 < /dev/null && [ -s "$T/new.obj" ] || { echo "FAILED  $u: $T/back.log"; bad=1; continue; }
  read -r form check < <(tr -d '\r' < "$T/form"); cp "$OLD/$u.log" "$T/new.log"
  if [ "$form" != whole ]; then
    powershell -NoProfile -ExecutionPolicy Bypass -File tools\\unit_check.ps1 -Object "$TW\\new.obj" -Arch "$G4GPU_ARCH" $check >> "$T/new.log" 2>&1 < /dev/null || { echo "FAILED  $u: tools/unit_check.ps1, $T/new.log"; bad=1; continue; }
  fi
  echo "machine code of $OLD/$u.obj ($(sha256sum < "$OLD/$u.obj" | cut -c1-16)), whose PTX is the $said; host half compiled $(date '+%F %T')" > "$T/new.reused"
  # The recipe last, as build_engine_unit.bat does: it says that all that lies beside it is finished.
  echo 0 > "$T/new.rc"; mv "$T/recipe" "$T/new.recipe"
  for x in log d reused obj rc recipe; do mv -f "$T/new.$x" "$O/$u.$x"; done
  [ -z "$REUSE_KEEP" ] && rm -r "${T:?}"
  echo "reused  $u, $((SECONDS - t0)) s"
done
exit $bad
