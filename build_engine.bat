@echo off
rem Compiles the transport engine to out\transport_run.lib, when it needs it.
rem
rem SEVENTEEN TRANSLATION UNITS, SIX AT A TIME, ARCHIVED INTO ONE LIBRARY.
rem
rem It was one unit until P8e - src\host\transport_run.cu instantiated the engine class, and
rem the launches inside BeamOn implicitly instantiated all eighteen stepping kernels for every
rem species. That took 25 minutes of nvcc, and with the ion's Urban multiple scattering
rem dispatched in step_hadron it stopped compiling at all: `ptxas died with status 0xC0000005`,
rem deterministically, in nine different arrangements of the same code (docs/RISK.md V55, V63).
rem There is now one unit per stepping kernel - held there by the explicit instantiation
rem declarations under the kernels in src\host\transport_run_impl.cuh - and transport_run.cu
rem holds the engine's host code and the three utility kernels that carry no physics.
rem docs/RISK.md V65 has the timings and the reason the granularity is per KERNEL and not per
rem kernel family: four charged-meson kernels in a unit of their own kill ptxas on their own,
rem alone on the machine, where the same four inside the eighteen-kernel unit compiled fine.
rem
rem The units are found by globbing rather than listed here, so adding or splitting one needs
rem no change to this file. What keeps the glob honest is the LINK: the engine's launches
rem reference a stub per specialisation, so a species with no instantiation anywhere is an
rem unresolved symbol rather than a track that is never stepped.
rem
rem THE OUTPUT IS A .lib AND THAT IS DELIBERATE. Every consumer links "%G4GPU_ENGINE_OBJ%" as
rem one quoted path - build_dose, build_view, build_gui, build_proton, examples\B1\build.bat
rem and every project the model builder generates - so making the variable a LIST of eight
rem objects would have meant editing all of them, including the generated build script in
rem src\builder\write_project.cc. One archive keeps that interface exactly as it was.
rem
rem The skip is decided by comparing timestamps - tools/freshness.ps1 - and not by an
rem environment variable. An "if defined, skip" guard is a cache with no invalidation: it is
rem right within one pipeline run and wrong the moment anyone sets the variable by hand, at
rem which point the build links an engine compiled before the change under test and the run
rem prints a plausible number for physics that was never compiled. See docs/RISK.md S4.
rem
rem freshness.ps1 is asked once PER UNIT, which costs twenty-four PowerShell starts - about
rem eight seconds - on every call, and since 2026-10-02 it answers for that unit alone, from the
rem unit's own dependency file (docs/RISK.md V221).
call "%~dp0setupenv.bat" || exit /b 1
pushd "%~dp0"
if not exist out mkdir out
set G4GPU_ENGINE_OBJ=%~dp0out\transport_run.lib

rem PER UNIT since 2026-10-02 (docs/RISK.md V221). A unit is fresh when its object is newer than
rem every file nvcc read to compile it - out\<unit>.d, written by -MD -MF in build_engine_unit.bat -
rem and the recipe (the arch flags and which nvcc) is the one it was built with; tools\freshness.ps1
rem decides, and every doubt is "stale". A fresh unit keeps its object and gets its .rc up front,
rem so the passes below compile only the stale ones and the archive step still sees all of them.
rem Before this, any newer header under src rebuilt all twenty-three units: 78 minutes for a change
rem to one cascade file that reaches one of them.
set STALE=
for %%U in ("%~dp0src\host\transport_run*.cu") do call :ask_fresh "%%~nU"
if not defined STALE if exist "%~dp0out\transport_run.lib" (
  popd
  echo transport_run.lib is up to date
  call :left_out
  exit /b 0
)
rem THE OLD LIBRARY GOES FIRST. The question above is whether there IS one: with the old one left in place, a build that ended after its last unit
rem and before `lib` was followed by one that found every unit fresh and handed out the old engine (docs/RISK.md V942).
if exist "%~dp0out\transport_run.lib" del /q "%~dp0out\transport_run.lib"
if exist "%~dp0out\transport_run.lib" (
  popd
  echo FATAL: out\transport_run.lib is out of date and cannot be deleted. Is a program being linked against it?
  exit /b 1
)

rem SIX AT A TIME, and the cap is a measurement. A single-kernel unit's ptxas peaks at 2.1 to
rem 2.8 GB of working set, so six is about 18 GB of the 64 this machine has - and it leaves
rem cores and memory for whatever else is building, which on this project is usually three or
rem four other worktrees. Unbounded is not free: the first version of this script started all
rem of them and the machine held eight ptxas processes at once, one of which wanted 8.7 GB.
rem
rem P15'S FIVE INTERACTION UNITS ARE NOT IN THAT CAP, AND THAT IS MEASURED TOO. They are the
rem only objects in the build that carry a hadronic model, and one ptxas of them peaks at:
rem
rem     transport_run_int_lightion   6,126 MB    40 s
rem     transport_run_int_ftfp       8,377 MB   130 s
rem     transport_run_int_bertini    9,319 MB   210 s
rem     transport_run_int_binary     9,838 MB   365 s
rem     transport_run_int_atrest    19,770 MB   660 s   (Bertini AND FTFP - see below)
rem
rem and P19 added two more, which the glob below picks up with the same rule. Measured under
rem CUDA 12.9.86, where the same serial build put the at-rest unit at 22,490 MB and 774 s:
rem
rem     transport_run_int_leptonuclear   11,147 MB   451 s   (both VD models, Bertini)
rem     transport_run_int_photonuclear   15,739 MB   508 s   (the gamma chain: PreCompound,
rem                                                          Bertini, the light-target collider)
rem
rem Six of those at once is 60+ GB on a 64 GB machine that usually has three or four other
rem worktrees building, so they are compiled ONE AT A TIME and BEFORE the stepping units, which
rem puts the 19.8 GB peak on an otherwise idle machine. The at-rest one is two models because
rem `stopping::at_rest` is one function that calls Bertini unconditionally and FTFP through an
rem invoke - splitting it by arm would put Bertini in both halves and cost twice. docs/RISK.md
rem V189 has the whole table, and the reason nobody had found this before: every model test in
rem this project is host-only, so no model had ever been compiled as device code at all.
rem
rem ALL OF THAT IS THE FORM `whole` (tools\unit_form.bat). In the form these units have now, `mid`, ptxas takes 94 to 166 s and 0.9 to
rem 1.5 GB for each, less than for a stepping unit, so they go with the others below (docs/RISK.md V942).
set CAP=6
rem G4GPU_COMPILES says how many at once on a machine that has other work.
if not "%G4GPU_COMPILES%"=="" set /a CAP=%G4GPU_COMPILES%
rem None at once would wait for ever.
if %CAP% LSS 1 set CAP=1
if /i "%G4GPU_UNIT_FORM%"=="whole" (
  echo compiling the stale interaction units, one at a time ^(they carry the hadronic models^)
  for %%U in ("%~dp0src\host\transport_run_int_*.cu") do (
    if not exist "%~dp0out\%%~nU.rc" (
      echo   %%~nU
      call "%~dp0build_engine_unit.bat" "%%~fU" "%~dp0out"
    )
  )
)
rem The GenericIon stepping unit is compiled ALONE as well, after the interaction units and before
rem the parallel pass: its ptxas survives only the -O1 rung (V195), and MEASURED on integ/wiring4
rem that rung died with an access violation twice in a row beside five other units while the same
rem source compiled alone, twice in a row - docs/RISK.md V202. So it gets the idle machine too.
if not exist "%~dp0out\transport_run_generic_ion.rc" (
  echo compiling the GenericIon stepping unit alone ^(docs/RISK.md V202^)
  call "%~dp0build_engine_unit.bat" "%~dp0src\host\transport_run_generic_ion.cu" "%~dp0out"
)
echo compiling the transport engine, %CAP% units at a time
call :launch_units

rem Waiting on the sentinel files, because cmd cannot wait on a process it started with
rem `start`. ping rather than `timeout /t`: timeout refuses to run when stdin is redirected
rem ("ERROR: Input redirection is not supported"), and every pipeline that calls this script
rem redirects, which would turn this into a hot loop.
rem
rem AND IT IS BOUNDED, because the unbounded version is what a mis-started unit turns into: a
rem script that prints "compiling" and then waits for a sentinel that will never be written,
rem for ever, with no output. 1200 turns of about two seconds is 40 minutes, against a whole
rem build that takes about five; a build that has not finished by then has something wrong with
rem it that waiting longer will not fix.
set WAITED=0
:wait
set PENDING=
for %%U in ("%~dp0src\host\transport_run*.cu") do (
  if not exist "%~dp0out\%%~nU.rc" set PENDING=1
)
if defined PENDING (
  set /a WAITED+=1
  if %WAITED% GEQ 1200 (
    echo FATAL: the engine units did not all finish within 40 minutes. Missing:
    for %%U in ("%~dp0src\host\transport_run*.cu") do (
      if not exist "%~dp0out\%%~nU.rc" echo        %%~nU
    )
    popd
    exit /b 1
  )
  ping -n 3 127.0.0.1 >nul
  goto wait
)

set BAD=
for %%U in ("%~dp0src\host\transport_run*.cu") do (
  for /f "usebackq delims=" %%R in ("%~dp0out\%%~nU.rc") do if not "%%R"=="0" set BAD=1
)
if defined BAD (
  echo FATAL: a transport engine unit did not compile. Its output follows.
  for %%U in ("%~dp0src\host\transport_run*.cu") do (
    for /f "usebackq delims=" %%R in ("%~dp0out\%%~nU.rc") do if not "%%R"=="0" (
      echo ---- %%~nU ----
      type "%~dp0out\%%~nU.log"
    )
  )
  popd
  exit /b 1
)

rem THE ENGINE UNIT MUST CARRY NO STEPPING KERNEL, AND THIS IS THE CHECK.
rem
rem The whole split rests on the explicit instantiation declarations in transport_run_impl.cuh
rem suppressing implicit instantiation in the unit that launches the kernels. Measured, and
rem inverted: with the declarations, cuobjdump reports no device function of that name in this
rem object and the program still runs; with them deleted it carries the kernels again. What it
rem does NOT do is fail - two objects holding the same specialisation link cleanly on CUDA
rem 11.6, the stubs being COMDAT-folded - so a launch added without a declaration would cost
rem 24 minutes of nvcc and say nothing at all. Hence a check on the artefact, not on the link.
rem `run_interaction` is in the pattern since P15 and matters MORE than `run_step_`, not less:
rem the five interaction kernels are the only ones carrying a hadronic model, so one of them
rem implicitly instantiated into the engine's own unit would put Bertini or FTFP in an object
rem that is meant to hold host code and three utility kernels - and would cost the ptxas peak
rem that unit's `.log` records rather than failing. `run_emextra` since P19, for the same reason:
rem the two drains carry P13's models, and one of them in this object would be the photon's gamma
rem chain or the leptons' Bertini compiled where no model belongs.
for /f "usebackq delims=" %%N in (`cuobjdump -res-usage "%~dp0out\transport_run.obj" ^| findstr /c:"run_step_" /c:"run_interaction" /c:"run_emextra"`) do (
  echo FATAL: out\transport_run.obj carries a stepping or interaction kernel:
  echo        %%N
  echo        A launch was added without a matching `extern template` in
  echo        src\host\transport_run_impl.cuh, so that kernel is compiled into the engine's
  echo        own translation unit again. See docs/RISK.md V65.
  popd
  exit /b 1
)
rem THE POOL UNIT MUST CARRY NO KERNEL EITHER. src\host\transport_run_pool.cu holds the interaction
rem pool's builder - the one object with the models' HOST code (docs/RISK.md V233) - and no launch;
rem a kernel in it would be a model instantiated where only its host side belongs.
for /f "usebackq delims=" %%N in (`cuobjdump -res-usage "%~dp0out\transport_run_pool.obj" 2^>nul ^| findstr /c:"run_step_" /c:"run_interaction" /c:"run_emextra"`) do (
  echo FATAL: out\transport_run_pool.obj carries a kernel:
  echo        %%N
  echo        That unit is the interaction pool's builder and launches nothing; see docs/RISK.md V233.
  popd
  exit /b 1
)

rem A response file, because lib.exe does not expand wildcards and the unit list is the glob's
rem to know rather than this script's. Rewritten from scratch each time: an appended-to list
rem would carry a unit that had been deleted into every later archive.
> "%~dp0out\transport_run_lib.rsp" echo /NOLOGO
>> "%~dp0out\transport_run_lib.rsp" echo /OUT:"%~dp0out\transport_run.lib"
for %%U in ("%~dp0src\host\transport_run*.cu") do (
  >> "%~dp0out\transport_run_lib.rsp" echo "%~dp0out\%%~nU.obj"
)
lib @"%~dp0out\transport_run_lib.rsp"
if errorlevel 1 (
  popd
  exit /b 1
)

rem Which units ptxas could not compile at its default -O3. An artefact and not a memory:
rem build_engine_unit writes a .o1 beside the log for each one - holding the rung that DID
rem compile, -O2 or -O1 - and deletes it when -O3 succeeds, so this list is what THIS build did.
rem It said "-O2" for a week, and ptxas's default is 3: docs/RISK.md V63, V191 and V195.
set ANYO1=
for %%O in ("%~dp0out\transport_run*.o1") do set ANYO1=1
if defined ANYO1 (
  echo.
  echo NOTE: ptxas died at its default -O3 with an access violation on these units, and each
  echo       is compiled at the rung shown instead. docs/RISK.md V63, V191, V195.
  for %%O in ("%~dp0out\transport_run*.o1") do for /f "usebackq delims=" %%R in ("%%~fO") do echo        %%~nO: %%R
  echo.
)
popd
echo built transport_run.lib
call :left_out
exit /b 0

rem Is this unit up to date, and in the form tools\unit_form.bat gives it?
:left_out
findstr /c:"form=left_out" "%~dp0out\transport_run_int_binary_heavy.recipe" >nul 2>&1 || exit /b 0
echo.
echo NOTE: transport_run_int_binary_heavy, the unit for heavy targets, was LEFT OUT: its compile needs 8 GB of free memory.
echo       Results do not need it. Hadron beams on elements above nickel take up to 1.6 times as long without it. To have it,
echo       close other programs and run build_engine.bat again, or set G4GPU_HEAVY_UNIT=1 to compile it in any case. docs/RISK.md V1031.
echo.
exit /b 0

:ask_fresh
if exist "%~dp0out\%~1.rc" del /q "%~dp0out\%~1.rc"
call "%~dp0tools\unit_form.bat" "%~1"
rem A unit left out for want of memory stays so while the memory is still short; a finished one is never given up for that (docs/RISK.md V1031).
if exist "%~dp0out\%~1.recipe" findstr /c:"form=left_out" "%~dp0out\%~1.recipe" >nul && call "%~dp0tools\heavy_room.bat" "%~1"
if "%G4GPU_HEAVY_ROOM%"=="0" set G4GPU_RECIPE=%G4GPU_ARCH% form=left_out
set G4GPU_HEAVY_ROOM=
for /f "usebackq delims=" %%R in (`powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\freshness.ps1" -Target "%~dp0out\%~1.obj" -Deps "%~dp0out\%~1.d" -Recipe "%~dp0out\%~1.recipe" -RecipeNow "%G4GPU_RECIPE%"`) do (
  if "%%R"=="fresh" (
    > "%~dp0out\%~1.rc" echo 0
  ) else (
    set STALE=1
    echo   %~1: %%R
  )
)
rem No answer at all, a powershell that could not start, is not "up to date".
if not exist "%~dp0out\%~1.rc" set STALE=1
exit /b 0

rem ---------------------------------------------------------------- the throttled launcher
rem
rem A subroutine, and it is a subroutine for one reason: it needs delayed expansion for its
rem counter, and `setlocal EnableDelayedExpansion` at the top of the script would discard
rem G4GPU_ENGINE_OBJ on the way out - which is the variable every caller links. A `call`d label
rem gets its own setlocal and the main scope keeps its variables.
rem
rem `cmd /c call "..."` and not `start /b "the.bat" "arg" "arg"`, and that is a rule of cmd's
rem own parser rather than a preference. When the string after `/c` BEGINS with a quote, cmd
rem strips the first and the last quote of the whole line - so `cmd /c "a.bat" "b" "c"` becomes
rem `a.bat" "b" "c`, one nonsense path, and the child reports "The filename, directory name, or
rem volume label syntax is incorrect" from inside a process this script never sees. Starting
rem the line with `call` means it does not begin with a quote and nothing is stripped. Every
rem unit failed that way at once and the wait loop above then waited for ever, which is how
rem this was found; `start`'s own quoted-argument handling has the same fault without `cmd /c`.
rem A unit whose .rc already exists was compiled by the serial pass above - the five interaction
rem units - and is skipped here rather than compiled twice. `BASE` is how many of those there
rem were, so that `await_slot`'s "done" count means THIS pass's units and not all of them; without
rem it `INFLIGHT` goes negative and every remaining unit starts at once, which is the 60 GB the
rem serial pass exists to avoid.
:launch_units
setlocal EnableDelayedExpansion
set BASE=0
for %%R in ("%~dp0out\transport_run*.rc") do set /a BASE+=1
set LAUNCHED=0
rem The unit for heavy targets needs 6.7 GB. With less than 24 GB free it does not run beside the others but after them, alone, and looks then whether there is room.
set LAST=
if not exist "%~dp0out\transport_run_int_binary_heavy.rc" (
  call "%~dp0tools\heavy_room.bat" transport_run_int_binary_heavy
  if "!G4GPU_HEAVY_FREE!"=="" set G4GPU_HEAVY_FREE=0
  if !G4GPU_HEAVY_FREE! LSS 24 set LAST=transport_run_int_binary_heavy
)
set G4GPU_HEAVY_ROOM=
for %%U in ("%~dp0src\host\transport_run*.cu") do (
  if not exist "%~dp0out\%%~nU.rc" if /i not "%%~nU"=="!LAST!" (
    call :await_slot
    start "" /b cmd /c call "%~dp0build_engine_unit.bat" "%%~fU" "%~dp0out"
    set /a LAUNCHED+=1
  )
)
if defined LAST (
  set CAP=1
  call :await_slot
  echo   !LAST! alone, after the others
  call "%~dp0build_engine_unit.bat" "%~dp0src\host\!LAST!.cu" "%~dp0out"
)
endlocal
exit /b 0

rem Blocks until fewer than CAP units are in flight. A unit is in flight from the moment it is
rem started until its .rc appears, so counting the .rc files is counting the ones that are done
rem - and the launcher deleted every stale .rc before starting anything, which is what makes
rem that count mean this build rather than the last one.
:await_slot
set DONE=0
for %%R in ("%~dp0out\transport_run*.rc") do set /a DONE+=1
set /a INFLIGHT=!LAUNCHED!-!DONE!+!BASE!
if !INFLIGHT! LSS %CAP% exit /b 0
ping -n 3 127.0.0.1 >nul
goto await_slot
