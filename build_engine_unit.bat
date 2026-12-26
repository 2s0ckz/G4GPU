@echo off
rem One engine unit. Since 2026-10-02 (docs/RISK.md V221) every compile here also writes the unit's
rem dependency file - nvcc's own list of every file it read, `-MD -MF out\<unit>.d` - and, after
rem a success, the recipe it was compiled with (the arch flags and which nvcc), so build_engine.bat
rem can ask tools\freshness.ps1 whether THIS unit needs compiling rather than rebuilding all of them.
rem Compiles ONE translation unit of the transport engine, and records its exit code.
rem
rem build_engine.bat starts eight of these at once - one per kernel family - and then waits for
rem the .rc files. This is a separate script rather than a `start /b cmd /c "..."` written into
rem that loop because the inner command needs its own redirections and && || operators, and
rem inside a quoted cmd /c inside a for body every one of them has to be escaped with a caret.
rem That is unreadable, and a build script nobody can read is how docs/RISK.md S4 happened.
rem
rem   %1  the .cu to compile, full path
rem   %2  the output directory
rem
rem Writes %2\<unit>.obj, %2\<unit>.log and %2\<unit>.rc. The .rc is written LAST and is the
rem only thing build_engine.bat waits on, so a unit that is still compiling cannot be mistaken
rem for one that finished: the object appears before the exit code does.
rem
rem -Xptxas -v is on, and the log is where the engine's register report lives. It costs nothing
rem - ptxas is already running - and this project's register budget is a measured quantity
rem rather than a remembered one (docs/RISK.md V22): out\transport_run_*.log holds the
rem registers, the stack frame and the spill counts for every kernel of the build that is
rem actually linked, per unit, without anyone having to rebuild 24 minutes of nvcc to ask.
call "%~dp0setupenv.bat" || exit /b 1
set UNIT=%~n1
set OUTDIR=%~2
if exist "%OUTDIR%\%UNIT%.rc" del /q "%OUTDIR%\%UNIT%.rc"
rem The recipe says that the object beside it was finished and checked. The last one must not speak for this one: stopped between nvcc and
rem the check below, the new object would be fresh at the next build and never be looked at (docs/RISK.md V942).
if exist "%OUTDIR%\%UNIT%.recipe" del /q "%OUTDIR%\%UNIT%.recipe"
rem THE FORM OF A UNIT COMES FROM A FIXED LIST (tools\unit_form.bat, docs/RISK.md V942). There is no way from one form to another by itself: they
rem are different programs, and a build must not choose between them by what happened to go wrong. The recipe beside the object names the form.
call "%~dp0tools\unit_form.bat" "%UNIT%"
rem The unit for heavy targets is left out by name where memory is short (tools\heavy_room.bat, docs/RISK.md V1031): the same file, without its kernels.
call "%~dp0tools\heavy_room.bat" "%UNIT%"
if "%G4GPU_HEAVY_ROOM%"=="0" (
  set G4GPU_FORM=left_out
  set G4GPU_FORM_FLAGS=-DG4GPU_HEAVY_UNIT_LEFT_OUT
  set G4GPU_RECIPE=%G4GPU_ARCH% form=left_out
)
if "%G4GPU_FORM%"=="parts" (
  call :in_parts "%~1"
  if not errorlevel 1 goto :made
  echo   %UNIT%: could not be made in parts, see its log ^(docs/RISK.md V942^)
  > "%OUTDIR%\%UNIT%.rc" echo 1
  exit /b 1
)
nvcc -std=c++17 -O2 -Werror cross-execution-space-call %G4GPU_ARCH% %G4GPU_FORM_FLAGS% -I "%~dp0src" -I "%~dp0src\g4" -Xptxas -v -c -MD -MF "%OUTDIR%\%UNIT%.d" ^
  -o "%OUTDIR%\%UNIT%.obj" "%~1" > "%OUTDIR%\%UNIT%.log" 2>&1

rem ---------------------------------------------------------------- the -O1 retry, and why
rem
rem `ptxas died with status 0xC0000005 (ACCESS_VIOLATION)` is docs/RISK.md V55, V63 and V65's
rem failure mode, and P15 met it again: with the inelastic process wired into `step_hadron`,
rem `transport_run_proton.cu` and `transport_run_antiproton.cu` - and ONLY those two of the
rem seventeen stepping units - stopped compiling at `-Xptxas -O2`. Four `__noinline__`
rem boundaries were tried first and each moved the crash without removing it:
rem `inelastic_xs_per_volume`, `choose_inelastic_model`, `enqueue_interaction` and
rem `inelastic_length`, which between them leave a MaterialXs, a ModelRange array and a
rem 392-byte queue entry entirely out of the kernel's own frame. V63 tried nine arrangements
rem and got one to compile; this is the same wall.
rem
rem `-Xptxas -O1` compiles the same source in the same time - 78 s against 69 - and the frame
rem it reports is 4,096 bytes against the 3,936 `-O2` gave before the process was wired. So the
rem retry is here, it is PER UNIT so nothing that compiles at -O2 is degraded, and it PRINTS,
rem because a build that silently drops an optimisation level is a build whose numbers nobody
rem can explain later. The `.o1` file beside the log records which units needed it, so the list
rem is an artefact rather than a memory.
rem
rem **AND PTXAS'S DEFAULT IS -O3, NOT -O2**, which this block said for its first week. The `-O2`
rem on nvcc's command line above is the HOST optimisation level; `ptxas --help` says
rem `--opt-level <N> ... Default value: 3`. So every unit reported as "died at -O2" had died at
rem -O3, and the retry jumped two levels without ever trying the one between. The ladder is now
rem -O3, -O2, -O1, each rung tried only when the one above it died with an access violation, the
rem marker says which rung succeeded, and the -O3 log is kept beside it as `<unit>.O3.log`
rem because the retry overwrites `<unit>.log`. docs/RISK.md V195 is the measurement that found
rem it - and the unit that found it, GenericIon's, dies on all three rungs at one source shape
rem and compiles on the first at another, which is why the source was changed and not the rung.
rem
rem AND A FOURTH RUNG, -O0, since docs/RISK.md V202: on integ/wiring4 - P15's wiring plus P17's
rem shared RandGaussQ - GenericIon's unit died on -O3 and -O2 every time, and on -O1 it compiled
rem once alone and died once alone and twice inside the parallel pass, from the SAME source. A
rem rung that is a coin toss is not a rung. V195 had already measured -O0 on that kernel: it
rem compiles, 4,256 B frame, 700/3,968 B spill, and nothing in it is optimised away, so it is
rem slow and correct - the ion stepping kernel's speed is the performance phase's (V193), and
rem the marker file records which rung the build actually took.
if errorlevel 1 (
  findstr /c:"ACCESS_VIOLATION" "%OUTDIR%\%UNIT%.log" >nul
  if not errorlevel 1 if "%G4GPU_FORM%"=="whole" (
    copy /y "%OUTDIR%\%UNIT%.log" "%OUTDIR%\%UNIT%.O3.log" >nul
    for %%L in (2 1 0) do (
      echo   %UNIT%: ptxas died with an access violation above -O%%L; retrying at -Xptxas -O%%L ^(docs/RISK.md V63, V195^)
      nvcc -std=c++17 -O2 -Werror cross-execution-space-call %G4GPU_ARCH% -Xptxas -O%%L -I "%~dp0src" -I "%~dp0src\g4" -Xptxas -v -c -MD -MF "%OUTDIR%\%UNIT%.d" ^
        -o "%OUTDIR%\%UNIT%.obj" "%~1" > "%OUTDIR%\%UNIT%.log" 2>&1
      if not errorlevel 1 (
        call :traps || exit /b 1
        > "%OUTDIR%\%UNIT%.o1" echo ptxas -O%%L
        powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\freshness.ps1" -Recipe "%OUTDIR%\%UNIT%.recipe" -RecipeNow "%G4GPU_RECIPE%" -Stamp
        > "%OUTDIR%\%UNIT%.rc" echo 0
        exit /b 0
      )
    )
  )
  > "%OUTDIR%\%UNIT%.rc" echo 1
  exit /b 1
)
:made
rem A unit made function by function must have no constants of its own, or its jump tables may be wrong without a word (docs/RISK.md V942);
rem in the form `midc` it may, and then every one of its jump tables is read.
if not "%G4GPU_FORM%"=="whole" if not "%G4GPU_FORM%"=="left_out" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\unit_check.ps1" -Object "%OUTDIR%\%UNIT%.obj" -Arch "%G4GPU_ARCH%" %G4GPU_FORM_CHECK% >> "%OUTDIR%\%UNIT%.log" 2>&1
  if errorlevel 1 (
    echo   %UNIT%: its finished code is not safe to run, see the end of its log ^(docs/RISK.md V942^)
    del /q "%OUTDIR%\%UNIT%.obj"
    > "%OUTDIR%\%UNIT%.rc" echo 1
    exit /b 1
  )
)
rem The stand-in has no finished code to look at.
if not "%G4GPU_FORM%"=="left_out" call :traps || exit /b 1
if exist "%OUTDIR%\%UNIT%.O3.log" del /q "%OUTDIR%\%UNIT%.O3.log"
rem The redirection comes FIRST on both lines. `echo 0 > file` writes "0 " - echo takes
rem everything up to the redirect, trailing space included - and build_engine.bat compares the
rem line against "0", so that one space would have reported every successful unit as a
rem failure. Found by reading it; it is the sort of thing that only fails once it matters.
if exist "%OUTDIR%\%UNIT%.o1" del /q "%OUTDIR%\%UNIT%.o1"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\freshness.ps1" -Recipe "%OUTDIR%\%UNIT%.recipe" -RecipeNow "%G4GPU_RECIPE%" -Stamp
> "%OUTDIR%\%UNIT%.rc" echo 0
exit /b 0

rem A unit has very few places that stop the run. Inlined at every draw of a random number they were 296 in one kernel: no test showed it, and ptxas needed four
rem times as long (docs/RISK.md V1195).
:traps
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\unit_check.ps1" -Object "%OUTDIR%\%UNIT%.obj" -Traps 16 >> "%OUTDIR%\%UNIT%.log" 2>&1
if not errorlevel 1 exit /b 0
echo   %UNIT%: a function that stops the run is inlined at every draw again, see the end of its log ^(docs/RISK.md V1195^)
del /q "%OUTDIR%\%UNIT%.obj"
> "%OUTDIR%\%UNIT%.rc" echo 1
exit /b 1

rem nvcc prints its steps (--dryrun) with its temporary files in a directory of this unit's own, so that no other nvcc's can have the same name;
rem tools\unit_in_parts.ps1 changes the ptxas step; -M writes the dependency file -MD would have written. The old object goes first.
:in_parts
setlocal
set PT=%OUTDIR%\%UNIT%.tmp
if exist "%PT%" rmdir /s /q "%PT%"
mkdir "%PT%"
if exist "%OUTDIR%\%UNIT%.obj" del /q "%OUTDIR%\%UNIT%.obj"
rem A function of the host called in a kernel is only a warning to nvcc, and the call gives nothing of use: std::isfinite answered no to every question
rem of a kernel for weeks (docs/RISK.md V1278). Here it is an error, in all three ways a unit is compiled.
set NVF=-std=c++17 -O2 -Werror cross-execution-space-call %G4GPU_ARCH% -I "%~dp0src" -I "%~dp0src\g4"
nvcc %NVF% -M -o "%OUTDIR%\%UNIT%.d" "%~1" > "%OUTDIR%\%UNIT%.log" 2>&1 || exit /b 1
set TEMP=%PT%
set TMP=%PT%
nvcc %NVF% -Xptxas -v --dryrun -c -o "%OUTDIR%\%UNIT%.obj" "%~1" > "%PT%\dryrun.txt" 2>&1 || (type "%PT%\dryrun.txt" >> "%OUTDIR%\%UNIT%.log" & exit /b 1)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\unit_in_parts.ps1" -DryRun "%PT%\dryrun.txt" -Out "%PT%\steps.bat" >> "%OUTDIR%\%UNIT%.log" 2>&1 || exit /b 1
call "%PT%\steps.bat" >> "%OUTDIR%\%UNIT%.log" 2>&1 || exit /b 1
if not exist "%OUTDIR%\%UNIT%.obj" exit /b 1
rmdir /s /q "%PT%"
exit /b 0
