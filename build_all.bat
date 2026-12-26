@echo off
rem The entry point for the PHYSICS: builds the transport engine, the dose drivers and example
rem B1; builds and runs every physics, geometry, material and transport test; and checks the dose
rem against Geant4. Exits non-zero on the first thing that fails. Nothing lands on main without
rem it green.
rem
rem   build_all.bat          build, run tests, run the 2M-event dose check
rem   build_all.bat build    build only
rem   build_all.bat test     build, then tests only
rem
rem What is NOT here since 2026-10-02 is in build_extras.bat: the viewer, the model-builder GUI
rem and the project it generates, the builder's voxel scenes, the trajectory store, and the two
rem custom-hook PROJECTS. None of it is physics, and the two hook projects alone cost two hours
rem of ptxas (docs/RISK.md V210, V220). A change under src/render, src/builder, src/scenes,
rem src/host/g4view.cu, src/host/g4builder.cu, tools/gen_hook_units.ps1 or build_hook_engine.bat
rem needs build_extras.bat green as well.
rem
rem For iterating, not for deciding: tools\quick.ps1 builds and runs a named subset in seconds
rem rather than the 33 minutes this takes when nothing changed, or the two hours when the engine
rem rebuilds - one kernel per translation unit, docs/RISK.md V65, V189 - which since V221 happens
rem only to the units and tests whose own dependency files say so.
rem
rem   tools\quick.ps1 hadron          every test matching *hadron*
rem   tools\quick.ps1 -Check proton   the proton depth-dose comparison alone
rem   tools\quick.ps1 -List           what there is
rem
rem Nothing there replaces this file. The sigma gates and the batch-vs-macro, mesh, physics-switch
rem and pool comparisons live only here, and no test links the drivers - so a change under
rem src/host or src/g4 is not tested by anything quick.ps1 can run.
rem
rem It runs the whole pipeline because building alone proved not to be evidence of anything:
rem a driver that compiled and printed a dose had two physics processes silently switched off.
setlocal EnableDelayedExpansion
call "%~dp0setupenv.bat" || exit /b 1
cd /d "%~dp0"

rem A running executable cannot be relinked, and the error the linker gives is
rem "LNK1104: cannot open file 'g4dose.exe'" with no hint that a window is open. That cost a
rem pipeline run, so the check is here rather than in the reader's memory. These are the four
rem this file links; the viewer and the builder, the two that get left open, are checked by
rem build_extras.bat, which is where they are built now.
rem ASKED OF THE FILE and not of the process list: Windows does not let anybody write to a running program's file, and the same
rem program run from another folder does not matter here.
for %%E in (g4dose.exe b1_gpu_sched.exe examples\B1\exampleB1.exe proton_depth.exe) do (
  if exist "%~dp0%%~E" (
    (call ) 2>nul >>"%~dp0%%~E" || (
      echo FATAL: %%~E is running, and a running executable cannot be relinked.
      echo        Close its window.
      exit /b 1
    )
  )
)

rem Every log this run writes carries a per-run id, so two builds - two worktrees integrating,
rem or a build beside a stray selftest - cannot read each other's output. They could: the
rem logs were fixed names under %TEMP%, and the findstr gates below would have passed on the
rem other run's file. RANDOM twice, because one is 15 bits.
set RUNID=%RANDOM%%RANDOM%
set MODE=%1
if "%MODE%"=="" set MODE=all
rem A whole run is a release's: every test runs, also one that passed with the same program before. G4GPU_TESTS_ALL=0 lets those out (tools\build_tests.ps1).
if "%MODE%"=="all" if not defined G4GPU_TESTS_ALL set G4GPU_TESTS_ALL=1

set SRC=%~dp0src
set NV=nvcc -std=c++17 -O2 -I "%SRC%"
set NVG=nvcc -std=c++17 -O2 %G4GPU_ARCH% -I "%SRC%"
rem The gate tests the program with all its units, and a machine without room for one of them is no place for it (tools\heavy_room.bat).
set G4GPU_HEAVY_UNIT=1
set TESTS=test_core test_cut_rows test_geometry test_navigation test_ray_exits test_start_on_face test_solids test_voxels test_safety test_slices test_mesh test_gamma_xs test_electron test_photoelectric test_brems test_rayleigh test_rayleigh_angular test_cuts test_general test_msc test_annihilation test_brems_rel test_hadron test_hadron_range test_hadron_delta test_fluctuation test_density_effect test_corrections test_muon test_hadron_radiative test_wentzel test_bragg test_ion_charge test_constants test_icru90 test_mott test_material_build test_all_materials test_nuclear_stopping test_wentzel_msc test_icru73qo test_nucleon_xs test_ion_fluctuation test_urban_general test_gun_position test_vs_oracle test_track_arena test_hadronic_process test_elastic_models test_decay test_hadronic_xs test_particlexs test_deex_nuclear test_deex_levels test_deex_probs test_deex_models test_deex_breakup test_species test_chargeodd test_coulomb_scattering test_precompound test_capture test_wiring test_isotopes test_ion_msc test_bic_nucleus test_bic_apply test_electron_hi test_ftf_params test_ftf_lund test_ftf_strings test_bic_imr test_ftf_model test_bertini_data test_bertini_collide test_bertini_cascade test_bertini_deex test_bertini_apply test_stopping test_ftf_entry test_emextra_config test_emextra_xs test_emextra_models test_rand_gauss_q test_inelastic_models test_bic_1h1 test_emextra_wiring test_bic_void test_strange test_gamma_general_tables test_ion_corrections test_anti_nucleon test_anti_handover test_ion_delta test_ftfp_tape test_ion_elastic test_ion_arm test_ion_gun test_mu_radiative test_lepton_lambda test_hadron_lambda test_mfp_energy test_pair_tape test_element_selector test_isotope_selector test_loss_fluct test_settings test_wentzel_steps test_loss_tables test_step_range test_wentzel_sampling test_em_sampling test_lepton_steps test_gamma_steps test_hadron_steps test_bic_calls test_nn_collisions test_bert_calls test_ftfp_calls test_stopping_calls test_emextra_calls test_interaction_rate test_run_notices test_neutrons_repaired test_seeds test_rng_layout test_ftf_zero_product test_used_slot test_own_materials test_neutral_steps test_ui_commands test_rerun test_gps test_analysis test_particles test_run test_hits test_scored_mass test_small test_weights test_geometry_api test_seed_calls test_bertini_rounds test_track_put test_seats test_bic_points test_bic_heavy

rem Tests that launch real kernels rather than calling __host__ __device__ code on the
rem host. They need the arch flag: StepTally reduces with atomicAdd on a double, which
rem does not exist before sm_60, and %NV% has no -arch so it defaults below that. This is
rem how that was found - the test would not compile until it was built like the engine.
set TESTS_GPU=test_step_hook test_neutron test_step_hadron test_capture_device test_ion_transport test_neutron_general test_lepton_transport test_inelastic_transport test_emextra_transport test_strange_tracks test_ion_primary test_bic_flat test_blir_flat test_npool_nucleus test_tail_flat test_stop test_seat_closing

rem A test that no list names is never compiled again, and nothing says so.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\check_test_lists.ps1" || exit /b 1

rem What the host writes the kernels read, and two compilers lay it out: every struct of the engine, as each of them sees it
rem (docs/RISK.md V1240). A minute, and no card.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\card_layout.ps1" || exit /b 1

rem A nested struct behind flags loses its first members in nvcc 12.9: no struct of the engine may have that order (docs/RISK.md V1292). 2 s.
where perl >nul 2>&1
if errorlevel 1 (echo flags before a nested struct: NOT LOOKED FOR, there is no perl on this machine) else (perl "%~dp0tools\lost_zeros_src.pl" "%~dp0src" || exit /b 1)

echo --- drivers ---
rem /IMPLIB keeps the import library and its .exp out of the project root. They are a
rem link-time artefact of an exe that exports symbols, not something anyone runs.
%NVG% -o b1_gpu_sched.exe src\host\b1_gpu_sched.cu -Xlinker /IMPLIB:out/b1_gpu_sched.lib || exit /b 1
call "%~dp0build_dose.bat" || exit /b 1

rem Every jump table in the engine's finished code against the compiler's own list of targets (docs/RISK.md V942): a wrong one is wrong
rem physics in silence, and no test need come by it. Without nvdisasm, or without perl, it was NOT run, and says so.
where perl >nul 2>&1
if errorlevel 1 (
  echo jump tables and the stack of nested solids: NOT RUN, there is no perl on this machine
) else (
  call :jump_tables || exit /b 1
  call :solid_stack || exit /b 1
)

echo --- example B1 (Geant4-shaped API) ---
call "%~dp0examples\B1\build.bat" || exit /b 1

echo --- tests ---
set COMPILES=6
if not "%G4GPU_COMPILES%"=="" set COMPILES=%G4GPU_COMPILES%
rem Incremental and parallel since 2026-10-02 (docs/RISK.md V221): tools\build_tests.ps1 compiles
rem only the tests whose own include set changed - nvcc's -MD dependency file per test, under
rem out\deps, read by tools\freshness.ps1 - six host-only tests at a time and the kernel-launching
rem ones one at a time, and prints each compile's output as it finishes.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\build_tests.ps1" -Root "%~dp0." ^
  -Plain "%TESTS%" -Gpu "%TESTS_GPU%" -Arch "%G4GPU_ARCH%" -Mode build -Jobs %COMPILES% || exit /b 1
rem The interaction units as they are linked, on the card against the host (docs/RISK.md V1128). Apart from the lists: it is the one test that
rem links the engine's objects without the engine, and it must be linked again whenever one of them is, whatever its own sources say.
set IU=
for %%O in ("%~dp0out\transport_run_int_*.obj") do set IU=!IU! "%%~fO"
%NVG% -o test_unit_replay.exe tests\test_unit_replay.cu !IU! "%~dp0out\transport_run_npool_factory.obj" -Xlinker /IMPLIB:out/test_unit_replay.lib || exit /b 1
rem The factory of nuclei as it is linked: test_npool_nucleus of the lists compiles its own copy of these kernels and never calls the two that work off a list.
%NVG% -DG4GPU_FACTORY_UNIT -o test_npool_unit.exe tests\test_npool_nucleus.cu "%~dp0out\transport_run_npool_factory.obj" -Xlinker /IMPLIB:out/test_npool_unit.lib || exit /b 1
rem The stepping units the same way (V1129): the card's side by nvcc with the engine, the host's side of the same source by cl.
%NVG% -I "%~dp0src\g4" -o test_step_replay.exe tests\test_step_replay.cu "%~dp0out\transport_run.lib" -Xlinker /IMPLIB:out/test_step_replay.lib || exit /b 1
cl /nologo /std:c++17 /O2 /EHsc /bigobj /TP /I "%~dp0src" /I "%~dp0src\g4" /I "%CUDA_PATH%\include" /Foout\test_step_replay_host.obj /Fetest_step_replay_host.exe tests\test_step_replay.cu /link /LIBPATH:"%CUDA_PATH%\lib\x64" cudart_static.lib || exit /b 1
rem From here on they are just tests - run and counted with the rest; the host-only list is kept
rem apart because the run schedules the two kinds differently.
set TESTS_HOST=%TESTS%
set TESTS_RUN_GPU=%TESTS_GPU%
set TESTS=%TESTS% %TESTS_GPU%
echo BUILD OK
if "%MODE%"=="build" exit /b 0

echo.
rem ---------------------------------------------------------------------------- the card
rem Everything from here to ALL OK runs on the GPU and nothing before it does, so the card's
rem lock - out\gpu.lock, the one file every agent's beam and GPU test takes (docs/RISK.md V263;
rem the user's rule of 2026-11-06: a card is never shared) - is taken HERE and released after
rem the last dose gate, whatever happens in between. The build phases above hold no lock, so an
rem agent's beam runs beside a gate's two and a half hours of compile instead of behind them;
rem the GPU phase is about half an hour. The phase is a `call :gpu_phase` subroutine because
rem `exit /b N` inside a called label RETURNS to the caller, which is the one way a batch file
rem can run a release on every one of this phase's forty exits without touching them. A caller
rem that already holds the lock (an older gate wrapper, a test harness) sets G4GPU_CARD_HELD=1
rem and the phase runs directly.
if "%G4GPU_CARD_HELD%"=="1" (
  call :gpu_phase
  exit /b !ERRORLEVEL!
)
:await_card
call "%~dp0tools\card.bat" take "build_all %MODE%"
call :gpu_phase
set "GPU_RC=%ERRORLEVEL%"
call "%~dp0tools\card.bat" give
exit /b %GPU_RC%

:loses
rem %1 the kind of launch, %2 the macro: the run with one reaction taken out must end with V1184's message.
set G4GPU_TEST_LOSE_REACTION=%1
pushd "%~dp0examples\B1"
"%~dp0examples\B1\exampleB1.exe" %2 > "%TEMP%\g4gpu_%RUNID%_lose.txt" 2>&1 && (popd & set G4GPU_TEST_LOSE_REACTION=& echo A LOST REACTION PASSES: %1 & exit /b 1)
popd
set G4GPU_TEST_LOSE_REACTION=
findstr /C:"docs/RISK.md V1184" "%TEMP%\g4gpu_%RUNID%_lose.txt"
exit /b

:jump_tables
set JT=
for %%O in ("%~dp0out\transport_run*.obj") do set JT=!JT! "%%~fO"
perl "%~dp0tools\jump_tables.pl" !JT!
if errorlevel 1 (
  echo FATAL: a jump table in the engine's finished code is wrong or could not be read, see above. docs/RISK.md V942.
  exit /b 1
)
rem The trace of zeros that nvcc lost, in the PTX the units were made from.
perl "%~dp0tools\lost_zeros_ptx.pl" !JT!
if errorlevel 1 (
  echo FATAL: a unit of the engine lost the first bytes of a struct, or its PTX could not be read, see above. docs/RISK.md V1292.
  exit /b 1
)
exit /b 0

:solid_stack
rem What the finished kernels need of the device stack for booleans in booleans, against what host\solid_stack.hh reserves (docs/RISK.md V1262). Too little is an
rem illegal memory access in a user's run, and only where the scene has such a solid.
perl "%~dp0tools\solid_stack.pl" "%~dp0src\host\solid_stack.hh" !JT!
if errorlevel 1 (
  echo FATAL: a kernel needs more stack for nested solids than host\solid_stack.hh reserves, or could not be read, see above. docs/RISK.md V1262.
  exit /b 1
)
exit /b 0

:gpu_phase
echo --- running tests ---
if "%G4GPU_ORACLE%"=="" set G4GPU_ORACLE=%~dp0ref\oracle
rem Six host-only tests at a time, the kernel-launching ones one at a time on the one GPU, and the
rem tail of any failing test's output printed - the loop this replaced ran them one by one into nul.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\build_tests.ps1" -Root "%~dp0." ^
  -Plain "%TESTS_HOST%" -Gpu "%TESTS_RUN_GPU%" -Mode run -Jobs 6 || exit /b 1
"%~dp0test_unit_replay.exe" > "%TEMP%\g4gpu_%RUNID%_replay.txt" 2>&1
set "REPLAY_RC=!ERRORLEVEL!"
type "%TEMP%\g4gpu_%RUNID%_replay.txt" | findstr /C:"test_unit_replay" /C:" ok " /C:"FAIL" /C:"FATAL"
if not "!REPLAY_RC!"=="0" (
  echo FAIL: a hadronic unit of the engine does not do what its source does, see above and docs/RISK.md V1128
  exit /b 1
)
"%~dp0test_npool_unit.exe" > "%TEMP%\g4gpu_%RUNID%_factory.txt" 2>&1
if errorlevel 1 (
  type "%TEMP%\g4gpu_%RUNID%_factory.txt"
  echo FAIL: the engine's factory of nuclei does not do what its source does
  exit /b 1
)
"%~dp0test_step_replay.exe" "%~dp0out\step_replay.snap" "%~dp0out\step_replay.card" > "%TEMP%\g4gpu_%RUNID%_steps.txt" 2>&1
if not errorlevel 1 "%~dp0test_step_replay_host.exe" "%~dp0out\step_replay.snap" -from "%~dp0out\step_replay.card" >> "%TEMP%\g4gpu_%RUNID%_steps.txt" 2>&1
set "REPLAY_RC=!ERRORLEVEL!"
type "%TEMP%\g4gpu_%RUNID%_steps.txt" | findstr /C:"test_step_replay" /C:" ok " /C:"FAIL" /C:"FATAL"
if not "!REPLAY_RC!"=="0" (
  echo FAIL: a stepping unit of the engine does not do what its source does, see above and docs/RISK.md V1129
  exit /b 1
)
del "%~dp0out\step_replay.snap" "%~dp0out\step_replay.card" 2>nul
if "%MODE%"=="test" exit /b 0

echo.
echo --- dose vs Geant4, 2M events ---
rem Every number below is held against Geant4 11.1.1 as released, so the port takes its loss tables too, whatever the
rem beam (docs/RISK.md V1057), and its neutrons (V977). The tests above ran at the default, both repaired.
set G4GPU_LOSS_TABLES=11.1.1
set G4GPU_STEP_RANGE=11.1.1
set G4GPU_NEUTRONS=11.1.1
"%~dp0b1_gpu_sched.exe" 2000000 > "%TEMP%\g4gpu_%RUNID%_dose.txt" 2>&1 || exit /b 1
findstr /C:"FATAL" "%TEMP%\g4gpu_%RUNID%_dose.txt" >nul 2>&1
if not errorlevel 1 (
  type "%TEMP%\g4gpu_%RUNID%_dose.txt"
  exit /b 1
)
findstr /C:"photoelectric:" /C:"rayleigh:" /C:"bremsstrahlung:" /C:"scaled to 10k" /C:"Geant4 11.1.1" /C:"uncertainty" "%TEMP%\g4gpu_%RUNID%_dose.txt"
echo.
echo --- example B1, 2M events ---
"%~dp0examples\B1\exampleB1.exe" -n 2000000 > "%TEMP%\g4gpu_%RUNID%_b1.txt" 2>&1 || exit /b 1
findstr /C:"FATAL" "%TEMP%\g4gpu_%RUNID%_b1.txt" >nul 2>&1
if not errorlevel 1 (
  type "%TEMP%\g4gpu_%RUNID%_b1.txt"
  exit /b 1
)
findstr /C:"scaled to 10k" /C:"Geant4 11.1.1" /C:"difference" "%TEMP%\g4gpu_%RUNID%_b1.txt"
rem And *checked*, not merely printed. The agreement with Geant4 is what this project claims;
rem printing it into a log for a person to read is not a test of it, and a drift to five sigma
rem would have passed here and been reported as ALL OK.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\check_sigma.ps1" ^
  -Log "%TEMP%\g4gpu_%RUNID%_b1.txt" || exit /b 1
rem The memory plan keeps a fixed place for the stepping kernels' code, which CUDA loads as a run goes. When the
rem kernels outgrow it, a run longer than a batch is refused at its first reaction (docs/RISK.md V1006).
set G4GPU_CHECK_KERNEL_CODE=1
"%~dp0examples\B1\exampleB1.exe" -n 100 > "%TEMP%\g4gpu_%RUNID%_code.txt" 2>&1 || (
  findstr /C:"kernel code" /C:"FATAL" "%TEMP%\g4gpu_%RUNID%_code.txt"
  exit /b 1
)
set G4GPU_CHECK_KERNEL_CODE=
findstr /C:"kernel code" "%TEMP%\g4gpu_%RUNID%_code.txt" || exit /b 1
rem No launch may need more device stack than the run has reserved, or the driver takes it from memory that was given to
rem something else and Windows pages (docs/RISK.md V1181): three beams with the thread path and both flat paths.
pushd "%~dp0examples\B1"
"%~dp0examples\B1\exampleB1.exe" stack_reserve.mac > "%TEMP%\g4gpu_%RUNID%_stack.txt" 2>&1 || (
  popd
  findstr /C:"stack" /C:"STACK" /C:"FATAL" /C:"kernel" "%TEMP%\g4gpu_%RUNID%_stack.txt"
  exit /b 1
)
popd
findstr /C:"the driver raised" /C:"FATAL" "%TEMP%\g4gpu_%RUNID%_stack.txt" && exit /b 1
findstr /C:"no launch needed more" "%TEMP%\g4gpu_%RUNID%_stack.txt" || exit /b 1
rem A nuclear reaction that is queued and not done takes its particles with it, and nothing but this count says so (V1184): one is taken away on
rem purpose, from the threads, from the flat drains and from the search of slow kaons' rounds, and each time the run must end.
call :loses thread stack_reserve.mac || exit /b 1
call :loses flat stack_reserve.mac || exit /b 1
call :loses rounds slow_kaons.mac || exit /b 1
call :loses photo photonuclear.mac || exit /b 1
rem Slow kaons: rounds searched by all slots, and every round in the reaction's own thread (V1183). The same dose and the same particles that leave.
pushd "%~dp0examples\B1"
"%~dp0examples\B1\exampleB1.exe" slow_kaons.mac > "%TEMP%\g4gpu_%RUNID%_ka.txt" 2>&1 || (popd & exit /b 1)
set G4GPU_BERTINI_FIRST_ROUNDS=2000
"%~dp0examples\B1\exampleB1.exe" slow_kaons.mac > "%TEMP%\g4gpu_%RUNID%_kb.txt" 2>&1 || (popd & exit /b 1)
set G4GPU_BERTINI_FIRST_ROUNDS=
popd
findstr /C:"needed more than the first ones" "%TEMP%\g4gpu_%RUNID%_ka.txt" || (echo SLOW KAONS: no reaction was searched & exit /b 1)
findstr /C:"needed more than the first ones" "%TEMP%\g4gpu_%RUNID%_kb.txt" && exit /b 1
for %%X in (a b) do findstr /C:"edep =" /C:"Cumulated dose" /C:"carried away" "%TEMP%\g4gpu_%RUNID%_k%%X.txt" > "%TEMP%\g4gpu_%RUNID%_k%%X.cmp"
fc "%TEMP%\g4gpu_%RUNID%_ka.cmp" "%TEMP%\g4gpu_%RUNID%_kb.cmp" || (echo SLOW KAONS: the result hangs on how many threads play the rounds & exit /b 1)

echo.
rem The same example, in batch and driven by a macro, must give the same answer.
rem
rem Nothing compared them until now, and they disagreed by a third. vis.mac set
rem `/gun/beamRectangular 8 8 cm` so that pressing Run in the viewer fired what the example
rem fires; B1's generator was later rewritten to draw its own spot and call
rem SetParticlePosition, which set the *centre* of that cross-section rather than the position.
rem The spot was sampled twice, a third of the beam missed the detector, and the interactive run
rem reported 287 pGy against batch's 429. Both numbers looked reasonable in isolation.
rem
rem The pipeline runs everything in batch, so every interactive path - the viewer's Run button,
rem any macro that touches the gun - was exercised only by a person. See docs/RISK.md V3.
pushd "%~dp0examples\B1"
"%~dp0examples\B1\exampleB1.exe" gunstate.mac > "%TEMP%\g4gpu_%RUNID%_b1mac.txt" 2>&1 || (popd & exit /b 1)
popd
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\compare_runs.ps1" ^
  -BatchLog "%TEMP%\g4gpu_%RUNID%_b1.txt" -MacroLog "%TEMP%\g4gpu_%RUNID%_b1mac.txt" || exit /b 1

echo --- mesh transport: the same geometry as a solid and as a mesh ---
rem B1's scoring volume is a G4Trd; B1mesh's is a twelve-triangle mesh of the identical
rem trapezoid. Same seed, same source, so the two must score the same. This is the check that
rem the triangles and the BVH actually reached the device: tests\test_mesh.exe exercises the
rem mesh routines on the host, and would pass with an upload path that copied nothing.
"%~dp0g4dose.exe" -compare B1 B1mesh -n 500000 || exit /b 1

echo.
echo --- every physics switch changes the answer ---
rem Eight switches once sat in the GUI, were written into generated projects, and were never
rem read by the stepper: turning Compton off changed the dose by exactly zero. See RISK.md A3.
rem This runs the scene once per switch and fails if any of them changes nothing.
"%~dp0g4dose.exe" -verify-processes -n 200000 || exit /b 1

echo.
echo --- the step hook sees every step ---
rem The general step-level customisation point (core/step_hook.cuh). Its whole claim is that
rem a hook is handed every real step exactly once, charged to the right event - so that is
rem what this asserts, against the scorer, which counts the same energy by a different route.
rem A hook that quietly missed a class of steps would still produce plausible-looking output,
rem which is why this is checked rather than assumed.
"%~dp0g4dose.exe" -verify-step-hook -n 20000 || exit /b 1

echo.
echo --- a number that is not finite ends the run ---
rem One NaN deposit in a million events used to print "-nan(ind) picoGy" and exit 0 (docs/RISK.md
rem V1121). The knob writes one into one event's score; the run must end with code 4 and no dose.
rem tests\test_nonfinite.cu (build_extras) does the same for every other sum the engine keeps.
set G4GPU_TEST_NONFINITE=score:1234
"%~dp0g4dose.exe" -n 20000 > "%TEMP%\g4gpu_%RUNID%_nan.txt" 2>&1
set "NAN_RC=%ERRORLEVEL%"
set G4GPU_TEST_NONFINITE=
if not "%NAN_RC%"=="4" (
  type "%TEMP%\g4gpu_%RUNID%_nan.txt"
  echo FATAL: a NaN score ended with exit code %NAN_RC%, not 4
  exit /b 1
)
findstr /C:"event 1234 of this run" "%TEMP%\g4gpu_%RUNID%_nan.txt" || exit /b 1

echo.
echo --- the pool size does not change the answer, odd or even ---
rem The throttle defers a track it has no room for rather than dropping it, so the dose must
rem not depend on how many live slots a run was given. Three pools, and 2.5 is there for a
rem second reason: it makes the pool ODD, which every other configuration in this pipeline
rem could not. A track slot is 236 bytes, so an odd pool put the second half of the ping-pong
rem arena at 4 mod 8 and every double in it was misaligned - a device fault that the default
rem -live 4 could never reach. tests\test_track_arena.exe checks the arithmetic; this checks
rem that a real run gives the same number three ways.
for %%L in (8.0 4.0 2.5) do (
  "%~dp0g4dose.exe" -n 200000 -live %%L > "%TEMP%\g4gpu_%RUNID%_pool_%%L.txt" 2>&1 || (
    echo FATAL: g4dose failed at -live %%L
    type "%TEMP%\g4gpu_%RUNID%_pool_%%L.txt"
    exit /b 1
  )
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\compare_pool.ps1" ^
  -Prefix "%TEMP%\g4gpu_%RUNID%_pool_" -Labels "8.0,4.0,2.5" || exit /b 1

echo.
echo --- a second run in one process is a second sample, and a new process replays ---
rem Geant4's behaviour, and two claims rather than one: B1.exe run twice gives the same
rem answer, while two /run/beamOn in one session give different answers within noise. A port
rem with only the first cannot offer a second sample; a port with only the second cannot be
rem checked against a reference. Three runs of the same program, because the sharp form of the
rem claim is that two runs of 20000 sum to one run of 40000 - an offset that jumped too far
rem would still differ and still replay, and would silently skip part of the stream.
pushd "%~dp0examples\B1"
"%~dp0examples\B1\exampleB1.exe" two_runs.mac > "%TEMP%\g4gpu_%RUNID%_seq_a.txt" 2>&1 || (
  echo FATAL: two_runs.mac failed.
  type "%TEMP%\g4gpu_%RUNID%_seq_a.txt"
  popd
  exit /b 1
)
"%~dp0examples\B1\exampleB1.exe" two_runs.mac > "%TEMP%\g4gpu_%RUNID%_seq_b.txt" 2>&1 || (
  echo FATAL: two_runs.mac failed on its second process.
  popd
  exit /b 1
)
"%~dp0examples\B1\exampleB1.exe" two_runs_one.mac > "%TEMP%\g4gpu_%RUNID%_seq_one.txt" 2>&1 || (
  echo FATAL: two_runs_one.mac failed.
  popd
  exit /b 1
)
popd
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\check_run_sequence.ps1" ^
  -TwoRunLog "%TEMP%\g4gpu_%RUNID%_seq_a.txt" -RepeatLog "%TEMP%\g4gpu_%RUNID%_seq_b.txt" ^
  -SingleLog "%TEMP%\g4gpu_%RUNID%_seq_one.txt" || exit /b 1
echo.
echo --- proton depth-dose against Geant4 ---
rem The transport-level check for the charged-particle physics, and the only one in this
rem pipeline that compares a *curve* rather than a number.
rem
rem ref/proton/proton_depth.cc is compiled twice - once against the real Geant4 11.1.1 by
rem ref/proton/build.bat, once against this port's headers by build_proton.bat - so the
rem phantom, the beam, the binning and the physics list are one description, not two that
rem have to be kept in step. The Geant4 half is run once and checked in as
rem ref/oracle/proton_depth.csv, exactly like every other oracle file; this runs the port's
rem half short and compares per proton.
rem
rem WHAT THE REFERENCE IS, and it changed in P8c. It was `G4EmStandardPhysics` and nothing
rem else, which is a Geant4 with no hadronic process at all - and the port has had `G4Decay`
rem since P8 and `hadElastic` and `CoulombScat` since P8b, so this gate was comparing two
rem different experiments and failed by the 1.32% that elastic scattering is worth to a
rem 100 MeV proton's plateau in water. It is QBBC on both sides now with ONLY what the port
rem lacks inactivated on the Geant4 side - every `*Inelastic`, `hBrems`/`hPairProd`,
rem `ionElastic`, `NeutronGeneralProc`, the electro-/muon-nuclear processes and the three
rem at-rest captures - and the reference run prints `/particle/process/dump` for the proton
rem and for GenericIon so the configuration is recorded by what ran rather than by what was
rem intended. docs/RISK.md V58, docs/PORTED.md 2.1.7.
rem
rem AND IT CHANGED AGAIN IN P15, in the other direction: `protonInelastic`, `NeutronGeneralProc`
rem and the THREE AT-REST CAPTURES came OFF that list, because the port does all of them now.
rem What is still inactivated is `dInelastic`, `tInelastic`, `He3Inelastic`, `alphaInelastic` and
rem `ionInelastic` - `G4BinaryLightIonReaction::Interact`, every ion at or above 50 MeV per
rem nucleon, is P9e's and is refused by name - plus `hBrems`/`hPairProd`, `ionElastic` and the
rem lepto-nuclear processes. Both references were regenerated.
rem
rem AND THE PORT SIDE HOLDS THE SAME TWO SWITCHES, which is the half that was missing and is
rem what docs/RISK.md V192 and V194 are. `proton_depth.cc` calls `SetIonInelastic(false)` so the
rem five ion names are off on BOTH sides rather than on Geant4's alone - the port refuses nine
rem in ten of an ion's interactions and disposes of each by killing the ion where the refusal
rem happened, which moves the deposit upstream of its range - and `SetHadronicStage(kFinal)` so
rem the neutron actually HAS an inelastic sub-process and a stopped negative hadron is actually
rem captured. The engine started in `kStage1`, in which neither is true, until V1126;
rem `G4RunManager` selects the final stage now, and this program says so itself.
rem
rem THE FOUR NUMBERS MOVED AND THE CONSERVATION CHECK CHANGED SHAPE. With inelastic processes
rem active on both sides a 100 MeV proton makes NEUTRONS, and a neutron leaves a 150 mm
rem phantom, so neither side contains the beam energy any more: Geant4 97.5749%, the port
rem 97.3203%. `compare_depth.ps1` compares the two CONTAINED fractions against each other now
rem rather than each against one - that difference is a statement about the escaping-neutron
rem budget and is one of the things an inelastic wiring can get wrong - and the old
rem one-part-in-a-million total check survives only as a floor. Measured, 100,000 reference
rem events against 6,000 port events:
rem
rem                   before P15            P15 first pass           P15 second pass
rem                   (no inelastic)        (ions off both sides,     (P9e's Interact: ions ON both
rem                                         port in stage 1)          sides; port in the final stage)
rem     contained     100% both sides       G4 97.5749%               G4 97.6119%
rem                                         port 97.3203%, -0.261%    port 97.4244%, -0.192%
rem     plateau       +0.158%               +0.048%                   +0.096%
rem     R80           77.730 / 77.742       77.714 / 77.656           77.720 / 77.657, -0.063 mm
rem     80-20 width   1.152 / 1.166         1.166 / 1.208             1.169 / 1.205, +0.036 mm
rem
rem All four are inside their limits in every column. The second pass is the like-for-like one:
rem the five ion inelastic processes are active on BOTH sides (the first pass had them off on
rem both, because the port refused Interact), and the port runs the final stage, whose neutron
rem reacts inelastically and whose stopped negatives are captured - the first pass had the port
rem in stage 1 while Geant4 ran both (docs/RISK.md V192, V194, V198). docs/PORTED.md 2.1.15.
rem
rem The phantom is also 150 mm wide rather than 50, because the conservation check's premise
rem ("the phantom is deeper than the range") is about depth and an elastic scatter sends a
rem proton sideways with nearly all of its energy: 1.1e-5 of the beam left a 50 mm box, on
rem the GEANT4 side, against a 1e-6 limit. Widened rather than excused - V58 has the number.
rem
rem 6000 events, which is a few seconds and puts the statistical error on R80 near 0.02 mm -
rem an order of magnitude under the limit, so a failure here means physics and not luck.
call "%~dp0build_proton.bat" || exit /b 1
"%~dp0proton_depth.exe" 6000 100 "%~dp0out\port_depth.csv" 0.7 0.5 || exit /b 1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\compare_depth.ps1" ^
  -Reference "%~dp0ref\oracle\proton_depth.csv" -Port "%~dp0out\port_depth.csv" || exit /b 1


echo.
echo --- the neutron as the engine has it by default ---
rem Every dose above is held to 11.1.1 as released and set G4GPU_NEUTRONS=11.1.1. This one runs what a user gets (docs/RISK.md V977).
set G4GPU_LOSS_TABLES=
set G4GPU_STEP_RANGE=
set G4GPU_NEUTRONS=
"%~dp0examples\B1\exampleB1.exe" "%~dp0examples\B1\neutron_default.mac" > "%TEMP%\g4gpu_%RUNID%_neutron.txt" 2>&1 || (
  findstr /C:"FATAL" "%TEMP%\g4gpu_%RUNID%_neutron.txt"
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\check_neutrons.ps1" -Log "%TEMP%\g4gpu_%RUNID%_neutron.txt" || exit /b 1

echo.
echo ALL OK
exit /b 0
