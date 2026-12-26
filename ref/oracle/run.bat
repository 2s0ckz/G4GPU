@echo off
set G4BASE=D:\Documents\Geant4\Windows\geant4-v11.1.1-install
set PATH=%G4BASE%\bin;%PATH%
set G4DATA=%G4BASE%\share\Geant4\data
set G4LEDATA=%G4DATA%\G4EMLOW8.2
set G4LEVELGAMMADATA=%G4DATA%\PhotonEvaporation5.7
set G4RADIOACTIVEDATA=%G4DATA%\RadioactiveDecay5.6
set G4PARTICLEXSDATA=%G4DATA%\G4PARTICLEXS4.0
set G4PIIDATA=%G4DATA%\G4PII1.3
set G4REALSURFACEDATA=%G4DATA%\RealSurface2.2
set G4SAIDXSDATA=%G4DATA%\G4SAIDDATA2.0
set G4ABLADATA=%G4DATA%\G4ABLA3.1
set G4INCLDATA=%G4DATA%\G4INCL1.0
set G4ENSDFSTATEDATA=%G4DATA%\G4ENSDFSTATE2.3
set G4NEUTRONHPDATA=%G4DATA%\G4NDL4.7
rem Relative to this file, so a package developed in a git worktree regenerates ITS OWN oracle
rem from ITS OWN dump program rather than D:\g4gpu's. See docs/HADRONIC_PLAN.md section 6.
cd /d "%~dp0"
rem `run.bat recorders [directory]`: only the block of that name below, into the directory (this one without it).
set "REC=%~dp0."
if /I "%~1"=="recorders" if not "%~2"=="" set "REC=%~f2"
if /I "%~1"=="recorders" goto recorders
rem ref\dumpbuild is not in git: a fresh clone has no dumper until this line. cd again, the dumper writes where it stands.
call "%~dp0..\dump\build.bat" || exit /b 1
cd /d "%~dp0"
"%~dp0..\dumpbuild\Release\g4dump.exe" || exit /b 1

rem P21: G4GammaGeneralProcess, asked rather than read - ref\gammagp\gammagp.cc against the same
rem install. Two files, both read by the tests (docs/RISK.md V207-V209 and P21's entries):
rem
rem   gammagp_tables.csv   the general process's own tables for B1's four materials (all but table
rem                        5, which it never builds), node by node as BuildPhysicsTable filled
rem                        them, and LogVectorValue at a set of energies.
rem                        tests\test_emextra_wiring.cu holds the port's table 9 to it. P26:
rem                        each sub-process's own lambda vectors as well (kind=subnode), and
rem                        13 more energies, in zones 0 and 3 where tables 0, 1 and 10-14 are
rem                        splined; tests\test_gamma_general_tables.cu holds every table to it.
rem   gammagp_counts.csv   which sub-process took the first interaction of FORTY MILLION photons,
rem                        at each point P21 was asked about: Rayleigh at 1.5 MeV in water and
rem                        bone, table 9 at 20, 22 and 60 MeV in both and at every other point of
rem                        docs/RISK.md V209's table, and its zero-store edge at 11.2 MeV in
rem                        water. tests\test_emextra_transport.cu runs the port's stepper at the
rem                        same points - a million photons - against these counts.
rem
rem Forty million and not one, so that Geant4's side of each comparison is not its noise: at a
rem million the probe left its conversion count at 1.5 MeV in water 2.1 sigma over its own table,
rem and its photonNuclear counts at the twelve points under their own table 9 by a mean of 1.0
rem sigma; at forty million the twelve are their table's, z -1.84 to +1.20 and a mean of -0.02
rem (docs/RISK.md V223, V224).
rem One invocation per point, each from the probe's fixed seed, so that a point's count does not
rem depend on which points were asked before it; about a minute a point. Here and not after the
rem `tables` exit below: a package regenerating the tables needs these files as much as any.
call "%~dp0..\gammagp\build.bat" || exit /b 1
if exist "%~dp0gammagp_tables.csv" del /q "%~dp0gammagp_tables.csv"
for %%M in (G4_AIR G4_WATER G4_A-150_TISSUE G4_BONE_COMPACT_ICRU) do (
  call "%~dp0..\gammagp\run.bat" %%M tables 0.2 0.3 0.5 0.8 1.0 1.2 1.5 2 2.5 3 3.9 4.5 5.4 6 7 8 10 11.2 12.5 14 17 20 21 22 23 25 30 40 60 80 99.9 0.002 0.01 0.03 0.05 0.1 0.149 150 300 1000 10000 100000 1000000 10000000 >> "%~dp0gammagp_tables.csv" || exit /b 1
)
if exist "%~dp0gammagp_counts.csv" del /q "%~dp0gammagp_counts.csv"
for %%P in ("G4_WATER 40000000 1.5" "G4_WATER 40000000 11.2" "G4_WATER 40000000 20" "G4_WATER 40000000 22" "G4_WATER 40000000 60" "G4_BONE_COMPACT_ICRU 40000000 1.5" "G4_BONE_COMPACT_ICRU 40000000 20" "G4_BONE_COMPACT_ICRU 40000000 22" "G4_BONE_COMPACT_ICRU 40000000 60" "G4_WATER 40000000 99.9" "G4_BONE_COMPACT_ICRU 40000000 99.9" "G4_AIR 40000000 17" "G4_AIR 40000000 6" "G4_A-150_TISSUE 40000000 60") do (
  call "%~dp0..\gammagp\run.bat" %%~P >> "%~dp0gammagp_counts.csv" || exit /b 1
)

rem V80: the e+- Urban transport length as the msc process reads it, seven materials with lead.
rem tests\test_msc.cu holds the port's table to it.
call "%~dp0..\urban\build.bat" || exit /b 1
call "%~dp0..\urban\run.bat" "%~dp0urban_transport.csv" || exit /b 1

:recorders
rem Whole calls of the hadronic models on given random numbers (docs/RISK.md V957, V960, V961, V963, V970, V974, V975), 20 minutes, most of it dump_ftfp, which repeats
rem 10,000 calls with the beam's last digits moved:
rem   bic_calls       bic_calls_cases.csv, bic_calls_products.csv                    tests\test_bic_calls.cu
rem   nn_collisions   nn_collisions.csv, resonance_decays.csv                        tests\test_nn_collisions.cu
rem   dump_bert       bert_calls_cases.csv, bert_calls_products.csv                  tests\test_bert_calls.cu
rem   dump_ftfp       ftfp_calls_cases.csv, ftfp_calls_products.csv, ftfp_calls_moved.csv   tests\test_ftfp_calls.cu
rem   dump_emextra    emextra_calls_cases.csv, emextra_calls_products.csv            tests\test_emextra_calls.cu
rem   dump_stopping   stopping_calls_cases.csv, stopping_calls_products.csv          tests\test_stopping_calls.cu
rem They change with Geant4 and with these programs only. A gate that has the files may leave them: the tests say which one is missing.
rem The programs take the directory without a backslash at its end, hence the dot.
call "%~dp0..\settings\build.bat" || exit /b 1
setlocal
for %%P in (bic_calls nn_collisions dump_bert dump_ftfp dump_emextra dump_stopping) do (
  call "%~dp0..\settings\run.bat" "%G4BASE%" "%~dp0..\..\out\settingsbuild\Release\%%P.exe" "%REC%" || exit /b 1
)
endlocal

rem The electromagnetic side the same way (P52, docs/RISK.md V1055 to V1072), 5 minutes. The third word is the program's switch.
rem   settings       settings_11.1.1.txt, _repaired.txt      V1055  tests\test_settings.cu, tests\test_run_notices.cu
rem   msc_steps      wentzel_steps.csv, _repaired.csv        V1056  tests\test_wentzel_steps.cu
rem   loss_tables    loss_tables_rad.csv, _repaired_rad.csv, _cut50.csv   V1057, V1072  tests\test_loss_tables.cu
rem                  hadron_losses.csv                       V1058  tests\test_run_notices.cu
rem                  lambda_between.csv                      V1061  tests\test_lepton_lambda.cu, tests\test_hadron_lambda.cu
rem   em_sampling    em_sampling_rad.csv, _scaled.csv         V1063, V1072, V982  tests\test_em_sampling.cu
rem   lepton_steps   lepton_steps.csv, _metals.csv, _kept.csv, _metals_kept.csv   V1064, V1071, V1065  tests\test_lepton_steps.cu
rem   gamma_steps    gamma_steps.csv, _metals.csv            V1064, V1071  tests\test_gamma_steps.cu
rem   hadron_steps   hadron_steps_rad.csv, hadron_steps_metals_rad.csv, _strange.csv, _strange_metals.csv   V1066, V1071, V1072, V1077  tests\test_hadron_steps.cu
rem                  hadron_steps_slow.csv, the hyperons that stop   V1075  tests\test_hadron_steps.cu
rem                  hadron_steps_cold.csv, lepton_steps_cold.csv, what has less than 1 keV   V1078  tests\test_hadron_steps.cu, test_lepton_steps.cu
rem                  lepton_steps_solids.csv, hadron_steps_solids.csv, solids of every kind, neighbours, a phantom   V1263, V1243  tests\test_lepton_steps.cu, test_hadron_steps.cu
rem                  lepton_steps_solids_many.csv, 32 daughters in one mother   V1270  tests\test_lepton_steps.cu
rem                  hadron_steps_bare.csv, nuclei without a ground state in G4ENSDFSTATE   V985  tests\test_hadron_steps.cu
rem                  hadron_steps_fine.csv, hadron_steps_fine_cold.csv, loss_tables_fine.csv, lambda_between_fine.csv, ion_tables_fine.csv, 50 points per decade   V1245  tests\test_hadron_steps.cu, test_loss_tables.cu, test_hadron_lambda.cu, test_ion_transport.cu
rem   stops          stops.csv, the step that stops a track and its step at rest   V1075  tests\step_ends.cuh
rem   neutral_steps  neutral_steps.csv, neutral_steps_metals.csv   V1076  tests\test_neutral_steps.cu
rem   neutron_repaired  neutron_repaired_tables.csv, neutron_repaired_mats.csv, neutron_separate_xs.csv   V977  tests\test_neutrons_repaired.cu
rem   dump_em        em1110_scatter.csv and seven more       V1060  tests\test_wentzel_sampling.cu (P62's program)
for %%P in ("settings settings_11.1.1.txt" "settings settings_11.1.1_repaired.txt repair" "msc_steps wentzel_steps.csv" "msc_steps wentzel_steps_repaired.csv repair" "loss_tables loss_tables_rad.csv" "loss_tables loss_tables_repaired_rad.csv repair" "loss_tables loss_tables_fine.csv fine" "loss_tables ion_tables_fine.csv ions_fine" "loss_tables lambda_between_fine.csv fine_lambda" "loss_tables loss_tables_cut50.csv cut50" "loss_tables hadron_losses.csv share" "loss_tables lambda_between.csv lambda" "em_sampling em_sampling_rad.csv" "em_sampling em_sampling_scaled.csv scaled" "lepton_steps lepton_steps.csv" "lepton_steps lepton_steps_metals.csv metals" "lepton_steps lepton_steps_kept.csv keep" "lepton_steps lepton_steps_metals_kept.csv keep_metals" "lepton_steps lepton_steps_solids_many.csv many" "gamma_steps gamma_steps.csv" "gamma_steps gamma_steps_metals.csv metals" "hadron_steps hadron_steps_rad.csv" "hadron_steps hadron_steps_metals_rad.csv metals" "hadron_steps hadron_steps_strange.csv strange" "hadron_steps hadron_steps_strange_metals.csv strange_metals" "hadron_steps hadron_steps_slow.csv slow" "hadron_steps hadron_steps_bare.csv bare" "stops stops.csv" "hadron_steps hadron_steps_cold.csv cold" "hadron_steps hadron_steps_fine.csv fine" "hadron_steps hadron_steps_fine_cold.csv fine_cold" "lepton_steps lepton_steps_cold.csv cold" "lepton_steps lepton_steps_solids.csv solids" "hadron_steps hadron_steps_solids.csv solids" "neutral_steps neutral_steps.csv" "neutral_steps neutral_steps_metals.csv metals" "neutron_repaired ." "neutron_repaired . separate" "dump_em .") do (
  call :record %%~P || exit /b 1
)
rem slow_kaons.csv, V1183, tests\test_bertini_rounds.cu: 20 minutes, because one K+ of 1 MeV costs Geant4 a second.
call :record slow_kaons slow_kaons.csv || exit /b 1

rem g4tables\*.asc, the tables Geant4 writes itself, and had_xs_peaks.csv, the peaks of its hadronic cross sections (V351, V1040): example B1.
rem tests\test_lepton_lambda.cu and tests\test_hadron_lambda.cu.
call "%~dp0..\b1mat\build.bat" || exit /b 1
setlocal
set G4FORCE_RUN_MANAGER_TYPE=Serial
if not exist "%REC%\g4tables" mkdir "%REC%\g4tables"
pushd "%REC%"
call "%~dp0..\b1mat\run.bat" "%~dp0..\b1mat\store_lambda_tables.mac" > "%REC%\g4tables\run.log" || exit /b 1
findstr /b "had_peaks," "%REC%\g4tables\run.log" > "%REC%\had_xs_peaks.csv" || exit /b 1
popd
endlocal
if /I "%~1"=="recorders" exit /b 0

rem `run.bat tables` stops here: every table dump above, none of the transport run below. The
rem tables take minutes; the proton depth-dose run below takes much longer, builds under
rem D:\g4gpu\ref\protonbuild rather than under this worktree, and is not what a package
rem developing a cross section or a model needs to regenerate.
if /I "%1"=="tables" exit /b 0

rem proton_depth.csv is an oracle file too, and it is produced by a different program: a real
rem Geant4 *transport* run rather than a table dump. It is here so that regenerating the
rem oracle after a Geant4 upgrade regenerates all of it - a stale depth-dose curve compared
rem against a freshly built port is the kind of disagreement that gets blamed on the port.
rem
rem 100,000 events so the reference itself is not the statistical limit: the pipeline runs the
rem port at 6,000 against it and the reference contributes about a sixth of the noise.
rem
rem WHAT THE REFERENCE IS, since P8c: QBBC with ONLY the processes this port lacks inactivated -
rem every `*Inelastic`, `hBrems`/`hPairProd`, the gamma-/electro-/muon-nuclear processes,
rem `ionElastic`, `NeutronGeneralProc` and the three at-rest captures. `hadElastic`,
rem `CoulombScat`, `msc`, `hIoni`, `ionIoni` and `Decay` are ACTIVE on both sides. The list is
rem in ref/proton/proton_depth.cc and the run prints `/particle/process/dump` for the proton and
rem for GenericIon, so the configuration is recorded by what ran. It was G4EmStandardPhysics and
rem nothing else until P8c, which is a reference with no elastic scattering in it - and that is
rem what made build_all.bat's plateau check fail by 1.32% once P8b wired hadElastic.
rem
rem RELATIVE, not D:\g4gpu: these two lines were the last place a worktree regenerated MAIN's
rem oracle from MAIN's source. See the note in ref/proton/build.bat and docs/RISK.md V45.
call "%~dp0..\proton\build.bat" || exit /b 1
call "%~dp0..\proton\run.bat" 100000 100 "%~dp0proton_depth.csv" 0.7 0.5 || exit /b 1

rem The same harness with an ELECTRON beam, added by P14c because nothing in this oracle had
rem ever asked Geant4 what a lepton above 100 MeV does to a depth-dose curve - which is the
rem question docs/RISK.md V64 turned out to be about. One source file, two builds, one
rem geometry: see the header of ref/proton/proton_depth.cc.
rem
rem 1 GeV in water is a SHOWER and not a track, so the phantom is not the proton's. X0 in water
rem is 360.8 mm, the shower maximum sits near 2 X0 and the tail runs for tens of radiation
rem lengths, so the depth is 4,000 mm in 20 mm slabs - 200 bins, the same count the proton run
rem uses - and the transverse half-width is 400 mm, which is 4.3 Moliere radii and holds the
rem 95% containment radius of 2 R_M with room. Both numbers are arguments and both are on the
rem CSV's header line, so a curve can never be read against the wrong phantom.
call "%~dp0..\proton\run.bat" 100000 1000 "%~dp0electron_depth.csv" 0.7 20 e- 4000 400 || exit /b 1
exit /b 0

:record
rem <program> <file> [switch]. ref\settings\run.bat clears every G4 variable, so in a scope of its own.
setlocal
call "%~dp0..\settings\run.bat" "%G4BASE%" "%~dp0..\..\out\settingsbuild\Release\%1.exe" "%REC%\%2" %3 > nul || exit /b 1
if "%2"=="." exit /b 0
if not exist "%REC%\%2" exit /b 1
exit /b 0
