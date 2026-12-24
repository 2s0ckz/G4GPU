@echo off
rem Builds the programs of ref\settings that make files for the tests, against Geant4 11.1.1, in out\settingsbuild (gitignored).
rem build.bat [target ...]: without arguments those that ref\oracle\run.bat runs. Visual Studio 16 2019 as in ref\gammagp\build.bat.
setlocal
set TARGETS=%*
if "%TARGETS%"=="" set TARGETS=bic_calls nn_collisions dump_bert dump_ftfp dump_emextra dump_stopping settings msc_steps loss_tables em_sampling lepton_steps gamma_steps hadron_steps neutron_repaired dump_em slow_kaons
call "%~dp0..\..\setupenv.bat" || exit /b 1
if not exist "%~dp0..\..\out\settingsbuild" mkdir "%~dp0..\..\out\settingsbuild"
pushd "%~dp0..\..\out\settingsbuild"
if not exist CMakeCache.txt (
  cmake -G "Visual Studio 16 2019" -A x64 -DGeant4_DIR=D:/Documents/Geant4/Windows/geant4-v11.1.1-install/lib/cmake/Geant4 "%~dp0."
  if errorlevel 1 (
    popd
    exit /b 1
  )
)
for %%T in (%TARGETS%) do (
  cmake --build . --config Release --target %%T
  if errorlevel 1 (
    popd
    exit /b 1
  )
)
popd
exit /b 0
