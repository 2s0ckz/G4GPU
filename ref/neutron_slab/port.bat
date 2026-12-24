@echo off
rem The port's side of neutron_slab.cc (docs/RISK.md V977): port.bat <engine library> <output directory>. Host code only: a library that is there will do.
setlocal
call "%~dp0..\..\setupenv.bat" || exit /b 1
if not exist "%~2" mkdir "%~2"
nvcc -std=c++17 -O2 %G4GPU_ARCH% -DG4GPU_PORT -I "%~dp0..\..\src" -I "%~dp0..\..\src\g4" -x cu -c -o "%~2\neutron_slab.obj" "%~dp0neutron_slab.cc" || exit /b 1
nvcc -std=c++17 -O2 %G4GPU_ARCH% -o "%~2\neutron_slab.exe" "%~2\neutron_slab.obj" "%~1" -Xlinker /IMPLIB:"%~2\neutron_slab.lib" || exit /b 1
echo built %~2\neutron_slab.exe
