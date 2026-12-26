@echo off
rem heavy_room.bat <unit>: sets G4GPU_HEAVY_FREE, the GB of free memory, and G4GPU_HEAVY_ROOM=0 when transport_run_int_binary_heavy cannot be compiled here for want of memory, otherwise 1 (docs/RISK.md V1031).
rem Its ptxas needs 6.7 GB for one kind of card, more than any other unit with nuclear reactions. In less it works from the disk and may take hours, for
rem a unit that only makes hadron beams on heavy targets faster. So under 8 GB of FREE memory it is left out, by name, and the program says so in every run that would use it.
rem This is the one unit chosen by memory, against the rule in unit_form.bat. It can be, because without it the same reactions run on the thread path with the same random numbers.
rem   G4GPU_HEAVY_UNIT=1   compile it whatever the memory is (build_all.bat, the gate, asks so)
rem   G4GPU_HEAVY_UNIT=0   leave it out where it is not built yet
set G4GPU_HEAVY_ROOM=1
set G4GPU_HEAVY_FREE=
if /i not "%~1"=="transport_run_int_binary_heavy" exit /b 0
for /f %%F in ('powershell -NoProfile -Command "[int][math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB)"') do set G4GPU_HEAVY_FREE=%%F
rem To try the build with less memory than there is.
if not "%G4GPU_TEST_FREE_GB%"=="" set G4GPU_HEAVY_FREE=%G4GPU_TEST_FREE_GB%
if "%G4GPU_HEAVY_UNIT%"=="1" exit /b 0
if "%G4GPU_HEAVY_UNIT%"=="0" (set G4GPU_HEAVY_ROOM=0& exit /b 0)
if "%G4GPU_HEAVY_FREE%"=="" exit /b 0
if %G4GPU_HEAVY_FREE% LSS 8 set G4GPU_HEAVY_ROOM=0
exit /b 0
