@echo off
rem run.bat <Geant4 install> <settings.exe> <output> [repair]: the environment is the install's own, data sets and all.
rem A data variable of the machine wins over GEANT4_DATA_DIR and may belong to another version, so they are cleared.
for /f "delims==" %%v in ('set G4 2^>nul') do set "%%v="
set PATH=%~1\bin;%PATH%
set GEANT4_DATA_DIR=%~1\share\Geant4\data
"%~2" "%~3" %~4
