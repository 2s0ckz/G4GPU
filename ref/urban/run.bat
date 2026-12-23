@echo off
rem Writes ref\oracle\urban_transport.csv, the e+- Urban transport mean free path of the seven sweep materials, and
rem beside it exit_angle.csv, the angles at which 14 MeV e+- leave 1.1 mm of lead (docs/RISK.md V922; 2 minutes).
rem
rem The G4*DATA set ref\b1neutron\run.bat exports, and SERIAL for the reason it gives.
setlocal
set G4FORCE_RUN_MANAGER_TYPE=Serial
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
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%~dp0..\oracle\urban_transport.csv"
set "RAW=%~dp0..\..\out\urbanbuild\raw.txt"
"%~dp0..\..\out\urbanbuild\Release\urban_transport.exe" > "%RAW%" || exit /b 1
> "%OUT%" echo row,material,particle,energy_MeV,lambda_mm
findstr /b "row," "%RAW%" >> "%OUT%"

set "RAW2=%~dp0..\..\out\urbanbuild\raw2.txt"
"%~dp0..\..\out\urbanbuild\Release\exit_angle.exe" 1000000 9220001 > "%RAW2%" || exit /b 1
for %%F in ("%OUT%") do set "OUT2=%%~dpFexit_angle.csv"
> "%OUT2%" echo row,particle,events,through,back,sum_cos,sum_cos2,sum_E,sum_E2,40 bins of the cosine from 0 to 1
findstr /b "row," "%RAW2%" >> "%OUT2%"
