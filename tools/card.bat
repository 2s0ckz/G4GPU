@echo off
rem card.bat take "<who>"  waits for the card's lock, out\gpu.lock, and takes it; sets G4GPU_CARD_MINE
rem card.bat give          gives it back, if it is still ours
rem
rem The lock is one file that every beam and every GPU test takes (docs/RISK.md V263). It is written under another name first and
rem then renamed: ren refuses where the name exists, so of two that wait only one gets it. "if exist, else echo > file" let two in.
rem Between two looks it waits 5 s, so a chain of short runs of others can keep a gate waiting for some of them, not for ever.
if /i "%~1"=="give" goto :give
if not exist "%~dp0..\out" mkdir "%~dp0..\out"
rem %RANDOM% is no name of one's own: two started in the same second get the same. mkdir gives a number to one only, and it is kept until give.
:number
set "CARD_NO=%RANDOM%"
mkdir "%~dp0..\out\gpu.wait.%CARD_NO%" 2>nul || goto :number
set "G4GPU_CARD_MINE=%~2 %CARD_NO% %DATE% %TIME%"
> "%~dp0..\out\gpu.wait.%CARD_NO%.txt" echo %G4GPU_CARD_MINE%
if exist "%~dp0..\out\gpu.lock" echo waiting for the card
:look
ren "%~dp0..\out\gpu.wait.%CARD_NO%.txt" gpu.lock 2>nul
if not errorlevel 1 exit /b 0
ping -n 6 127.0.0.1 >nul
goto :look

:give
set "CARD_NOW="
if exist "%~dp0..\out\gpu.lock" set /p CARD_NOW=<"%~dp0..\out\gpu.lock"
if "%CARD_NOW%"=="%G4GPU_CARD_MINE%" (del /q "%~dp0..\out\gpu.lock") else echo the card's lock is not ours any more: "%CARD_NOW%"
set "G4GPU_CARD_MINE="
rmdir "%~dp0..\out\gpu.wait.%CARD_NO%" 2>nul
exit /b 0
