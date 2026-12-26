@echo off
rem unit_form.bat <unit>: sets G4GPU_FORM, the way this unit is compiled, G4GPU_FORM_FLAGS, what nvcc is told for it, and G4GPU_RECIPE, what
rem tools\freshness.ps1 compares and stamps (docs/RISK.md V942).
rem
rem   whole   plain nvcc, which hands ptxas the unit as one closed program
rem   mid     the same with `ptxas --Ofast-compile=mid`, which leaves the costly work across functions out; cicc's work stays as it is. NEVER WITHOUT
rem           --disable-optimizer-constants: alone it gives jump tables that point to the wrong place (tools\unit_check.ps1)
rem   midc    mid WITH the optimizer's constants, which are worth a tenth of the Binary cascade's time on the card. Only for transport_run_int_binary, whose
rem           constants are 35 KB of the bank's 64, and only for sm_70 alone: tools\unit_check.ps1 reads every jump table of it and refuses the unit if one is
rem           wrong or cannot be read, and it knows the instructions of sm_70 only. With any other architecture in G4GPU_ARCH the unit is `mid`.
rem   parts   nvcc's own steps with `ptxas -c` and nvlink (tools\unit_in_parts.ps1); only by hand
rem
rem A FIXED LIST BY UNIT, so that two builds of one source are the same program: never a choice by time, by memory or by what went wrong. On it stand
rem the units that carry the hadronic models, but for transport_run_int_binary_heavy: ptxas does it `whole` in 14.5 minutes and 6.7 GB for sm_70 alone,
rem and all its times, digits and doses in docs/RISK.md V1025 are of that form. How long it takes for other cards was not measured.
rem G4GPU_UNIT_FORM=whole^|mid^|midc^|parts chooses for all of them by hand. build_engine.bat (is it fresh?),
rem build_engine_unit.bat (compile, stamp) and build_hook_engine.bat all ask here.
set G4GPU_FORM=whole
for %%M in (atrest bertini binary binary_flat ftfp leptonuclear lightion lightion_flat photonuclear) do if /i "%~1"=="transport_run_int_%%M" set G4GPU_FORM=mid
set G4GPU_FORM_UNIT=%~1
if /i "%G4GPU_FORM_UNIT:~0,9%"=="hook_int_" set G4GPU_FORM=mid
set G4GPU_FORM_UNIT=
set G4GPU_FORM_OTHER=%G4GPU_ARCH:sm_70=%
if /i "%~1"=="transport_run_int_binary" if "%G4GPU_FORM_OTHER%"=="%G4GPU_FORM_OTHER:sm_=%" set G4GPU_FORM=midc
set G4GPU_FORM_OTHER=
if not "%G4GPU_FORM%"=="whole" if not "%G4GPU_UNIT_FORM%"=="" set G4GPU_FORM=%G4GPU_UNIT_FORM%
set G4GPU_FORM_FLAGS=
if "%G4GPU_FORM%"=="mid" set G4GPU_FORM_FLAGS=-Xptxas --Ofast-compile=mid -Xptxas --disable-optimizer-constants
if "%G4GPU_FORM%"=="midc" set G4GPU_FORM_FLAGS=-Xptxas --Ofast-compile=mid
set G4GPU_FORM_CHECK=
if "%G4GPU_FORM%"=="midc" set G4GPU_FORM_CHECK=-Constants
set G4GPU_RECIPE=%G4GPU_ARCH% form=%G4GPU_FORM%
exit /b 0
