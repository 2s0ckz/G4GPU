@echo off
rem Builds g4builder: the model-building GUI.
rem
rem Links the prebuilt engine archive rather than compiling the engine's seventeen translation
rem units itself - minutes of nvcc for files that have not changed. build_engine.bat decides by
rem timestamp whether they need rebuilding (tools/freshness.ps1).
rem
rem The viewer's translation unit is *not* linked here: the builder has its own render path
rem and its own panels, and pulling in vis_manager.obj would give it a second window
rem implementation it never opens.
call "%~dp0setupenv.bat" || exit /b 1
call "%~dp0build_engine.bat" || exit /b 1

rem What has not changed is neither compiled nor linked again; a builder that is open is refused there, and only if it has to be linked.
pushd "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\keep_program.ps1" -Exe g4builder.exe -Src "src\host\g4builder.cu;src\builder\write_project.cc" ^
  -Lib "%G4GPU_ENGINE_OBJ%" -Link "-lopengl32 -luser32 -lgdi32 -lcomdlg32"
if errorlevel 1 (
  popd
  exit /b 1
)
popd
echo built g4builder.exe
