@echo off
rem Builds g4view: the interactive viewer.
rem
rem Links two prebuilt objects: the transport engine and the viewer itself. vis_manager.cu is
rem compiled once by build_vis.bat and linked into whatever needs it - g4view, example B1, a
rem generated project - for the same reason Geant4 ships libG4vis rather than a header: it
rem pulls in Win32, WGL, GDI and the CUDA renderer, and every program that included it would
rem pay to compile all of that again.
call "%~dp0setupenv.bat" || exit /b 1
call "%~dp0build_engine.bat" || exit /b 1
call "%~dp0build_vis.bat" || exit /b 1

rem What has not changed is neither compiled nor linked again; a viewer that is open is refused there, and only if it has to be linked.
pushd "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\keep_program.ps1" -Exe g4view.exe ^
  -Src "src\host\g4view.cu;src\scenes\scene_b1.cu;src\scenes\scene_b1mesh.cu" -Lib "%G4GPU_ENGINE_OBJ%;%G4GPU_VIS_OBJ%" ^
  -Link "-lopengl32 -luser32 -lgdi32"
if errorlevel 1 (
  popd
  exit /b 1
)
popd
echo built g4view.exe
