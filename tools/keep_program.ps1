# Compiles a program's sources to objects and links it, and does of the two only what is needed.
#
#   tools\keep_program.ps1 -Exe tests\x.exe -Src "tests\x.cu;src\scenes\scene_b1.cu" -Lib "out\transport_run.lib" [-Inc "dir;dir"] [-Link "-luser32"]
#
# The viewer, the builder and the tests with a scene used to be compiled whole at every run of build_extras.bat, and a program linked anew is another
# program to build_tests.ps1, so every one of these tests ran again too. Now:
#   an object is kept while nothing that nvcc read for it has changed, nor the command (tools\freshness.ps1, as for the engine's units);
#   a program is kept while its objects, its libraries and the link's command are the very files it was linked from: name, size and time of each stand in
#   out\prog\<program>.link, with the program's own. Not "older than the program": a library put back from a copy is older and different.
# Objects go to out\prog, one for a source and the include directories it is read with, so scene_b1.cu is compiled once for all that use it.
param(
  [Parameter(Mandatory = $true)][string]$Exe,
  [Parameter(Mandatory = $true)][string]$Src,
  [string]$Lib = "",
  [string]$Inc = "",
  [string]$Link = "",
  [string]$Arch = $env:G4GPU_ARCH
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root
$dir = Join-Path $Root "out\prog"
New-Item -ItemType Directory -Force $dir | Out-Null
$fresh = Join-Path $PSScriptRoot "freshness.ps1"
$name = [System.IO.Path]::GetFileNameWithoutExtension($Exe)
if (-not [System.IO.Path]::IsPathRooted($Exe)) { $Exe = Join-Path $Root $Exe }

# nvcc writes to stderr for a warning, which is no error here.
function Invoke-Nvcc([string]$line) {
  $ErrorActionPreference = "Continue"
  cmd /d /c "nvcc $line 2>&1" | ForEach-Object { Write-Host $_ }
  return $LASTEXITCODE
}

$flags = "-std=c++17 -O2 $Arch -I `"$Root\src`" -I `"$Root\src\g4`""
foreach ($i in ($Inc -split ';' | Where-Object { $_ })) { $flags += " -I `"$i`"" }
$sha = [System.Security.Cryptography.SHA256]::Create()
$tag = if ($Inc) { "_" + ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($Inc))) -replace '-', '').Substring(0, 8) } else { "" }

$objs = @()
foreach ($s in ($Src -split ';' | Where-Object { $_ })) {
  $base = Join-Path $dir ([System.IO.Path]::GetFileNameWithoutExtension($s) + $tag)
  $cmd = "$flags -c -MD -MF `"$base.d`" -o `"$base.obj`" `"$s`""
  $why = & $fresh -Target "$base.obj" -Deps "$base.d" -Recipe "$base.recipe" -RecipeNow $cmd | Select-Object -Last 1
  if ($why -ne "fresh") {
    Write-Host "  compiling $s ($why)"
    # The time a source had BEFORE the compile counts: one edited while nvcc ran must be stale afterwards.
    $begun = (Get-Date).ToUniversalTime()
    foreach ($f in "$base.recipe", "$base.obj") { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force } }
    $rc = Invoke-Nvcc $cmd
    if ($rc -ne 0 -or -not (Test-Path -LiteralPath "$base.obj")) { Write-Host "FATAL: $s did not compile."; exit 1 }
    (Get-Item -LiteralPath "$base.obj").LastWriteTimeUtc = $begun
    & $fresh -Recipe "$base.recipe" -RecipeNow $cmd -Stamp | Out-Null
  }
  $objs += "$base.obj"
}

$parts = @($objs) + @($Lib -split ';' | Where-Object { $_ })
$line = "$Arch -o `"$Exe`" " + (($parts | ForEach-Object { "`"$_`"" }) -join ' ') + " $Link -Xlinker /IMPLIB:out/$name.lib"
function Get-Stamp([string]$f) { $i = Get-Item -LiteralPath $f; return "{0} {1} {2}" -f $i.FullName, $i.Length, $i.LastWriteTimeUtc.Ticks }
$inputs = (@($line, (Get-Command nvcc).Source) + @($parts | ForEach-Object { Get-Stamp $_ })) -join "`n"
$stamp = Join-Path $dir "$name.link"
if ((Test-Path -LiteralPath $Exe) -and (Test-Path -LiteralPath $stamp)) {
  if ((Get-Content -LiteralPath $stamp -Raw).Trim() -eq "$inputs`n$(Get-Stamp $Exe)") { Write-Host "  ${name}: up to date"; exit 0 }
}
if (Test-Path -LiteralPath $Exe) {
  # Asked of the file, not of the list of processes: the same program run from another folder does not matter here.
  try { Remove-Item -LiteralPath $Exe -Force } catch { Write-Host "FATAL: $Exe is running, and a running executable cannot be relinked. Close its window."; exit 1 }
}
if (Test-Path -LiteralPath $stamp) { Remove-Item -LiteralPath $stamp -Force }
$rc = Invoke-Nvcc $line
if ($rc -ne 0 -or -not (Test-Path -LiteralPath $Exe)) { Write-Host "FATAL: $name did not link."; exit 1 }
[System.IO.File]::WriteAllText($stamp, "$inputs`n$(Get-Stamp $Exe)")
Write-Host "  ${name}: linked"
exit 0
