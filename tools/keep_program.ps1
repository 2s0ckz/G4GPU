# Compiles a program's sources to objects and links it, and does of the two only what is needed.
#
#   tools\keep_program.ps1 -Exe tests\x.exe -Src "tests\x.cu;src\scenes\scene_b1.cu" -Lib "out\transport_run.lib" [-Inc "dir;dir"] [-Link "-luser32"]
#
# The viewer, the builder and the tests with a scene used to be compiled whole at every run of build_extras.bat, and a program linked anew is another
# program to build_tests.ps1, so every one of these tests ran again too. Now:
#   an object is kept while the command, the compilers, setupenv.bat and every file that nvcc read for it (its own list, -MD) are the same;
#   a program is kept while its objects, its libraries and the link's command are the very files it was linked from.
# The same means name, size and time of each file, not "older than the product": a header or a library put back from a copy is older and different.
# The stamps stand beside the products, out\prog\<object>.made and <program>.link. A file that changed while it was compiled leaves no stamp.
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
$name = [System.IO.Path]::GetFileNameWithoutExtension($Exe)
if (-not [System.IO.Path]::IsPathRooted($Exe)) { $Exe = Join-Path $Root $Exe }

function Get-Stamp([string]$f) { $i = Get-Item -LiteralPath $f; return "{0} {1} {2}" -f $i.FullName, $i.Length, $i.LastWriteTimeUtc.Ticks }
$sha = [System.Security.Cryptography.SHA256]::Create()
function Get-Hash([string]$s) { return ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($s))) -replace '-', '') }
$tools = "nvcc=" + (Get-Command nvcc).Source + " cl=" + (Get-Command cl).Source + " " + (Get-Stamp (Join-Path $Root "setupenv.bat"))
# The files of a dependency list in make's syntax: spaces in a path are "\ ", a line goes on after "\".
function Get-Read([string]$d) {
  $t = (Get-Content -LiteralPath $d -Raw) -replace "\\\r?\n", " "
  $cut = $t.IndexOf(": ")
  if ($cut -lt 0) { throw "$d is no dependency list" }
  return ($t.Substring($cut + 2) -replace '\\ ', [string][char]1) -split '\s+' | Where-Object { $_ } | ForEach-Object { ($_ -replace [char]1, ' ') -replace '/', '\' } | Sort-Object -Unique
}
# What the object was made from, or a text that no stamp has when something is missing.
function Get-Made([string]$cmd, [string]$d) {
  try { return (Get-Hash ((@($cmd, $tools) + @(Get-Read $d | ForEach-Object { Get-Stamp $_ })) -join "`n")) } catch { return "nothing: $($_.Exception.Message)" }
}

# nvcc writes to stderr for a warning, which is no error here.
function Invoke-Nvcc([string]$line) {
  $ErrorActionPreference = "Continue"
  cmd /d /c "nvcc $line 2>&1" | ForEach-Object { Write-Host $_ }
  return $LASTEXITCODE
}

$flags = "-std=c++17 -O2 $Arch -I `"$Root\src`" -I `"$Root\src\g4`""
foreach ($i in ($Inc -split ';' | Where-Object { $_ })) { $flags += " -I `"$i`"" }
$tag = if ($Inc) { "_" + (Get-Hash $Inc).Substring(0, 8) } else { "" }

$objs = @()
foreach ($s in ($Src -split ';' | Where-Object { $_ })) {
  $base = Join-Path $dir ([System.IO.Path]::GetFileNameWithoutExtension($s) + $tag)
  $cmd = "$flags -c -MD -MF `"$base.d`" -o `"$base.obj`" `"$s`""
  if (-not ((Test-Path -LiteralPath "$base.made") -and (Test-Path -LiteralPath "$base.obj") -and
            (Get-Content -LiteralPath "$base.made" -Raw).Trim() -eq ((Get-Made $cmd "$base.d") + " " + (Get-Stamp "$base.obj")))) {
    Write-Host "  compiling $s"
    foreach ($f in "$base.made", "$base.d", "$base.obj") { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force } }
    $begun = (Get-Date).ToUniversalTime()
    $rc = Invoke-Nvcc $cmd
    if ($rc -ne 0 -or -not (Test-Path -LiteralPath "$base.obj")) { Write-Host "FATAL: $s did not compile."; exit 1 }
    $late = @(Get-Read "$base.d" | Where-Object { (Get-Item -LiteralPath $_).LastWriteTimeUtc -gt $begun })
    if ($late.Count -eq 0) { [System.IO.File]::WriteAllText("$base.made", (Get-Made $cmd "$base.d") + " " + (Get-Stamp "$base.obj")) }
    else { Write-Host "  $($late[0]) changed while it was compiled: no stamp" }
  }
  $objs += "$base.obj"
}

$parts = @($objs) + @($Lib -split ';' | Where-Object { $_ })
$line = "$Arch -o `"$Exe`" " + (($parts | ForEach-Object { "`"$_`"" }) -join ' ') + " $Link -Xlinker /IMPLIB:out/$name.lib"
$inputs = (@($line, $tools) + @($parts | ForEach-Object { Get-Stamp $_ })) -join "`n"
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
