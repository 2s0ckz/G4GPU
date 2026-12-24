# nvcc's own steps for one unit, with ptxas told to work function by function (docs/RISK.md V942).
#
#   tools\unit_in_parts.ps1 -DryRun <what `nvcc --dryrun ...` printed> -Out <steps.bat>
#       writes the steps as a batch file; prints one line and exits 1 if the text is not what this script knows
#
# nvcc hands ptxas a unit as ONE CLOSED PROGRAM, and ptxas then works across all its functions. For the interaction units that costs more
# than linearly: int_atrest had 8,780 CPU seconds and 21 GB in gate ba80 and was not at its end. No function of it is slow: with `ptxas -c`
# the same PTX takes 153 s and 1.2 GB. So
#       ptxas -arch=A x.ptx -o x.A.cubin
# becomes
#       ptxas -c --disable-optimizer-constants -arch=A x.ptx -o x.A.rel.cubin  and  nvlink --arch=A x.A.rel.cubin -o x.A.cubin
# once for every architecture of G4GPU_ARCH. The PTX, the host object, the names and every later link command are what nvcc makes: this is not
# `-rdc=true`, which changes the PTX and would have every program that links the library link its device code a second time.
#
# --disable-optimizer-constants IS NOT A MATTER OF SPEED: without it some jump tables of a large unit are wrong. tools\unit_check.ps1 says why, and
# build_engine_unit.bat asks it about every unit made here.
#
# STRICT ON PURPOSE: a step this script does not know, or a cubin that no ptxas step makes, is a refusal and the unit fails with that line.
param([Parameter(Mandatory)][string]$DryRun, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = "Stop"
function Refuse([string]$why) { Write-Output "unit_in_parts: $why"; exit 1 }

$known = '^(cl\.exe|cudafe\+\+|fatbinary) '
$steps = New-Object System.Collections.Generic.List[string]
$made = @{}; $obj = $null
foreach ($line in Get-Content -LiteralPath $DryRun) {
  if (-not $line.StartsWith('#$ ')) { continue }
  $s = $line.Substring(3).TrimEnd()
  if ($s -match '^-- Filter Dependencies' -or $s -match '^erase ') { continue }
  if ($s -match '^([A-Z_]+)=\s*(.*)$') {
    if ($Matches[1] -in 'PATH', 'CICC_PATH', 'NVVMIR_LIBRARY_DIR', 'TOP') { $steps.Add("set $($Matches[1])=$($Matches[2])") }
    continue
  }
  if ($s -match '^""%CICC_PATH%\\cicc" (.*)"$') { $steps.Add('"%CICC_PATH%\cicc" ' + $Matches[1] + ' || exit /b 1'); continue }
  if ($s -match '^ptxas (.*?)\s+"([^"]+\.ptx)"\s+-o "([^"]+)\.cubin"$') {
    $opt = $Matches[1]; $ptx = $Matches[2]; $bin = $Matches[3]
    if ($opt -notmatch '-arch=(sm_\w+)') { Refuse "a ptxas step without -arch=sm_NN: $s" }
    $a = $Matches[1]
    $steps.Add("ptxas -c --disable-optimizer-constants $opt `"$ptx`" -o `"$bin.rel.cubin`" || exit /b 1")
    $steps.Add("nvlink -v -m64 --arch=$a `"$bin.rel.cubin`" -o `"$bin.cubin`" || exit /b 1")
    $made["$bin.cubin"] = $false
    continue
  }
  if ($s -match $known) {
    foreach ($m in [regex]::Matches($s, 'kind=elf,[^"]*?file=([^"]+)')) {
      if (-not $made.ContainsKey($m.Groups[1].Value)) { Refuse "no step makes $($m.Groups[1].Value)" }
      $made[$m.Groups[1].Value] = $true
    }
    if ($s -match '^cl\.exe .*-Fo"([^"]+\.obj)".* -c ') { $obj = $Matches[1] }
    $steps.Add("$s || exit /b 1")
    continue
  }
  Refuse "a step it does not know: $($s.Substring(0, [math]::Min(120, $s.Length)))"
}
if ($made.Count -eq 0) { Refuse "no ptxas step" }
if ($made.ContainsValue($false)) { Refuse "a cubin goes into no fatbinary" }
if (-not $obj) { Refuse "no host object" }
Set-Content -LiteralPath $Out -Encoding Default -Value (@('@echo off', 'setlocal') + $steps)
exit 0
