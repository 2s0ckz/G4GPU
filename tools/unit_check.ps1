# Is the finished code of a unit made function by function safe to run? (docs/RISK.md V942)
#
#   tools\unit_check.ps1 -Object <x.obj> -Arch "<G4GPU_ARCH>"      prints one line and exits 1 if not
#
# TWO QUESTIONS. Is there finished code for every sm_NN that was asked for? Without it the program would hand the unit's PTX to the driver, which
# compiles for hours at the first start. And does no function have constants of its own?
#
# The second is why this file exists. Where ptxas works function by function (`-c`, or --Ofast-compile), a function brings its constants with it, the
# jump tables of its switches among them, and where a kernel's functions have more than 64 KB of them together, ptxas and nvlink 12.9 lay them on
# top of one another and read some tables at the wrong place. No message, no error code. int_atrest jumped to the start of a function
# and stopped with an illegal access; of its 2,355 jumps 15 were wrong, and one that lands on another valid place gives wrong
# physics in silence. With --disable-optimizer-constants the tables stand in the code and nothing is laid together. What is left to see is that no
# such section exists. Allowed are .nv.constant0, the kernel's parameters, .nv.constant3, the program's own __constant__, and .nv.constant4,
# addresses; the functions' own are .nv.constant2 on sm_70, sm_80, sm_86 and sm_90. Any other number is refused too: nobody has looked at it.
#
# A G4GPU_ARCH without any sm_NN asks for PTX alone. That is allowed, there is nothing here to look at, and setupenv.bat says what it means.
#
# Plain nvcc lays them together as well and does it right (every table of int_atrest was compared with the compiler's own list of targets).
param([Parameter(Mandatory)][string]$Object, [Parameter(Mandatory)][string]$Arch)
$ErrorActionPreference = "Stop"
function Refuse([string]$why) { Write-Output "unit_check: $why"; exit 1 }

$want = @([regex]::Matches($Arch, 'sm_\w+') | ForEach-Object { $_.Value } | Sort-Object -Unique)
$full = (Resolve-Path -LiteralPath $Object).Path
$dir = Join-Path ([IO.Path]::GetTempPath()) ("g4gpu_unit_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory $dir | Out-Null
try {
  Push-Location $dir
  try { & cuobjdump -xelf all $full | Out-Null } finally { Pop-Location }
  $files = @(Get-ChildItem -LiteralPath $dir -Filter *.cubin)
  foreach ($a in $want) { if (-not ($files | Where-Object { $_.Name -match "\.$a\.cubin$" })) { Refuse "no finished code for $a in $Object" } }
  foreach ($f in $files) {
    $b = [IO.File]::ReadAllBytes($f.FullName)
    if ($b.Length -lt 64 -or [BitConverter]::ToUInt32($b, 0) -ne 0x464C457F) { Refuse "$($f.Name) is no ELF file" }
    $off = [BitConverter]::ToInt64($b, 40); $size = [BitConverter]::ToUInt16($b, 58); $n = [BitConverter]::ToUInt16($b, 60); $ix = [BitConverter]::ToUInt16($b, 62)
    $names = [BitConverter]::ToInt64($b, $off + $ix * $size + 24)
    $code = 0
    for ($i = 0; $i -lt $n; ++$i) {
      $p = $names + [BitConverter]::ToUInt32($b, $off + $i * $size)
      $s = [Text.Encoding]::ASCII.GetString($b, $p, [Array]::IndexOf($b, [byte]0, [int]$p) - $p)
      if ($s.StartsWith('.text.')) { ++$code }
      if ($s -match '^\.nv\.constant' -and $s -notmatch '^\.nv\.constant[034](\.|$)') { Refuse "a function with constants of its own in $($f.Name): $s" }
    }
    if ($code -eq 0) { Refuse "no code in $($f.Name)" }
  }
  if ($files.Count -eq 0) { Write-Output "unit_check: NOT CHECKED, G4GPU_ARCH asks for no finished code"; exit 0 }
  Write-Output "unit_check: finished code for $(($files | ForEach-Object { $_.Name -replace '^.*\.(sm_\w+)\.cubin$', '$1' }) -join ', '), no function with constants of its own"
} finally { Remove-Item -LiteralPath $dir -Recurse -Force -Confirm:$false }
exit 0
