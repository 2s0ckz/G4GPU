# Builds the pipeline's test lists incrementally and in parallel, and runs them.
#
#   powershell -File tools\build_tests.ps1 -Root <repo> -Plain "<names>" -Gpu "<names>" -Arch "<flags>" -Mode build
#   powershell -File tools\build_tests.ps1 -Root <repo> -Plain "<names>" -Gpu "<names>" -Mode run
#
# WHY THIS EXISTS. Until 2026-10-02 build_all.bat recompiled every test on every run and ran them
# one after another: 43 minutes of nvcc and 35 of running for 92 tests, on a gate whose actual
# validation - the two 2M-event dose gates and the depth-dose comparison - takes 25 (docs/RISK.md
# V221). A test is a standalone translation unit, so whether it needs compiling is decided by
# exactly the files nvcc read the last time it compiled it, and nvcc writes that list itself with
# -MD -MF: out\deps\<test>.d. tools\freshness.ps1 reads it; a test is rebuilt when its exe is
# missing, its dependency file is missing, any file in it is missing or newer than the exe, or the
# recipe (nvcc and the flags) changed. There is no heuristic in it, and every doubt recompiles.
#
# PARALLEL, WITH ONE RULE PER KIND. The -Plain tests are host-only translation units that call
# __host__ __device__ code on the host: one core and about a gigabyte each, so -Jobs of them
# compile at once and -Jobs of them run at once. The -Gpu tests launch real kernels: each compile
# is a ptxas of 5 to 12 GB (test_emextra_transport instantiates the steppers), so they compile
# ONE at a time - beside the plain ones, which cost little - and they run one at a time, because
# there is one GPU and a test that measures anything about it must have it to itself. No test in
# either list writes a file, which is what makes running them side by side safe; the oracle CSVs
# are read-only and G4GPU_ORACLE is inherited.
#
# WHAT IT PRINTS. Each compile's own output when it finishes (nvcc's warnings are evidence the
# gate log is read for, so they are kept, in completion order), one line per test that was up to
# date, and for the run the two lines build_all.bat has always printed - "N passed, M failed" and
# "FAILED: ..." - plus the tail of every failing test's output, which the old loop threw away.
# Exit 1 on the first compile that fails (after the ones in flight finish) and when any test fails.
#
# A TEST UNCHANGED SINCE ITS LAST PASS IS NOT RUN AGAIN. Every test here is deterministic: a fixed
# seed, a fixed oracle, no clock, no file written. So its answer is a function of its binary, of
# the oracle directory it reads and, for a kernel test, of the card it runs on - and re-running it
# when none of those changed proves what the last run proved (gate ba66, 2026-11-16: the 98 tests
# ran for 25 minutes, test_bic_apply alone for 18, on a package that had not touched the
# cascade). A pass is stamped in out\deps\<test>.pass with that function's inputs: the SHA-256
# of the exe, a fingerprint of G4GPU_ORACLE (every *.csv's name, size and write time), the card
# (CUDA_VISIBLE_DEVICES and nvidia-smi's names) for a kernel test; a run whose inputs match the
# stamp is reported as "unchanged since its last pass" and counted as passed. Anything else -
# a rebuilt exe, a regenerated oracle file, a different card, no stamp - runs. G4GPU_TESTS_ALL=1
# runs every test regardless and restamps; a failure never stamps.
param(
  [Parameter(Mandatory = $true)][string]$Root,
  [string]$Plain = "",
  [string]$Gpu = "",
  [string]$Arch = "",
  [ValidateSet("build", "front", "run", "all")][string]$Mode = "all",
  [int]$Jobs = 6,
  [double]$MinFreeGB = 12
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path -LiteralPath $Root).Path
Set-Location $Root
$deps = Join-Path $Root "out\deps"
if (-not (Test-Path -LiteralPath $deps)) { New-Item -ItemType Directory -Force $deps | Out-Null }
if (-not $env:G4GPU_ORACLE) { $env:G4GPU_ORACLE = Join-Path $Root "ref\oracle" }
$fresh = Join-Path $PSScriptRoot "freshness.ps1"

function Split-Names([string]$s) { return @($s -split '\s+' | Where-Object { $_ }) }
$plainNames = Split-Names $Plain
$gpuNames = Split-Names $Gpu
if ($Jobs -lt 1) { $Jobs = 1 }

# -Mode front is a build without ptxas, for a check beside a gate (tools\host_tests.sh -nvcc): a card test is compiled with its flags of a build, for the
# same cards, but every code=sm_NN is PTX, and its files go to out\front. What it leaves untested is ptxas and the run. A plain test is built as ever.
$front = $Mode -eq "front"
if ($front) {
  $Arch = ($Arch -replace "-arch=sm_(\d+)", '-gencode arch=compute_$1,code=x') -replace "arch=compute_(\d+),code=\S+", 'arch=compute_$1,code=compute_$1'
  if ($Gpu -and $Arch -notmatch "code=compute_") { Write-Host "FATAL: -Mode front needs -Arch with the cards of a build"; exit 1 }
  New-Item -ItemType Directory -Force (Join-Path $Root "out\front") | Out-Null
}

# One entry per test: how it is compiled and how it is run.
function New-Item2([string]$name, [bool]$isGpu) {
  $exe = Join-Path $Root "tests\$name.exe"
  $src = Join-Path $Root "tests\$name.cu"
  $d = Join-Path $deps "$name.d"
  $deps2 = $deps
  $lib = "out/$name.lib"
  if ($front -and $isGpu) { $deps2 = Join-Path $Root "out\front"; $exe = Join-Path $deps2 "$name.exe"; $d = Join-Path $deps2 "$name.d"; $lib = "out/front/$name.lib" }
  # A plain test gets PTX and no machine code (RISK V946). Its kernels are probes that show the code compiles for the device; the
  # test calls the same functions on the host. nvcc's default turned them into sm_52 code, which no card this project supports can
  # run - up to 12 GB and 10 minutes of ptxas for one test. The two that do launch a kernel get it from the driver, as before.
  # compute_70 is the oldest card the project supports; below compute_60 there is no atomicAdd(double*), which the steppers' books use.
  $flags = "-std=c++17 -O2"
  # A test that instantiates a whole hadronic reaction is compiled as the engine's units of the same reactions are, function by function (tools\unit_form.bat,
  # form mid; docs/RISK.md V942): taken as one closed program test_blir_flat had 3,300 CPU seconds of ptxas and 16 GB behind it and was not at its end, where
  # the engine's unit of the same code was made in 306 s. A fixed list, and never the first switch without the second: that gives wrong jump tables without a word.
  $byFunction = $isGpu -and -not $front -and $name -in @("test_blir_flat", "test_bic_flat", "test_tail_flat")
  if ($byFunction) { $flags = "$flags -Xptxas --Ofast-compile=mid -Xptxas --disable-optimizer-constants" }
  if ($isGpu) { $flags = "$flags $Arch" } else { $flags = "$flags -gencode arch=compute_70,code=compute_70" }
  $cmd = "$flags -I `"$Root\src`" -MD -MF `"$d`" -o `"$exe`" `"$src`""
  if ($isGpu) { $cmd = "$cmd -Xlinker /IMPLIB:$lib" }
  return [pscustomobject]@{ Name = $name; Gpu = $isGpu; ByFunction = $byFunction; Exe = $exe; Src = $src; Deps = $d
    Recipe = (Join-Path $deps2 "$name.recipe"); RecipeNow = $cmd; Args = $cmd
    Out = (Join-Path $deps2 "$name.out.log"); Err = (Join-Path $deps2 "$name.err.log")
    RunOut = (Join-Path $deps2 "$name.run.log"); RunErr = (Join-Path $deps2 "$name.runerr.log")
    Pass = (Join-Path $deps2 "$name.pass")
    Proc = $null; Started = $null }
}
$items = @()
foreach ($n in $plainNames) { $items += New-Item2 $n $false }
foreach ($n in $gpuNames) { $items += New-Item2 $n $true }
if ($items.Count -eq 0) { Write-Host "build_tests.ps1: no tests named"; exit 1 }

function Show-File([string]$path, [int]$tail = 0) {
  if (-not (Test-Path -LiteralPath $path)) { return }
  $lines = @(Get-Content -LiteralPath $path)
  if ($tail -gt 0 -and $lines.Count -gt $tail) { $lines = $lines[($lines.Count - $tail)..($lines.Count - 1)] }
  foreach ($l in $lines) { if ($l -ne "") { Write-Host $l } }
}

# A scheduler: launches from $queue while slots are free - a GPU item only when no other GPU item
# is in flight - and calls $onDone for each finished process. Returns the number of failures;
# stops launching after the first failure when $failFast.
# EVERY LAUNCH GOES THROUGH .NET's Process.Start, NOT Start-Process -PassThru. The difference is
# who holds the process handle: Process.Start owns it from creation, so ExitCode is always the
# child's; Start-Process creates the process and opens a handle to it afterwards, and a child
# that has already exited by then - test_core runs in under a second - reads back ExitCode
# $null, which gate ba62t (2026-11-06) logged as "test_core FAILED (exit )" under a test that had
# printed ALL PASS, the first time in some four hundred test runs and enough to stop build_all
# before the dose gates. Reading .Handle right after Start-Process narrows that window to the
# scheduler's whim; this closes it. The redirections are cmd's, so no stream is pumped here; the
# exit code is the child's, which cmd /c returns for a single command.
function Start-Proc([string]$File, [string]$ArgLine, [string]$Out, [string]$Err, [string]$Cwd) {
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $env:ComSpec
  $psi.Arguments = '/d /c ""' + $File + '" ' + $ArgLine + ' > "' + $Out + '" 2> "' + $Err + '""'
  $psi.WorkingDirectory = $Cwd
  $psi.UseShellExecute = $false
  $psi.CreateNoWindow = $true
  return [System.Diagnostics.Process]::Start($psi)
}


function Get-FreeGB { return (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB }

function Invoke-Scheduled($queue, [scriptblock]$launch, [scriptblock]$onDone, [bool]$failFast) {
  $pending = [System.Collections.ArrayList]@($queue)
  $running = [System.Collections.ArrayList]@()
  $failures = 0
  while ($pending.Count -gt 0 -or $running.Count -gt 0) {
    $gpuBusy = @($running | Where-Object { $_.Gpu }).Count -gt 0
    if (-not ($failFast -and $failures -gt 0)) {
      $i = 0
      while ($i -lt $pending.Count -and $running.Count -lt $Jobs) {
        $it = $pending[$i]
        if ($it.Gpu -and $gpuBusy) { $i++; continue }
        # Beside another compile a new one starts only with $MinFreeGB of memory free (RISK V946): its own need shows minutes later.
        if ($MinFreeGB -gt 0 -and $running.Count -gt 0 -and (Get-FreeGB) -lt $MinFreeGB) { break }
        $pending.RemoveAt($i)
        $it.Started = Get-Date
        $it.Proc = & $launch $it
        # Start-Proc's Process object holds its handle from creation (see the function); the read
        # stays as a no-op guard for any launch that still goes through Start-Process -PassThru.
        $null = $it.Proc.Handle
        [void]$running.Add($it)
        if ($it.Gpu) { $gpuBusy = $true }
      }
    } elseif ($running.Count -eq 0) { break }
    Start-Sleep -Milliseconds 300
    $done = @($running | Where-Object { $_.Proc.HasExited })
    foreach ($it in $done) {
      $running.Remove($it)
      $it.Proc.WaitForExit()
      if (-not (& $onDone $it $it.Proc.ExitCode)) { $failures++ }
    }
  }
  return $failures
}

$swAll = [System.Diagnostics.Stopwatch]::StartNew()
if ($Mode -eq "build" -or $front -or $Mode -eq "all") {
  $toBuild = @()
  foreach ($it in $items) {
    $why = (& $fresh -Target $it.Exe -Deps $it.Deps -Recipe $it.Recipe -RecipeNow $it.RecipeNow | Select-Object -Last 1)
    if ($why -eq "fresh") { Write-Host ("  {0}: up to date" -f $it.Name) } else { $it | Add-Member -NotePropertyName Why -NotePropertyValue $why -Force; $toBuild += $it }
  }
  Write-Host ("compiling {0} of {1} tests ({2} up to date), {3} host-only at a time, kernel tests one at a time" -f $toBuild.Count, $items.Count, ($items.Count - $toBuild.Count), $Jobs)
  $launch = {
    param($it)
    foreach ($f in @($it.Out, $it.Err)) { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force } }
    if (Test-Path -LiteralPath $it.Exe) { Remove-Item -LiteralPath $it.Exe -Force }
    return Start-Proc "nvcc" $it.Args $it.Out $it.Err $Root
  }
  $onDone = {
    param($it, $code)
    $secs = [int]((Get-Date) - $it.Started).TotalSeconds
    Write-Host ("--- {0} ({1}; {2} s, exit {3})" -f $it.Name, $it.Why, $secs, $code)
    Show-File $it.Out
    Show-File $it.Err
    if ($code -eq 0 -and $it.ByFunction -and (Test-Path -LiteralPath $it.Exe)) {
      # The same question as after a unit of the engine: does a function carry constants of its own?
      & (Get-Process -Id $PID).Path -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "unit_check.ps1") -Object $it.Exe -Arch $Arch | Write-Host
      if ($LASTEXITCODE -ne 0) { $code = 1; Remove-Item -LiteralPath $it.Exe -Force }
    }
    if ($code -eq 0 -and (Test-Path -LiteralPath $it.Exe)) {
      & $fresh -Recipe $it.Recipe -RecipeNow $it.RecipeNow -Stamp | Out-Null
      return $true
    }
    Write-Host ("FATAL: {0} did not compile." -f $it.Name)
    return $false
  }
  $failed = Invoke-Scheduled $toBuild $launch $onDone $true
  Write-Host ("tests built in {0} s" -f [int]$swAll.Elapsed.TotalSeconds)
  if ($failed -gt 0) { exit 1 }
}

if ($Mode -eq "run" -or $Mode -eq "all") {
  $swRun = [System.Diagnostics.Stopwatch]::StartNew()
  foreach ($it in $items) {
    if (-not (Test-Path -LiteralPath $it.Exe)) { Write-Host ("FATAL: tests\{0}.exe does not exist - was it built?" -f $it.Name); exit 1 }
  }
  # The inputs a pass depends on besides the exe: the oracle directory as it is now, and the card.
  $oracleDir = $env:G4GPU_ORACLE
  $oracleFp = ""
  if (Test-Path -LiteralPath $oracleDir) {
    $oracleFp = ((Get-ChildItem -LiteralPath $oracleDir -Filter *.csv | Sort-Object Name | ForEach-Object { "{0}:{1}:{2}" -f $_.Name, $_.Length, $_.LastWriteTimeUtc.Ticks }) -join ";")
  }
  $cardFp = ""
  try { $cardFp = ((& nvidia-smi --query-gpu=name,uuid --format=csv,noheader 2>$null) -join ";") } catch { $cardFp = "" }
  $cardFp = "CUDA_VISIBLE_DEVICES=" + $env:CUDA_VISIBLE_DEVICES + "|" + $cardFp
  $sha = [System.Security.Cryptography.SHA256]::Create()
  function Get-StringHash([string]$s) {
    return ([System.BitConverter]::ToString($sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($s)))).Replace("-", "")
  }
  function Get-PassKey($it) {
    $exeHash = (Get-FileHash -LiteralPath $it.Exe -Algorithm SHA256).Hash
    $inputs = "exe=" + $exeHash + "|oracle=" + $oracleDir + "|" + (Get-StringHash $oracleFp)
    if ($it.Gpu) { $inputs += "|card=" + (Get-StringHash $cardFp) }
    return $inputs
  }
  $runAll = ($env:G4GPU_TESTS_ALL -eq "1")
  $toRun = @(); $unchanged = @()
  foreach ($it in $items) {
    $it | Add-Member -NotePropertyName Key -NotePropertyValue (Get-PassKey $it) -Force
    $stamped = ""
    if (Test-Path -LiteralPath $it.Pass) { $stamped = (Get-Content -LiteralPath $it.Pass -Raw).Trim() }
    if (-not $runAll -and $stamped -eq $it.Key) {
      $unchanged += $it.Name
      Write-Host ("  {0}: unchanged since its last pass ({1})" -f $it.Name, (Get-Item -LiteralPath $it.Pass).LastWriteTime.ToString("yyyy-MM-dd HH:mm"))
    } else { $toRun += $it }
  }
  Write-Host ("running {0} of {1} tests ({2} unchanged since their last pass{3})" -f $toRun.Count, $items.Count, $unchanged.Count, $(if ($runAll) { "; G4GPU_TESTS_ALL=1" } else { "" }))
  $passed = @(); $failedNames = @()
  $launch = {
    param($it)
    foreach ($f in @($it.RunOut, $it.RunErr)) { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force } }
    return Start-Proc $it.Exe "" $it.RunOut $it.RunErr $Root
  }
  $onDone = {
    param($it, $code)
    if ($code -eq 0) {
      $script:passed += $it.Name
      Set-Content -LiteralPath $it.Pass -Value $it.Key -Encoding ASCII
      return $true
    }
    $script:failedNames += $it.Name
    Write-Host ("--- {0} FAILED (exit {1}); the last lines of its output:" -f $it.Name, $code)
    Show-File $it.RunOut 40
    Show-File $it.RunErr 20
    return $false
  }
  [void](Invoke-Scheduled $toRun $launch $onDone $false)
  Write-Host ("{0} passed, {1} failed" -f ($passed.Count + $unchanged.Count), $failedNames.Count)
  Write-Host ("  {0} ran and passed, {1} unchanged since their last pass" -f $passed.Count, $unchanged.Count)
  Write-Host ("tests ran in {0} s" -f [int]$swRun.Elapsed.TotalSeconds)
  if ($failedNames.Count -gt 0) { Write-Host ("FAILED: " + ($failedNames -join " ")); exit 1 }
}
exit 0
