# check_test_lists.ps1 [-Root dir]: every tests\*.cu is built by build_all.bat or build_extras.bat, or stands below with the reason why not.
#
# A test that no list names is never compiled again, and nothing says so: six tests of the seats and test_rare_shower were in none. What counts is what
# the two files DO: a `set TESTS...=` line, or a compile line with the file's own name. A comment does not count.
param([string]$Root = (Split-Path $PSScriptRoot -Parent))

$notBuilt = @{
  'tool_reaction_tape' = 'no test: one side of ref/reaction, run by hand; tools\compare_reaction.pl joins the two (V1080)'
  # THE HOLE: until the seats are the default no gate shows that their ledger can fail. Then it goes into build_extras.bat. Before that, by hand on every
  # build whose engine changed, and before any change of the default.
  'test_seat_ledger' = 'needs the units seats and gamma compiled a second time with -DG4GPU_SEATS_SABOTAGE; run by hand, NO GATE SHOWS THAT THE LEDGER CAN FAIL'
}

$bad = 0
function Bad([string]$what) { Write-Output "FATAL: $what"; $script:bad++ }

$lists = @{}  # test -> where it is named
foreach ($bat in 'build_all.bat', 'build_extras.bat') {
  foreach ($line in [IO.File]::ReadAllLines((Join-Path $Root $bat))) {
    if ($line -match '^\s*(@?rem\b|::|echo\b)') { continue }
    $names = @()
    $where = "a line of its own in $bat"
    if ($line -match '^\s*set (TESTS\w*)=(.*)$') {
      $where = "$($Matches[1]) of $bat"
      $names = $Matches[2] -split '\s+' | Where-Object { $_ -and $_ -notmatch '%' }
    } else {
      $names = [regex]::Matches($line, '\btests\\(\w+)\.cu\b') | ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique
    }
    foreach ($n in $names) {
      if (-not $lists.ContainsKey($n)) { $lists[$n] = @() }
      if ($lists[$n] -notcontains $where) { $lists[$n] += $where }
      elseif ($where -like 'TESTS*') { Bad "$n stands twice in $where" }
    }
  }
}

$files = @(Get-ChildItem (Join-Path $Root 'tests') -Filter *.cu -File | ForEach-Object BaseName)
foreach ($f in $files) {
  if ($lists.ContainsKey($f) -and $notBuilt.ContainsKey($f)) { Bad "tests\$f.cu is in $($lists[$f] -join ', ') and among the exceptions of tools\check_test_lists.ps1" }
  if (-not $lists.ContainsKey($f) -and -not $notBuilt.ContainsKey($f)) {
    Bad "tests\$f.cu is in no list of build_all.bat or build_extras.bat, so nothing builds it. Put it into one, or into the exceptions of tools\check_test_lists.ps1 with the reason."
  }
}
foreach ($n in @($lists.Keys) + @($notBuilt.Keys) | Sort-Object -Unique) {
  if ($files -notcontains $n) { Bad "there is no tests\$n.cu, but a list names it" }
}
if ($files.Count -lt 100) { Bad "only $($files.Count) files in $Root\tests: is that the right folder?" }
if ($bad) { exit 1 }
Write-Output "test lists: $($files.Count) files in tests, $($files.Count - $notBuilt.Count) in the build, $($notBuilt.Count) not, with the reason"
foreach ($n in $notBuilt.Keys | Sort-Object) { Write-Output "  not built: ${n}: $($notBuilt[$n])" }
exit 0
