# A twelve-beam sweep of example B1: this port against Geant4 11.1.1, four species at three
# energies each, dose in the Shape2 bone trapezoid and the time each side took.
#
#   tools\b1_sweep.ps1 [-Only "gamma_6,proton_210"] [-Scale 1.0] [-SkipQBBC] [-Out out\b1_sweep]
#
# Three runs per beam, as tools\compare_b1_beams.ps1 does, and for the same reason:
#
#   port          this port's examples\B1\exampleB1.exe
#   G4 EM-only    the real Geant4 with ONLY what the port still lacks inactivated: since P19
#                 that is the hadron radiative processes hBrems/hPairProd (left at P by P1) and
#                 ionElastic for the recoil nuclei - the list below says what came off and when.
#                 Elastic, capture, decay, single Coulomb scattering, every inelastic process
#                 and the photo-, electro- and muo-nuclear ones stay active on both sides. The
#                 name is older than the list. This is the LIKE-FOR-LIKE
#                 column; agreement here is the claim
#   G4 QBBC       the real Geant4 as QBBC ships; its distance from EM-only is what the missing
#                 physics is worth for that beam, measured rather than argued
#
# WHAT IS INACTIVATED, per species, is read off ref\oracle\species_processes.csv - the dump of
# the constructed QBBC's own process managers - and not off the source, because
# /process/inactivate silently ignores a name the species does not carry (docs\RISK.md V43).
# Until P19 the photon needed one more step: QBBC folds phot/compt/conv/Rayl/photonNuclear into
# one G4GammaGeneralProcess, inside which photonNuclear cannot be inactivated, so the EM-only
# photon run switched the general process off BEFORE /run/initialize and then inactivated
# photonNuclear. With photonNuclear wired neither is needed, and both Geant4 photon columns now
# run the general process as QBBC ships it - which the port's default
# (`had::GammaGeneralProcess::kOn`) reproduces, zone-3 behaviour included (docs\RISK.md V207).
#
# ENERGIES. B1's gun sits on the -z face of a 30 cm water envelope and the scoring volume is
# the 6 cm bone trapezoid centred at z = +7 cm, so a charged primary has to cross about 19 cm of
# water and tissue before it can deposit anything there. That is why the lowest proton energy
# is 210 MeV (it stops inside the trapezoid - RESULT.md's headline - so its row is a Bragg-peak
# dose, the most range-sensitive kind), the lowest alpha 840 MeV (the same range), and the
# lowest electron 20 MeV, whose own range is 10 cm and whose row is therefore the dose its
# bremsstrahlung photons carry forward. The photon rows have no such constraint.
#
# EVENTS. B1's printed rms is the standard error and scales as 1/sqrt(N); the counts below are
# chosen so that every row is at or under 0.2%, and -Scale multiplies all of them (0.1 for a
# smoke test). The count is part of the measurement (docs\RISK.md V44 is the half day that
# taught it), so the table prints it.
#
# TIMING. Each side measures its own event loop: the port's host clock over primary generation
# plus every batch ("event loop ... ms"), Geant4's G4Timer from InitializeEventLoop to
# TerminateEventLoop (the "User= Real=" line, printed only at /run/verbose 1). Wall clock is
# the whole process, start-up and table building included. Geant4 is forced serial; the port
# runs on the one GPU. Both are quoted, and neither is a speedup until the port carries the same
# physics - see RESULT.md for why the EM-only column is the one to quote.
param(
  [string]$Only = "",
  [double]$Scale = 1.0,
  [switch]$SkipQBBC,
  [string]$Out = ""
)

$ErrorActionPreference = "Stop"
$env:G4FORCE_RUN_MANAGER_TYPE = "Serial"
$root = Split-Path -Parent $PSScriptRoot
$tmp  = Join-Path $env:TEMP ("g4gpu_b1sweep_" + $PID)
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
if ($Out -eq "") { $Out = Join-Path $root "out\b1_sweep" }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Out) | Out-Null

$portExe = Join-Path $root "examples\B1\exampleB1.exe"
$runb1   = Join-Path $root "ref\run\runb1.bat"
if (-not (Test-Path -LiteralPath $portExe)) { Write-Output "FATAL: no $portExe"; exit 1 }
if (-not (Test-Path -LiteralPath $runb1))   { Write-Output "FATAL: no $runb1"; exit 1 }

# Per species: what the port does not transport, by the process names QBBC's managers carry.
#
# P15 CHANGED THIS TABLE AND THE CHANGE IS THE MEASUREMENT, so what came off and what stayed on
# is written out rather than left to a diff.
#
# OFF THE LIST (the port does these now):
#   protonInelastic   wired. The Binary cascade below 1.5 GeV, Bertini 1-6, FTFP from 3, chosen
#                     as `G4EnergyRangeManager` chooses. What it refused until P18 was
#                     `G4BinaryCascade::Propagate1H1` - a nucleon or pion on a HYDROGEN target -
#                     which in water is not a corner: hydrogen is two atoms in three, 0 of 93
#                     interactions for a 210 MeV proton and 31 of 256 at 1 GeV on P15's grid.
#                     P18 answered it (docs/RISK.md V204-V206) and the sweep's own run
#                     prints the refused fraction per beam. It is off the list because a
#                     process that does seven eighths of its work is not "what the port lacks";
#                     the eighth is reported instead of being hidden by switching the whole
#                     process off.
#   NeutronGeneralProc  was never in these lists (the neutron general process has been wired
#                     since P8d) but its INELASTIC sub-process was refused by name until P15
#                     and is applied now, which is what makes a proton's secondary neutrons
#                     comparable at all.
#   pi+/pi-/kaon+/kaon-Inelastic  never in these lists either, and until P15 that was a hole
#                     rather than a statement: a 1 GeV proton makes pions and Geant4's were
#                     interacting where the port's were not. They are wired now.
#
#   alphaInelastic, dInelastic, tInelastic, He3Inelastic, ionInelastic   OFF SINCE P9e.
#                     `G4BinaryLightIonReaction::Interact` - every ion at or above 50 MeV per
#                     NUCLEON - was refused by name until P9e ported it, and all three alpha
#                     beams of this sweep sit above that threshold at 210, 400 and 1000 MeV/n:
#                     measured, 10,266 of 11,223 queued interactions of the 840 MeV beam refused.
#                     So the five stayed off on the Geant4 side, and - after the first sweep read
#                     alpha_840 at -39.27% (-201.8 sigma) for no reason but a one-sided switch -
#                     on the port side too, through `G4GPU_ION_INELASTIC=0` (docs/RISK.md V192).
#                     With `Interact` wired both come off together, which is what V192 said the
#                     day it landed would look like: `tests/test_inelastic_transport.cu`'s grid
#                     books 49 cascade-arm refusals where it booked 914. The switch stays, as a
#                     study knob, and nothing below sets it.
#
# STAYING ON THE LIST (the port still lacks these):
#   hBrems, hPairProd    the radiative processes of a charged hadron: both models' dE/dx is
#                     exact and neither has a SampleSecondaries (docs/PORTED.md 1.3).
#   ionElastic        G4NuclNuclDiffuseElastic, both halves ported and the channel not wired.
#
# P19 TOOK FOUR MORE OFF, and with them the photon's PreInit line:
#   photonNuclear     wired inside the port's general-process step (G4LowEGammaNuclearModel to
#                     200 MeV, Bertini's photon arm from 199 MeV to 6 GeV, the QGS string model
#                     from 3 GeV refused by name). With the general process ON - as QBBC ships
#                     it and as both columns now run it - it is reachable only between 2 m_e and
#                     100 MeV: above 100 MeV 11.1.1's table 14 equals table 13 and its share
#                     goes to conversion (docs\RISK.md V207). `/process/em/UseGeneralProcess
#                     false` came off with
#                     it; that switch existed only so that photonNuclear could be inactivated.
#   electronNuclear, positronNuclear   G4ElectroVDNuclearModel: the equivalent photon to
#                     Bertini below 10 GeV, wired; to FTF as a pi0 above it, refused by name -
#                     unreachable from any lepton below 10 GeV, so from every beam here.
#   muonNuclear       never on these lists, because the muons are secondaries of the hadron
#                     beams and Geant4's always had it; the port's has it since P19 too.
# The port reports every one of these per beam: the `photo-/lepto-nuclear:` line below.
$emOnly = @{
  "gamma"  = @{ PreInit = @(); Inactivate = @("ionElastic") }
  "e-"     = @{ PreInit = @(); Inactivate = @("ionElastic") }
  "proton" = @{ PreInit = @(); Inactivate = @("hBrems", "hPairProd", "ionElastic") }
  "alpha"  = @{ PreInit = @(); Inactivate = @("hBrems", "hPairProd", "ionElastic") }
}

$beams = @(
  @{ Name = "gamma_1";     Particle = "gamma";  Energy = 1;    Unit = "MeV"; Events = 2000000 },
  @{ Name = "gamma_6";     Particle = "gamma";  Energy = 6;    Unit = "MeV"; Events = 2000000 },
  @{ Name = "gamma_100";   Particle = "gamma";  Energy = 100;  Unit = "MeV"; Events = 1000000 },
  @{ Name = "e-_20";       Particle = "e-";     Energy = 20;   Unit = "MeV"; Events = 500000 },
  @{ Name = "e-_100";      Particle = "e-";     Energy = 100;  Unit = "MeV"; Events = 300000 },
  @{ Name = "e-_1000";     Particle = "e-";     Energy = 1000; Unit = "MeV"; Events = 100000 },
  @{ Name = "proton_210";  Particle = "proton"; Energy = 210;  Unit = "MeV"; Events = 500000 },
  @{ Name = "proton_400";  Particle = "proton"; Energy = 400;  Unit = "MeV"; Events = 300000 },
  @{ Name = "proton_1000"; Particle = "proton"; Energy = 1000; Unit = "MeV"; Events = 200000 },
  @{ Name = "alpha_840";   Particle = "alpha";  Energy = 840;  Unit = "MeV"; Events = 300000 },
  @{ Name = "alpha_1600";  Particle = "alpha";  Energy = 1600; Unit = "MeV"; Events = 200000 },
  @{ Name = "alpha_4000";  Particle = "alpha";  Energy = 4000; Unit = "MeV"; Events = 100000 }
)
if ($Only -ne "") { $want = $Only -split ","; $beams = @($beams | Where-Object { $want -contains $_.Name }) }

function New-Macro([hashtable]$b, [string]$side, [int]$n) {
  $lines = @()
  if ($side -eq "em") { foreach ($c in $emOnly[$b.Particle].PreInit) { $lines += $c } }
  $lines += @("/run/initialize", "/control/verbose 0", "/run/verbose 1", "")
  if ($side -eq "em") { foreach ($p in $emOnly[$b.Particle].Inactivate) { $lines += "/process/inactivate $p" }; $lines += "" }
  if ($side -ne "port") {
    # The stage recorded by what ran: Active/InActive for every process on the beam's manager.
    $lines += "/particle/select $($b.Particle)"; $lines += "/particle/process/dump"; $lines += ""
  }
  $lines += "/gun/particle $($b.Particle)"
  $lines += "/gun/energy $($b.Energy) $($b.Unit)"
  # Its own seeds for every beam and side, from their names: rows on one seed share their primaries (docs/RISK.md V1091).
  $h = [Security.Cryptography.MD5]::Create().ComputeHash([Text.Encoding]::ASCII.GetBytes("$($b.Name)|$side"))
  $lines += "/random/setSeeds $(1 + [BitConverter]::ToUInt32($h, 0) % 2147483646) $(1 + [BitConverter]::ToUInt32($h, 4) % 2147483646)"
  $lines += "/run/printProgress $([math]::Max(1000, [int]($n / 10)))"
  $lines += "/run/beamOn $n"
  $path = Join-Path $tmp "$($b.Name)_$side.mac"
  Set-Content -Path $path -Value $lines -Encoding ASCII
  return $path
}

$doseUnit = @{ "picoGy" = 1e-12; "nanoGy" = 1e-9; "microGy" = 1e-6; "milliGy" = 1e-3; "Gy" = 1.0; "kGy" = 1e3; "femtoGy" = 1e-15 }
function Get-Dose([string[]]$out) {
  foreach ($l in $out) {
    if ($l -match 'Cumulated dose per run, in scoring volume :\s*([0-9.eE+-]+)\s+(\S+)\s+rms\s*=\s*([0-9.eE+-]+)\s+(\S+)') {
      $d = [double]$Matches[1]; $du = $Matches[2]; $r = [double]$Matches[3]; $ru = $Matches[4]
      if (-not $doseUnit.ContainsKey($du)) { throw "unrecognised dose unit '$du'" }
      if (-not $doseUnit.ContainsKey($ru)) { throw "unrecognised rms unit '$ru'" }
      return @{ Dose = $d * $doseUnit[$du]; Rms = $r * $doseUnit[$ru] }
    }
  }
  return $null
}
function Get-PortLoopMs([string[]]$out) { foreach ($l in $out) { if ($l -match '^event loop\s+([0-9.eE+-]+)\s+ms for') { return [double]$Matches[1] } }; return [double]::NaN }
function Get-PortGpuMs([string[]]$out)  { foreach ($l in $out) { if ($l -match '^time\s+([0-9.eE+-]+)\s+ms for') { return [double]$Matches[1] } }; return [double]::NaN }
function Get-G4LoopMs([string[]]$out)   { $ms = [double]::NaN; foreach ($l in $out) { if ($l -match 'User=([0-9.eE+-]+)s\s+Real=([0-9.eE+-]+)s') { $ms = 1000 * [double]$Matches[2] } }; return $ms }
function Get-ProcessDump([string[]]$out) {
  $keep = @(); $on = $false
  foreach ($l in $out) {
    if ($l -match 'G4ProcessManager: particle\[') { $on = $true }
    if ($on) { $keep += $l; if ($l -match '^\s*$' -and $keep.Count -gt 3) { break } }
  }
  return $keep
}
# The port's refusal ledger and its interaction line, per beam.
#
# THE BRIEF ASKS FOR THE REFUSED FRACTION PER BEAM BY NAME and until P15 there was nothing to
# ask it of - the port had no inelastic process, so a hadron beam's only holes were whole
# processes that were simply absent. Now a beam can run an interaction and refuse ONE ARM of it
# (`G4BinaryLightIonReaction::Interact`'s own refusals inside the ion cascade, and until P18
# `G4BinaryCascade::Propagate1H1` on hydrogen), and the rate of that is a number the row is not interpretable without: a dose that
# agrees while a third of the interactions were refused is not agreement.
#
# The engine prints the ledger in two groups - SIZE (one booking per lost interaction) and WHY
# (a second booking on the same event, naming the arm) - and `had::HadronicRefusal`'s own comment
# says they must not be summed. This captures the block verbatim rather than parsing it, so the
# file beside the table says what ran.
function Get-PortRefusals([string[]]$out) {
  # The banner, then every LEDGER LINE - a count, an energy in MeV and a name - and the
  # `interactions:` line. Not "everything up to the first blank line": the ledger prints a blank
  # line and a paragraph of explanation straight after its banner, and the first version of this
  # function stopped there and recorded the banner alone for every beam of a full sweep.
  $keep = @()
  foreach ($l in $out) {
    if ($l -match 'HADRONIC INTERACTIONS WITH NO FINAL STATE') { $keep += $l; continue }
    if ($l -match '^\s+\d+\s+[0-9.eE+-]+\s+MeV\s+\S') { $keep += $l; continue }
    if ($l -match '^interactions:') { $keep += $l; continue }
    if ($l -match '^photo-/lepto-nuclear:') { $keep += $l; continue }
    if ($l -match '^stack:|^STACK:') { $keep += $l; continue }
  }
  if ($keep.Count -eq 0) { $keep = @("(no refusal ledger printed - no hadronic interaction in this beam)") }
  return $keep
}function Invoke-Run([scriptblock]$launch) {
  $sw = [Diagnostics.Stopwatch]::StartNew(); $out = & $launch; $sw.Stop()
  return @{ Ms = $sw.Elapsed.TotalMilliseconds; Out = $out }
}

$rows = @(); $dumps = @(); $refusals = @()
foreach ($b in $beams) {
  $n = [int][math]::Round($b.Events * $Scale)
  Write-Output ("=== {0}: {1} events per run" -f $b.Name, $n)
  # port
  #
  # THE HADRON BEAMS NEED A BIGGER TRACK POOL SINCE P15, and the photon and electron ones must
  # NOT get one or their rows would move for a reason that is not physics.
  #
  # The engine steps at most `(pool capacity - live) / max_secondaries_per_step(species)` tracks
  # of a species per launch, and that reservation is 48 for every hadronic species now (one
  # 4 GeV proton interaction in compact bone emits 29 secondaries - measured) against 4 for the
  # EM ones. At the default of 4 live tracks an event a proton run would step about one hadron
  # per 24 events per iteration: correct, and two dozen times the iterations. 32 is what
  # `ref/proton/proton_depth.cc` already gives an electron shower for the same reason.
  #
  # `G4GPU_LIVE_PER_EVENT` rather than a flag, because `examples/B1` is Geant4's own B1 and
  # takes no such option - the environment variable is the engine's documented override and it
  # is set per beam here so that what each row was measured with is in this file.
  $isHadron = ($b.Particle -eq "proton" -or $b.Particle -eq "alpha")
  if ($isHadron) { $env:G4GPU_LIVE_PER_EVENT = "32" } else { Remove-Item Env:\G4GPU_LIVE_PER_EVENT -ErrorAction SilentlyContinue }
  # THE PORT SIDE HOLDS OFF EXACTLY WHAT THE GEANT4 SIDE HOLDS OFF - which since P9e is none of
  # the five ion processes. Until `G4BinaryLightIonReaction::Interact` landed, `$emOnly`
  # inactivated them on every beam and this line held them off in the port as well, through
  # `G4GPU_ION_INELASTIC=0`, because the port refused 91.5% of an ion's interactions and disposed
  # of each by killing the ion where the refusal happened - 6.03e6 MeV of the 840 MeV beam dumped
  # upstream of the scoring trapezoid, which read as -39.27% / -201.8 sigma when only ONE side was
  # switched (docs/RISK.md V192). Both switches came off together; the variable is cleared rather
  # than set so that no stale value in the caller's environment decides the column.
  Remove-Item Env:\G4GPU_ION_INELASTIC -ErrorAction SilentlyContinue
  # AND THE NEUTRON'S SIDE OF THE SAME RULE. The Geant4 column above does NOT inactivate
  # `NeutronGeneralProc`, so its secondary neutrons scatter, capture AND react inelastically.
  # The port's default hadronic stage was `kStage1` until V1126, where a neutron has `hadElastic` and
  # `nCapture` as separate processes and no inelastic sibling at all - so a proton beam compared
  # in the default configuration is a port whose secondary neutrons cannot react against a
  # Geant4 whose can. `kFinal` is `G4NeutronGeneralProcess` as QBBC actually builds it, and P15
  # is what made it reachable: nothing in this repository selected it before. docs/RISK.md V194.
  $env:G4GPU_HADRONIC_STAGE = "final"
  # Loss tables of 11.1.1 as released, the version of the other column (RISK V1057).
  $env:G4GPU_LOSS_TABLES = "11.1.1"
  $env:G4GPU_STEP_RANGE = "11.1.1"   # and its 7 points per decade (V1245)
  $env:G4GPU_NEUTRONS = "11.1.1"  # and its general neutron process (V977)
  $mac = New-Macro $b "port" $n
  $r = Invoke-Run { & $portExe $mac 2>&1 | ForEach-Object { "$_" } }
  Remove-Item Env:\G4GPU_HADRONIC_STAGE, Env:\G4GPU_LOSS_TABLES, Env:\G4GPU_STEP_RANGE, Env:\G4GPU_NEUTRONS -ErrorAction SilentlyContinue
  Remove-Item Env:\G4GPU_ION_INELASTIC -ErrorAction SilentlyContinue
  Remove-Item Env:\G4GPU_LIVE_PER_EVENT -ErrorAction SilentlyContinue
  $d = Get-Dose $r.Out
  if ($null -eq $d) { Write-Output "  port produced no dose line; last lines:"; $r.Out | Select-Object -Last 15; exit 1 }
  $rows += [pscustomobject]@{ Beam = $b.Name; Particle = $b.Particle; EnergyMeV = $b.Energy; Events = $n; Code = "port"
                              Dose = $d.Dose; Rms = $d.Rms; WallMs = $r.Ms; LoopMs = (Get-PortLoopMs $r.Out); GpuMs = (Get-PortGpuMs $r.Out) }
  $refusals += ("=== {0}: {1:N0} events of {2} MeV {3}" -f $b.Name, $n, $b.Energy, $b.Particle)
  $refusals += (Get-PortRefusals $r.Out); $refusals += ""
  Write-Output ("  port        {0,12:E5} Gy +/- {1,9:E2}   loop {2,9:N0} ms   wall {3,9:N0} ms" -f $d.Dose, $d.Rms, (Get-PortLoopMs $r.Out), $r.Ms)
  # Geant4, like-for-like then as shipped
  $sides = @("em"); if (-not $SkipQBBC) { $sides += "qbbc" }
  foreach ($side in $sides) {
    $mac = New-Macro $b $side $n
    $r = Invoke-Run { & cmd /c "`"$runb1`" `"$mac`"" 2>&1 | ForEach-Object { "$_" } }
    $d = Get-Dose $r.Out
    if ($null -eq $d) { Write-Output "  Geant4 ($side) produced no dose line; last lines:"; $r.Out | Select-Object -Last 15; exit 1 }
    foreach ($l in $r.Out) { if ($l -match 'starts on worker thread') { Write-Output "FAIL: Geant4 ran multithreaded"; exit 1 } }
    $label = if ($side -eq "em") { "G4 EM-only" } else { "G4 QBBC" }
    $rows += [pscustomobject]@{ Beam = $b.Name; Particle = $b.Particle; EnergyMeV = $b.Energy; Events = $n; Code = $label
                                Dose = $d.Dose; Rms = $d.Rms; WallMs = $r.Ms; LoopMs = (Get-G4LoopMs $r.Out); GpuMs = [double]::NaN }
    Write-Output ("  {0,-11} {1,12:E5} Gy +/- {2,9:E2}   loop {3,9:N0} ms   wall {4,9:N0} ms" -f $label, $d.Dose, $d.Rms, (Get-G4LoopMs $r.Out), $r.Ms)
    $dumps += ("--- {0} {1}" -f $b.Name, $label); $dumps += (Get-ProcessDump $r.Out)
  }
  $rows | Export-Csv -NoTypeInformation -Path "$Out.csv"
}

# ---- the table
$md = @()
$md += "| beam | events | port (Gy) | G4 EM-only (Gy) | diff | sigma | G4 QBBC (Gy) | QBBC vs EM-only | port loop | G4 EM loop | ratio | port wall | G4 EM wall |"
$md += "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
foreach ($b in $beams) {
  $p = $rows | Where-Object { $_.Beam -eq $b.Name -and $_.Code -eq "port" }
  $e = $rows | Where-Object { $_.Beam -eq $b.Name -and $_.Code -eq "G4 EM-only" }
  $q = $rows | Where-Object { $_.Beam -eq $b.Name -and $_.Code -eq "G4 QBBC" }
  $diff = ($p.Dose - $e.Dose) / $e.Dose; $sig = ($p.Dose - $e.Dose) / [math]::Sqrt($p.Rms * $p.Rms + $e.Rms * $e.Rms)
  $qcol = if ($q) { ("{0:E4}" -f $q.Dose) } else { "-" }
  $qd = if ($q) { ("{0:+0.00%;-0.00%}" -f (($q.Dose - $e.Dose) / $e.Dose)) } else { "-" }
  $ratio = $e.LoopMs / $p.LoopMs
  $md += ("| {0} | {1:N0} | {2:E4} ± {3:E1} | {4:E4} ± {5:E1} | {6:+0.00%;-0.00%} | {7:0.0} | {8} | {9} | {10:N0} ms | {11:N0} ms | {12:N0}x | {13:N0} ms | {14:N0} ms |" -f `
    $b.Name, $p.Events, $p.Dose, $p.Rms, $e.Dose, $e.Rms, $diff, $sig, $qcol, $qd, $p.LoopMs, $e.LoopMs, $ratio, $p.WallMs, $e.WallMs)
}
$md | Set-Content -Path "$Out.md" -Encoding UTF8
$dumps | Set-Content -Path "$Out.dumps.txt" -Encoding UTF8
$refusals | Set-Content -Path "$Out.refusals.txt" -Encoding UTF8
Write-Output ""; $md | ForEach-Object { Write-Output $_ }
Write-Output ""; Write-Output "written: $Out.csv, $Out.md, $Out.dumps.txt, $Out.refusals.txt"
