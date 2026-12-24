# The one dose of build_all.bat that runs with the engine's default neutrons, the two faults of 11.1.1's general process repaired (docs/RISK.md V977).
# examples/B1/neutron_default.mac: B1, 100 MeV neutrons. Every other dose there is held to 11.1.1 as released and sets G4GPU_NEUTRONS=11.1.1.
#
# The reference is Geant4 11.1.1 with hadElastic, neutronInelastic and nCapture as processes of their own (ref/b1mat, /B1/had/neutronSeparate),
# per 10,000 events. Released, 11.1.1 gives 4498 pGy there, and so does the engine if it has lost its repair.
param(
  [Parameter(Mandatory = $true)][string]$Log,
  [double]$Reference = 2634.8,
  [double]$ReferenceSigma = 7.5,
  [double]$MaxSigma = 4.0
)
if (-not (Test-Path -LiteralPath $Log)) { Write-Output "FATAL: no log at $Log"; exit 1 }
$text = Get-Content -LiteralPath $Log
if (@($text | Where-Object { $_ -like "neutrons: repaired: *" }).Count -ne 1) {
  Write-Output "FATAL: a run without G4GPU_NEUTRONS did not end with the line 'neutrons: repaired: ...'"
  $text | Where-Object { $_ -like "neutrons: *" }
  exit 1
}
$m = $text | Select-String -Pattern 'scaled to 10k events:\s*(\S+) pGy\s*\+/-\s*(\S+)' | Select-Object -Last 1
if ($null -eq $m) { Write-Output "FATAL: no dose in $Log"; exit 1 }
$dose = [double]$m.Matches[0].Groups[1].Value
$sigma = [double]$m.Matches[0].Groups[2].Value
$apart = ($dose - $Reference) / [Math]::Sqrt($sigma * $sigma + $ReferenceSigma * $ReferenceSigma)
$line = "100 MeV neutrons in B1, repaired: {0:N1} +- {1:N1} pGy, Geant4's separate processes {2:N1} +- {3:N1}, {4:N2} sigma (limit {5})" -f $dose, $sigma, $Reference, $ReferenceSigma, $apart, $MaxSigma
if ($sigma -le 0 -or $sigma -gt 0.02 * $Reference -or [Math]::Abs($apart) -gt $MaxSigma) { Write-Output "FATAL: $line"; exit 1 }
Write-Output $line
exit 0
