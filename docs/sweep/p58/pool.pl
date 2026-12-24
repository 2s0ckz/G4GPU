# perl pool.pl <compare.csv> [indep]   the mean deviation port / Geant4 - 1 of groups of rows, with the error it really has.
#
# WHICH ROWS: every B1 row with a rate on both sides, light materials and lead apart. The z_ rows (gun at the face) are left out, they
#   have another beam. A row is left out for no other reason; no row is dropped by its value.
# WEIGHTS: 1 / (port error^2 + Geant4 error^2), the errors each side reports for the row.
# THE ERROR: the rows are NOT independent. The sweep ran every row on one default seed, on both sides: event i of every row starts at the
#   same place (RISK V1122). The dose of an event goes with its chord through the trapezoid, and that part of the noise is common to all
#   rows of a side. Its relative variance per event is V = <c^2>/<c>^2 - 1 over B1's beam, computed below from the geometry. Two rows with
#   Ni and Nj events share V / max(Ni,Nj), being beginnings of one stream. A straight-line chord is assumed: right for muons, an upper
#   bound where a shower or scattering blurs it.
#   "indep": the port's rows have a seed of their own each (P58's reruns); then only Geant4's side is shared.
use strict; my($file,$ind)=@ARGV; my($c1,$c2,$n)=(0,0,0);
for my $i(0..1599){ my $y=-8+16*($i+0.5)/1600; my $c=0; for my $j(0..199){ my $h=5+3*($j+0.5)/200; $c++ if abs($y+1)<$h } $c/=200; $c1+=$c; $c2+=$c*$c; $n++ } $c1*=0.75/$n; $c2*=0.75/$n;  # x: 12 of 16 cm
my $V=$c2/$c1**2-1; printf "common variance per event V = %.4f\n",$V; my(%g,$vmin); $vmin=1e9; open F,$file or die; my $head=<F>;
while(<F>){ my @c=/"([^"]*)"/g; my($k,$d,$N,$pe,$M,$ge)=@c[1,3,4,5,8,9]; next unless $k=~/^(.*?)_([\d.]+)_(G4_(?:[A-Z]+[a-z]*))/; my($p,$e,$m)=($1,$2,$3); next if $k=~/^z_/||!$pe||!$ge||!$N||!$M;
  my $cl=$p=~/^gamma$/?"gamma":$p=~/^e[-+]$/?"e-+":$p=~/^mu/?"muon":$p=~/^(proton|neutron|pi|kaon|anti_proton|anti_neutron|deuteron|triton)/?"hadron":next; my $r=[$d,$pe,$ge,$N,$M]; if($cl eq "muon"){ my $x=$M*($ge/100)**2; $vmin=$x if $x<$vmin }
  my @w=($m eq "G4_Pb"?"lead":"light"); for my $C($cl,$cl=~/gamma|e-/?"e+gamma":()){ push @{$g{"$C, $w[0]"}},$r; push @{$g{"$C, $m"}},$r; push @{$g{sprintf "%s, light, %6g MeV",$C,$e}},$r if $w[0] eq "light" } }
printf "smallest variance per event of any muon row in Geant4: %.4f (cannot be under V)\n\n%-32s %4s %8s | %-22s | %-22s | chi2 about the mean\n",$vmin,'group','rows','mean %','if rows were indep.','with the common part';
for my $k(sort keys %g){ my @r=@{$g{$k}}; next if @r<3; my @w=map{1/($_->[1]**2+$_->[2]**2)}@r; my $W=0; $W+=$_ for @w; my $m=0; $m+=$w[$_]*$r[$_][0]/$W for 0..$#r; my($v,$x)=(0,0);
 for my $i(0..$#r){ $x+=$w[$i]*($r[$i][0]-$m)**2; for my $j(0..$#r){ my($a,$b)=@r[$i,$j]; my $c=$i==$j?$a->[1]**2+$a->[2]**2:1e4*$V*(($ind?0:1/($a->[3]>$b->[3]?$a->[3]:$b->[3]))+1/($a->[4]>$b->[4]?$a->[4]:$b->[4]));
   if($i!=$j){ my $u=sqrt(($a->[1]**2+$a->[2]**2)*($b->[1]**2+$b->[2]**2)); $c=$u if $c>$u } $v+=$w[$i]*$w[$j]*$c } } my($e1,$e2)=(1/sqrt $W,sqrt($v)/$W);
 printf "%-32s %4d %+8.3f | +- %.3f  (%+.1f sigma) | +- %.3f  (%+.1f sigma) | %.0f for %d\n",$k,scalar @r,$m,$e1,$m/$e1,$e2,$m/$e2,$x,@r-1 }
