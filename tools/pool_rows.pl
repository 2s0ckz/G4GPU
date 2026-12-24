# perl tools/pool_rows.pl <runs.csv | compare.csv> [common]
#   The mean deviation port / Geant4 - 1 of groups of rows of the acceptance sweep, with the error it really has (docs/RISK.md V1091).
#
# WHICH ROWS: every B1 row with a dose on both sides (port: its largest run with status ok; Geant4: its last box run that is not a pilot).
#   The z_ rows (gun at the face) are left out, they have another beam. No row is left out for its value.
# WEIGHTS: 1 / (port error^2 + Geant4 error^2), the errors each side reports for the row.
# ROWS WITH EQUAL SEEDS ON A SIDE ARE NOT INDEPENDENT: event i starts at the same place in both, and the dose of an event goes with its
#   chord through the trapezoid. runs.csv has the seeds (seed1, seed2) since 2026-12-24; a file without those columns was made on one
#   default seed (P27, P59). Such rows are REFUSED, unless "common" is given: then the shared part goes into the error. Its relative variance
#   per event is V = <c^2>/<c>^2 - 1 over B1's beam, computed below from the geometry. Two rows with Ni and Nj events share V / max(Ni,Nj),
#   being beginnings of one stream. A straight chord is assumed: right for muons, an upper bound where a shower or scattering blurs it.
use strict; my($file,$opt)=@ARGV; die "usage: pool_rows.pl <runs.csv|compare.csv> [common]\n" unless $file; open F,$file or die "$file: $!\n";
sub fields { my $l=shift; $l=~s/\r?\n$//; my @f; while($l=~/\G(?:"((?:[^"]|"")*)"|([^,]*))(?:,|$)/g){ push @f,defined $1?$1:$2; last if pos($l)>=length $l } @f }
my @h=fields(scalar <F>); my %c=map{$h[$_]=>$_}0..$#h; my @R;
if(exists $c{sig_after}){ while(<F>){ my @f=fields($_); my($k,$d,$N,$pe,$M,$ge)=@f[@c{qw(key diff_after port_events port_rel_rms g4_events g4_rel_rms)}]; push @R,[$k,$d,$pe,$ge,$N,$M,"default","default"] if $N&&$M&&$pe&&$ge } }
elsif(exists $c{side}){ my(%p,%g); while(<F>){ my @f=fields($_); my %r=map{$_=>$f[$c{$_}]//""}keys %c; next if $r{status} ne "ok"||!$r{dose_gy}; $r{seed}=($r{seed1}//"") ne ""?"$r{seed1} $r{seed2}":"default";
    if($r{side} eq "port"){ $p{$r{key}}=\%r if !$p{$r{key}}||$r{events}>$p{$r{key}}{events} } elsif($r{side} eq "box"&&$r{log}!~/_pilot_/){ $g{$r{key}}=\%r } }
  for my $k(sort keys %p){ my($p,$g)=($p{$k},$g{$k}); next unless $g; push @R,[$k,100*($p->{dose_gy}/$p->{events}/($g->{dose_gy}/$g->{events})-1),100*$p->{rel_rms},100*$g->{rel_rms},$p->{events},$g->{events},$p->{seed},$g->{seed}] } }
else { die "$file: neither a runs.csv nor a compare.csv\n" }
my($c1,$c2)=(0,0); for my $i(0..1599){ my $y=-8+16*($i+0.5)/1600; my $c=0; for my $j(0..199){ my $h=5+3*($j+0.5)/200; $c++ if abs($y+1)<$h } $c/=200; $c1+=$c; $c2+=$c*$c } $c1*=0.75/1600; $c2*=0.75/1600; # x: 12 of 16 cm
my $V=$c2/$c1**2-1; my(%g,%shared); my %cl=(gamma=>"gamma","e-"=>"e-+","e+"=>"e-+","mu-"=>"muon","mu+"=>"muon");
for my $r(@R){ next if $r->[0]=~/^z_/; my($p,$e,$m)=$r->[0]=~/^(.*?)_([\d.]+)_(G4_(?:[A-Z]+[a-z]*))/ or next; my $cl=$cl{$p}//($p=~/^(proton|neutron|pi[-+]|kaon[-+]|anti_proton|anti_neutron|deuteron|triton)$/?"hadron":$p=~/^(He3|alpha|C12|O16|Si28|Fe56)$/?"nuclei":"rarer");
  my $w=$m eq "G4_Pb"?"lead":"light"; for my $C($cl,$cl=~/gamma|e-/?"e+gamma":()){ push @{$g{$_}},$r for "$C, $w","$C, $m",sprintf("%s, %s, %6g MeV",$C,$w,$e) } }
if(($opt//"") ne "common"){ for my $s(6,7){ my %n; push @{$n{$_->[$s]}},$_->[0] for grep{$_->[0]!~/^z_/}@R; for(grep{@{$n{$_}}>1}sort keys %n){ my @k=@{$n{$_}}; die sprintf("REFUSED: %d rows of the %s side ran on the same seed (%s): %s, %s, ... They are not independent.\nGive \"common\" to count what they share, or run every row on its own seed.\n",scalar @k,$s==6?"port":"Geant4",$_,@k[0,1]) } } }
printf "common variance per event V = %.4f\n\n%-32s %4s %8s | %-22s | %-22s | chi2 about the mean\n",$V,'group','rows','mean %','if rows were indep.','true error';
for my $k(sort keys %g){ my @r=@{$g{$k}}; next if @r<3; my @w=map{1/($_->[2]**2+$_->[3]**2)}@r; my($W,$m,$v,$x)=(0,0,0,0); $W+=$_ for @w; $m+=$w[$_]*$r[$_][1]/$W for 0..$#r;
  for my $i(0..$#r){ $x+=$w[$i]*($r[$i][1]-$m)**2; for my $j(0..$#r){ my($a,$b)=@r[$i,$j]; my $c=0; if($i==$j){ $c=1/$w[$i] } else { $c+=1e4*$V/($a->[4]>$b->[4]?$a->[4]:$b->[4]) if $a->[6] eq $b->[6]; $c+=1e4*$V/($a->[5]>$b->[5]?$a->[5]:$b->[5]) if $a->[7] eq $b->[7]; my $u=1/sqrt($w[$i]*$w[$j]); $c=$u if $c>$u } $v+=$w[$i]*$w[$j]*$c } }
  my($e1,$e2)=(1/sqrt $W,sqrt($v)/$W); printf "%-32s %4d %+8.3f | +- %.3f  (%+.1f sigma) | +- %.3f  (%+.1f sigma) | %.0f for %d\n",$k,scalar @r,$m,$e1,$m/$e1,$e2,$m/$e2,$x,@r-1 }
