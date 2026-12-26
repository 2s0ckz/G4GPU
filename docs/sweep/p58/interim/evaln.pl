# evaln.pl [first last]: P62's rows, port against Geant4 with separate neutron processes, by docs/sweep/p58/neutron_rows.txt
use strict; my($a,$b)=(@ARGV,1,304); my %u=(femtoGy=>1e-15,picoGy=>1e-12,nanoGy=>1e-9,microGy=>1e-6,milliGy=>1e-3,Gy=>1);
my(%p); open F,"nd/out/runs.csv"; <F>; while(<F>){ s{("[^"]*")}{my $q=$1; $q=~tr{,"}{;}d; $q}ge; my @c=split /,/; if($c[34]=~/^ok/){ next if $p{$c[2]} and $p{$c[2]}[0]>$c[8]; # of several runs with one seed the largest
  $p{$c[2]}=[@c[8,9,11,27]] } else { print "NOT OK $c[2] $c[8]: $c[34]\n" } }
# pieces.csv (ba91): a row counts when every piece has a run with exit 0 and no abandoned track is unnamed; the two 10 GeV pion rows replace ba89's unless BA89=1; O16's repeat is not here (ev_o16.pl)
my %w; if(open Q,"pieces.csv"){ <Q>; while(<Q>){ chomp; my @c=split /,/; next if $c[7]!=0 or $c[9] eq "NONE"; $w{$c[1]}{$c[3]}{$c[2]}=[@c[4,9,10,11]] } }
for my $k (keys %w){ next if $k eq "O16_10000_G4_BONE_COMPACT_ICRU" or $k eq "Fe56_10000_G4_Al"; next if $p{$k} and ($ENV{BA89} or $k!~/^pi[+-]_10000_/);
  for my $c (keys %{$w{$k}}){ my @q=values %{$w{$k}{$c}}; if(@q<$c){ print "$k: ".@q." of $c pieces\n"; next } my($n,$d,$v,$ab)=(0)x4; for(@q){$n+=$_->[0];$d+=$_->[1];$v+=$_->[2]**2;$ab+=$_->[3]} print "ABANDONED $k $ab\n" if $ab; $p{$k}=[$n,$d,sqrt($v)/$d,""] } }
printf "%-36s %9s %9s %9s %14s %6s\n","row","G4 ev","port ev","G4 Gy","port-G4 %","sigma"; my($sw,$sx,$c2,$n)=(0)x4; open L,"nplan.txt";
while(<L>){ my @r=split; next if $r[0]<$a||$r[0]>$b; my $k=$r[1]; my($d,$e); open G,"neut/log/g4_$k.log" or next; next unless -e "neut/log/g4_$k.done"; while(<G>){ ($d,$e)=($1*$u{$2},$3*$u{$4}) if /^\s*Cumulated dose per run, in scoring volume :\s*(\S+)\s+(\S+)\s+rms\s*=\s*(\S+)\s+(\S+)/ }
 my $q=$p{$k}; unless($q){ print "$k: Geant4 there, port not yet\n"; next } my $x=100*(($q->[1]/$q->[0])/($d/$r[5])-1); my $s=100*sqrt($q->[2]**2+($e/$d)**2);
 printf "%-36s %9d %9d %9.3e %+7.2f +- %4.2f %+6.1f%s\n",$k,$r[5],$q->[0],$d/$r[5],$x,$s,$x/$s,abs($x/$s)>3?"  OUTSIDE":""; $sw+=1/$s**2; $sx+=$x/$s**2; $c2+=($x/$s)**2; $n++ }
exit unless $n; my $m=$sx/$sw; printf "%d rows: weighted mean %+.3f +- %.3f %% (%+.1f sigma), chi2 about the mean %.1f for %d\n",$n,$m,1/sqrt($sw),$m*sqrt($sw),$c2-$m*$m*$sw,$n-1;
