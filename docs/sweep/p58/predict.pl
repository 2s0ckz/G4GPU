# predict.pl : each row's predicted shift from the fixes, written BEFORE the fixed port runs.
#   R = sum of E* of long-lived residuals / dose (V1082, same events)     from the r runs
#   K = dose with PreCompound kaons / Geant4's stored row - 1  (V1081)    from the rk runs
#   D = the refusals' deposit inside the scoring volume (V1085), 0..its whole share: half +- half/sqrt3
# predicted port change (now vs P59) = -(R+K+D); predicted deviation from Geant4 = P59's - (R+K+D).
use strict; my %u=(femtoGy=>1e-15,picoGy=>1e-12,nanoGy=>1e-9,microGy=>1e-6,milliGy=>1e-3,Gy=>1); my %rho=(G4_Pb=>11.35,G4_WATER=>1,G4_BONE_COMPACT_ICRU=>1.85);
my (%g,%o,%disp,%q); my %cmpn; { open my $c,"<","../../docs/sweep/p27/rerun/compare.csv"; local $/="\n"; <$c>; while(<$c>){ my @c=map{s/"//gr} split /,/; $cmpn{$c[1]}=$c[4]; } }
open my $f,'<','../../docs/sweep/p27/rerun/runs.csv'; <$f>;
while(<$f>){ my @c=split/,/; my($s,$k,$n,$d,$r)=@c[0,2,8,9,10]; next unless $d && $r; $g{$k}=[$n,$d,$r] if $s eq 'box' && (!$g{$k}||$n>$g{$k}[0]);
  if($s eq 'port' && $n==($cmpn{$k}//-1)){ $o{$k}=[$n,$d,$r]; $disp{$k}=0; $disp{$k}+=$1 while /\d+ ([0-9.e+]+) MeV WHERE: of the refused/g; } }
for my $file (glob 'pred/*.done'){ local(@ARGV)=$file; my $l=<>; my($k,$n,$fl)=split ' ',$l; next if $k eq 'smoke';
  my($d,$du,$e,$eu)=$l=~/volume :\s*(\S+)\s+(\S+)\s+rms\s*=\s*(\S+)\s+(\S+)/; my($x,$xe)=$l=~/extra_Gy (\S+) rms_Gy (\S+)/; push @{$q{$k}{$fl}},[$n,$d*$u{$du},$e*$u{$eu},$x,$xe]; }
my $m1; printf "%-34s %-16s %-14s %-14s %-12s | %-15s | %-16s\n",'row','P59 port vs G4','R: levels','K: kaon model','D: refused','port change','predicted vs G4';
my($W,%S); 
for my $k (sort { ($a=~/_(\d+)_G4/)[0] <=> ($b=~/_(\d+)_G4/)[0] || $a cmp $b } keys %q){ my($R,$Re,$K,$Ke)=(0,0,0,0); my $r=$q{$k}{r}||$q{$k}{rk}; 
  my($a,$b,$c)=(0,0,0); for(@$r){$a+=$_->[1];$b+=$_->[3];$c+=$_->[4]**2} $R=100*$b/$a; $Re=100*sqrt($c)/$a;
  my $G=$g{$k}; my($gd,$ge)=($G->[1]/$G->[0],$G->[2]/$G->[1]);
  if(my $h=$q{$k}{rk}){ my($n,$d,$v)=(0,0,0); for(@$h){$n+=$_->[0];$d+=$_->[1];$v+=$_->[2]**2} $K=100*($d/$n/$gd-1); $Ke=100*sqrt($v/$d**2+$ge**2); }
  my $P=$o{$k}; my $dev=100*($P->[1]/$P->[0]/$gd-1); my $de=100*sqrt(($P->[2]/$P->[1])**2+$ge**2);
  my($mat)=$k=~/(G4_\w+)/; my $kg=936e-6*$rho{$mat}*1e3; my $Df=100*($disp{$k}//0)*1.602177e-13/$kg/$P->[1]; my($D,$De)=($Df/2,$Df/2/sqrt 3);
  my $c1=-($R+$K+$D); my $ce=sqrt($Re**2+$Ke**2+$De**2); my $pv=$dev+$c1; my $pe=sqrt($de**2+$Re**2+$De**2+($Ke?$Ke**2:0));
  printf "%-34s %+6.2f +- %.2f  %5.3f +- %.3f %5.2f +- %.2f  %5.3f       | %+6.2f +- %.2f | %+6.2f +- %.2f (%+.1f s)\n",$k,$dev,$de,$R,$Re,$K,$Ke,$D,$c1,$ce,$pv,$pe,$pv/$pe;
  if($k=~/^(?!z_|omega).*_(\d+)_G4_Pb/){ my $w=1/$de**2; $S{$1}[0]+=$w; $S{$1}[1]+=$w*$dev; $S{$1}[2]+=$w*$pv; } }
printf "lead, %5d MeV: weighted mean %+.2f +- %.2f before, predicted %+.2f after\n",$_,$S{$_}[1]/$S{$_}[0],1/sqrt $S{$_}[0],$S{$_}[2]/$S{$_}[0] for sort{$a<=>$b}keys %S;
