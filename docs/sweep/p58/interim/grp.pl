# grp.pl <evaln.pl's output>: the rows compared so far, worst first, and their weighted means by medium, species group and energy
use strict; my (@r,%o); my %mn=(WATER=>'water',BONE_COMPACT_ICRU=>'bone',Al=>'aluminium',AIR=>'air',POLYETHYLENE=>'polyethylene',Pb=>'lead');
while(<>){ next unless /^(\S+?)_([\d.]+)_G4_(\S+)\s+(\d+)\s+(\d+)\s+(\S+)\s+([-+][\d.]+) \+- ([\d.]+)\s+([-+][\d.]+)/;
  my($s,$e,$m,$g,$p,$d,$x,$u,$z)=($1,$2,$3,$4,$5,$6,$7,$8,$9);
  my $c=$s=~/^(neutron|z_neutron)$/?'neutrons':$s=~/^(deuteron|triton|He3|alpha)$/?'d, t, He3, alpha':$s=~/^(C12|O16|Si28|Fe56)$/?'C, O, Si, Fe':$s=~/^(pi|kaon|proton|anti_proton)/?'p, pbar, pi, K':'hyperons';
  my $f=$s=~/^pi[+-]$/&&$e==10000?'repeat (V1072)':abs($z)>3?'repeat (outside 3 sigma)':'holds'; push @r,[$c,$mn{$m}//$m,$s,$e,$g,$p,$d,$x,$u,$z,$f]; $o{$f}++ }
printf "%d rows; %s\n",scalar @r,join(', ',map{"$_: $o{$_}"} sort keys %o);
sub mean{ my($t,@q)=@_; my($w,$x)=(0,0); for(@q){$w+=1/$_->[8]**2;$x+=$_->[7]/$_->[8]**2} $x/=$w; my $c=0; $c+=(($_->[7]-$x)/$_->[8])**2 for @q; printf "%-34s %3d rows %+6.2f +- %.2f %% %+5.1f sigma, chi2 %5.1f/%d\n",$t,scalar @q,$x,1/sqrt$w,$x*sqrt$w,$c,@q-1 }
for my $k (0,1){ my %g; push @{$g{$_->[$k]}},$_ for @r; print "\n"; mean($_,@{$g{$_}}) for sort keys %g }
print "\nenergy, MeV or MeV/n\n"; { my %g; push @{$g{$_->[3]}},$_ for @r; mean($_,@{$g{$_}}) for sort {$a<=>$b} keys %g }
my %g; push @{$g{"$_->[0] in $_->[1]"}},$_ for @r; print "\n";
for my $k (sort { my($x,$y)=map{my $m=0; for(@{$g{$_}}){$m=abs$_->[9] if abs$_->[9]>$m} $m}($a,$b); $y<=>$x } keys %g){ mean($k,@{$g{$k}});
  printf "    %-10s %6s  Geant4 %.3e Gy (%d), port %d events: %+6.2f +- %.2f %%, %+4.1f sigma  %s\n",@$_[2,3,6,4,5,7,8,9,10] for sort {abs$b->[9]<=>abs$a->[9]} @{$g{$k}} }
