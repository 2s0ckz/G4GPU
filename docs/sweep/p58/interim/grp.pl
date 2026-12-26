# grp.pl <evaln.pl's output>: the rows compared so far, worst first, and their weighted means by medium, species group and energy
use strict; my (@tot,@with); @tot=(0,0); @with=(0,0);
# tracks abandoned at the 20,000 rounds and tracks dropped for want of room, from the row's own log of the port
sub lost{ my($k,$n)=@_; my($a,$d,$end)=(0,0,0); my @f=glob("pc/${k}_*of*_*.log"); my $f="nd/out/logs/${k}_port_$n.log"; @f=($f) if -e $f and !(@f and $k=~/^pi[+-]_10000_/); die "no log of $k $n" unless @f; for my $g (@f){ $end=0; open my $l,$g; while(<$l>){ $a+=$1 if /^WARNING: (\d+) tracks abandoned/; $d+=$1||$2 if /(\d+) TRACKS WERE DROPPED|overflowed (\d+)/; $end=1 if /^total track-steps/ } die "$k has no end" unless $end } ($a,$d) } my (@r,%o); my %mn=(WATER=>'water',BONE_COMPACT_ICRU=>'bone',Al=>'aluminium',AIR=>'air',POLYETHYLENE=>'polyethylene',Pb=>'lead');
while(<>){ next unless /^(\S+?)_([\d.]+)_G4_(\S+)\s+(\d+)\s+(\d+)\s+(\S+)\s+([-+][\d.]+) \+- ([\d.]+)\s+([-+][\d.]+)/;
  my($s,$e,$m,$g,$p,$d,$x,$u,$z)=($1,$2,$3,$4,$5,$6,$7,$8,$9);
  my $c=$s=~/^(neutron|z_neutron)$/?'neutrons':$s=~/^(deuteron|triton|He3|alpha)$/?'d, t, He3, alpha':$s=~/^(C12|O16|Si28|Fe56)$/?'C, O, Si, Fe':$s=~/^(pi|kaon|proton|anti_proton)/?'p, pbar, pi, K':'hyperons';
  my ($ab,$dr)=lost($s."_${e}_G4_$m",$p); $tot[0]+=$ab; $tot[1]+=$dr; $with[0]++ if $ab; $with[1]++ if $dr;
  my $f=$s=~/^pi[+-]$/&&$e==10000?'repeat (V1072)':abs($z)>3?'repeat (outside 3 sigma)':'holds'; push @r,[$c,$mn{$m}//$m,$s,$e,$g,$p,$d,$x,$u,$z,$f,$ab,$dr]; $o{$f}++ }
printf "%d rows; %s\n",scalar @r,join(', ',map{"$_: $o{$_}"} sort keys %o);
printf "Tracks abandoned at the 20,000 rounds: %d, in %d rows. Tracks dropped for want of room: %d, in %d rows. Counted in the port's log of each of these rows; every log has its end.\n",$tot[0],$with[0],$tot[1],$with[1];
sub mean{ my($t,@q)=@_; my($w,$x)=(0,0); for(@q){$w+=1/$_->[8]**2;$x+=$_->[7]/$_->[8]**2} $x/=$w; my $c=0; $c+=(($_->[7]-$x)/$_->[8])**2 for @q; printf "%-34s %3d rows %+6.2f +- %.2f %% %+5.1f sigma, chi2 %5.1f/%d\n",$t,scalar @q,$x,1/sqrt$w,$x*sqrt$w,$c,@q-1 }
for my $k (0,1){ my %g; push @{$g{$_->[$k]}},$_ for @r; print "\n"; mean($_,@{$g{$_}}) for sort keys %g }
print "\nenergy, MeV or MeV/n\n"; { my %g; push @{$g{$_->[3]}},$_ for @r; mean($_,@{$g{$_}}) for sort {$a<=>$b} keys %g }
my %g; push @{$g{"$_->[0] in $_->[1]"}},$_ for @r; print "\n";
for my $k (sort { my($x,$y)=map{my $m=0; for(@{$g{$_}}){$m=abs$_->[9] if abs$_->[9]>$m} $m}($a,$b); $y<=>$x || $a cmp $b } keys %g){ mean($k,@{$g{$k}});
  printf "    %-10s %6s  Geant4 %.3e Gy (%d), port %d events: %+6.2f +- %.2f %%, %+4.1f sigma  %s; abandoned %d, dropped %d\n",@$_[2,3,6,4,5,7,8,9,10,11,12] for sort {abs$b->[9]<=>abs$a->[9]} @{$g{$k}} }
