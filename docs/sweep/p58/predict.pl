# perl predict.pl [off] (in this directory): each row's predicted shift, written BEFORE the fixed port ran.
#   R = sum of E* of long-lived residuals / dose, Geant4, same events (V1082)       r runs of fault_runs.txt
#   K = Geant4's dose with PreCompound kaons / its stored row - 1 (V1081)           rk runs, kaon and hyperon beams
#   S = the same fault through SECONDARY kaons and hyperons: their inelastic interactions below 6 GeV in
#       the scoring volume x the extra deposit of one, taken from the 1 GeV kaon rows; error 40%, by judgement
#   I = Geant4's dose without its hadronic integral approach / with it - 1: P52's change, on the same build (i runs)
#   0 and P runs: new Geant4 and port events (P59 reseed.csv, and P58) pooled with the stored rows.
#   D = the refusals' deposit in the scoring volume (V1085): between 0 and all of it, so half +- half/sqrt3
# port change = -(R+K+I+S+D). predicted vs G4 = P59's deviation + that. need = port events for an error of a
# third of the shift. "off": every row outside lead with R above 0.1%.
use strict; my %u=(femtoGy=>1e-15,picoGy=>1e-12,nanoGy=>1e-9,microGy=>1e-6,milliGy=>1e-3,Gy=>1);
my %rho=(G4_Pb=>11.35,G4_WATER=>1,G4_BONE_COMPACT_ICRU=>1.85,G4_Al=>2.699,G4_POLYETHYLENE=>0.94,G4_AIR=>0.00120479);
my (%n59,%g,%o,%disp,%rate,%q,%nstr); open my $f,'<','../p27/rerun/compare.csv' or die; <$f>;
while(<$f>){ my @c=map{s/"//gr} split /,/; $n59{$c[1]}=$c[4]; $rate{$c[1]}=$c[6]; }
open $f,'<','../p27/rerun/runs.csv' or die; <$f>;
while(<$f>){ my @c=split/,/; my($s,$k,$n,$d,$r)=@c[0,2,8,9,10]; next unless $d && $r; $g{$k}=[$n,$d,$r] if $s eq 'box' && (!$g{$k}||$n>$g{$k}[0]);
  if($s eq 'port' && $n==($n59{$k}//-1)){ $o{$k}=[$n,$d,$r]; $disp{$k}=0; $disp{$k}+=$1 while /\d+ ([0-9.e+]+) MeV WHERE: of the refused/g; } }
open $f,'<','fault_runs.txt' or die; while(<$f>){ s/\r//; my($k,$n,$fl)=split; my($d,$du,$e,$eu)=/volume :\s*(\S+)\s+(\S+)\s+rms\s*=\s*(\S+)\s+(\S+)/;
  my($x,$xe)=/extra_Gy (\S+) rms_Gy (\S+)/; push @{$q{$k}{$fl}},[$n,$d*$u{$du},$e*$u{$eu},$x//0,$xe//0]; if($fl eq 'r' && /strangeInelastic (\d+)/){ $nstr{$k}[0]+=$1; $nstr{$k}[1]+=$n; } }
sub pool { my($a,$b,$c,$n,$v)=(0)x5; for(@_){$n+=$_->[0];$a+=$_->[1];$v+=$_->[2]**2;$b+=$_->[3];$c+=$_->[4]**2} ($n,$a,$v,$b,$c) }
# the electromagnetic half of the integral approach: runs with flag e, or pairs with the same seeds (em_pairs.txt)
my %emp; if(open my $z,"<","em_pairs.txt"){ while(<$z>){ $emp{"$1_G4_Pb"}=[$2,$3] if /^(\S+)\s.*:\s*([+-][\d.]+) \+- ([\d.]+)%/ } }
my $off=(($ARGV[0]//'') eq 'off'); my(%row,@k1);
for my $k (keys %q){ next unless $q{$k}{r}||$q{$k}{rk}; my($n,$a,$v,$b,$c)=pool(@{$q{$k}{r}||$q{$k}{rk}}); my %r=(R=>100*$b/$a,Re=>100*sqrt($c)/$a,K=>0,Ke=>0,I=>0,Ie=>0,S=>0,Se=>0,E=>0,Ee=>0);
  my $G=$g{$k}; my($gd,$ge)=$G?($G->[1]/$G->[0],$G->[2]/$G->[1]):($a/$n,sqrt($v)/$a); $r{gd}=$gd;
  my @z=@{$q{$k}{0}||[]}; if(@z){ my($zn,$za,$zv)=pool(@z); my $w1=1/$ge**2; my $w2=$za**2/$zv; $gd=($gd*$w1+$za/$zn*$w2)/($w1+$w2); $ge=1/sqrt($w1+$w2); $r{gd}=$gd; }
  if($q{$k}{P} && $o{$k}){ my($pn,$pa,$pv)=pool(@{$q{$k}{P}}); $o{$k}=[$o{$k}[0]+$pn,$o{$k}[1]+$pa,sqrt($o{$k}[2]**2+$pv)]; }
  if($q{$k}{i}){ my($m,$d,$w)=pool(@{$q{$k}{i}}); $r{I}=100*($d/$m/$gd-1); $r{Ie}=100*sqrt($w/$d**2+$ge**2); }
  if($q{$k}{e}){ my($m,$d,$w)=pool(@{$q{$k}{e}}); $r{E}=100*($d/$m/$gd-1); $r{Ee}=100*sqrt($w/$d**2+$ge**2); } if(my $e=$emp{$k}){ @r{qw(E Ee)}=@$e; }
  if($q{$k}{rk}){ my($m,$d,$w)=pool(@{$q{$k}{rk}}); $r{K}=100*($d/$m/$gd-1); $r{Ke}=100*sqrt($w/$d**2+$ge**2); push @k1,$k if $k=~/^kaon._1000_G4_Pb/ && $nstr{$k}; }
  if(my $P=$o{$k}){ $r{dev}=100*($P->[1]/$P->[0]/$gd-1); $r{pe}=100*$P->[2]/$P->[1]; $r{de}=sqrt($r{pe}**2+(100*$ge)**2); $r{N}=$P->[0];
    my($mat)=$k=~/(G4_\w+)/; $r{D}=50*($disp{$k}//0)*1.602177e-13/(0.936*$rho{$mat})/$P->[1]; $r{De}=$r{D}/sqrt 3; }
  $row{$k}=\%r; }
my($x,$xn)=(0,0); for(@k1){ my $per=$nstr{$_}[0]/$nstr{$_}[1]; $x+=$row{$_}{K}/100*$row{$_}{gd}/$per; $xn++; } # Gy of one strange interaction
for my $k (keys %row){ my $r=$row{$k}; if($xn && $nstr{$k} && !$q{$k}{rk}){ $r->{S}=100*$x/$xn*$nstr{$k}[0]/$nstr{$k}[1]/$r->{gd}; $r->{Se}=0.4*$r->{S}; }
  $r->{c}=$r->{R}+$r->{K}+$r->{I}+$r->{S}+$r->{E}+($r->{D}//0); $r->{ce}=sqrt($r->{Re}**2+$r->{Ke}**2+$r->{Ie}**2+$r->{Se}**2+$r->{Ee}**2+($r->{De}//0)**2); }
printf "%-36s %-15s %-14s %-13s %-13s %-13s %-13s %-6s| %-15s| %-22s| %s\n",'row, all in %','P59 port vs G4','R: levels','K: beam','I: P52','S: secondary','E: EM half','D','port change','predicted vs G4','need, port events';
my %S; for my $k (sort { ($a=~/_([\d.]+)_G4/)[0] <=> ($b=~/_([\d.]+)_G4/)[0] || $a cmp $b } keys %row){ my $r=$row{$k}; my $lead=$k=~/^(?!z_).*_(\d+)_G4_Pb/; my $E=$1; my $L=($k=~/^(pi|kaon|proton|anti|neutron|deuteron|triton)/ && $lead);
  next if $off ? $lead||$r->{R}<0.1 : !$lead && $k!~/^omega|^z_kaon|^z_neutron_10_/; my $e=defined $r->{dev}?sqrt($r->{de}**2+$r->{ce}**2):0; my $need=$r->{N}&&$r->{c}>0.02?$r->{N}*($r->{pe}/($r->{c}/3))**2:0;
  printf "%-36s %+6.2f +- %.2f %6.3f +- %.3f %5.2f +- %.2f %5.2f +- %.2f %5.2f +- %.2f %5.2f +- %.2f %5.3f | %+5.2f +- %.2f | %+5.2f +- %.2f (%+.1f s) | %s\n",$k,$r->{dev}//0,$r->{de}//0,@$r{qw(R Re K Ke I Ie S Se E Ee)},$r->{D}//0,-$r->{c},$r->{ce},($r->{dev}//0)-$r->{c},$e,$e?(($r->{dev}//0)-$r->{c})/$e:0,$need?sprintf('%.1fM, %.0f min',$need/1e6,$need/($rate{$k}||1e9)/60):'-';
  if($L && defined $r->{dev}){ my $w=1/$r->{de}**2; my $s=$S{$E}||=[0,0,0,0]; $s->[0]+=$w; $s->[1]+=$w*$r->{dev}; $s->[2]+=$w*($r->{dev}-$r->{c}); $s->[3]+=($w*$r->{ce})**2; } }
for(sort{$a<=>$b}keys %S){ my @s=@{$S{$_}}; my($e1,$e2)=(1/sqrt $s[0],sqrt(1/$s[0]+$s[3]/$s[0]**2)); printf "lead, %5d MeV: weighted mean %+.2f +- %.2f before, predicted %+.2f +- %.2f after (%.1f s)\n",$_,$s[1]/$s[0],$e1,$s[2]/$s[0],$e2,$s[2]/$s[0]/$e2; }
