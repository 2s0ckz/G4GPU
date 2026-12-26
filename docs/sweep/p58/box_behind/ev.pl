# comparison port - Geant4 of the row "box behind": every run of 4M photons is a batch
use strict; my %d;
for my $f (<g4_*.log>, <port_*.log>) { my ($side,$k)= $f =~ /^(g4|port)_([a-z]+\d+)_/ or next; open my $F,'<',$f; my ($n,%v)=(4e6);
  while(<$F>){ s/\r//;
    if(/^INSIDE (\S+) \+- (\S+), BEHIND (\S+) \+- (\S+)/){ $v{inside}=[$1,$2]; $v{behind}=[$3,$4]; }
    if(/^PARTS (.*)/){ my @p=map{[split /:/]} split ' ',$1; $v{inside}=$p[0]; if(@p==2){$v{behind}=$p[1]} else { for my $i(1..50){ my $g=$i<=5?sprintf("z%02d",$i):sprintf("z%02d-%02d",6+9*int(($i-6)/9),14+9*int(($i-6)/9)); $v{$g}[0]+=$p[$i][0]; $v{$g}[1]+=$p[$i][1]; $v{behind}[0]+=$p[$i][0]; } } }
    if(/^(FORWARD|BACK) (.*)/){ my $w=lc $1; my @a=split ' ',$2; my @s=('g6','g','e-','e+'); for my $i(0..3){ my ($c,$e,$ee)=@a[3*$i..3*$i+2]; next if $c<100; my $q=$c/$n; $v{"$w N $s[$i]"}=[$q,sqrt($q*(1-($i?0:$q))/$n)]; $v{"$w E $s[$i]"}=[$e,sqrt(($ee-($i?0:$e*$e))/$n)]; } }
    if(/^SPEC(\d) (.*)/){ my @h=split ' ',$2; for my $r([0,0],[1,4],[5,9],[10,19],[20,39],[40,59]){ my $c=0; $c+=$_ for @h[$r->[0]..$r->[1]]; next if $c<200; $v{sprintf("spec %s %.1f-%.1f MeV",('','g','e-','e+')[$1],$r->[0]/10,($r->[1]+1)/10)}=[$c/$n,sqrt($c)/$n]; } } }
  push @{$d{$k}{$_}{$side}},$v{$_} for keys %v; }
for my $k (sort keys %d){ my ($c2,$nn)=(0,0); print "== $k\n"; for my $q (sort keys %{$d{$k}}){ my %m; for my $s('g4','port'){ my @r=@{$d{$k}{$q}{$s}||[]}; next unless @r; my ($a,$b)=(0,0); for(@r){$a+=$_->[0]; my $e=$_->[1]; if(!defined $e){$e=0.00064} $b+=$e*$e;} $m{$s}=[$a/@r,sqrt($b)/@r,scalar @r]; }
  next unless $m{g4}&&$m{port}&&$m{g4}[0]>0; next unless $m{g4}[1]+$m{port}[1]>0; my $r=100*($m{port}[0]/$m{g4}[0]-1); my $e=100*sqrt($m{port}[1]**2+$m{g4}[1]**2)/$m{g4}[0]; printf "%-24s G4 %.6g(%d) port %.6g(%d)  %+.3f +- %.3f %%  %+.1f s\n",$q,$m{g4}[0],$m{g4}[2],$m{port}[0],$m{port}[2],$r,$e,$r/$e; $c2+=($r/$e)**2; $nn++ } }
