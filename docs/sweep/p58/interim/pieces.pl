# pieces.pl <plan> <tag>: the rows of the plan that have no finished run yet, cut into pieces of at most some 200 s of card. A row in one piece keeps the seeds that
# tools/p27_sweep.ps1 makes from its name; piece k of several has the seeds of "key|port|piece k". Prints: key piece pieces events seed1 seed2 seconds. Shortest rows first.
use strict; my ($plan,$tag)=@ARGV; my %d; open R,"nd/out/runs.csv"; while(<R>){ s{("[^"]*")}{my $q=$1; $q=~tr{,"}{;}d; $q}ge; my @c=split /,/; $d{$c[2]}=1 if ($c[34]//'')=~/^ok/ }
sub fnv{ my $h=2166136261; $h=(($h^$_)*16777619)%4294967296 for unpack 'C*',$_[0]; $h }
my @o; open P,$plan or die; while(<P>){ my($t,$k,$sp,$e,$m,$n,$w)=split; next if $d{$k};
  my $c=int(($w*1.15+199)/200); $c=1 if $c<1; my $each=int($n/$c/1000)*1000; my $rest=$n;
  for my $i (1..$c){ my $ev=$i==$c?$rest:$each; $rest-=$ev; my $a=$c==1?"":"piece $i"; push @o,[$w,$k,$i,$c,$ev,1+fnv("$k|port|$a|a")%2147483646,1+fnv("b|$a|port|$k")%2147483646,int($w*$ev/$n+9)] } }
my %s; for(@o){ die "same seeds" if $s{"$_->[5] $_->[6]"}++; print "@$_[1..7]\n" } 
