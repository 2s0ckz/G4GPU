# spr.pl <log>...: runs of one beam with seeds of their own: does their spread agree with the error each of them prints?
use strict; my %u=(femtoGy=>1e-15,picoGy=>1e-12,nanoGy=>1e-9,microGy=>1e-6,milliGy=>1e-3);
for my $f (@ARGV){ my(@d,@e,$n); open F,$f or next; while(<F>){ $n=$1 if /^\s*The run consists of (\d+)/; push(@d,$1*$u{$2}/$n),push(@e,$3*$u{$4}/$n) if /^\s*Cumulated dose per run, in scoring volume :\s*(\S+)\s+(\S+)\s+rms\s*=\s*(\S+)\s+(\S+)/ }
 my $k=@d; next if $k<3; my $m=0; $m+=$_/$k for @d; my($s,$p,$c)=(0,0,0); for(0..$#d){ $s+=($d[$_]-$m)**2/($k-1); $p+=$e[$_]**2/$k; $c+=(($d[$_]-$m)/$e[$_])**2 }
 my $r=sqrt($s/$p); my @z=map{sprintf "%+.1f",($d[$_]-$m)/$e[$_]} 0..$#d; printf "%-34s %2d runs of %6d: mean %.4e +- %.2f %%, printed error %.3f %%, spread %.3f %%, ratio %.2f +- %.2f, chi2 %.1f/%d\n   %s\n",$f,$k,$n,$m,100*sqrt($s/$k)/$m,100*sqrt($p)/$m,100*sqrt($s)/$m,$r,$r/sqrt(2*($k-1)),$c,$k-1,"@z" }
