# perl compare.pl <a.txt> <b.txt>: the settings that differ between two outputs of settings.exe - name, old -> new, and where
my @f; for my $k (0,1) { open F, $ARGV[$k]; while(<F>){ s/\r?\n//; my($w,$n,$v)=split /\t/,$_,3; my $q="$w\t$n"; $q.="#".++$c[$k]{$q} if exists $f[$k]{$q}; $f[$k]{$q}=$v; } close F; }
my %g; for my $q (keys %{$f[0]}, grep { !exists $f[0]{$_} } keys %{$f[1]}) { my($a,$b)=map { exists $f[$_]{$q} ? $f[$_]{$q} : "(absent)" } 0,1; next if $a eq $b; my($w,$n)=split /\t/,$q,2; my($p,$r)=split /\//,$w,2; $r//=""; $r=~s/^\Q$p\E(Inelastic)/X$1/; push @{$g{"$n\t$a -> $b"}{$r}}, $p; }
# One line for each object and setting, so that a line read alone still says whose it is.
for my $k (sort keys %g) {
  my ($n, $v) = split /\t/, $k, 2;
  for my $r (sort keys %{$g{$k}}) { print "$n\t$v\t", ($r eq "" ? "" : "$r of "), join(" ", sort @{$g{$k}{$r}}), "\n"; }
}
