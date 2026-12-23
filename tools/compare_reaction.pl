#!/usr/bin/perl
# P58 (docs/RISK.md V1080): joins ref/reaction's output and tests/tool_reaction_tape's, one block a case.
#
#   perl tools/compare_reaction.pl <geant4.csv> <port.csv> [min sigma to print, default 0]
#   perl tools/compare_reaction.pl -xs <geant4.csv.xs> <port.csv.xs>
#
# The error of a mean comes from the per-event sums of squares on each side.
use strict; use warnings;
my %name = (22=>'gamma',11=>'e-',2112=>'n',2212=>'p',211=>'pi+',-211=>'pi-',111=>'pi0',321=>'K+',
  -321=>'K-',130=>'K0L',310=>'K0S',3122=>'lambda',3222=>'sigma+',3212=>'sigma0',3112=>'sigma-',
  1000010020=>'d',1000010030=>'t',1000020030=>'He3',1000020040=>'alpha',
  1=>'heavy',2=>'heavy A | Z',3=>'n(E*>1keV) | E*',0=>'n_sec | edep',4=>'- | KE charged',13=>'mu-');
if (@ARGV && $ARGV[0] eq '-xs') {
  my (%g, %w, %n); open my $f, '<', $ARGV[1] or die $!; <$f>;
  while (<$f>) { chomp; my @c = split /,/; $g{"$c[0],$c[1],$c[2],".sprintf('%.6e',$c[3])} = $c[4]; }
  open my $p, '<', $ARGV[2] or die $!; <$p>; my %gn;
  my @rows;
  while (<$p>) { chomp; my @c = split /,/; my $k = "$c[0],$c[1],$c[2],".sprintf('%.6e',$c[3]);
    next unless exists $g{$k}; push @rows, [$c[0],$c[1],$c[2],$c[3],$g{$k},$c[4]]; }
  # Geant4's column is macroscopic (its material's own density): one scale per element, the median
  # ratio over every process and species, which a wrong cross section cannot follow.
  my %r; for (@rows) { push @{$r{$_->[2]}}, $_->[4]/$_->[5] if $_->[5] > 0 && $_->[4] > 0; }
  my %s; for my $z (keys %r) { my @v = sort { $a <=> $b } @{$r{$z}}; $s{$z} = $v[@v/2]; }
  for (@rows) { my ($pdg,$pr,$z,$e,$a,$b) = @$_; next unless $s{$z}; $b *= $s{$z};
    my $m = $a > $b ? $a : $b; next unless $m > 0; my $d = abs($a-$b)/$m; my $k = "$pdg $pr";
    $n{$k}++; if (!$w{$k} || $d > $w{$k}[0]) { $w{$k} = [$d,$z,$e,$a,$b]; } }
  printf "%-22s %5d points, worst relative %.2e at Z %d, %.4g MeV (G4 %.6g, port %.6g /mm)\n",
    $_, $n{$_}, @{$w{$_}} for sort keys %n;
  exit 0;
}
my $min = $ARGV[2] // 0;
sub rd { my %d; open my $f, '<', $_[0] or die "$_[0]: $!"; <$f>;
  while (<$f>) { chomp; my @c = split /,/; $d{$c[0]}{h} = "$c[1] pdg $c[2] T $c[3] Z $c[4]";
    $d{$c[0]}{N} = $c[5]; $d{$c[0]}{none} = $c[6]; $d{$c[0]}{k}{$c[7]} = [@c[8..11]]; } return \%d; }
my ($g, $p) = (rd($ARGV[0]), rd($ARGV[1]));
sub ms { my ($r, $i, $N) = @_; return (0,0) unless $r && $N; my $m = $r->[$i]/$N;
  my $v = ($r->[$i+1]/$N - $m*$m)/$N; return ($m, $v > 0 ? $v : 0); }
for my $id (sort { $a <=> $b } keys %$g) {
  next unless $p->{$id}; my ($ga, $pb) = ($g->{$id}, $p->{$id});
  printf "\ncase %d %s: G4 %d (%d none), port %d (%d none)\n", $id, $ga->{h}, $ga->{N}, $ga->{none}, $pb->{N}, $pb->{none};
  my %k = map { $_ => 1 } (keys %{$ga->{k}}, keys %{$pb->{k}});
  for my $k (sort { $a <=> $b } keys %k) {
    my @l;
    for my $i (0, 2) { my ($x,$vx) = ms($ga->{k}{$k},$i,$ga->{N}); my ($y,$vy) = ms($pb->{k}{$k},$i,$pb->{N});
      my $z = ($vx+$vy) > 0 ? ($y-$x)/sqrt($vx+$vy) : 0; push @l, [$x,$y,$z]; }
    next if $k == 3 && $l[0][0] == 0 && $l[0][1] == 0;   # no level: E* is a 1e-8 MeV mass subtraction
    next if abs($l[0][2]) < $min && abs($l[1][2]) < $min;
    printf "  %-16s n %10.4f %10.4f %+7.1f   KE %11.4f %11.4f %+7.1f%s\n", $name{$k} // $k,
      @{$l[0]}, @{$l[1]}, (abs($l[0][2]) > 4 || abs($l[1][2]) > 4) ? '  <<' : '';
  }
}
