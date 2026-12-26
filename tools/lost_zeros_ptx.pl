#!/usr/bin/perl
# The trace of nvcc 12.9's lost zeros in compiled units (docs/RISK.md V1292): in one basic block an object's word is written whole by a store of 4 bytes or more, and the next word lacks its first
# byte or bytes while a later one of it is written. tools/lost_zeros_src.pl finds the pattern in the source; this one sees what the compiler has made of all the code, also of shapes nobody thought
# of. It does not see a nested struct all of whose flags are lost (3 or fewer): only the source shows that.
#
#   perl tools/lost_zeros_ptx.pl <unit.obj | file.ptx> ...      exit 0: none but the innocent, 1: a place, by name, 2: a unit without PTX or no unit at all
# 4 units at a time, about 10 s each. The PTX goes to a folder below TEMP and is deleted.
use strict; use warnings; use File::Temp qw(tempdir); use File::Basename; use File::Spec; use Cwd qw(abs_path getcwd);

# Innocent places, by function, with the reason. `max`: how many of them a function may have.
my @innocent = (
  { fn => qr/ftf_model_init|3ftf14apply_yourself/, len => 3, max => 2,
    why => 'FtfParameters::enable_diff_dissociation_for_b_greater_10 is set by the constructor alone, and a reaction must not touch it (RISK V104)' },
);

sub scan {
  my ($ptx, $unit) = @_; open my $h, '<', $ptx or return "$unit: $!\n"; my ($fn, %root, %w, %hit) = ('');
  my $flush = sub {
    for my $k (keys %w) { my $b = $w{$k}; my %word = map { int($_ / 4) => 1 } keys %$b;
      for my $q (keys %word) { next if grep { ($b->{ 4 * $q + $_ } // 0) < 4 } 0 .. 3; my $n = 4 * $q + 4; my @m = grep { !exists $b->{ $n + $_ } } 0 .. 3;
        $hit{"$fn\t$n"} //= [scalar @m, $.] if @m && @m < 4 && $m[0] == 0 } } %w = () };
  while (<$h>) {
    if (/^\s*(?:\.weak |\.visible )?\.(?:func|entry)\s*(?:\(.*?\)\s*)?(\S+?)\(?\s*$/) { $flush->(); $fn = $1; %root = (); next }
    if (/^\$L|^\s*(?:\@!?%p\d+ )?bra|^\s*call|^\s*ret;/) { $flush->(); next }
    if (/^\s*add\.[us]64\s+(%\w+), (%\w+), (-?\d+);/) { my $r = $root{$2} || [$2, 0]; $root{$1} = [$r->[0], $r->[1] + $3]; next }
    if (/^\s*(?:mov|cvta)\S*\s+(%rd\d+|%SPL?), (%rd\d+|%SPL?);/) { $root{$1} = $root{$2} || [$2, 0]; next }
    if (/^\s*(?:ld|mul|mad|shl|cvt|or)\S*\s+(%rd\d+),/) { delete $root{$1}; next }
    if (/^\s*st\.(?:volatile\.)?(?:local\.|global\.)?(?:v(\d)\.)?[ubsf](\d+)\s+\[(%\w+)\+?(-?\d*)\]/) {
      my $n = $2 / 8 * ($1 || 1); my $r = $root{$3} || [$3, 0]; my $o = $r->[1] + ($4 || 0); $w{ $r->[0] }{$_} = $n for $o .. $o + $n - 1 }
  }
  $flush->(); my ($out, %used) = ('');
  for (sort keys %hit) { my ($f, $at) = split /\t/; my ($len, $line) = @{ $hit{$_} }; my $ok = 0;
    for my $x (@innocent) { $ok = 1 if $f =~ $x->{fn} && $len == $x->{len} && ++$used{"$f$x->{fn}"} <= $x->{max} }
    $out .= "FAIL  $unit: $f: the first bytes of the word at $at are not written, near line $line of its PTX (docs/RISK.md V1292)\n" unless $ok }
  return $out;
}
my @units = map { File::Spec->rel2abs($_) } @ARGV; my $dir = tempdir('lost_zeros_XXXXXX', TMPDIR => 1, CLEANUP => 1); my $home = getcwd(); my ($at_once, $code) = (4, 0); my %run;
for my $i (0 .. $#units) {
  while (keys %run >= $at_once) { delete $run{ wait() } }
  my $pid = fork() // die "fork: $!\n"; if ($pid) { $run{$pid} = 1; next }
  my $u = $units[$i]; my $unit = basename($u); my $d = "$dir/$i"; mkdir $d; my @ptx = ($u);
  if ($u =~ /\.obj$/i) { chdir $d; system("cuobjdump --extract-ptx all \"$u\" >NUL.txt 2>&1"); @ptx = glob('*.ptx') }
  my $out = @ptx && -s $ptx[0] ? join('', map { scan($_, $unit) } @ptx) : "NO PTX  $unit\n"; chdir $home;
  open my $o, '>', "$dir/$i.txt"; print $o $out; close $o; require POSIX; POSIX::_exit(0);
}
1 while wait() > 0; my $n = 0;
for my $i (0 .. $#units) { my $t = do { local $/; open my $h, '<', "$dir/$i.txt"; $h ? <$h> // '' : "NO ANSWER  $units[$i]\n" }; print $t; $n += () = $t =~ /^FAIL/gm; $code = 2 if $t =~ /^NO /m }
printf "lost_zeros_ptx: %d units, %d places\n", scalar @units, $n; $code = 2 if !@units; exit($code || ($n ? 1 : 0));
