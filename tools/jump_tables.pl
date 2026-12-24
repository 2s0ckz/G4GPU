#!/usr/bin/perl
# jump_tables.pl <object or program...>: does every jump table in the finished code hold the places the compiler meant? (docs/RISK.md V942)
#
# ptxas makes a table of places out of a `switch` and puts it into the kernel's bank of constants. Where it works function by function and the
# bank would be over 64 KB, ptxas and nvlink 12.9 lay the functions' constants on top of one another and some tables are read at the wrong
# place, without a word. The compiler also lists each jump's true targets in the code (EIATTR_INDIRECT_BRANCH_TARGETS), so table and
# list can be compared: every entry must be on the list, and every place on the list must be in the table.
#
# One line per cubin; exit code 1 if a table is wrong or a jump could not be read. Needs cuobjdump, and nvdisasm, which the smaller CUDA packages
# leave out: without it, or where it cannot read a file at all, the check says NOT RUN and ends with 0 (build_all.bat); users have tools/unit_check.ps1, which needs neither.
# nvdisasm may be older than the toolkit, if it knows the card. NVDISASM names it by hand.
use strict; use warnings; use File::Temp qw(tempdir); use File::Basename; use File::Glob qw(bsd_glob); use Cwd qw(getcwd);

my $nvd = $ENV{NVDISASM};
if (!$nvd) { for my $p (split /;|(?<=[^:]):(?=\/)/, $ENV{PATH}) { my $q = "$p/nvdisasm.exe"; if (-f $q) { $nvd = $q; last } } }
if (!$nvd) { my $r = $ENV{ProgramFiles} || 'C:/Program Files'; $r =~ s{\\}{/}g; my $v = sub { $_[0] =~ m{/v(\d+)\.(\d+)/} ? $1 * 1000 + $2 : 0 }; my @c = sort { $v->($b) <=> $v->($a) } bsd_glob("$r/NVIDIA GPU Computing Toolkit/CUDA/v*/bin/nvdisasm.exe"); $nvd = $c[0]; }
if (!$nvd) { print "jump tables: NOT RUN, there is no nvdisasm on this machine\n"; exit 0 }

my $failed = 0;
for my $file (@ARGV) {
  -f $file or die "jump tables: no $file\n";
  my $full = $file; $full =~ s{\\}{/}g; $full = getcwd() . "/$full" unless $full =~ m{^(/|[A-Za-z]:)}; $full =~ s{^/([a-z])/}{$1:/};  # cuobjdump is a Windows program
  my $dir = tempdir(CLEANUP => 1); my $here = getcwd();
  chdir $dir; my $said = `cuobjdump -xelf all "$full" 2>&1`; if ($?) { print "jump tables: cuobjdump on $file: $said\n"; exit 1 } my @cubin = sort glob "*.cubin"; my $k = 0;
  for my $c (@cubin) { ++$k; $failed += check(basename($file =~ s{\\}{/}gr) . (@cubin > 1 ? " $k" : ''), $c); unlink $c }
  if (!@cubin) { print "jump tables: ", basename($file), ": no finished code\n" }
  chdir $here;
}
exit($failed ? 1 : 0);

sub check {
  my ($name, $cubin) = @_;
  open my $h, '<', $cubin or die; binmode $h; my $e = do { local $/; <$h> }; close $h;
  my ($so) = unpack 'Q<', substr($e, 40, 8); my ($es, $n, $sx) = unpack 'v3', substr($e, 58, 6);
  my @s = map { [unpack 'V V Q< Q< Q< Q<', substr($e, $so + $_ * $es, 40)] } 0 .. $n - 1; my %bank; my ($functions, $seen) = (0, 0);
  for my $s (@s) { my $x = unpack 'Z*', substr($e, $s[$sx][4] + $s->[0], 20000); $bank{$1} = substr($e, $s->[4], $s->[5]) if $x =~ /^\.nv\.constant2\.(.*)/; ++$functions if $x =~ /^\.text\./ }
  my ($right, $wrong, $unread, $incode) = (0, 0, 0, 0); my ($fn, @window, %place, @pending, @jump); my @text;
  my $close = sub {
    for my $j (@jump) {
      my ($at, $b, $last, $targets) = @$j; my %want = map { defined $place{$_} ? ($place{$_} => 1) : () } @$targets; my $good = 0;
      if (!defined $b) {  # the row behind the jump
        my @row = map { hex($at) + 16 * $_ } 1 .. $last + 1; $good = @row == keys %want && !grep { !$want{$_} } @row; ++$incode if $good;
      }
      else {
        for my $k (defined $bank{$fn} ? $bank{$fn} : values %bank) {  # a called function reads the bank of the kernel it was linked to
          my (%have, $all); $all = 1;
          for my $i (0 .. $last) { my $p = $b + 4 * $i; my $v = $p >= 0 && $p + 4 <= length $k ? unpack('V', substr($k, $p, 4)) : -1; $all = 0 if !$want{$v}; $have{$v} = 1 }
          $good = 1 if $all && keys %have == keys %want;
        }
      }
      if ($good) { ++$right } else { ++$wrong; push @text, sprintf("    wrong: the jump at %s of %s", $at, substr($fn, 0, 120)) if @text < 5 }
    }
    @jump = (); %place = ();
  };
  open my $d, '-|', "\"$nvd\" -c $cubin 2>nvdisasm.err" or die;
  while (<$d>) {
    s/\r//;
    if (/^\.text\.(\S+):/) { $close->() if defined $fn; $fn = $1; ++$seen; @window = (); @pending = (); next }
    if (/^(\.L_x_\d+):/) { push @pending, $1; next }
    next unless defined $fn && m{/\*([0-9a-f]+)\*/};
    my $a = $1; $place{$_} = hex $a for @pending; @pending = (); push @window, $_; shift @window if @window > 400;
    next unless /BRX (R\d+)/;
    # Back along the register, instruction by instruction: the jump's place comes from the bank (LDC), or it is 16 bytes times the index and the
    # jump lands on a row of BRA's right behind itself; the index is held below its limit by a SEL. Anything else is not read, and that fails.
    my $reg = $1; my ($offset, $row, $last, $add) = (undef, 0, undef, 0);
    for (reverse @window[0 .. $#window - 1]) {
      next unless m{\*/\s+([A-Z][\w.]*) \Q$reg\E(?:\.reuse)?, (.*?) ;};  # an instruction without a condition that writes it
      my ($op, $from) = ($1, $2); $from =~ s/\.reuse//g;
      if (!defined $offset && !$row) {
        if ($op eq 'LDC' && $from =~ /^c\[0x2\]\[(R\d+)(?:([+-]{1,2})0x([0-9a-f]+))?\]$/) { my ($sign, $v) = ($2 // q(), $3 // 0); $reg = $1; $offset = hex $v; $offset = -$offset if $sign =~ /-/; next }
        if ($op eq 'IMAD.SHL.U32' && $from =~ /^(R\d+), 0x10, RZ$/ or $op eq 'SHF.L.U32' && $from =~ /^(R\d+), 0x4, RZ$/) { $reg = $1; $row = 1; next }
        last;
      }
      if ($op eq 'SEL' && $from =~ /^R\w+, (0x[0-9a-f]+), /) { $last = hex $1; last }
      if ($op eq 'IADD3' && $from =~ /^(R\d+), (-?)0x([0-9a-f]+), RZ$/) { $reg = $1; $add += ($2 ? -1 : 1) * hex $3; next }
      if ($op eq 'IMAD.SHL.U32' && $from =~ /^(R\d+), 0x4, RZ$/ || $op eq 'SHF.L.U32' && $from =~ /^(R\d+), 0x2, RZ$/ || $op eq 'MOV' && $from =~ /^(R\d+)$/ ||
          $op eq 'IMAD.MOV.U32' && $from =~ /^RZ, RZ, (R\d+)$/) { $reg = $1; next }
      last;
    }
    my ($t) = /BRANCH_TARGETS ([^"]+)"/;
    if (!defined $last || !$t) { ++$unread; push @text, "    not read: the jump at $a of " . substr($fn, 0, 120) if @text < 5; next }
    push @jump, [$a, $row ? undef : $offset + $add, $last, [split /,/, $t]];
  }
  $close->() if defined $fn;
  my $closed = close($d);
  if ($functions && !$seen) {  # an nvdisasm older than the card reads nothing: that is no wrong table
    my $m = ''; if (open my $q, '<', 'nvdisasm.err') { $m = <$q> // ''; $m =~ s/\s+$// }
    print "  NOT RUN $name: $nvd could not read it: $m\n"; return 0;
  }
  my $ok = $closed && $seen == $functions;  # every function of the file was read
  if ($ok && !$functions) { print "  ok   $name: no functions\n"; return 0 }
  if (!$ok) { open my $q, '<', 'nvdisasm.err'; my $m = <$q> // ''; $m =~ s/\s+$//; push @text, "    nvdisasm: $m ($seen of $functions functions read)" }
  my $bytes = 0; $bytes = length $_ > $bytes ? length $_ : $bytes for values %bank;
  printf "  %-4s %-42s %5d jump tables right, %d wrong, %d not read; %d of them in the code; constants %d B\n", ($ok && !$wrong && !$unread ? 'ok' : 'FAIL'), $name, $right, $wrong, $unread, $incode, $bytes;
  print "$_\n" for @text;
  return !$ok || $wrong || $unread ? 1 : 0;
}
