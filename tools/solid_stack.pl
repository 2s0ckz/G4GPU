#!/usr/bin/perl
# solid_stack.pl <solid_stack.hh> <unit.obj ...>: the device stack that finished kernels need for boolean solids inside boolean solids, against what
# host/solid_stack.hh reserves (docs/RISK.md V1262).
#
# ptxas cannot add the frames of the distance routines up, for they call themselves, and says nothing about it. So it is done here: every function's frame out of
# the object (cuobjdump -elf), who calls whom out of its PTX, and the dearest way down through 0 to 4 nested booleans. One level down is a step from
# boolean_dist to an operand's distance, from inside_local to an operand, or from boolean_safety to an operand or its side. Any other function that comes to call itself is refused, not guessed at.
#
# An object that does not name the routines is passed over. Six objects at a time. One line for each kernel that walks solids; exit code 1 if one needs more
# than is reserved or if nothing could be read. Needs cuobjdump, and the PTX in the object.
use strict; use warnings; no warnings 'recursion';
my $head = shift or die "usage: solid_stack.pl <solid_stack.hh> <unit.obj ...>\n";
open my $h, '<', $head or die "$head: $!\n"; my $text = do { local $/; <$h> };
my ($base, $per) = $text =~ /kStackForSolids = (\d+), kStackPerBoolean = (\d+)/ or die "$head: no rule in it\n";
my @reserved = map { $_ ? $base + $per * $_ : 16384 } 0 .. 4;

# The kernels of one object, a line each; the first word is ok or FAIL.
sub look {
  my ($obj) = @_;
  my (%frame, %calls, %entry, $f, $open);
  open my $e, '-|', "cuobjdump -elf \"$obj\"" or die "cuobjdump: $!\n";
  while (<$e>) {
    next unless /function:\s*(\S+?)\(0x[0-9a-f]+\)\s+frame.size:\s*0x([0-9a-f]+)/i;
    my ($n, $v) = ($1, hex $2);
    $n =~ s/^\$.*\$(?=_)//;  # $kernel$function: a copy that belongs to one kernel
    $frame{$n} = $v if $v > ($frame{$n} // -1);
  }
  my $p; my $ptx = $obj;  # a cubin has no PTX in it: then of the .ptx beside it, to look at one unit alone
  if ($ptx =~ s/\.cubin$/.ptx/) { open $p, "<", $ptx or die "$ptx: $!\n" }
  else { open $p, "-|", "cuobjdump --dump-ptx \"$obj\"" or die "cuobjdump: $!\n" }
  while (<$p>) {
    if (/^\s*(?:\.visible |\.weak |\.globl )*\.(func|entry)\b(.*)/) {
      my ($k, $r) = ($1, $2); $r =~ s/^\s*\(.*?\)\s*//;
      if ($r =~ /^\s*([\w\$]+)/) { $f = $1; $open = 0 } else { $f = ''; $open = 1 }
      $entry{$f} = 1 if $k eq 'entry';
    } elsif ($open && /^\s*\)?\s*([A-Za-z_\$][\w\$]+)/) { $f = $1; $open = 0 }
    elsif (/^\s*(?:\@\S+\s+)?call/) {
      my $l = $_;
      while ($l !~ /;/) { my $m = <$p>; last unless defined $m; $l .= $m }
      $calls{$f}{$1} = 1 if $l =~ /call(?:\.uni)?\s*(?:\([^)]*\)\s*,)?\s*([\w\$]+)/;
    }
  }
  return "FAIL $obj: no frames or no PTX in it\n" if !%frame || !%entry;
  my (%need, %on, %seen, $deepest, $walks);
  $walks = sub {
    my ($x) = @_; return $seen{$x} if exists $seen{$x}; $seen{$x} = 0;
    return $seen{$x} = ($x =~ /geom12boolean_dist|geom12inside_local|geom14boolean_safety/ || grep { $walks->($_) } keys %{$calls{$x} || {}}) ? 1 : 0;
  };
  $deepest = sub {
    my ($x, $left) = @_; return $need{"$x $left"} if exists $need{"$x $left"};
    die "FAIL $obj: $x calls itself on a way that tools/solid_stack.pl does not know\n" if $on{"$x $left"}; $on{"$x $left"} = 1;
    my $most = 0;
    for my $y (keys %{$calls{$x} || {}}) {
      my $down = ($x =~ /geom12boolean_dist/ && $y !~ /geom12inside_local/) || ($x =~ /geom12inside_local/ && $y =~ /geom\d+inside/)
        || ($x =~ /geom14boolean_safety/ && $y =~ /geom14boolean_safety|geom13operand_holds/);
      next if $left == 0 && ($down || $y =~ /geom12boolean_dist|geom14boolean_safety/);
      my $n = $deepest->($y, $left - ($down ? 1 : 0)); $most = $n if $n > $most;
    }
    $on{"$x $left"} = 0; return $need{"$x $left"} = $most + ($frame{$x} // 0);
  };
  my $out = '';
  for my $k (sort keys %entry) {
    next unless $walks->($k);
    my @n = map { $deepest->($k, $_) } 0 .. 4;
    my ($name) = $k =~ /host\d+([a-z_]+?)I/; $name //= $k; my ($kind) = $k =~ /ParticleTypeE(\d+)/;
    $out .= sprintf "%s %s%s: %s B for 0 to 4 booleans, reserved %s\n", (grep { $n[$_] > $reserved[$_] } 0 .. 4) ? 'FAIL' : 'ok  ', $name, defined $kind ? " $kind" : '', join(' ', @n), join(' ', @reserved);
  }
  return $out;
}

my (@todo, @running); my ($bad, $kernels, $others) = (0, 0, 0);
for my $obj (@ARGV) {
  open my $o, '<:raw', $obj or die "$obj: $!\n"; my $all = do { local $/; <$o> };
  if (index($all, 'geom12boolean_dist') >= 0 || index($all, 'geom12inside_local') >= 0) { push @todo, $obj } else { ++$others }
}
while (@todo || @running) {
  while (@todo && @running < 6) {
    my $obj = shift @todo; my $pid = open my $c, '-|'; die "fork: $!\n" unless defined $pid;
    if (!$pid) { my $r = eval { look($obj) }; print defined $r ? $r : $@ || "FAIL $obj\n"; exit 0 }
    push @running, $c;
  }
  my $c = shift @running; my $got = 0;
  while (<$c>) { print "  $_"; ++$got; ++$kernels if /^ok|^FAIL run/; ++$bad if !/^ok/ }
  if (!$got) { print "  FAIL: an object that names the routines, and no kernel that calls them\n"; ++$bad }
  close $c;
}
if ($bad || !$kernels) { print "solid_stack: ", $bad ? "$bad line(s) above are not right" : "no kernel found that walks solids", " (docs/RISK.md V1262)\n"; exit 1 }
print "solid_stack: $kernels kernels walk solids and have the stack for 4 nested booleans; $others objects have none\n";
