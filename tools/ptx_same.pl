#!/usr/bin/perl
# perl tools/ptx_same.pl <a.ptx> <b.ptx>: is it the same program? Prints "same" or the first lines that differ; exit code 0 or 1. For tools/reuse_unit.sh.
#
# Put aside, because it makes no other machine code or none that means anything else:
#   white space and comments          the PTX inside an object has lost them
#   the numbers of local constants    name$123: a count over all that the front end has read
#   the numbers of registers          counted anew in each function in the order in which they come. Two compiles of int_atrest had two constants in %fd12776 and %fd12777 the other way
#                                     round. One to one, so what is computed is the same; the declared counts are compared.
# Everything else must agree to the letter, also the id that nvcc gives each compile and puts into the names of file-scope variables and of all in a namespace without a name:
# the host half registers kernels and variables by those names. So the second compile is to be given the id of the first (tools/reuse_unit.sh).
use strict; use warnings;
sub lines {
  my ($file) = @_; my (%const, %reg, $k, %n, @out); $k = 0;
  open my $h, '<:raw', $file or die "ptx_same: $file\n";
  while (<$h>) {
    s/\0//g; s{//.*}{}; s/\s+//g; next unless length;
    if (/^\{/ || /^(\.visible|\.weak)?\.(entry|func)/) { %reg = (); %n = (); }
    s{([A-Za-z_])\$(\d+)(?=\W|$)}{ $const{$2} //= ++$k; "$1\$n$const{$2}" }ge;
    s{%([a-z]+)(\d+)}{ $reg{"$1$2"} //= ++$n{$1}; "%$1n" . $reg{"$1$2"} }ge;
    push @out, $_;
  }
  die "ptx_same: $file is no PTX\n" unless grep { /^\.target/ } @out[0 .. ($#out < 20 ? $#out : 20)];
  return \@out;
}
my ($a, $b) = map { lines($_) } @ARGV[0, 1];
my $other = 0;
if (join('', @$a) eq join('', @$b)) { print "same, ", scalar(@$a), " lines\n"; exit 0 }
for my $i (0 .. ($#$a > $#$b ? $#$a : $#$b)) {
  my ($x, $y) = ($a->[$i] // '', $b->[$i] // ''); next if $x eq $y;
  print "line ", $i + 1, ": ", substr($x, 0, 150), "\n   now: ", substr($y, 0, 150), "\n" if $other++ < 2;
}
print "$other lines differ (after the first, a line more or less counts all that follow)\n"; exit 1;
