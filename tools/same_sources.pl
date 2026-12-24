#!/usr/bin/perl
# Were the objects of one link made from the same sources?
#
#   perl tools/same_sources.pl stamp [-since <file>] <X.obj ...>   right after each compile: X.from, a hash of every file of
#                                       this project that nvcc read for X (its own list, X.d, which build_engine_unit.bat writes)
#   perl tools/same_sources.pl check [-allow <file>=<why>]... <X.obj ...>   before a link of these objects
#
# WHY. On the night of 2026-12-23 two test programs were linked from objects of different hours. In one, two hadron units
# were older than the counts that every step kernel now makes; an e+ of 100 MeV frees a proton now and then, the old kernel
# stepped it and said nothing, and the run stopped with one track in two million missing that was never lost. In the other a
# repair seemed not to work, because the object that held it was from before. No size had changed, so the layout tag
# (core/layout_tag.cuh) could say nothing, and tools/freshness.ps1 is asked by build_engine.bat only, not by a link made by hand.
#
# WHAT IS ASKED. Not whether an object is up to date with the tree, which may have moved on during hours of compiling, but
# whether the objects agree with EACH OTHER: a file that two of them read must have been the same file. By content and not by
# date: a merge touches dates, and objects come from other folders and other worktrees. Line ends do not count.
#
# A file that differs and does not matter is let through by its name and a reason, and both are printed with the link.
use strict; use warnings; use Digest::SHA;

my $mode = shift // '';
my (%allow, $since, @objs);
while (@ARGV) {
  my $a = shift;
  if ($a eq '-since') { $since = shift; }
  elsif ($a eq '-allow') { my ($f, $why) = split /=/, shift, 2; die "same_sources: -allow $f needs a reason\n" unless $why; $allow{$f} = $why; }
  else { push @objs, $a; }
}
die "usage: same_sources.pl stamp|check <X.obj ...>\n" unless $mode =~ /^(stamp|check)$/ && @objs;

sub beside { my ($o, $ext) = @_; $o =~ s/\.obj$/$ext/; return $o; }
sub slurp { my $f = shift; open my $h, '<:raw', $f or return undef; local $/; return scalar <$h>; }

# Path on disk by its name in the project: src/..., hybrid/..., tests/... of whatever folder was compiled. The compiler's and
# CUDA's own headers are not the project's; the recipe names the compiler.
sub sources {
  my $d = slurp(beside($_[0], '.d')) // return ();
  $d =~ s/\r//g; $d =~ s/\\\n/\n/g; $d =~ s/^.*?\.obj\s*:\s*//s;
  my %f;
  for my $p (split /\n/, $d) {
    $p =~ s/^\s+|\s+$//g; $p =~ s/\\ /\0/g;
    for my $q (split / +/, $p) {
      $q =~ tr/\0\\/ \//; 1 while $q =~ s{[^/]+/\.\./}{};
      $f{$2} = $q if $q =~ m{^(.*/)?((?:src|hybrid|tests|examples)/.+)$};
    }
  }
  return %f;
}

my $bad = 0;
if ($mode eq 'stamp') {
  my $t0 = defined $since ? (stat $since)[9] // die "same_sources: no $since\n" : undef;
  for my $o (@objs) {
    my $from = beside($o, '.from'); unlink $from;
    my %f = sources($o);
    if (!-s $o || !%f) { print "$o: no object, or no list of its sources\n"; $bad = 1; next; }
    if ((stat $o)[9] < (stat beside($o, ".d"))[9]) { print "$o: older than the list beside it, which is of a later compile\n"; $bad = 1; next; }
    my $out = '';
    for my $n (sort keys %f) {
      my $text = slurp($f{$n});
      if (!defined $text) { print "$o: $f{$n} is gone\n"; $bad = 1; next; }
      if (defined $t0 && (stat $f{$n})[9] > $t0) { print "$o: $n was changed while it was compiled\n"; $bad = 1; }
      $text =~ s/\r\n/\n/g;
      $out .= Digest::SHA::sha1_hex($text) . " $n\n";
    }
    next if $bad;
    open my $h, '>:raw', $from or die "same_sources: $from: $!\n"; print $h $out; close $h;
  }
  exit $bad;
}

my (%seen, %recipe);  # file -> hash -> the objects made from it
for my $o (@objs) {
  my $t = slurp(beside($o, '.from'));
  if (!defined $t) { print "$o: nobody wrote down what it was made from\n"; $bad = 1; next; }
  if ((stat beside($o, '.from'))[9] < (stat $o)[9]) { print "$o: made again after its sources were written down\n"; $bad = 1; next; }
  (my $short = $o) =~ s{.*[\\/]}{};
  for (split /\n/, $t) { my ($h, $n) = split / /, $_, 2; push @{$seen{$n}{$h}}, $short; }
  my $r = slurp(beside($o, '.recipe')) // 'none'; $r =~ s/\s+$//;
  # The form is how ptxas translates a unit's own kernels (tools/unit_form.bat, RISK V942): units of one library have different ones on purpose.
  $r =~ s/ form=\w+//; push @{$recipe{$r}}, $short;
}
for my $n (sort keys %seen) {
  my @h = sort { @{$seen{$n}{$b}} <=> @{$seen{$n}{$a}} } keys %{$seen{$n}};
  next if @h < 2;
  if (my $why = $allow{$n}) { print "let through: $n differs ($why)\n"; next; }
  $bad = 1;
  print "$n is not the same file in all of them:\n", map { "  " . substr($_, 0, 8) . "  @{$seen{$n}{$_}}\n" } @h;
}
if (keys %recipe > 1) { $bad = 1; print "not compiled alike:\n", map { "  $_\n    @{$recipe{$_}}\n" } sort keys %recipe; }
print $bad ? "REFUSED: these objects do not belong together\n" : scalar(@objs) . " objects of the same sources\n";
exit $bad;
