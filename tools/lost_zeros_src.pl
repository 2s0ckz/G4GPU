#!/usr/bin/perl
# nvcc 12.9 leaves the first members of a nested struct unwritten when only members of 1 or 2 bytes and the gap behind them stand in front of it, and it starts with such members itself
# (docs/RISK.md V1292, ref/findings/nvcc_nested_flags). A struct in front that has a wider member is rounded up to its size, so there is no gap: measured in 9 forms, nothing lost.
# This reads every struct of the folders it is given and fails on each place that has the pattern. The cure is the order of the members: the nested struct in front, the flags behind.
# A base class counts as a first member.
#
#   perl tools/lost_zeros_src.pl <folder> [<folder> ...]        exit 0: no place, 1: a place, by name, 2: a folder without a struct
use strict; use warnings; use File::Find;
# Structs that only the host's compiler builds, which is right.
my %host_only = (
  G4GenericAnalysisManager => 'the analysis manager of the Geant4 facade',
  Products => 'src/host/seats.hh, what the host hands to a Geant4 thread',
);
my (@files, %def, %small, %wide, %known);
$small{$_} = 1 for ('bool', 'char', 'unsigned char', 'signed char', 'uint8_t', 'int8_t', 'std::uint8_t', 'std::int8_t', 'std::byte');
$small{$_} = 2 for ('short', 'unsigned short', 'uint16_t', 'int16_t', 'std::uint16_t', 'std::int16_t');
for my $root (@ARGV) { find({ no_chdir => 1, wanted => sub { push @files, $_ if /\.(?:cuh|hh|cu|h)$/ } }, $root) }
my %text;
for my $f (@files) {
  open my $h, '<', $f or die "$f: $!\n"; local $/; my $t = <$h>; close $h;
  $t =~ s/\r//g; $t =~ s{/\*.*?\*/}{ }gs; $t =~ s{//[^\n]*}{}g; $t =~ s/^[ \t]*#.*$//gm; $t =~ s/"(?:[^"\\\n]|\\.)*"/""/g; $t =~ s/'(?:[^'\\\n]|\\.)'/0/g;
  $text{$f} = $t;
  while ($t =~ /\benum\s+(?:class\s+|struct\s+)?(\w+)\s*:\s*([\w: ]*?\w)\s*\{/g) { $small{$1} = $small{$2} if $small{$2} }
  while ($t =~ /\busing\s+(\w+)\s*=\s*([\w: ]*?\w)\s*;/g) { $small{$1} = $small{$2} if $small{$2} }
}
# The members of a body: [type, name], functions and nested bodies left out.
sub members {
  my ($body) = @_; my ($depth, $flat) = (0, '');
  for my $c (split //, $body) { if ($c eq '{') { $flat .= '{' if ++$depth == 1 } elsif ($c eq '}') { $flat .= "}" if --$depth == 0 } elsif (!$depth) { $flat .= $c } }
  $flat =~ s/\)\s*(?:const\b\s*|noexcept\b\s*|override\b\s*|final\b\s*|:[^;{]*(?:\{\}[^;{]*)*)*\{\}(?!\s*[;,])/);/g;   # a function's body ends a declaration
  $flat =~ s/\b((?:struct|union|enum|class)\b[^;{]*)\{\}\s*;/$1;/g;
  my @m;
  for my $s (split /;/, $flat) {
    $s =~ s/\s+/ /g; $s =~ s/^ | $//g; $s =~ s/^(?:(?:public|private|protected) ?: ?)+//;
    next if $s eq '' || $s =~ /^(?:using|typedef|static|enum|friend|template|struct|union|class|static_assert|explicit|virtual|operator)\b/;
    (my $head = $s) =~ s/[={].*//; next if $head =~ /\(/;
    $s =~ s/^(?:(?:const|volatile|mutable|inline|constexpr|alignas ?\([^)]*\)) )+//;
    next unless $s =~ /^((?:unsigned |signed )?[\w:]+(?: ?<.*?>(?=[ *&]))?) ?([*&]*) ?(\w+)(.*)$/;
    my ($type, $ptr, $name, $rest) = ($1, $2, $3, $4); $rest =~ s/\{[^}]*\}//g; $rest =~ s/\([^()]*\)//g;
    push @m, [$ptr ? '*' : $type, $name];
    push @m, map { /^\s*([*&]*)\s*(\w+)/ ? [$1 ? '*' : $type, $2] : () } (split /,(?![^\[]*\])/, $rest)[1 .. 40] ? grep { defined } (split /,(?![^\[]*\])/, $rest)[1 .. 40] : ();
  }
  return @m;
}
my $n = 0;
for my $f (sort keys %text) {
  my $t = $text{$f};
  while ($t =~ /\b(?:struct|class)\s+(?:alignas\s*\([^)]*\)\s*)?(\w+)(?:\s+final)?\s*(:(?!:)[^;{()]*)?\{/g) {
    my ($name, $base, $from) = ($1, $2 // '', pos $t); my ($depth, $i) = (1, $from);
    while ($depth && $i < length $t) { my $c = substr $t, $i++, 1; $depth++ if $c eq '{'; $depth-- if $c eq '}' }
    my @m = members(substr $t, $from, $i - $from - 1); $base =~ s/^://; my ($d, $b) = (0, ''); my @b;
    for my $c (split //, $base) { $d++ if $c eq '<'; $d-- if $c eq '>'; if ($c eq ',' && !$d) { push @b, $b; $b = '' } else { $b .= $c } } push @b, $b if $b =~ /\w/;
    for (@b) { s/^\s+|\s+$//g; s/\b(?:public|private|protected|virtual)\s+//g }
    push @{ $def{$name} }, { file => $f, line => 1 + (substr($t, 0, $from) =~ tr/\n//), m => [ (map { [$_, 'its base'] } @b), @m ] }; $n++;
  }
}
sub bare { my $t = shift; $t =~ s/\s*<.*//; $t =~ s/^.*:://; $t }
# Does a type begin with a small member?
sub begins { my ($t, $d) = @_; return 1 if $small{$t}; my $k = $def{ bare($t) }; return 0 if $t eq '*' || !$k || $d > 8;
  for (@$k) { my $m = $_->{m}; return 1 if @$m && begins($m->[0][0], $d + 1) } 0 }
# Nothing but small members?
sub only_small { my ($t, $d) = @_; return 1 if $small{$t}; my $k = $def{ bare($t) }; return 0 if $t eq '*' || !$k || $d > 8;
  for (@$k) { my $m = $_->{m}; return 1 if @$m && !grep { !only_small($_->[0], $d + 1) } @$m } 0 }
# Anything wider than one byte in it? Then it has an alignment, and a gap can stand in front of it.
sub wider { my ($t, $d) = @_; return 0 if ($small{$t} // 0) == 1; my $k = $def{ bare($t) }; return 1 if $t eq '*' || !$k || $d > 8; for (@$k) { for my $m (@{ $_->{m} }) { return 1 if wider($m->[0], $d + 1) } } 0 }
my $bad = 0;
for my $name (sort keys %def) { for my $s (@{ $def{$name} }) { my $m = $s->{m};
  for my $i (1 .. $#$m) { my ($p, $q) = ($m->[$i - 1], $m->[$i]);
    next if $host_only{$name} || $small{ $q->[0] } || !begins($q->[0], 0) || !only_small($p->[0], 0) || !wider($q->[0], 0);
    print "FAIL  $s->{file}:$s->{line}: $name: `$q->[0] $q->[1]` starts with small members and stands behind `$p->[0] $p->[1]`: nvcc can leave its first members unwritten (docs/RISK.md V1292)\n"; $bad++ } } }
print "lost_zeros_src: $n structs, $bad with flags in front of a nested struct that starts with flags\n";
exit($n ? $bad ? 1 : 0 : 2);
