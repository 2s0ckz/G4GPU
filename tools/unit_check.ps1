# Is the finished code of a unit made function by function safe to run? (docs/RISK.md V942)
#
#   tools\unit_check.ps1 -Object <x.obj> -Arch "<G4GPU_ARCH>" [-Constants]     one line for each piece of code; exits 1 if one is not safe
#   tools\unit_check.ps1 -Object <x.obj>[,<y.obj>...] -Tables                  the jump tables of any object or program, however it was made
#   tools\unit_check.ps1 -Object <x.obj>[,<y.obj>...] -Traps <n>                exits 1 if a piece of code has more than n traps
#
# THREE QUESTIONS. Is there finished code for every sm_NN that was asked for? Without it the program would hand the unit's PTX to the driver, which
# compiles for hours at the first start. Does a function have constants of its own? And, with -Constants, for a unit that may have them:
# is every jump table right?
#
# WHY. Where ptxas works function by function (`-c`, or --Ofast-compile), a function brings its constants with it, the jump tables of its switches
# among them, in .nv.constant2.<function>. Where a kernel's functions have more than 64 KB of them together, ptxas and nvlink 12.9 lay them on top of
# one another and read some tables at the wrong place. No message, no error code. int_atrest jumped to the start of a function and
# stopped with an illegal access; of its 2,355 jumps 11 were wrong, and one that lands on another valid place gives wrong physics in silence.
# With --disable-optimizer-constants the tables stand in the code and nothing is laid together: then no such section may exist.
# Allowed are .nv.constant0, the kernel's parameters, .nv.constant3, the program's own __constant__, and .nv.constant4, addresses; the
# functions' own are .nv.constant2 on sm_70, sm_80, sm_86 and sm_90. Any other number is refused: nobody has looked at it.
#
# HOW A TABLE IS PROVEN. The compiler lists the true targets of every jump in the file (EIATTR_INDIRECT_BRANCH_TARGETS). The jump (BRX) goes to the next
# place + a constant + a register, and the register comes either from a table in constant bank 2 (LDC) or is 16 times the index, into the row of BRA's
# behind the jump; the index is held below its limit by a SEL. This script follows the register back through those few instructions, reads the table, and
# asks for the same set of places as the list. The size of the section proves nothing: the wrong units end at 54 to 57 KB, because they have been
# pushed together already. WHAT IT CANNOT READ IT REFUSES, another architecture as well. tools\jump_tables.pl does the same from nvdisasm's text.
#
# THE TRAPS (-Traps) are the places where a kernel stops the run (src/core/stop.cuh). There are few, and the function that has them is not inlined. For one day it was, at
# every draw of a random number: 296 traps in the finished code of muon_plus, 284 in neutral, and no test that showed it (V1195).

# Plain nvcc lays constants together as well and does it right in every unit read so far.
param([Parameter(Mandatory)][string[]]$Object, [string]$Arch, [switch]$Constants, [switch]$Tables, [int]$Traps = -1)
$ErrorActionPreference = "Stop"
function Refuse([string]$why) { Write-Output "unit_check: $why"; exit 1 }

Add-Type -TypeDefinition @'
using System; using System.Collections.Generic; using System.Text;
public static class G4gpuUnit {
  sealed class Sec { public string Name; public long Off, Size; }
  // Instructions whose bits 16..23 are no register that is written: compares, stores, atomics without a result, control flow.
  static readonly HashSet<uint> NoResult = new HashSet<uint> { 0x20b, 0x20c, 0x22a, 0x42a, 0x62a, 0x80b, 0x80c, 0x82a, 0xa0b, 0xa0c, 0xa2a, 0x343, 0x348, 0x356,
    0x385, 0x386, 0x387, 0x388, 0x389, 0x589, 0x38a, 0x3a8, 0x3aa, 0x98e, 0x804, 0x81c, 0x95c, 0x941, 0x942, 0x943, 0x944, 0x945, 0x946, 0x947, 0x949, 0x94d, 0x950 };
  /// The number of BPT.TRAP in all functions of an ELF file, or -1 if it is none. The instruction is the same on sm_70 to sm_90: 16 bytes, 0x95c in the lowest twelve bits.
  public static int Traps(byte[] b) {
    if (b.Length < 64 || BitConverter.ToUInt32(b, 0) != 0x464C457F) return -1;
    long so = BitConverter.ToInt64(b, 40); int es = BitConverter.ToUInt16(b, 58), n = BitConverter.ToUInt16(b, 60), sx = BitConverter.ToUInt16(b, 62), found = 0;
    long names = BitConverter.ToInt64(b, (int)(so + sx * es) + 24);
    for (int i = 0; i < n; ++i) {
      int h = (int)(so + i * es); int p = (int)(names + BitConverter.ToUInt32(b, h));
      if (Encoding.ASCII.GetString(b, p, Math.Min(6, b.Length - p)) != ".text.") continue;
      long o = BitConverter.ToInt64(b, h + 24), end = o + BitConverter.ToInt64(b, h + 32);
      for (; o + 16 <= end; o += 16) if ((BitConverter.ToUInt32(b, (int)o) & 0xfff) == 0x95c) ++found;
    }
    return found;
  }
  public static string Read(byte[] b, bool tables) {  // "" and a summary after a bar, or what is wrong
    if (b.Length < 64 || BitConverter.ToUInt32(b, 0) != 0x464C457F) return "no ELF file";
    long so = BitConverter.ToInt64(b, 40); int es = BitConverter.ToUInt16(b, 58), n = BitConverter.ToUInt16(b, 60), sx = BitConverter.ToUInt16(b, 62);
    uint sm = BitConverter.ToUInt32(b, 48) & 0xff; long names = BitConverter.ToInt64(b, (int)(so + sx * es) + 24);
    var text = new Dictionary<string, Sec>(); var info = new Dictionary<string, Sec>(); var bank = new Dictionary<string, Sec>(); long most = 0; string own = null;
    for (int i = 0; i < n; ++i) {
      int h = (int)(so + i * es); int p = (int)(names + BitConverter.ToUInt32(b, h)); int q = Array.IndexOf(b, (byte)0, p);
      var s = new Sec { Name = Encoding.ASCII.GetString(b, p, q - p), Off = BitConverter.ToInt64(b, h + 24), Size = BitConverter.ToInt64(b, h + 32) };
      if (s.Name.StartsWith(".text.", StringComparison.Ordinal)) text[s.Name.Substring(6)] = s;
      else if (s.Name.StartsWith(".nv.info.", StringComparison.Ordinal)) info[s.Name.Substring(9)] = s;
      else if (s.Name.StartsWith(".nv.constant2.", StringComparison.Ordinal)) { bank[s.Name.Substring(14)] = s; own = s.Name; most = Math.Max(most, s.Size); }
      else if (s.Name.StartsWith(".nv.constant", StringComparison.Ordinal)) {
        char c = s.Name[12]; if (!(c == '0' || c == '3' || c == '4') || (s.Name.Length > 13 && s.Name[13] != '.')) return "constants of a kind nobody has looked at: " + s.Name;
      }
    }
    if (!tables) return own != null ? "a function with constants of its own: " + own : text.Count == 0 ? "no code" : "|no function with constants of its own";
    if (sm != 70) return "jump tables of sm_" + sm + ", whose instructions this script does not know";
    int right = 0, incode = 0;
    foreach (var t in text) {
      long o = t.Value.Off, size = t.Value.Size; int seen = 0, listed = 0;
      for (long a = 0; a + 16 <= size; a += 16) { uint op = (uint)(BitConverter.ToUInt64(b, (int)(o + a)) & 0xfff); if (op == 0x949) ++seen; else if (op == 0x94a || op == 0x94b || op == 0x94c) return "a jump of a kind this script does not know at " + a.ToString("x") + " of " + t.Key; }
      Sec x; if (info.TryGetValue(t.Key, out x)) {
        for (long p = x.Off; p + 4 <= x.Off + x.Size; ) {
          byte f = b[p], at = b[p + 1]; int sz = BitConverter.ToUInt16(b, (int)p + 2); p += 4; if (f != 4) continue;
          if (at == 0x34) {
            for (long r = p; r + 12 <= p + sz; ) {
              long jump = BitConverter.ToUInt32(b, (int)r); int k = (int)BitConverter.ToUInt32(b, (int)r + 8); var want = new HashSet<long>(); r += 12;
              if (k <= 0 || r + 4L * k > p + sz) return "a list of targets that ends early in " + t.Key;
              for (int j = 0; j < k; ++j, r += 4) want.Add(BitConverter.ToUInt32(b, (int)r));
              bool row; string why = Check(b, o, size, jump, want, bank, t.Key, out row); if (why != null) return why + ", the jump at " + jump.ToString("x") + " of " + t.Key;
              ++listed; ++right; if (row) ++incode;
            }
          }
          p += sz;
        }
      }
      if (seen != listed) return seen + " jumps by a register and " + listed + " lists of targets in " + t.Key;
    }
    if (text.Count == 0) return tables ? "|no functions" : "no code";
    return "|" + right + " jump tables right, " + incode + " of them in the code; constants " + most + " B";
  }
  static string Check(byte[] b, long o, long size, long jump, HashSet<long> want, Dictionary<string, Sec> bank, string fn, out bool row) {
    row = false; if (jump < 16 || jump + 16 > size) return "a jump outside its function";
    ulong w = BitConverter.ToUInt64(b, (int)(o + jump)); if ((w & 0xfff) != 0x949) return "no jump where the list has one";
    long from = jump + 16 + (int)(w >> 32); uint reg = (uint)(w >> 24) & 0xff; long off = 0; bool table = false; long last = -1;
    for (long a = jump - 16; a >= 0 && a >= jump - 16 * 400; a -= 16) {
      w = BitConverter.ToUInt64(b, (int)(o + a)); uint hi = BitConverter.ToUInt32(b, (int)(o + a) + 8); uint op = (uint)(w & 0xfff);
      if (((w >> 16) & 0xff) != reg || ((w >> 12) & 0xf) != 7 || NoResult.Contains(op)) continue;
      uint ra = (uint)(w >> 24) & 0xff; int imm = (int)(w >> 32);
      if (!table && !row) {
        if (op == 0xb82 && ((w >> 54) & 0x1f) == 2 && ra != 0xff) { off = (short)(w >> 38); table = true; reg = ra; continue; }
        if (((op == 0x824 && (hi & 0xff) == 0xff && imm == 16) || (op == 0x819 && (hi & 0xffff) == 0x06ff && imm == 4)) && ra != 0xff) { row = true; reg = ra; continue; }
        return "a register this script cannot follow (" + op.ToString("x") + ")";
      }
      if (op == 0x807) { last = imm; break; }
      if (op == 0x810 && (hi & 0x3ffffff) == 0x3ffe0ff && ra != 0xff) { off += imm; reg = ra; continue; }
      if (((op == 0x824 && (hi & 0xff) == 0xff && imm == 4) || (op == 0x819 && (hi & 0xffff) == 0x06ff && imm == 2)) && ra != 0xff) { reg = ra; continue; }
      if (op == 0x202) { reg = (uint)(w >> 32) & 0xff; continue; }
      if (op == 0x224 && ra == 0xff && ((w >> 32) & 0xff) == 0xff) { reg = hi & 0xff; continue; }
      return "an index this script cannot follow (" + op.ToString("x") + ")";
    }
    if (last < 0 || last > 65535) return "a jump whose limit was not found";
    if (row) { if (from != jump + 16) return "a row that does not stand behind its jump"; var g = new HashSet<long>(); for (long i = 0; i <= last; ++i) g.Add(from + 16 * i); return g.SetEquals(want) ? null : "a wrong row"; }
    Sec own; var look = new List<Sec>(); if (bank.TryGetValue(fn, out own)) look.Add(own); else look.AddRange(bank.Values);  // a called function reads the bank of its kernel
    foreach (var s in look) {
      var g = new HashSet<long>(); bool inside = true;
      for (long i = 0; i <= last && inside; ++i) { long p = off + 4 * i; if (p < 0 || p + 4 > s.Size) inside = false; else g.Add(from + BitConverter.ToInt32(b, (int)(s.Off + p))); }
      if (inside && g.SetEquals(want)) return null;
    }
    return "A WRONG JUMP TABLE";
  }
}
'@

if (-not $Tables -and $Traps -lt 0) {
  if ($Object.Count -ne 1) { Refuse "one object at a time, or -Tables" }
  $want = @([regex]::Matches($Arch, 'sm_\w+') | ForEach-Object { $_.Value } | Sort-Object -Unique)
  if ($want.Count -eq 0) { Refuse "no sm_NN in '$Arch'" }
}
foreach ($one in $Object) {
  $full = (Resolve-Path -LiteralPath $one).Path
  $dir = Join-Path ([IO.Path]::GetTempPath()) ("g4gpu_unit_" + [guid]::NewGuid().ToString("N"))
  New-Item -ItemType Directory $dir | Out-Null
  try {
    Push-Location $dir
    try { & cuobjdump -xelf all $full | Out-Null } finally { Pop-Location }
    $files = @(Get-ChildItem -LiteralPath $dir -Filter *.cubin | Sort-Object Name)
    if ($Traps -ge 0) {
      if ($files.Count -eq 0) { Refuse "no finished code in $one" }
      foreach ($f in $files) {
        $n = [G4gpuUnit]::Traps([IO.File]::ReadAllBytes($f.FullName))
        if ($n -lt 0) { Refuse "$($f.Name): no ELF file" }
        if ($n -gt $Traps) { Refuse "$($f.Name): $n traps, at most $Traps are expected: is a function that stops the run (src/core/stop.cuh) inlined at every draw again? (docs/RISK.md V1195)" }
        Write-Output "unit_check: $($f.Name): $n traps"
      }
      continue
    }
    if (-not $Tables) { foreach ($a in $want) { if (-not ($files | Where-Object { $_.Name -match "\.$a\.cubin$" })) { Refuse "no finished code for $a in $one" } } }
    if ($files.Count -eq 0) { Write-Output "unit_check: $one`: no finished code" }
    # The linker leaves an empty piece in a program beside the real one. At least one piece for each card must have code.
    $code = @{}
    foreach ($f in $files) {
      $said = [G4gpuUnit]::Read([IO.File]::ReadAllBytes($f.FullName), [bool]($Tables -or $Constants))
      if (-not $Tables -and $said -eq "no code") { continue }
      if ($f.Name -match '\.(sm_\w+)\.cubin$') { $code[$Matches[1]] = $true }
      if (-not $said.StartsWith('|')) { Refuse "$($f.Name): $said" }
      Write-Output "unit_check: $($f.Name): $($said.Substring(1))"
    }
    if (-not $Tables) { foreach ($a in $want) { if (-not $code[$a]) { Refuse "no code for $a in $one" } } }
  } finally { Remove-Item -LiteralPath $dir -Recurse -Force -Confirm:$false }
}
exit 0
