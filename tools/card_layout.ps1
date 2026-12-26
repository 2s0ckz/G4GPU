# The card and the host must lay every struct out alike: what the host writes, the kernels read. Two compilers decide it, MSVC and the
# one in nvcc, and they agree except where they do not: `alignas(8)` around an int was 8 bytes of head for the one and 16 for the other,
# and three tables were read 8 bytes too far (docs/RISK.md V1240). In a test on the host one compiler writes and reads: it sees nothing.
#
# So MSVC is asked for the layout of every class it meets in the engine (/d1reportAllClassLayout): the kernels' arguments, the tables
# of the uploads, the slots of the pools and what they hold. Each size and each member's place becomes a static_assert, and nvcc compiles
# those for the card. No list to keep, and no card needed.
#   powershell -File tools\card_layout.ps1            0: alike   1: not alike, with the names   2: it could not be asked
# Another program that writes tables for these kernels names its own headers, its namespaces and its defines. Lists go through -Command:
#   powershell -Command "& tools\card_layout.ps1 -Heads 'a.cuh','b.cu' -Include src,mysrc -Space g4gpu,g4geo -Define MY_BUILD"
param([string]$Out = "out\card_layout",
      [string[]]$Heads = @("host/transport_run_impl.cuh", "host/transport_run_int_impl.cuh", "host/flat_drain_kernels.cuh",
                           "physics/hadronic/npool/nucleus_factory_launch.cuh", "host/transport_run.cu", "host/transport_run_seats.cu", "tests/include/CellTap.hh"),
      [string[]]$Include = @("src", "src\g4", "."),
      [string[]]$Space = @("g4gpu"), [string[]]$Define = @())
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)
New-Item -ItemType Directory -Force $Out | Out-Null
$lines = $Heads | ForEach-Object { "#include `"$_`"" }
$flags = @("-std=c++17", "-gencode", "arch=compute_70,code=compute_70") + @($Include | ForEach-Object { "-I"; $_ }) + @($Define | ForEach-Object { "-D$_" })

Set-Content "$Out\ask.cu" $lines
$ErrorActionPreference = "Continue"
$report = & nvcc @flags -Xcompiler /d1reportAllClassLayout -c -o "$Out\ask.obj" "$Out\ask.cu" 2>&1 | ForEach-Object { "$_" }
$rc = $LASTEXITCODE
Set-Content "$Out\msvc.txt" $report
if ($rc -ne 0) { $report | Select-String "error" | Select-Object -First 5; Write-Host "card_layout: the engine's headers do not compile"; exit 2 }

# Different on purpose, with the reason.
$apart = @{ "g4gpu::deex::StepLease" = "counts the holders of a buffer on the host and is nothing on the card; a local object, never copied" }
# Private by the keyword `class`, or a reference: the check cannot ask for their place. Of objects of the host; a new one fails until it stands here.
$hidden = @{
  "g4gpu::data::RowsKey" = "rows"  # an argument of a constructor on the host
  "g4gpu::g4io::LineBuf" = "_Gcount _Gfirst _Gnext _IGcount _IGfirst _IGnext _IPcount _IPfirst _IPnext _Pcount _Pfirst _Plocale _Pnext"  # a stream of the host
  "g4gpu::g4::SmartVoxels" = "mother_ out_"  # references of the one who cuts the slices, on the host; the tables it writes are compared
  "g4gpu::seats::SeatLoop" = "o_ t_"  # the seats' loop on the host
  "g4gpu::seats::SeatService" = "table_"  # the seats' service on the host
}
$ours = "^(" + ($Space -join "|") + ")::"
$asserts = New-Object System.Collections.Generic.List[string]
$passed = New-Object System.Collections.Generic.List[string]
$seen = @{}; $class = $null; $classes = 0; $members = 0
foreach ($line in $report) {
  if ($line -match '^class (.+?)\s+size\((\d+)\):') {
    $class = $Matches[1].Trim(); $size = $Matches[2]
    # A lambda, a class inside a function and one without a name cannot be named here. None of them goes to the card in a table or an argument.
    if ($class -notmatch $ours -or $class -match '__l\d+|lambda_|anonymous|unnamed|template-type-parameter' -or $seen[$class] -or $apart[($class -replace '::Book$')]) { $class = $null; continue }
    $seen[$class] = $true; $classes++
    $asserts.Add("using C$classes = $class; static_assert(sizeof(C$classes) == $size, `"LAYOUT $class has $size bytes on the host`");")
  } elseif ($class -and $line -match '^\s*(\d+)\t\|[ |]*([A-Za-z_]\w*)\s*$') {
    $members++; $name = $Matches[2]; $at = $Matches[1]
    $or = -1; if ($hidden[$class] -and ($hidden[$class] -split ' ') -contains $name) { $or = $at; $passed.Add("${class}::$name") }
    $asserts.Add("template <class T, class = void> struct M$members { static constexpr long long at = $or; }; " +
                 "template <class T> struct M$members<T, std::void_t<decltype(__builtin_offsetof(T, $name))>> { static constexpr long long at = __builtin_offsetof(T, $name); }; " +
                 "static_assert(M$members<C$classes>::at == $at, `"LAYOUT ${class}::$name is at $at on the host`");")
  }
}
if ($classes -lt 200 -or $members -lt 1000) { Write-Host "card_layout: MSVC named only $classes classes and $members members"; exit 2 }

# Private members have a place too. The library's own headers come first, with their `private`.
$std = "algorithm array atomic cassert cfloat chrono climits cmath complex condition_variable csignal cstddef cstdint cstdio cstdlib cstring ctime deque exception " +
       "filesystem fstream functional future initializer_list iomanip iostream iterator limits list map memory mutex new numeric optional queue random regex set " +
       "sstream stdexcept string string_view system_error thread tuple type_traits typeinfo unordered_map unordered_set utility variant vector"
$text = @($std -split ' ' | ForEach-Object { "#include <$_>" }) + "#include <cuda_runtime.h>" + "#define private public" + "#define protected public" + $lines + $asserts
Set-Content "$Out\check.cu" $text
$answer = & nvcc @flags -ptx -o "$Out\check.ptx" "$Out\check.cu" 2>&1 | ForEach-Object { "$_" }
$rc = $LASTEXITCODE
Set-Content "$Out\nvcc.txt" $answer
$bad = @($answer | Select-String 'static assertion failed with "LAYOUT (.*on the host)' | ForEach-Object { $_.Matches[0].Groups[1].Value } | Sort-Object -Unique)
if ($bad.Count) { $bad | Select-Object -First 30 | ForEach-Object { Write-Host "  $_ and not on the card" }; Write-Host "card_layout: FAILED, $($bad.Count) places"; exit 1 }
if ($rc -ne 0) { $answer | Select-String "error" | Select-Object -First 5; Write-Host "card_layout: the check does not compile"; exit 2 }
$apart.Keys | ForEach-Object { Write-Host "  not compared: $_ ($($apart[$_]))" }
$passed | ForEach-Object { Write-Host "  not compared: $_ (private or a reference, on the host only)" }
Write-Host "card_layout: $classes classes and $members members lie alike on the host and on the card"
exit 0
