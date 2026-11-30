[CmdletBinding()]
param(
    [string]$Compiler,
    [string]$OutputDirectory
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Compiler) {
    $Compiler = Join-Path $project 'work/vision-rust-tools/llvm-mingw-20261117-ucrt-x86_64/bin/i686-w64-mingw32-gcc.exe'
}
if (-not (Test-Path -LiteralPath $Compiler -PathType Leaf)) {
    throw 'Pass -Compiler with the path to i686-w64-mingw32-gcc.exe.'
}
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $project 'work/cs16/compact-backbuffer-probe'
}

$output = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
$minHookCommit = 'c3fcafdc10146beb5919319d0683e44e3c30d537'
$minHook = Join-Path $output "minhook-$minHookCommit"
if (-not (Test-Path -LiteralPath (Join-Path $minHook 'src/hook.c'))) {
    $download = Join-Path $output "minhook-$minHookCommit.zip"
    Invoke-WebRequest -Uri "https://codeload.github.com/TsudaKageyu/minhook/zip/$minHookCommit" -OutFile $download
    Expand-Archive -LiteralPath $download -DestinationPath $output -Force
}

$dll = Join-Path $output 'backbuffer32.dll'
$exe = Join-Path $output 'backbuffer-bench32.exe'
$objects = (New-Item -ItemType Directory -Force -Path (Join-Path $output 'objects')).FullName
$minHookSources = @('src/hook.c', 'src/buffer.c', 'src/trampoline.c', 'src/hde/hde32.c') |
    ForEach-Object { Join-Path $minHook $_ }
$dllObjects = foreach ($source in @(
    (Join-Path $PSScriptRoot 'backbuffer32.c'),
    (Join-Path $PSScriptRoot 'client_timing.c'),
    (Join-Path $PSScriptRoot 'shm_input_client.c')
) + $minHookSources) {
    $object = Join-Path $objects ([IO.Path]::GetFileNameWithoutExtension($source) + '.o')
    & $Compiler -std=c11 -O2 -c -I (Join-Path $minHook 'include') $source -o $object
    if ($LASTEXITCODE -ne 0) { throw "Could not compile $source" }
    $object
}
& $Compiler -shared -static '-Wl,--kill-at' @dllObjects -o $dll -lopengl32 -ld3d11 -ldxgi -ldxguid -lgdi32 -luser32
if ($LASTEXITCODE -ne 0) { throw 'Could not build the OpenGL capture DLL.' }

$benchObject = Join-Path $objects 'backbuffer_bench32.o'
$bootstrapObject = Join-Path $objects 'shm_sdk_bootstrap.o'
foreach ($unit in @(@('backbuffer_bench32.c', $benchObject), @('shm_sdk_bootstrap.c', $bootstrapObject))) {
    & $Compiler -std=c11 -O2 -Wall -Wextra -c (Join-Path $PSScriptRoot $unit[0]) -o $unit[1]
    if ($LASTEXITCODE -ne 0) { throw "Could not compile $($unit[0])." }
}
& $Compiler -municode -static $benchObject $bootstrapObject -o $exe -ld3d11 -ldxgi -ldxguid -luser32 -lwinmm -lpsapi
if ($LASTEXITCODE -ne 0) { throw 'Could not build the benchmark.' }

$package = @($dll, $exe, (Join-Path $PSScriptRoot 'Start-BackbufferBenchmark.cmd'),
    (Join-Path $PSScriptRoot 'Start-GpuBackbufferBenchmark.cmd'), (Join-Path $minHook 'LICENSE.txt'))
$archive = Join-Path $output 'CS16-GpuBackbuffer-Benchmark.zip'
Compress-Archive -LiteralPath $package -DestinationPath $archive -Force
Get-Item -LiteralPath $archive
