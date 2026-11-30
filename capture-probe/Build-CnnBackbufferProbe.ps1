[CmdletBinding()]
param(
    [string]$OutputDirectory,
    [switch]$AimPolicy,
    [switch]$AimPpo,
    [switch]$Frames,
    [string]$Checkpoint
)

$ErrorActionPreference = 'Stop'
if ($AimPolicy -and $AimPpo) { throw 'Select one aim mode.' }
if ($Frames -and -not $AimPpo) { throw '-Frames requires -AimPpo.' }
$project = Split-Path -Parent $PSScriptRoot
if (-not $OutputDirectory) {
    $OutputDirectory = if ($AimPolicy) { Join-Path $project 'work/cs16/aim-policy-backbuffer' }
        elseif ($AimPpo) { Join-Path $project 'work/cs16/aim-ppo-runtime' }
        else { Join-Path $project 'work/cs16/cnn-backbuffer-probe' }
}
$output = (New-Item -ItemType Directory -Path $OutputDirectory -Force).FullName
$tools = Join-Path $project 'work/vision-rust-tools'
$rust = Join-Path $tools 'rustup/toolchains/stable-x86_64-pc-windows-gnu/bin'
$mingw = Join-Path $tools 'llvm-mingw-20261117-ucrt-x86_64/bin'
$target = Join-Path $tools 'target'

if (-not $Frames) {
    $exporter = if ($AimPolicy) { 'export_aim_policy_720.py' } else { 'export_cnn_720.py' }
    $model = if ($AimPolicy) { 'aim-policy-720.onnx' } else { 'aim-cnn-720.onnx' }
    $exportArguments = @('--output', (Join-Path $output $model))
    if ($Checkpoint) { $exportArguments += @('--checkpoint', $Checkpoint) }
    & (Join-Path $project 'work/.venv/Scripts/python.exe') (Join-Path $PSScriptRoot $exporter) @exportArguments
    if ($LASTEXITCODE) { throw "Could not export $model." }
}
& (Join-Path $PSScriptRoot 'Build-BackbufferProbe.ps1') -OutputDirectory $output

$oldEnvironment = @{}
$buildEnvironment = @{
    PATH = "$rust;$mingw;$env:PATH"
    CARGO_HOME = (Join-Path $tools 'cargo')
    CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = (Join-Path $mingw 'x86_64-w64-mingw32-gcc.exe')
    RUSTFLAGS = '-C link-self-contained=yes'
}
try {
    foreach ($name in $buildEnvironment.Keys) {
        $oldEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $buildEnvironment[$name], 'Process')
    }
    & (Join-Path $rust 'cargo.exe') build --release --offline --manifest-path (Join-Path $project 'vision-rust/Cargo.toml') --target-dir $target
    if ($LASTEXITCODE) { throw 'Could not build the DirectML receiver.' }
} finally {
    foreach ($name in $oldEnvironment.Keys) {
        if ($null -eq $oldEnvironment[$name]) { Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($name, $oldEnvironment[$name], 'Process') }
    }
}

$receiver = Join-Path $target 'release/duel-vision.exe'
if ($Frames) {
    Copy-Item -LiteralPath $receiver -Destination $output -Force
    return
}
$files = @(
    $receiver
    (Join-Path $tools 'directml/onnxruntime.dll')
    (Join-Path $tools 'directml/onnxruntime_providers_shared.dll')
    (Join-Path $tools 'directml/DirectML.dll')
)
Copy-Item -LiteralPath $files -Destination $output -Force
if ($AimPolicy -or $AimPpo) { return }
Copy-Item -LiteralPath @(
    (Join-Path $PSScriptRoot 'Start-CnnBackbufferBenchmark.cmd')
    (Join-Path $PSScriptRoot 'Start-BackbufferBenchmark.cmd')
) -Destination $output -Force
$licenses = (New-Item -ItemType Directory -Path (Join-Path $output 'licenses') -Force).FullName
foreach ($package in @('microsoft.ai.directml', 'microsoft.ml.onnxruntime.directml')) {
    $destination = (New-Item -ItemType Directory -Path (Join-Path $licenses $package) -Force).FullName
    Get-ChildItem -LiteralPath (Join-Path $tools $package) -File | Where-Object {
        $_.Name -like 'LICENSE*' -or $_.Name -eq 'ThirdPartyNotices.txt'
    } | Copy-Item -Destination $destination -Force
}
$minHook = Get-ChildItem -LiteralPath $output -Directory -Filter 'minhook-*' | Select-Object -First 1
Copy-Item -LiteralPath (Join-Path $minHook.FullName 'LICENSE.txt') -Destination (Join-Path $licenses 'MinHook-LICENSE.txt') -Force
$packageFiles = @('backbuffer32.dll', 'backbuffer-bench32.exe', 'duel-vision.exe', 'aim-cnn-720.onnx',
    'Start-CnnBackbufferBenchmark.cmd', 'Start-BackbufferBenchmark.cmd', 'onnxruntime.dll',
    'onnxruntime_providers_shared.dll', 'DirectML.dll', 'licenses') | ForEach-Object { Join-Path $output $_ }
$archive = Join-Path $output 'CS16-Backbuffer-CNN-Benchmark.zip'
Compress-Archive -LiteralPath $packageFiles -DestinationPath $archive -Force
Get-Item -LiteralPath $archive
