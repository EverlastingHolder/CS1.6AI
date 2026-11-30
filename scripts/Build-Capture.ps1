[CmdletBinding()]
param([string]$Compiler, [string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $root 'work/v2/capture' }
$output = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
& (Join-Path $root 'capture/native/Build-BackbufferProbe.ps1') -Compiler $Compiler -OutputDirectory $output
# Run from a VS Developer PowerShell / configured x64 Rust MSVC environment.
& cargo build --locked --release --manifest-path (Join-Path $root 'Cargo.toml') --target-dir (Join-Path $root 'work/v2/target') -p capture-receiver -p capture-hip
if ($LASTEXITCODE -ne 0) { throw 'Capture Rust build failed.' }
foreach ($name in @('capture-receiver.exe','hip-smoke.exe','gpu-capture-load.exe')) {
    Copy-Item -LiteralPath (Join-Path $root "work/v2/target/release/$name") -Destination $output -Force
}
