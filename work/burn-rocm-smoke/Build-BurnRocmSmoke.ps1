[CmdletBinding()]
param(
    [ValidateSet(0, 2)][int]$OptimizationLevel = 0,
    [switch]$Autotune,
    [switch]$Persistence,
    [switch]$Fusion
)

$ErrorActionPreference = 'Stop'
$work = Split-Path -Parent $PSScriptRoot
$tools = Join-Path $work 'vision-rust-tools'
$rust = Join-Path $tools 'rustup/toolchains/stable-x86_64-pc-windows-msvc/bin'
$llvm = Join-Path $work 'rocm-7.14.1/Lib/site-packages/_rocm_sdk_core/lib/llvm/bin'
$sdk = Join-Path $PSScriptRoot '.msvc-tools/sysroot'
$mingw = Join-Path $tools 'llvm-mingw-20261117-ucrt-x86_64/bin'
$archiver = Join-Path $mingw 'llvm-lib.exe'
$temp = (New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot '.target-msvc/tmp')).FullName
$compiler = Join-Path $llvm 'clang-cl.exe'
$linker = Join-Path $llvm 'lld-link.exe'
$cargo = Join-Path $rust 'cargo.exe'
$libraries = @("$sdk/crt/lib/x86_64", "$sdk/sdk/lib/ucrt/x86_64", "$sdk/sdk/lib/um/x86_64")
$headers = @("$sdk/crt/include", "$sdk/sdk/include/ucrt", "$sdk/sdk/include/um", "$sdk/sdk/include/shared", "$sdk/sdk/include/winrt")
foreach ($path in @($cargo, $compiler, $linker, $archiver) + $libraries + $headers) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing build tool or SDK path: $path." }
}

$buildEnvironment = @{
    PATH = "$rust;$llvm;$env:PATH"
    CARGO_HOME = (Join-Path $PSScriptRoot '.cargo-home')
    CARGO_TARGET_DIR = (Join-Path $PSScriptRoot '.target-msvc')
    CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = $linker
    CC = $compiler
    CXX = $compiler
    AR = $archiver
    LIB = ($libraries -join ';')
    INCLUDE = ($headers -join ';')
    TEMP = $temp
    TMP = $temp
    TRACEL_LLVM_LOCAL_ROOT = (Join-Path $PSScriptRoot '.target/llvm-local')
    CARGO_PROFILE_RELEASE_OPT_LEVEL = "$OptimizationLevel"
}
$previousEnvironment = @{}
$scratchDrive = $null
try {
    if ($Persistence -and -not (Get-Command rc.exe -ErrorAction SilentlyContinue)) {
        $resourceCompiler = Join-Path $mingw 'llvm-rc.exe'
        if (-not (Test-Path -LiteralPath $resourceCompiler)) {
            throw "Missing LLVM resource compiler at $resourceCompiler."
        }
        $resourceTools = (New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot '.msvc-tools/rc-bin')).FullName
        $resourceAlias = Join-Path $resourceTools 'rc.exe'
        if (-not (Test-Path -LiteralPath $resourceAlias)) {
            $null = New-Item -ItemType HardLink -Path $resourceAlias -Target $resourceCompiler
        }
        # llvm-rc needs an ASCII path for its preprocessor scratch files on Windows.
        $drive = @('R:', 'Q:', 'P:', 'O:') | Where-Object {
            -not (Test-Path -LiteralPath "$_/") -and -not (Get-PSDrive -Name $_.TrimEnd(':') -ErrorAction SilentlyContinue)
        } | Select-Object -First 1
        if (-not $drive) { throw 'No free drive letter for the resource compiler scratch path.' }
        $project = Split-Path -Parent $work
        subst.exe $drive $project
        if ($LASTEXITCODE -ne 0) { throw "Could not map the project to $drive." }
        $scratchDrive = $drive
        $buildEnvironment.PATH = "$resourceTools;$mingw;$($buildEnvironment.PATH)"
        $buildEnvironment.TEMP = "$drive/work/burn-rocm-smoke/.target-msvc/tmp"
        $buildEnvironment.TMP = $buildEnvironment.TEMP
    }
    foreach ($name in $buildEnvironment.Keys) {
        $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $buildEnvironment[$name], 'Process')
    }
    $arguments = @('build', '--locked', '--release', '--jobs', '8', '--manifest-path',
        (Join-Path $PSScriptRoot 'Cargo.toml'))
    $features = @()
    if ($Autotune) { $features += 'autotune' }
    if ($Persistence) { $features += 'persistence' }
    if ($Fusion) { $features += 'fusion' }
    if ($features.Count) { $arguments += @('--features', ($features -join ',')) }
    & $cargo @arguments
    if ($LASTEXITCODE -ne 0) { throw "Burn ROCm build exited with code $LASTEXITCODE." }
} finally {
    foreach ($name in $previousEnvironment.Keys) {
        if ($null -eq $previousEnvironment[$name]) { Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue }
        else { [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], 'Process') }
    }
    if ($scratchDrive) { subst.exe $scratchDrive /D }
}
