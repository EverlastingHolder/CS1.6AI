[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$GamePath,
    [ValidateRange(1,100000)][int]$Frames=100,
    [switch]$VerifyPixels, [string]$OutputDirectory, [string]$ProfileDirectory,
    [switch]$VerifyTelemetryPixels, [switch]$TimingMatrix,
    [ValidateRange(20,240)][int]$DiagnosticFps,
    [ValidateRange(10,1000)][int]$TimingServerTickrate
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $root 'work/v2/capture' }
$game = (Resolve-Path -LiteralPath $GamePath).ProviderPath
if (Get-Process -Name hl -ErrorAction SilentlyContinue) { throw 'Close the existing game client.' }
$output = (Resolve-Path -LiteralPath $OutputDirectory).ProviderPath
foreach ($name in 'backbuffer32.dll', 'backbuffer-bench32.exe', 'capture-receiver.exe', 'hip-smoke.exe') {
    if (-not (Test-Path -LiteralPath (Join-Path $output $name) -PathType Leaf)) {
        throw "Missing $name. Run Build-Capture.ps1 first."
    }
}

$server = $null
$originalTemp = $env:TEMP
$originalTmp = $env:TMP
$originalProfile = $env:CS16_CAPTURE_PROFILE
$originalTelemetryPixels = $env:CS16_CAPTURE_TELEMETRY_PIXELS
$originalTiming = $env:CS16_CAPTURE_TIMING_MATRIX
$originalDiagnosticFps = $env:CS16_CAPTURE_DIAGNOSTIC_FPS
$originalClientTiming = $env:CS16_CAPTURE_CLIENT_TIMING
$originalServerTiming = $env:CS16_CAPTURE_SERVER_TIMING
try {
    $env:CS16_CAPTURE_PROFILE = $null
    $env:CS16_CAPTURE_TELEMETRY_PIXELS = $null
    $env:CS16_CAPTURE_TIMING_MATRIX = $null
    $env:CS16_CAPTURE_DIAGNOSTIC_FPS = $null
    $env:CS16_CAPTURE_CLIENT_TIMING = $null
    $env:CS16_CAPTURE_SERVER_TIMING = $null
    if ($TimingMatrix -and (-not $ProfileDirectory -or $VerifyTelemetryPixels)) {
        throw 'Timing matrix requires -ProfileDirectory and collects its own telemetry pixels.'
    }
    if ($PSBoundParameters.ContainsKey('TimingServerTickrate') -and -not $TimingMatrix) {
        throw '-TimingServerTickrate requires -TimingMatrix.'
    }
    if ($TimingMatrix) { $env:CS16_CAPTURE_TIMING_MATRIX = '1' }
    if ($PSBoundParameters.ContainsKey('DiagnosticFps')) { $env:CS16_CAPTURE_DIAGNOSTIC_FPS = "$DiagnosticFps" }
    if ($VerifyTelemetryPixels -and -not $ProfileDirectory) { throw 'Telemetry pixel checks require -ProfileDirectory.' }
    if ($ProfileDirectory) {
        if ($VerifyPixels) { throw 'Run pixel readback separately from performance profiling.' }
        $profile = (New-Item -ItemType Directory -Force -Path $ProfileDirectory).FullName
        foreach ($name in 'receiver.jsonl','consumer.jsonl','telemetry-luma.bin','timing-client.bin','timing_server.csv') {
            if (Test-Path -LiteralPath (Join-Path $profile $name)) { throw "Profile already exists in $profile." }
        }
        $env:CS16_CAPTURE_PROFILE = Join-Path $profile 'receiver.jsonl'
        if ($VerifyTelemetryPixels) { $env:CS16_CAPTURE_TELEMETRY_PIXELS = '1' }
        if ($TimingMatrix) {
            $env:CS16_CAPTURE_CLIENT_TIMING = Join-Path $profile 'timing-client.bin'
            $env:CS16_CAPTURE_SERVER_TIMING = '1'
        }
    }
    # Steam's game startup needs a writable temp directory in the invoking session.
    $env:TEMP = (New-Item -ItemType Directory -Force -Path (Join-Path $root 'work/v2/tmp')).FullName
    $env:TMP = $env:TEMP
    $existingServer = Get-NetUDPEndpoint -LocalPort 27033 -ErrorAction SilentlyContinue
    if ($TimingMatrix -and $existingServer) { throw 'Timing matrix needs its own local server on UDP 27033.' }
    if (-not $existingServer) {
        $serverOptions = @{ AimTraining = $true }
        if ($TimingMatrix) {
            $serverOptions.TimingProbe = $true
            if ($PSBoundParameters.ContainsKey('TimingServerTickrate')) {
                $serverOptions.TimingServerTickrate = $TimingServerTickrate
            }
        }
        $server = & (Join-Path $root 'environment/server/Start-Counterstrafe.ps1') @serverOptions
        $deadline = [DateTime]::UtcNow.AddSeconds(15)
        while (-not (Get-NetUDPEndpoint -LocalAddress 127.0.0.1 -LocalPort 27033 -OwningProcess $server.Id -ErrorAction SilentlyContinue)) {
            if ($server.HasExited -or [DateTime]::UtcNow -ge $deadline) {
                throw 'Aim-hall server not ready. See work/cs16/counterstrafe-27033/stdout.txt and stderr.txt.'
            }
            Start-Sleep -Milliseconds 100
        }
    }
    $arguments = @((Join-Path $output 'backbuffer-bench32.exe'), $game, "$Frames")
    if ($VerifyPixels) { $arguments += '--verify-pixels' }
    & (Join-Path $output 'hip-smoke.exe') @arguments
    if ($LASTEXITCODE -ne 0) { throw 'Capture smoke failed.' }
    if ($TimingMatrix) {
        Copy-Item -LiteralPath $server.TimingProbeOutputPath -Destination (Join-Path $profile 'timing_server.csv')
        if (-not (Test-Path -LiteralPath $env:CS16_CAPTURE_CLIENT_TIMING -PathType Leaf)) {
            throw 'The client timing probe did not create a trace.'
        }
    }
} finally {
    $env:TEMP = $originalTemp
    $env:TMP = $originalTmp
    $env:CS16_CAPTURE_PROFILE = $originalProfile
    $env:CS16_CAPTURE_TELEMETRY_PIXELS = $originalTelemetryPixels
    $env:CS16_CAPTURE_TIMING_MATRIX = $originalTiming
    $env:CS16_CAPTURE_DIAGNOSTIC_FPS = $originalDiagnosticFps
    $env:CS16_CAPTURE_CLIENT_TIMING = $originalClientTiming
    $env:CS16_CAPTURE_SERVER_TIMING = $originalServerTiming
    if ($server) {
        if (-not $server.HasExited) { Stop-Process -InputObject $server -Force }
        $server.WaitForExit()
        $server.Dispose()
    }
}
