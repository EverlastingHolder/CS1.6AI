[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$GamePath,
    [ValidateRange(1,100000)][int]$Frames=100,
    [switch]$VerifyPixels, [string]$OutputDirectory, [string]$ProfileDirectory,
    [switch]$VerifyTelemetryPixels, [switch]$TimingMatrix,
    [switch]$ModularAimTraining,
    [ValidateSet('server','client','direct','shm')][string]$ControlMatrix,
    [switch]$DirectMovement, [switch]$InputEndurance,
    [ValidateRange(1,8)][int]$ControlRepeats = 6,
    [ValidateRange(1,360)][int]$DiagnosticYawRate,
    [ValidateRange(1,360)][int]$DiagnosticPitchRate,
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
$originalControl = $env:CS16_CAPTURE_CONTROL_MATRIX
$originalCreateMove = $env:CS16_CAPTURE_CLIENT_TIMING_CREATEMOVE
$originalDirectBoot = $env:CS16_CAPTURE_DIRECT_BOOT
$originalDirectInbox = $env:CS16_CAPTURE_DIRECT_INBOX
$originalDirectMovement = $env:CS16_CAPTURE_DIRECT_MOVEMENT
$originalShmSession = $env:CS16_CAPTURE_SHM_SESSION
$originalEndurance = $env:CS16_CAPTURE_INPUT_ENDURANCE
$directMailbox = $null
try {
    $env:CS16_CAPTURE_PROFILE = $null
    $env:CS16_CAPTURE_TELEMETRY_PIXELS = $null
    $env:CS16_CAPTURE_TIMING_MATRIX = $null
    $env:CS16_CAPTURE_DIAGNOSTIC_FPS = $null
    $env:CS16_CAPTURE_CLIENT_TIMING = $null
    $env:CS16_CAPTURE_SERVER_TIMING = $null
    $env:CS16_CAPTURE_CONTROL_MATRIX = $null
    $env:CS16_CAPTURE_CLIENT_TIMING_CREATEMOVE = $null
    $env:CS16_CAPTURE_DIRECT_BOOT = $null
    $env:CS16_CAPTURE_DIRECT_INBOX = $null
    $env:CS16_CAPTURE_DIRECT_MOVEMENT = $null
    $env:CS16_CAPTURE_SHM_SESSION = $null
    $env:CS16_CAPTURE_INPUT_ENDURANCE = $null
    if ($ControlMatrix -and $TimingMatrix) { throw 'Select one diagnostic matrix.' }
    $usesTiming = $TimingMatrix -or [bool]$ControlMatrix
    if ($TimingMatrix -and (-not $ProfileDirectory -or $VerifyTelemetryPixels)) {
        throw 'Timing matrix requires -ProfileDirectory and collects its own telemetry pixels.'
    }
    if ($ControlMatrix -and (-not $ProfileDirectory -or $VerifyTelemetryPixels)) {
        throw 'Control matrix requires -ProfileDirectory and collects its own telemetry pixels.'
    }
    if ($DirectMovement -and $ControlMatrix -notin 'direct','shm') {
        throw '-DirectMovement requires -ControlMatrix direct or shm.'
    }
    if ($InputEndurance) {
        if (-not $DirectMovement -or $Frames -lt 8500) {
            throw '-InputEndurance requires -DirectMovement and at least 8500 frames.'
        }
        $env:CS16_CAPTURE_INPUT_ENDURANCE = '1'
    }
    if ($PSBoundParameters.ContainsKey('TimingServerTickrate') -and -not $usesTiming) {
        throw '-TimingServerTickrate requires a diagnostic matrix.'
    }
    $hasTurnRates = $PSBoundParameters.ContainsKey('DiagnosticYawRate') -or $PSBoundParameters.ContainsKey('DiagnosticPitchRate')
    if ($hasTurnRates -and $ControlMatrix -ne 'server') {
        throw 'Diagnostic turn rates require -ControlMatrix server.'
    }
    if ($TimingMatrix) { $env:CS16_CAPTURE_TIMING_MATRIX = '1' }
    if ($ControlMatrix) {
        $env:CS16_CAPTURE_CONTROL_MATRIX = "$ControlRepeats"
        $env:CS16_CAPTURE_CLIENT_TIMING_CREATEMOVE = '1'
    }
    if ($PSBoundParameters.ContainsKey('DiagnosticFps')) { $env:CS16_CAPTURE_DIAGNOSTIC_FPS = "$DiagnosticFps" }
    if ($VerifyTelemetryPixels -and -not $ProfileDirectory) { throw 'Telemetry pixel checks require -ProfileDirectory.' }
    if ($ProfileDirectory) {
        if ($VerifyPixels -and ($ControlMatrix -ne 'shm' -or -not $DirectMovement -or $InputEndurance)) {
            throw 'Run pixel readback separately from performance profiling, or in an isolated SHM movement probe.'
        }
        $profile = (New-Item -ItemType Directory -Force -Path $ProfileDirectory).FullName
        foreach ($name in 'receiver.jsonl','consumer.jsonl','telemetry-luma.bin','timing-client.bin','timing_server.csv','receiver-error.txt','shm-input.json') {
            if (Test-Path -LiteralPath (Join-Path $profile $name)) { throw "Profile already exists in $profile." }
        }
        $env:CS16_CAPTURE_PROFILE = Join-Path $profile 'receiver.jsonl'
        if ($VerifyTelemetryPixels) { $env:CS16_CAPTURE_TELEMETRY_PIXELS = '1' }
        if ($usesTiming) {
            $env:CS16_CAPTURE_CLIENT_TIMING = Join-Path $profile 'timing-client.bin'
            $env:CS16_CAPTURE_SERVER_TIMING = '1'
        }
    }
    # Steam's game startup needs a writable temp directory in the invoking session.
    $env:TEMP = (New-Item -ItemType Directory -Force -Path (Join-Path $root 'work/v2/tmp')).FullName
    $env:TMP = $env:TEMP
    $existingServer = Get-NetUDPEndpoint -LocalPort 27033 -ErrorAction SilentlyContinue
    if (($usesTiming -or $ModularAimTraining) -and $existingServer) { throw 'The diagnostic matrix or modular plugin requires its own local server on UDP 27033.' }
    if ($ControlMatrix -eq 'direct') {
        . (Join-Path $PSScriptRoot 'New-DirectControlMailbox.ps1')
        $directMailbox = New-DirectControlMailbox (Join-Path (Split-Path -Parent $game) 'cstrike') $profile
        $env:CS16_CAPTURE_DIRECT_BOOT = [IO.Path]::GetFileName($directMailbox.Boot)
        $env:CS16_CAPTURE_DIRECT_INBOX = $directMailbox.Inbox
    }
    if ($ControlMatrix -eq 'shm') {
        $env:CS16_CAPTURE_SHM_SESSION = [Guid]::NewGuid().ToString('N').Substring(0,16)
    }
    if ($DirectMovement) { $env:CS16_CAPTURE_DIRECT_MOVEMENT = '1' }
    if (-not $existingServer) {
        $serverOptions = @{ AimTraining = $true }
        if ($ModularAimTraining) { $serverOptions.ModularAimTraining = $true }
        if ($usesTiming) {
            $serverOptions.TimingProbe = $true
            if ($PSBoundParameters.ContainsKey('TimingServerTickrate')) {
                $serverOptions.TimingServerTickrate = $TimingServerTickrate
            }
        }
        if ($ControlMatrix -eq 'client') { $serverOptions.DiagnosticClientControl = $true }
        if ($ControlMatrix -in 'direct','shm') {
            if ($DirectMovement) { $serverOptions.DiagnosticDirectMovement = $true }
            else { $serverOptions.DiagnosticDirectControl = $true }
        }
        if ($PSBoundParameters.ContainsKey('DiagnosticYawRate')) { $serverOptions.DiagnosticYawRate = $DiagnosticYawRate }
        if ($PSBoundParameters.ContainsKey('DiagnosticPitchRate')) { $serverOptions.DiagnosticPitchRate = $DiagnosticPitchRate }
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
    if ($LASTEXITCODE -ne 0) {
        if ($ProfileDirectory -and (Test-Path -LiteralPath (Join-Path $profile 'receiver-error.txt'))) {
            Get-Content -LiteralPath (Join-Path $profile 'receiver-error.txt') | Out-Host
        }
        throw 'Capture smoke failed.'
    }
    if ($usesTiming) {
        Copy-Item -LiteralPath $server.TimingProbeOutputPath -Destination (Join-Path $profile 'timing_server.csv')
        if (-not (Test-Path -LiteralPath $env:CS16_CAPTURE_CLIENT_TIMING -PathType Leaf)) {
            throw 'The client timing probe did not create a trace.'
        }
        if ($ControlMatrix) {
            Copy-Item -LiteralPath (Join-Path $root 'work/cs16/counterstrafe-27033/stdout.txt') -Destination (Join-Path $profile 'server_stdout.txt')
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
    $env:CS16_CAPTURE_CONTROL_MATRIX = $originalControl
    $env:CS16_CAPTURE_CLIENT_TIMING_CREATEMOVE = $originalCreateMove
    $env:CS16_CAPTURE_DIRECT_BOOT = $originalDirectBoot
    $env:CS16_CAPTURE_DIRECT_INBOX = $originalDirectInbox
    $env:CS16_CAPTURE_DIRECT_MOVEMENT = $originalDirectMovement
    $env:CS16_CAPTURE_SHM_SESSION = $originalShmSession
    $env:CS16_CAPTURE_INPUT_ENDURANCE = $originalEndurance
    if ($server) {
        if (-not $server.HasExited) { Stop-Process -InputObject $server -Force }
        $server.WaitForExit()
        $server.Dispose()
    }
    if ($directMailbox) {
        foreach ($file in $directMailbox.Owned) { Remove-Item -LiteralPath $file -ErrorAction SilentlyContinue }
        Remove-Item -LiteralPath $directMailbox.Link -ErrorAction SilentlyContinue
    }
}
