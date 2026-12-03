[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$GamePath,
    [ValidateRange(1,100000)][int]$Frames=100,
    [switch]$VerifyPixels, [string]$OutputDirectory, [string]$ProfileDirectory,
    [switch]$VerifyTelemetryPixels, [switch]$TimingMatrix,
    [switch]$ModularAimTraining,
    [switch]$TerminalTiming,
    [switch]$TrainingAcceptance,
    [switch]$TrainingFaults,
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
$originalTrainingProtocol = $env:CS16_TRAINING_PROTOCOL
$originalTerminalTiming = $env:CS16_CAPTURE_TERMINAL_TIMING
$originalTrainingAcceptance = $env:CS16_TRAINING_ACCEPTANCE
$originalKeepGame = $env:CS16_TRAINING_KEEP_GAME
$ownedGame = $null
$profile = $null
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
    $env:CS16_CAPTURE_TERMINAL_TIMING = $null
    $env:CS16_TRAINING_PROTOCOL = if ($ModularAimTraining) { '2' } else { $null }
    $env:CS16_TRAINING_ACCEPTANCE = if ($TrainingAcceptance) { '1' } else { $null }
    $env:CS16_TRAINING_KEEP_GAME = if ($TrainingFaults) { '1' } else { $null }
    if ($TrainingFaults -and (-not $ModularAimTraining -or -not $ProfileDirectory)) {
        throw '-TrainingFaults requires -ModularAimTraining and a fresh -ProfileDirectory.'
    }
    if ($TrainingAcceptance -and -not $ProfileDirectory) {
        throw '-TrainingAcceptance requires a fresh -ProfileDirectory.'
    }
    if ($ControlMatrix -and $TimingMatrix) { throw 'Select one diagnostic matrix.' }
    if ($TerminalTiming -and (-not $ModularAimTraining -or $ControlMatrix -ne 'shm' -or $ControlRepeats -ne 1)) {
        throw '-TerminalTiming requires -ModularAimTraining -ControlMatrix shm -ControlRepeats 1.'
    }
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
    if ($TerminalTiming) { $env:CS16_CAPTURE_TERMINAL_TIMING = '1' }
    if ($PSBoundParameters.ContainsKey('DiagnosticFps')) { $env:CS16_CAPTURE_DIAGNOSTIC_FPS = "$DiagnosticFps" }
    if ($VerifyTelemetryPixels -and -not $ProfileDirectory) { throw 'Telemetry pixel checks require -ProfileDirectory.' }
    if ($ProfileDirectory) {
        if ($VerifyPixels -and ($ControlMatrix -ne 'shm' -or -not $DirectMovement -or $InputEndurance)) {
            throw 'Run pixel readback separately from performance profiling, or in an isolated SHM movement probe.'
        }
        $profile = (New-Item -ItemType Directory -Force -Path $ProfileDirectory).FullName
        if (@(Get-ChildItem -LiteralPath $profile -Force).Count) { throw "Profile directory must be empty: $profile" }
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
        if ($TrainingFaults) {
            $diagnosticRcon = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(16)).ToLowerInvariant()
            $serverOptions.RconPassword = $diagnosticRcon
        }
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
    $gameCheckClock = [Diagnostics.Stopwatch]::StartNew()
    $serverCpuBefore = if ($server) { $server.TotalProcessorTime.TotalMilliseconds } else { $null }
    & (Join-Path $output 'hip-smoke.exe') @arguments
    $smokeExitCode = $LASTEXITCODE
    if ($TrainingFaults) {
        $retained = @(Get-Process -Name hl -ErrorAction SilentlyContinue)
        if ($retained.Count -eq 1 -and $retained[0].Path -eq $game) { $ownedGame = $retained }
    }
    if ($smokeExitCode -ne 0) {
        if ($ProfileDirectory -and (Test-Path -LiteralPath (Join-Path $profile 'receiver-error.txt'))) {
            Get-Content -LiteralPath (Join-Path $profile 'receiver-error.txt') | Out-Host
        }
        throw 'Capture smoke failed.'
    }
    if ($TrainingAcceptance -and $ControlMatrix -eq 'shm') {
        & (Join-Path $PSScriptRoot 'Test-TrainingTerminalNeutral.ps1') -ProfileDirectory $profile |
            Set-Content -LiteralPath (Join-Path $profile 'terminal-neutral-check.json') -Encoding utf8
        Write-Output 'Terminal SHM neutral PASS (publication before reply and matching APPLIED).'
    }
    $gameCheckClock.Stop()
    if ($ProfileDirectory -and $server) {
        $server.Refresh()
        @{
            plugin = $(if ($ModularAimTraining) { 'v2' } else { 'legacy' })
            frames = $Frames
            diagnostic_fps = $DiagnosticFps
            server_tickrate = $TimingServerTickrate
            wall_ms = $gameCheckClock.Elapsed.TotalMilliseconds
            server_cpu_ms = $server.TotalProcessorTime.TotalMilliseconds - $serverCpuBefore
            scope = 'whole game check including client startup, smoke, and diagnostic matrix; one-core CPU time'
        } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $profile 'server-load.json') -Encoding utf8
        Copy-Item -LiteralPath (Join-Path $root 'work/cs16/counterstrafe-27033/stdout.txt') -Destination (Join-Path $profile 'server_stdout.txt') -Force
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
    if ($TrainingFaults) {
        $ownedGame = @(Get-Process -Name hl -ErrorAction Stop)
        if ($ownedGame.Count -ne 1 -or $ownedGame[0].Path -ne $game) { throw 'Cannot identify retained diagnostic game client.' }
        $ownershipPath = Join-Path $profile 'owned-processes.json'
        @{
            run_id = [Guid]::NewGuid().ToString('N')
            game_pid = $ownedGame[0].Id
            game_path = $ownedGame[0].Path
            game_start_ticks = $ownedGame[0].StartTime.ToUniversalTime().Ticks.ToString()
            server_pid = $server.Id
            server_path = $server.Path
            server_start_ticks = $server.StartTime.ToUniversalTime().Ticks.ToString()
            game_port = 27033
            training_port = 27034
        } | ConvertTo-Json | Set-Content -LiteralPath $ownershipPath -Encoding utf8
        & (Join-Path $PSScriptRoot 'Test-TrainingLifecycle.ps1') -OwnershipManifest $ownershipPath -GamePort 27033 -TrainingPort 27034 -RconPassword $diagnosticRcon -OutputDirectory (Join-Path $profile 'lifecycle')
        # Rejoin the same live HLDS with a new owned client and a fresh receiver
        # session. Keep the primary acceptance traces intact.
        $returnProfile = (New-Item -ItemType Directory -Path (Join-Path $profile 'client_return')).FullName
        $savedProfile = $env:CS16_CAPTURE_PROFILE
        $savedAcceptance = $env:CS16_TRAINING_ACCEPTANCE
        $savedKeepGame = $env:CS16_TRAINING_KEEP_GAME
        try {
            $env:CS16_CAPTURE_PROFILE = Join-Path $returnProfile 'receiver.jsonl'
            $env:CS16_TRAINING_ACCEPTANCE = $null
            $env:CS16_TRAINING_KEEP_GAME = $null
            & (Join-Path $output 'hip-smoke.exe') (Join-Path $output 'backbuffer-bench32.exe') $game 8
            if ($LASTEXITCODE -ne 0) { throw 'Client return on the existing HLDS failed.' }
            Set-Content -LiteralPath (Join-Path $returnProfile 'passed.txt') -Value 'New client and TCP session rejoined the same live HLDS; reset, START, SAMPLE and GPU smoke passed.'
        } finally {
            $env:CS16_CAPTURE_PROFILE = $savedProfile
            $env:CS16_TRAINING_ACCEPTANCE = $savedAcceptance
            $env:CS16_TRAINING_KEEP_GAME = $savedKeepGame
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
    $env:CS16_TRAINING_PROTOCOL = $originalTrainingProtocol
    $env:CS16_CAPTURE_TERMINAL_TIMING = $originalTerminalTiming
    $env:CS16_TRAINING_ACCEPTANCE = $originalTrainingAcceptance
    $env:CS16_TRAINING_KEEP_GAME = $originalKeepGame
    if ($ownedGame) {
        foreach ($process in $ownedGame) {
            $process.Refresh()
            if (-not $process.HasExited) { Stop-Process -InputObject $process -Force }
            $process.Dispose()
        }
    }
    if ($server) {
        if (-not $server.HasExited) { Stop-Process -InputObject $server -Force }
        $server.WaitForExit()
        $server.Dispose()
        if ($profile) {
            foreach ($file in 'stdout','stderr') {
                $sourceLog = Join-Path $root "work/cs16/counterstrafe-27033/$file.txt"
                if (Test-Path -LiteralPath $sourceLog) {
                    Copy-Item -LiteralPath $sourceLog -Destination (Join-Path $profile "server_$file.txt") -Force
                }
            }
        }
    }
    if ($directMailbox) {
        foreach ($file in $directMailbox.Owned) { Remove-Item -LiteralPath $file -ErrorAction SilentlyContinue }
        Remove-Item -LiteralPath $directMailbox.Link -ErrorAction SilentlyContinue
    }
}
