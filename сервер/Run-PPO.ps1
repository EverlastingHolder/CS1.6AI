param(
    [Parameter(Mandatory)]
    [string]$RunDirectory,
    [string]$ResumeFrom,
    [ValidateRange(1, 65535)]
    [int]$Environments = 2,
    [ValidateRange(1, 65535)]
    [int]$BaseGamePort = 27017,
    [ValidateRange(1, 65535)]
    [int]$BaseBridgePort = 27016,
    [ValidatePattern('^[A-Za-z0-9_-]+$')]
    [string]$Map = 'de_dust2',
    [string]$PositionsFile,
    [switch]$MapSpawns,
    [switch]$AimOnly,
    [switch]$AimAxes,
    [switch]$AimContinuous,
    [ValidateRange(1, [int]::MaxValue)]
    [int]$RolloutSteps = 128,
    [ValidateRange(1, [int]::MaxValue)]
    [int]$Checkpoints = 4,
    [ValidateRange(1, [int]::MaxValue)]
    [int]$StepsPerCheckpoint = 32768,
    [ValidateRange(1, [int]::MaxValue)]
    [int]$DurationSeconds,
    [double]$EntCoef = 0.0,
    [ValidateRange(1, [int]::MaxValue)]
    [int]$TimeScale = 128,
    [ValidateRange(0, 1000)]
    [int]$FramePauseMicroseconds = 0,
    [switch]$DamageRewards,
    [switch]$MarksmanshipRewards,
    [switch]$KillOnlyRewards,
    [switch]$AimPracticeRewards,
    [switch]$AimTrackingRewards,
    [switch]$AimPrecision,
    [switch]$AimContactOnly,
    [switch]$AimHeadBonus,
    [switch]$OpponentCeasefire,
    [switch]$AgentCeasefire,
    [switch]$BlockRollouts,
    [switch]$Evaluate,
    [ValidateRange(1, [int]::MaxValue)]
    [int]$DuelsPerScenario = 25
)

$ErrorActionPreference = 'Stop'

if ($AimTrackingRewards -and ($DamageRewards -or $MarksmanshipRewards -or $KillOnlyRewards -or $AimPracticeRewards)) {
    throw 'AimTrackingRewards is a standalone reward mode.'
}
if ($AimPrecision -and -not $AimTrackingRewards) {
    throw 'AimPrecision requires -AimTrackingRewards.'
}
if ($AimContactOnly -and -not $AimPrecision) {
    throw 'AimContactOnly requires -AimPrecision.'
}
if ($AimHeadBonus -and -not $AimContactOnly) {
    throw 'AimHeadBonus requires -AimContactOnly.'
}
if ($AimAxes -and $AimContinuous) {
    throw '-AimAxes and -AimContinuous cannot be combined.'
}
if (($AimAxes -or $AimContinuous) -and (-not $AimOnly -or -not $AimPrecision)) {
    throw '-AimAxes and -AimContinuous require -AimOnly and -AimPrecision.'
}
if ($AimOnly -and ($AimAxes -or $AimContinuous) -and -not $PSBoundParameters.ContainsKey('PositionsFile')) {
    throw '-AimOnly with -AimAxes or -AimContinuous requires an explicit -PositionsFile.'
}
if ($AimOnly -and $MapSpawns) {
    throw 'AimOnly requires fixed positions. Remove -MapSpawns.'
}
if ($AimOnly -and $Map -ne 'aim_ak-colt' -and -not $PSBoundParameters.ContainsKey('PositionsFile')) {
    throw 'AimOnly requires aim_ak-colt or a -PositionsFile containing aim01.'
}
if ([Math]::Max($BaseGamePort, $BaseBridgePort) + $Environments - 1 -gt 65535) {
    throw 'The requested server count exceeds the available port range.'
}
if ($EntCoef -lt 0 -or [double]::IsNaN($EntCoef) -or [double]::IsInfinity($EntCoef)) {
    throw 'EntCoef must be finite and nonnegative.'
}

$projectPath = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectPath 'work/.venv/Scripts/python.exe'
$trainer = Join-Path $projectPath 'ppo_train.py'
$serverScript = Join-Path $PSScriptRoot 'Start-DuelBridge.ps1'
$runPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDirectory)
$modelPath = Join-Path $runPath 'model'
$resumeCheckpoint = $null
if ($PSBoundParameters.ContainsKey('ResumeFrom')) {
    if (-not (Test-Path -LiteralPath $ResumeFrom -PathType Leaf)) {
        throw "Resume checkpoint was not found: '$ResumeFrom'."
    }
    $resumeCheckpoint = (Resolve-Path -LiteralPath $ResumeFrom).Path
}
$null = New-Item -ItemType Directory -Path $runPath
$customPositions = $PSBoundParameters.ContainsKey('PositionsFile')

function Invoke-PPOStage([string]$Stage, [int]$ServerCount, [string[]]$TrainerArgs) {
    $servers = [System.Collections.Generic.List[System.Diagnostics.Process]]::new()
    $stdout = Join-Path $runPath "$Stage-stdout.txt"
    $stderr = Join-Path $runPath "$Stage-stderr.txt"
    try {
        for ($index = 0; $index -lt $ServerCount; $index++) {
            $bridgePort = $BaseBridgePort + $index
            $serverArgs = @{
                GamePort = $BaseGamePort + $index
                BridgePort = $bridgePort
                LogDirectory = Join-Path $runPath "$Stage-servers/$bridgePort"
                TimeScale = $TimeScale
                FramePauseMicroseconds = $FramePauseMicroseconds
                Map = $Map
                MapSpawns = $MapSpawns
                AimOnly = $AimOnly
                OpponentCeasefire = $OpponentCeasefire
                AgentCeasefire = $AgentCeasefire
                Quiet = $true
            }
            if ($customPositions) {
                $serverArgs.PositionsFile = $PositionsFile
            }
            $servers.Add((& $serverScript @serverArgs))
        }

        # The native invocation waits for Python to exit; logs only go to files.
        & $python -u $trainer $Stage $modelPath @TrainerArgs 1> $stdout 2> $stderr
        if ($LASTEXITCODE -ne 0) {
            throw "PPO $Stage failed with exit code $LASTEXITCODE. See $stderr"
        }
    } finally {
        foreach ($server in $servers) {
            if (-not $server.HasExited) {
                Stop-Process -Id $server.Id
                $server.WaitForExit()
            }
        }
    }
}

$ports = @($BaseBridgePort..($BaseBridgePort + $Environments - 1))
$trainingArgs = @('--checkpoints', "$Checkpoints", '--steps-per-checkpoint', "$StepsPerCheckpoint",
    '--ent-coef', $EntCoef.ToString([Globalization.CultureInfo]::InvariantCulture),
    '--rollout-steps', "$RolloutSteps", '--bridge-ports') + $ports
if ($DamageRewards) {
    $trainingArgs += '--damage-rewards'
}
if ($MarksmanshipRewards) {
    $trainingArgs += '--marksmanship-rewards'
}
if ($KillOnlyRewards) {
    $trainingArgs += '--kill-only-rewards'
}
if ($AimPracticeRewards) {
    $trainingArgs += '--aim-practice-rewards'
}
if ($AimTrackingRewards) {
    $trainingArgs += '--aim-tracking-rewards'
}
if ($AimPrecision) {
    $trainingArgs += '--aim-precision'
}
if ($AimAxes) {
    $trainingArgs += '--aim-axes'
}
if ($AimContinuous) {
    $trainingArgs += '--aim-continuous'
}
if ($AimContactOnly) {
    $trainingArgs += '--aim-contact-only'
}
if ($AimHeadBonus) {
    $trainingArgs += '--aim-head-bonus'
}
if ($resumeCheckpoint) {
    $trainingArgs += @('--resume-from', $resumeCheckpoint)
}
if ($AimOnly -and -not ($AimAxes -or $AimContinuous)) {
    $trainingArgs += @('--scenario', 'aim01')
}
if ($BlockRollouts) {
    $trainingArgs += '--block-rollouts'
}
if ($PSBoundParameters.ContainsKey('DurationSeconds')) {
    $trainingArgs += @('--duration-seconds', "$DurationSeconds")
}

$summary = [ordered]@{
    status = 'running'
    environments = $Environments
    bridge_ports = $ports
    timescale = $TimeScale
    frame_pause_microseconds = $FramePauseMicroseconds
    map = $Map
    map_spawns = [bool]$MapSpawns
    aim_only = [bool]$AimOnly
    aim_precision = [bool]$AimPrecision
    aim_axes = [bool]$AimAxes
    aim_continuous = [bool]$AimContinuous
    aim_contact_only = [bool]$AimContactOnly
    aim_head_bonus = [bool]$AimHeadBonus
    opponent_ceasefire = [bool]($OpponentCeasefire -or $AimOnly)
    agent_ceasefire = [bool]($AgentCeasefire -or $AimOnly)
}
$summaryPath = Join-Path $runPath 'job.json'
try {
    Invoke-PPOStage 'train' $Environments $trainingArgs
    $summary.training = Get-Content -Raw -LiteralPath (Join-Path $modelPath 'training.json') | ConvertFrom-Json
    if ($Evaluate) {
        Invoke-PPOStage 'evaluate' 1 @('--bridge-port', "$BaseBridgePort", '--duels-per-scenario', "$DuelsPerScenario")
        $evaluation = Get-Content -Raw -LiteralPath (Join-Path $modelPath 'evaluation.json') | ConvertFrom-Json
        $summary.selected = $evaluation.selected
    }
    $summary.status = 'complete'
} catch {
    $summary.status = 'failed'
    $summary.error = $_.Exception.Message
    throw
} finally {
    $summary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $summaryPath -Encoding UTF8
}
Get-Content -Raw -LiteralPath $summaryPath
