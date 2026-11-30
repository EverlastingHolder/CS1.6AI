[CmdletBinding()]
param(
    [string]$GamePath = (Join-Path ${env:ProgramFiles(x86)} 'Steam/steamapps/common/Half-Life/hl.exe'),
    [string]$Checkpoint,
    [string]$OutputDirectory,
    [switch]$Frames,
    [switch]$Burn,
    [switch]$HipFrameProbe,
    [switch]$Background,
    [switch]$KeepGameOpen,
    [switch]$VerifyBackground,
    [ValidateSet(1, 2)][int]$DecisionEveryFrames,
    [switch]$FreezeCnn,
    [switch]$ShortHoldBonus,
    [switch]$RandomStartPitch,
    [switch]$RandomStartAim,
    [ValidateRange(4, 32)][int]$FrameChunkSize,
    [switch]$BatchedGru,
    [ValidateSet(0, 2)][int]$BurnOptimizationLevel = 2,
    [switch]$BurnAutotune,
    [switch]$BurnPersistence,
    [switch]$BurnFusion,
    [ValidateRange(0.0, 3.0)][double]$MissPenaltyPerSecond,
    [ValidateSet('ram','gpu')][string]$FrameStorage = 'ram',
    [string]$RecordRollout,
    [ValidateRange(1, 1000000)][int]$Updates = 6,
    [ValidateRange(1, 1000000)][int]$EpisodesPerUpdate = 8,
    [ValidateRange(0, 1000000)][int]$Evaluate = 8,
    [int]$Seed = 61
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
if ($HipFrameProbe -and (-not $Burn -or $RecordRollout)) {
    throw '-HipFrameProbe requires -Burn and runs separately from -RecordRollout.'
}
if (-not $Burn -and ($FrameStorage -ne 'ram' -or $RecordRollout)) {
    throw '-FrameStorage gpu and -RecordRollout require -Burn.'
}
if ($RecordRollout -and $FrameStorage -ne 'ram') {
    throw '-RecordRollout requires -FrameStorage ram.'
}
if (($Background -or $KeepGameOpen -or $VerifyBackground) -and -not $Burn) {
    throw '-Background, -KeepGameOpen and -VerifyBackground require -Burn.'
}
if (($BurnAutotune -or $BurnPersistence -or $BurnFusion) -and -not $Burn) {
    throw 'Burn backend features require -Burn.'
}
if ($DecisionEveryFrames -and (-not $Burn -or $HipFrameProbe)) {
    throw '-DecisionEveryFrames requires a Burn training or background verification run.'
}
if ($RandomStartPitch -and $RandomStartAim) {
    throw 'Select either vertical or two-axis random starts.'
}
if (($FreezeCnn -or $ShortHoldBonus -or $RandomStartPitch -or $RandomStartAim -or $MissPenaltyPerSecond -or $FrameChunkSize -or $BatchedGru) -and
        (-not $Burn -or $HipFrameProbe -or $VerifyBackground)) {
    throw 'Training options require a live Burn training run.'
}
if ($RecordRollout -and ($FreezeCnn -or $FrameChunkSize -or $BatchedGru)) {
    throw 'Optimizer options require an update rather than rollout recording.'
}
if ($VerifyBackground -and ($HipFrameProbe -or $RecordRollout -or
        ($PSBoundParameters.ContainsKey('FrameStorage') -and $FrameStorage -ne 'gpu'))) {
    throw '-VerifyBackground uses live GPU frames and runs separately from the HIP frame probe and rollout recording.'
}
if ($VerifyBackground) { $Background = $true }
if ($Burn) {
    $Frames = $true
    if (-not $PSBoundParameters.ContainsKey('BurnAutotune')) { $BurnAutotune = $true }
    if (-not $PSBoundParameters.ContainsKey('BurnPersistence')) { $BurnPersistence = $true }
    if (-not $PSBoundParameters.ContainsKey('BurnFusion')) { $BurnFusion = $true }
    if (-not $PSBoundParameters.ContainsKey('FrameStorage') -and -not $RecordRollout) {
        $FrameStorage = 'gpu'
    }
    if (-not $PSBoundParameters.ContainsKey('Updates')) { $Updates = 1 }
    if (-not $PSBoundParameters.ContainsKey('Evaluate')) { $Evaluate = 4 }
}
if ($VerifyBackground -and $Evaluate -eq 0) {
    throw '-VerifyBackground requires at least one evaluation attempt.'
}
if (-not $Checkpoint) {
    $Checkpoint = if ($Burn) {
        $burnWeights = Join-Path $project 'work/cs16/aim-ppo-burn-rocm-verified-20261129100314/initial-weights.json'
        if (-not (Test-Path -LiteralPath $burnWeights -PathType Leaf)) {
            throw 'Default Burn weights are missing. Pass -Checkpoint with a .bpk or exported .json. To import a legacy .pt, pass it explicitly.'
        }
        $burnWeights
    } else {
        Join-Path $project 'work/cs16/aim-hall-head-1000/checkpoint-01387.pt'
    }
}
if (-not $OutputDirectory) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $mode = if ($VerifyBackground) { 'burn-background-check' } elseif ($HipFrameProbe) { 'burn-hip-frame-probe' } elseif ($Burn) { 'burn-rocm-frames' }
        elseif ($Frames) { 'frames' } else { 'features' }
    $OutputDirectory = Join-Path $project "work/cs16/aim-ppo-backbuffer-$mode-$stamp"
}
$checkpointPath = (Resolve-Path -LiteralPath $Checkpoint).ProviderPath
$game = (Resolve-Path -LiteralPath $GamePath).ProviderPath
if (Get-Process -Name hl -ErrorAction SilentlyContinue) {
    throw 'Close the existing CS client before starting the dedicated PPO client.'
}
$output = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
if (Test-Path -LiteralPath (Join-Path $output 'progress.jsonl')) {
    throw 'Use a new output directory when resuming PPO from a checkpoint.'
}
$extension = [IO.Path]::GetExtension($checkpointPath)
if (-not $Burn -or $extension -eq '.pt') {
    $python = if ($Frames -and -not $Burn) { Join-Path $project 'work/visual-policy-gpu-tools/venv/Scripts/python.exe' }
        else { Join-Path $project 'work/.venv/Scripts/python.exe' }
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "PPO Python environment is missing at $python."
    }
} elseif ($extension -notin '.json', '.bpk') {
    throw 'Burn accepts a training checkpoint (.bpk), a weight export (.json), or PyTorch weights (.pt).'
}
$runtime = Join-Path $output 'runtime'
& (Join-Path $PSScriptRoot 'Build-CnnBackbufferProbe.ps1') -AimPpo -Frames:$Frames -Checkpoint $checkpointPath -OutputDirectory $runtime

$port = 27033
$listener = Get-NetUDPEndpoint -LocalPort $port -ErrorAction SilentlyContinue
if (-not $listener) {
    & (Join-Path $project 'сервер/Start-Counterstrafe.ps1') -AimTraining
    $deadline = [DateTime]::UtcNow.AddSeconds(8)
    do {
        Start-Sleep -Milliseconds 100
        $listener = Get-NetUDPEndpoint -LocalPort $port -ErrorAction SilentlyContinue
    } until ($listener -or [DateTime]::UtcNow -ge $deadline)
}
if (-not $listener -or @($listener | Where-Object {
    (Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue).ProcessName -eq 'hlds'
}).Count -eq 0) {
    throw 'The local CS server is unavailable on UDP 27033.'
}

Write-Host "PPO output: $output"
if ($Burn) {
    $burnProject = Join-Path $project 'work/burn-rocm-smoke'
    $burnBuild = @{
        OptimizationLevel = $BurnOptimizationLevel
        Autotune = $BurnAutotune
        Persistence = $BurnPersistence
        Fusion = $BurnFusion
    }
    & (Join-Path $burnProject 'Build-BurnRocmSmoke.ps1') @burnBuild
    $weights = $checkpointPath
    if ($extension -eq '.pt') {
        $weights = Join-Path $output 'initial-weights.json'
        & $python (Join-Path $burnProject 'Export-BurnAimWeights.py') --input $checkpointPath --output $weights
        if ($LASTEXITCODE -ne 0) { throw "Burn weight export exited with code $LASTEXITCODE." }
    } elseif ($RecordRollout) {
        $name = if ($extension -eq '.bpk') { 'initial-checkpoint.bpk' } else { 'initial-weights.json' }
        $weights = Join-Path $output $name
        if ($checkpointPath -ne $weights) {
            Copy-Item -LiteralPath $checkpointPath -Destination $weights
        }
    }
    $arguments = if ($VerifyBackground) { @($weights, '--background-probe', $runtime, $game, $output, "$Evaluate") }
        elseif ($HipFrameProbe) { @($weights, '--hip-probe', $runtime, $game, $output) }
        else { @($weights, $runtime, $game, $output, "$EpisodesPerUpdate", "$Evaluate", "$Seed", $FrameStorage.ToLowerInvariant(), "$Updates") }
    if ($RecordRollout) { $arguments += $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RecordRollout) }
    $launchOptions = @{
        CS16_PPO_BACKGROUND = if ($Background) { '1' } else { $null }
        CS16_PPO_KEEP_GAME_OPEN = if ($KeepGameOpen) { '1' } else { $null }
        CS16_PPO_DECISION_EVERY_FRAMES = if ($DecisionEveryFrames) { "$DecisionEveryFrames" } else { $null }
        CS16_PPO_FREEZE_CNN = if ($FreezeCnn) { '1' } else { $null }
        CS16_PPO_SHORT_HOLD_BONUS = if ($ShortHoldBonus) { '1' } else { $null }
        CS16_PPO_RANDOM_START_PITCH = if ($RandomStartPitch) { '1' } else { $null }
        CS16_PPO_TWO_AXES = if ($RandomStartAim) { '1' } else { $null }
        CS16_PPO_FRAME_CHUNK = if ($FrameChunkSize) { "$FrameChunkSize" } else { $null }
        CS16_PPO_BATCHED_GRU = if ($BatchedGru) { '1' } else { $null }
        CS16_PPO_MISS_PENALTY_PER_SECOND = if ($MissPenaltyPerSecond) {
            $MissPenaltyPerSecond.ToString([Globalization.CultureInfo]::InvariantCulture)
        } else { $null }
    }
    $previousLaunchOptions = @{}
    $cacheLock = $null
    $usingCacheDirectory = $false
    try {
        if ($BurnPersistence) {
            $cacheDirectory = (New-Item -ItemType Directory -Force -Path (Join-Path $burnProject 'ppo-cache')).FullName
            $lockPath = Join-Path $cacheDirectory 'launcher.lock'
            # Windows Turso uses single-process WAL. Keep the lease until the trainer has exited.
            try {
                $cacheLock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
            } catch [IO.IOException] {
                throw "Cannot lock the Burn PPO cache at $cacheDirectory. $($_.Exception.Message)"
            }
            Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'burn-ppo-cubecl.toml') -Destination (Join-Path $cacheDirectory 'cubecl.toml') -Force
            Push-Location -LiteralPath $cacheDirectory
            $usingCacheDirectory = $true
            Write-Host "Burn PPO kernel cache: $cacheDirectory"
        }
        foreach ($name in $launchOptions.Keys) {
            $previousLaunchOptions[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            if ($null -eq $launchOptions[$name]) {
                Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
            } else {
                [Environment]::SetEnvironmentVariable($name, $launchOptions[$name], 'Process')
            }
        }
        & (Join-Path $burnProject 'Invoke-BurnRocmSmoke.ps1') -Binary 'burn-frame-ppo' -ArgumentList $arguments
    } finally {
        if ($usingCacheDirectory) { Pop-Location }
        if ($cacheLock) { $cacheLock.Dispose() }
        foreach ($name in $previousLaunchOptions.Keys) {
            if ($null -eq $previousLaunchOptions[$name]) {
                Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
            } else {
                [Environment]::SetEnvironmentVariable($name, $previousLaunchOptions[$name], 'Process')
            }
        }
    }
    return
}
$trainerArguments = @(
    '--runtime', $runtime, '--game', $game, '--output', $output, '--resume-from', $checkpointPath,
    '--updates', $Updates, '--episodes-per-update', $EpisodesPerUpdate, '--evaluate', $Evaluate, '--seed', $Seed
)
if ($Frames) { $trainerArguments += '--frames' }
& $python (Join-Path $project 'aim_backbuffer_train.py') @trainerArguments
if ($LASTEXITCODE -ne 0) { throw "Backbuffer PPO exited with code $LASTEXITCODE." }
