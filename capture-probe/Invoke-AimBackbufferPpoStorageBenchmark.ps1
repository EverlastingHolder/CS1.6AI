[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$Checkpoint,
    [string]$GamePath,
    [switch]$Resume,
    [ValidateRange(1, 8)][int]$Repetitions = 2
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$burn = Join-Path $root 'work/burn-rocm-smoke'
$output = (New-Item -ItemType Directory -Force $OutputDirectory).FullName
$recording = Join-Path $output 'rollout.bgra'
$collection = Join-Path $output 'collection'
$weights = Join-Path $collection 'initial-weights.json'
$nativeWeights = Join-Path $collection 'initial-checkpoint.bpk'
if (-not $Resume -and (Test-Path -LiteralPath $collection)) { throw 'Choose a new benchmark output directory.' }
if (Get-Process -Name 'burn-frame-ppo' -ErrorAction SilentlyContinue) {
    throw 'Close the other Burn PPO trainer before measuring per-process VRAM.'
}

$collect = @{
    Burn = $true; Updates = 1; EpisodesPerUpdate = 2; Evaluate = 0
    BurnOptimizationLevel = 0; BurnAutotune = $false; BurnPersistence = $false; BurnFusion = $false
    OutputDirectory = $collection; RecordRollout = $recording
}
if ($Checkpoint) {
    $collect.Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).ProviderPath
}
if ($GamePath) { $collect.GamePath = $GamePath }
if ($Resume) {
    if (Test-Path -LiteralPath $nativeWeights -PathType Leaf) { $weights = $nativeWeights }
    if (-not (Test-Path -LiteralPath $recording -PathType Leaf) -or
        -not (Test-Path -LiteralPath $weights -PathType Leaf)) {
        throw '-Resume requires a completed recording and its starting weights.'
    }
    & (Join-Path $burn 'Build-BurnRocmSmoke.ps1')
} else {
    & (Join-Path $PSScriptRoot 'Invoke-AimBackbufferPpo.ps1') @collect
    if (Test-Path -LiteralPath $nativeWeights -PathType Leaf) { $weights = $nativeWeights }
}

for ($repeat = 1; $repeat -le $Repetitions; $repeat++) {
    $order = if ($repeat % 2 -eq 1) { 'ram', 'gpu' } else { 'gpu', 'ram' }
    foreach ($storage in $order) {
        $run = (New-Item -ItemType Directory -Force (Join-Path $output "$storage-$repeat")).FullName
        if ($Resume -and (Test-Path -LiteralPath (Join-Path $run 'benchmark.json')) -and
            (Test-Path -LiteralPath (Join-Path $run 'vram.csv'))) { continue }
        $phaseFile = Join-Path $run 'phase.txt'
        if (Test-Path -LiteralPath $phaseFile) { Remove-Item -LiteralPath $phaseFile }
        $probe = Start-ThreadJob -ArgumentList $run -ScriptBlock {
            param($Run)
            $signal = Join-Path $Run 'phase.txt'
            while ($true) {
                $trainer = Get-Process -Name 'burn-frame-ppo' -ErrorAction SilentlyContinue
                if ($trainer -and (Test-Path -LiteralPath $signal)) {
                    $phase = Get-Content -LiteralPath $signal -Raw -ErrorAction SilentlyContinue
                    $sample = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue
                    $owned = @($sample.CounterSamples | Where-Object InstanceName -Like "pid_$($trainer.Id)_*")
                    if ($owned.Count -gt 0 -and $phase) {
                        [pscustomobject]@{
                            utc = [DateTime]::UtcNow.ToString('O')
                            phase = $phase
                            vram_bytes = ($owned | Measure-Object CookedValue -Sum).Sum
                        }
                    }
                    if ($phase -eq 'done') { break }
                }
                Start-Sleep -Milliseconds 200
            }
        }
        try {
            & (Join-Path $burn 'Invoke-BurnRocmSmoke.ps1') -Binary 'burn-frame-ppo' -ArgumentList @(
                $weights, '--replay', $recording, $run, $storage
            )
        } finally {
            Stop-Job $probe
            Receive-Job $probe | Select-Object utc,phase,vram_bytes |
                Export-Csv -NoTypeInformation -LiteralPath (Join-Path $run 'vram.csv')
            Remove-Job $probe
        }
    }
}
