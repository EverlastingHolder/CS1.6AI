[CmdletBinding()]
param([string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path (Split-Path -Parent $PSScriptRoot) ('work/v2/terminal-verifier-' + [Guid]::NewGuid().ToString('N'))
}
$directory = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
$checker = Join-Path $PSScriptRoot 'Test-TrainingTerminalNeutral.ps1'
$terminal = @{ phase='TERMINAL'; snapshot_id=7; episode_id=1 }
$rows = @(
    @{ qpc_hz=1000 },
    @{ phase='training-contract'; command='STEP 1'; send=100; received=200; snapshot=$terminal; state=@{ms=3205} }
)
foreach ($command in @('STEP 2','STEP 3','STATE STEP 0','STATE CONTROL 1','STATE START','INPUT 32')) {
    $rows += @{ phase='training-terminal-blocked'; command=$command; send=210; received=280; snapshot=$terminal }
}
$rows += @{ phase='training-reset-recovery'; command='STATE HEADRESET 0'; send=290; received=300; snapshot=@{phase='READY';episode_id=2;snapshot_id=8} }
$rows += @{ phase='training-reset-recovery'; command='STEP 1'; send=310; received=330; snapshot=@{phase='RUNNING';episode_id=2;snapshot_id=9} }
$rows | ForEach-Object { ConvertTo-Json -InputObject $_ -Depth 5 -Compress } | Set-Content (Join-Path $directory 'consumer.jsonl') -Encoding utf8
$commands = @(
    @{ generation=1;seq=1;mask=1;publish_qpc=90 },
    @{ generation=1;seq=2;mask=0;publish_qpc=150 },
    @{ generation=1;seq=3;mask=1;publish_qpc=320 }
)
$acks = @(
    @{ generation=1;seq=2;mask=0;flags=1;publish_qpc=150;read_qpc=155;apply_qpc=160 },
    @{ generation=1;seq=3;mask=1;flags=1;publish_qpc=320;read_qpc=323;apply_qpc=325 }
)
function Write-Shm($PublicationRows, $AcknowledgementRows) {
    @{commands=@($PublicationRows);acks=@($AcknowledgementRows)} | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $directory 'shm-input.json') -Encoding utf8
}
function Require-Rejection([string]$Expected) {
    try { & $checker -ProfileDirectory $directory | Out-Null } catch {
        if ($_.Exception.Message.Contains($Expected)) { return }
        throw
    }
    throw "Verifier accepted invalid evidence: $Expected"
}
Write-Shm $commands $acks
$valid = (& $checker -ProfileDirectory $directory) | ConvertFrom-Json
if ($valid.blocked_commands -ne 6 -or $valid.terminal_reactivation_publications -ne 0 -or -not $valid.reset_restored_input_applied) { throw 'Valid evidence rejected or misreported.' }
Write-Shm ($commands + @{generation=1;seq=4;mask=2;publish_qpc=230}) $acks
Require-Rejection 'reactivated after known Terminal'
Write-Shm ($commands + @{generation=1;seq=4;mask=32;publish_qpc=299}) $acks
Require-Rejection 'reactivated after known Terminal'
Write-Shm $commands @($acks[1])
Require-Rejection 'Terminal neutral has no matching ordered APPLIED'
Write-Shm $commands @($acks[0])
Require-Rejection 'Restored input has no matching APPLIED'
Write-Shm @($commands[0],$commands[2]) $acks
Require-Rejection 'Terminal STEP did not publish neutral'
Write-Shm @($commands[0],$commands[1]) $acks
Require-Rejection 'Successful RESET did not restore SHM input'
Write-Shm $commands $acks
Write-Output 'Terminal neutral verifier PASS (7 cases: valid, STEP/INPUT reactivation, missing neutral/ACK, missing restored input/ACK).'
