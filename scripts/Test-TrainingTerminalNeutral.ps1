[CmdletBinding()]
param([Parameter(Mandatory)][string]$ProfileDirectory)
$ErrorActionPreference = 'Stop'
$rows = @(Get-Content -LiteralPath (Join-Path $ProfileDirectory 'consumer.jsonl') | ForEach-Object { $_ | ConvertFrom-Json })
$hz = $rows[0].qpc_hz
if ($hz -le 0) { throw 'Invalid QPC frequency.' }
$terminal = @($rows | Where-Object { $_.phase -eq 'training-contract' -and $_.command -eq 'STEP 1' -and $_.snapshot.phase -eq 'TERMINAL' })
if ($terminal.Count -ne 1) { throw 'Expected one held-input terminal STEP in the acceptance probe.' }
$shm = Get-Content -LiteralPath (Join-Path $ProfileDirectory 'shm-input.json') -Raw | ConvertFrom-Json
$neutral = @($shm.commands | Where-Object { $_.mask -eq 0 -and $_.publish_qpc -ge $terminal[0].send -and $_.publish_qpc -le $terminal[0].received })
if ($neutral.Count -ne 1) { throw 'Terminal STEP did not publish neutral before replying.' }
$previous = @($shm.commands | Where-Object { $_.generation -eq $neutral[0].generation -and $_.seq -lt $neutral[0].seq } | Sort-Object seq)
if (-not $previous.Count -or $previous[-1].mask -ne 1) { throw 'The terminal neutral did not release held SHM input.' }
$ack = @($shm.acks | Where-Object { $_.generation -eq $neutral[0].generation -and $_.seq -eq $neutral[0].seq -and $_.flags -eq 1 -and $_.mask -eq 0 })
if ($ack.Count -ne 1 -or $ack[0].publish_qpc -ne $neutral[0].publish_qpc -or $ack[0].read_qpc -lt $neutral[0].publish_qpc -or $ack[0].apply_qpc -lt $ack[0].read_qpc) {
    throw 'Terminal neutral has no matching ordered APPLIED acknowledgement.'
}
$blocked = @($rows | Where-Object { $_.phase -eq 'training-terminal-blocked' -and $_.command })
$recovery = @($rows | Where-Object { $_.phase -eq 'training-reset-recovery' -and $_.command -eq 'STATE HEADRESET 0' })
if ($blocked.Count -lt 5 -or $recovery.Count -ne 1 -or $recovery[0].snapshot.phase -ne 'READY') {
    throw 'Missing repeated-input / successful RESET regression evidence.'
}
foreach ($row in $blocked) {
    if ($row.snapshot.phase -ne 'TERMINAL' -or $row.snapshot.snapshot_id -ne $terminal[0].snapshot.snapshot_id -or $row.snapshot.episode_id -ne $terminal[0].snapshot.episode_id) {
        throw 'A command after known Terminal changed the final snapshot.'
    }
}
$reactivated = @($shm.commands | Where-Object { $_.mask -ne 0 -and $_.publish_qpc -ge $terminal[0].received -and $_.publish_qpc -le $recovery[0].received })
if ($reactivated.Count) { throw 'Input was reactivated after known Terminal before successful RESET.' }
$resumed = @($rows | Where-Object { $_.phase -eq 'training-reset-recovery' -and $_.command -eq 'STEP 1' })
if ($resumed.Count -ne 1 -or $resumed[0].snapshot.phase -ne 'RUNNING') { throw 'Missing running STEP after RESET.' }
$restored = @($shm.commands | Where-Object { $_.mask -eq 1 -and $_.publish_qpc -ge $resumed[0].send -and $_.publish_qpc -le $resumed[0].received })
if (-not $restored.Count) { throw 'Successful RESET did not restore SHM input.' }
$restoredAck = @($shm.acks | Where-Object { $_.generation -eq $restored[0].generation -and $_.seq -eq $restored[0].seq -and $_.flags -eq 1 -and $_.mask -eq 1 })
if ($restoredAck.Count -ne 1) { throw 'Restored input has no matching APPLIED acknowledgement.' }
@{
    terminal_ms = $terminal[0].state.ms
    neutral_seq = $neutral[0].seq
    neutral_published_before_reply = $true
    neutral_applied = $true
    publish_to_apply_ms = ($ack[0].apply_qpc - $neutral[0].publish_qpc) * 1000 / $hz
    blocked_commands = $blocked.Count
    terminal_reactivation_publications = $reactivated.Count
    reset_restored_input_applied = $true
} | ConvertTo-Json
