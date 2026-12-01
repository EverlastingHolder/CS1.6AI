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
@{
    terminal_ms = $terminal[0].state.ms
    neutral_seq = $neutral[0].seq
    neutral_published_before_reply = $true
    neutral_applied = $true
    publish_to_apply_ms = ($ack[0].apply_qpc - $neutral[0].publish_qpc) * 1000 / $hz
} | ConvertTo-Json
