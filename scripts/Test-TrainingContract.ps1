[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)][int]$GamePort = 27033,
    [ValidateRange(5, 120)][int]$TimeoutSeconds = 30
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$server = $null
$stdout = Join-Path $root "work/cs16/counterstrafe-$GamePort/stdout.txt"
$stderr = Join-Path $root "work/cs16/counterstrafe-$GamePort/stderr.txt"
try {
    $server = & (Join-Path $root 'environment/server/Start-Counterstrafe.ps1') -AimTraining -TrainingContractProbe -GamePort $GamePort
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    while ([DateTime]::UtcNow -lt $deadline) {
        $server.Refresh()
        if ($server.HasExited) { throw "Contract probe server exited: $($server.ExitCode). See $stdout and $stderr." }
        if (Test-Path -LiteralPath $stdout) {
            $log = Get-Content -LiteralPath $stdout -Raw
            if ($log -match '\[AMXX\] Plugin says: ([^\r\n]+)') {
                throw "Contract probe failed: $($Matches[1]). See $stdout."
            }
            if ($log -match '\[training_contract_probe\] PASS \((\d+) assertions\)') {
                Write-Output "Training contract probe PASS ($($Matches[1]) assertions)"
                return
            }
        }
        Start-Sleep -Milliseconds 100
    }
    throw "Contract probe did not report PASS within $TimeoutSeconds seconds. See $stdout and $stderr."
} finally {
    if ($server) {
        $server.Refresh()
        if (-not $server.HasExited) { Stop-Process -InputObject $server -Force }
        $server.WaitForExit()
        $server.Dispose()
    }
}
