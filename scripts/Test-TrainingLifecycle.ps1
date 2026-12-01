[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OwnershipManifest,
    [Parameter(Mandatory)][string]$RconPassword,
    [int]$GamePort = 27033,
    [int]$TrainingPort = 27034,
    [Parameter(Mandatory)][string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
$output = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
$results = [Collections.Generic.List[object]]::new()
$wire = [Collections.Generic.List[object]]::new()
$ownership = Get-Content -LiteralPath $OwnershipManifest -Raw | ConvertFrom-Json
if ($ownership.run_id -notmatch '^[a-f0-9]{32}$' -or $ownership.game_port -ne $GamePort -or $ownership.training_port -ne $TrainingPort) { throw 'Invalid diagnostic ownership manifest.' }
$gameProcess = Get-Process -Id $ownership.game_pid -ErrorAction Stop
$serverProcess = Get-Process -Id $ownership.server_pid -ErrorAction Stop
if ($gameProcess.ProcessName -ne 'hl') { throw 'Expected the owned diagnostic hl process.' }
if ($serverProcess.ProcessName -ne 'hlds') { throw 'Expected the owned diagnostic HLDS process.' }
if ($gameProcess.Path -ne $ownership.game_path -or $gameProcess.StartTime.ToUniversalTime().Ticks.ToString() -cne $ownership.game_start_ticks -or
    $serverProcess.Path -ne $ownership.server_path -or $serverProcess.StartTime.ToUniversalTime().Ticks.ToString() -cne $ownership.server_start_ticks) {
    throw 'Diagnostic process identity does not match the recorded launch.'
}
if (-not ('TrainingProcessControl' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class TrainingProcessControl {
    [DllImport("ntdll.dll")] public static extern int NtSuspendProcess(IntPtr process);
    [DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr process);
}
'@
}
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,$TrainingPort)
$script:client = $null
$suspended = $false
$serverSuspended = $false
function Check([bool]$Value,[string]$Name) {
    if (-not $Value) { throw "FAIL: $Name" }
    $results.Add(@{name=$Name;passed=$true})
}
function Read-Line {
    $bytes = [Collections.Generic.List[byte]]::new()
    while ($bytes.Count -lt 512) {
        $next = $script:client.GetStream().ReadByte()
        if ($next -lt 0) { throw 'Unexpected plugin EOF' }
        $bytes.Add([byte]$next)
        if ($next -eq 10) { return [Text.Encoding]::ASCII.GetString($bytes.ToArray()).TrimEnd("`n") }
    }
    throw 'Oversized plugin reply'
}
function Request([string]$Command) {
    $bytes=[Text.Encoding]::ASCII.GetBytes("$Command`n")
    $timer=[Diagnostics.Stopwatch]::StartNew()
    $script:client.GetStream().Write($bytes,0,$bytes.Length)
    $reply=Read-Line
    $wire.Add(@{command=$Command;reply=$reply;rtt_ms=$timer.Elapsed.TotalMilliseconds})
    return $reply
}
function Connect-Session {
    if ($script:client) { $script:client.Dispose() }
    $deadline=[DateTime]::UtcNow.AddSeconds(10)
    while (-not $listener.Pending()) {
        if ([DateTime]::UtcNow -gt $deadline) { throw 'No TCP reconnect' }
        Start-Sleep -Milliseconds 20
    }
    $script:client=$listener.AcceptTcpClient()
    $script:client.NoDelay=$true
    $script:client.ReceiveTimeout=5000
    Check ((Read-Line) -ceq 'READY 2') 'reconnect greeting'
    $token=[Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(16)).ToLowerInvariant()
    Check ((Request "HELLO $token") -ceq "HELLO_OK $token") 'new session token'
    return $token
}
function Ready-Entities {
    $deadline=[DateTime]::UtcNow.AddSeconds(10)
    do {
        $reply=Request 'PREPARE'
        if ($reply -match '^STATUS [A-Z]+ 1 [0-9]+ [A-Z_]+$') { return }
        Start-Sleep -Milliseconds 100
    } while ([DateTime]::UtcNow -lt $deadline)
    throw "Entities not ready: $reply"
}
function Rcon([string]$Command) {
    $udp=[Net.Sockets.UdpClient]::new()
    $udp.Client.ReceiveTimeout=2000
    $udp.Connect('127.0.0.1',$GamePort)
    try {
        $prefix=[byte[]](255,255,255,255)
        $packet=$prefix+[Text.Encoding]::ASCII.GetBytes("challenge rcon`n")
        $null=$udp.Send($packet,$packet.Length)
        $endpoint=[Net.IPEndPoint]::new([Net.IPAddress]::Any,0)
        $challenge=[Text.Encoding]::ASCII.GetString($udp.Receive([ref]$endpoint))
        if ($challenge -notmatch 'challenge rcon (-?[0-9]+)') { throw 'No RCON challenge' }
        $packet=$prefix+[Text.Encoding]::ASCII.GetBytes("rcon $($Matches[1]) `"$RconPassword`" $Command`n")
        $null=$udp.Send($packet,$packet.Length)
        return [Text.Encoding]::ASCII.GetString($udp.Receive([ref]$endpoint))
    } finally { $udp.Dispose() }
}
try {
    $listener.Start()
    $firstSession=Connect-Session
    Ready-Entities
    Check ((Request 'RESET HEAD 1') -match '^SNAP .* READY HEAD 1 3200 0 ') 'reset after receiver disconnect'
    Check ((Request 'START') -match '^SNAP .* RUNNING HEAD 1 3200 0 ') 'start before watchdog fault'
    Check ([TrainingProcessControl]::NtSuspendProcess($gameProcess.Handle) -eq 0) 'suspend owned client'
    $suspended=$true
    try {
        $deadline=[DateTime]::UtcNow.AddSeconds(2)
        $firstStallSnapshot = $null
        $lastStallSnapshot = $null
        do {
            $reply=Request 'SAMPLE'
            if ($reply -match '^ERR ABORTED ABORTED [0-9]+$') { break }
            if ($reply -match '^SNAP ') {
                $parts=$reply.Split(' ')
                if ($null -eq $firstStallSnapshot) { $firstStallSnapshot=[int]$parts[3] }
                $lastStallSnapshot=[int]$parts[3]
            }
            Start-Sleep -Milliseconds 20
        } while ([DateTime]::UtcNow -lt $deadline)
        if ($reply -match '^ERR ABORTED ABORTED [0-9]+$') {
            $null=Request 'STATUS'
            Check $true 'client stall invalidates snapshot; abort reason recorded without inferring callback absence'
        } else {
            Check ($lastStallSnapshot -gt $firstStallSnapshot) 'client stall still produces server PostThink snapshots'
        }
    } finally {
        Check ([TrainingProcessControl]::NtResumeProcess($gameProcess.Handle) -eq 0) 'resume owned client'
        $suspended=$false
    }
    Ready-Entities
    Check ((Request 'RESET HEADX 2') -match '^SNAP .* READY HEADX 2 3200 0 ') 'reset after watchdog'
    # A stopped HLDS cannot execute either callback. The external timeout must
    # detect this case; no synthetic server result can be delivered while stopped.
    Check ([TrainingProcessControl]::NtSuspendProcess($serverProcess.Handle) -eq 0) 'suspend owned server'
    $serverSuspended=$true
    try {
        $script:client.ReceiveTimeout=400
        $timedOut=$false
        try { $null=Request 'SAMPLE' } catch [IO.IOException] {
            $timedOut=$_.Exception.InnerException.SocketErrorCode -eq [Net.Sockets.SocketError]::TimedOut
            if (-not $timedOut) { throw }
        }
        Check $timedOut 'stopped HLDS detected by external network timeout'
    } finally {
        $null=[TrainingProcessControl]::NtResumeProcess($serverProcess.Handle)
        $serverSuspended=$false
        $script:client.ReceiveTimeout=5000
    }
    Check ((Read-Line) -match '^SNAP ') 'pending reply resumes only after server resumes'
    $script:client.Dispose()
    $secondSession=Connect-Session
    Check ($firstSession -cne $secondSession) 'session key changes after TCP loss'
    Check ((Request 'SAMPLE') -match '^ERR (NOT_READY|ABORTED) (UNAVAILABLE|ABORTED) 0$') 'old episode inaccessible after reconnect'
    Ready-Entities
    $null=Request 'RESET HEAD 1'
    $null=Request 'START'
    $null=Rcon 'kick "Aim Target"'
    $deadline=[DateTime]::UtcNow.AddSeconds(3)
    do {
        $reply=Request 'SAMPLE'
        if ($reply -match '^ERR (ABORTED|NOT_READY) (ABORTED|UNAVAILABLE) [0-9]+$') { break }
        Start-Sleep -Milliseconds 20
    } while ([DateTime]::UtcNow -lt $deadline)
    Check ($reply -match '^ERR (ABORTED|NOT_READY) (ABORTED|UNAVAILABLE) [0-9]+$') 'target loss invalidates snapshot'
    Ready-Entities
    Check ((Request 'RESET HEAD 1') -match '^SNAP .* READY HEAD 1 3200 0 ') 'prepare restores target with fresh identity'
    $null=Request 'START'
    foreach ($action in 0..8) {
        Check ((Request "CONTROL $action") -match '^SNAP .* RUNNING HEAD 1 3200 ') "server control action $action"
    }
    # Keep one CONTROL outstanding per PostThink through the exact terminal
    # transition: the last deferred reply must complete with the frozen SNAP.
    $deadline=[DateTime]::UtcNow.AddSeconds(8)
    do {
        $terminal=Request 'CONTROL 1'
        if ($terminal -match '^SNAP .* TERMINAL HEAD 1 3200 ') { break }
        if ($terminal -match '^ERR CONTROL TERMINAL [0-9]+$') {
            # Terminal may occur after the preceding reply and before this
            # request is parsed. The rejected CONTROL must not hide SAMPLE.
            $terminal=Request 'SAMPLE'
            break
        }
        if ([DateTime]::UtcNow -gt $deadline) { throw 'No terminal reply to pending CONTROL' }
    } while ($true)
    Check ($terminal -match '^SNAP .* TERMINAL HEAD 1 3200 ') 'CONTROL terminal boundary yields or preserves final snapshot'
    Check ((Request 'STOP') -ceq 'OK STOP') 'stop leaves terminal session usable'
    Check ((Request 'SAMPLE') -ceq $terminal) 'terminal sample remains exact after STOP'
    $null=Rcon 'kick "Aim Target"'
    $deadline=[DateTime]::UtcNow.AddSeconds(3)
    do {
        $reply=Request 'SAMPLE'
        if ($reply -match '^ERR (ABORTED|NOT_READY) TERMINAL [0-9]+$') { break }
        Start-Sleep -Milliseconds 20
    } while ([DateTime]::UtcNow -lt $deadline)
    Check ($reply -match '^ERR (ABORTED|NOT_READY) TERMINAL [0-9]+$') 'entity loss hides terminal payload without rewriting it'
    Ready-Entities
    $null=Request 'RESET HEAD 1'
    $null=Request 'START'
    $beforeLoss=Rcon 'status'
    $humans=@([regex]::Matches($beforeLoss, '(?m)^#\s*\d+\s+"([^"\r\n]+)"\s+(\d+)\s+(\S+)') | Where-Object { $_.Groups[1].Value -ne 'Aim Target' -and $_.Groups[3].Value -ne 'BOT' })
    Check ($humans.Count -eq 1) 'identify owned client userid before hard loss'
    $lostUserid=$humans[0].Groups[2].Value
    Stop-Process -InputObject $gameProcess -Force
    $gameProcess.WaitForExit()
    $deadline=[DateTime]::UtcNow.AddSeconds(3)
    do {
        $reply=Request 'SAMPLE'
        if ($reply -match '^ERR (ABORTED|NOT_READY) (ABORTED|UNAVAILABLE) [0-9]+$') { break }
        Start-Sleep -Milliseconds 20
    } while ([DateTime]::UtcNow -lt $deadline)
    Check ($reply -match '^ERR (ABORTED|NOT_READY) (ABORTED|UNAVAILABLE) [0-9]+$') 'client loss invalidates snapshot'
    $afterLoss=Rcon 'status'
    $wire.Add(@{command='RCON STATUS AFTER CLIENT LOSS';reply=$afterLoss})
    # A hard process kill does not send the GoldSrc disconnect packet. Preserve
    # that fault evidence, then release the known dead client's slot for rejoin.
    if ($afterLoss -match "(?m)^#\s*\d+\s+`"[^`"\r\n]+`"\s+$lostUserid\s+") {
        $null=Rcon "kick #$lostUserid"
    }
    Check ((Request 'STATUS') -match '^STATUS (ABORTED|UNAVAILABLE) 0 [0-9]+ [A-Z_]+$') 'release dead client slot before rejoin'
    Write-Output "Training lifecycle PASS ($($results.Count) assertions). $output"
} finally {
    if ($suspended) { $null=[TrainingProcessControl]::NtResumeProcess($gameProcess.Handle) }
    if ($serverSuspended) { $null=[TrainingProcessControl]::NtResumeProcess($serverProcess.Handle) }
    if ($script:client) { $script:client.Dispose() }
    $listener.Stop()
    $gameProcess.Dispose()
    $serverProcess.Dispose()
    $results.ToArray() | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $output 'assertions.json') -Encoding utf8
    $wire.ToArray() | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $output 'wire.json') -Encoding utf8
}
